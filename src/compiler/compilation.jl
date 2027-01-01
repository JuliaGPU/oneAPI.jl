## gpucompiler interface implementation

Base.@kwdef struct oneAPICompilerParams <: AbstractCompilerParams
    sub_group_size::Union{Nothing,Int} = nothing
    register_file::Symbol = :default
end

const register_file_flags = (default = "", large = "-ze-opt-large-register-file",
                             auto = "-ze-intel-enable-auto-large-GRF-mode")

const oneAPICompilerConfig = CompilerConfig{SPIRVCompilerTarget, oneAPICompilerParams}
const oneAPICompilerJob = CompilerJob{SPIRVCompilerTarget,oneAPICompilerParams}

"""
    oneAPIResults

Cached compilation results for a oneAPI kernel job, managed by
`GPUCompiler.cached_results`. Fields are populated through the compile pipeline:
`image` (SPIR-V bytes), `entry`, `relocations` and `exception_sites` after codegen, and
`kernels` after the session-local link onto a Level Zero module. All but `kernels` are
session-portable (cached through precompilation); `kernels` is never populated during
precompilation. `param_spill`, the arguments the kernel takes through memory, is cached
along with the image it describes.
`image === nothing` identifies a job that has not been compiled yet.

`kernels` is a small linear cache of `(ZeContext, ZeDevice, ZeKernel)` tuples. The cache
partition already covers everything that affects codegen via `GPUCompiler.cache_owner`, so
the only runtime-visible dimensions left are the Level Zero context and device that own the
linked `ZeKernel` (a `ZeModule` is built for a specific `(context, device)` pair). A linear
scan with `===`/`==` is fastest in the common case (n=1) and stays cheap for the rare
workload that bounces between a handful of contexts or devices.
"""
mutable struct oneAPIResults
    image::Union{Nothing, Vector{UInt8}}                    # SPIR-V binary
    entry::Union{Nothing, String}
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    param_spill::Union{Nothing, GPUCompiler.ParamSpillPlan} # arguments passed through memory
    kernels::Vector{Tuple{ZeContext, ZeDevice, ZeKernel}}   # session-local; linear-scanned
    oneAPIResults() = new(nothing, nothing, GPUCompiler.Relocations(),
                          GPUCompiler.ExceptionSite[], nothing,
                          Tuple{ZeContext, ZeDevice, ZeKernel}[])
end

# The compiler runs in the world at the end of `__init__`, so that it keeps using the code
# that was precompiled for it when packages loaded later invalidate some of that code.
# Kernels are still compiled in the world of the launch. Defined for our own jobs only:
# other packages can add compiler methods for their own parameter types.
const initialization_world = GPUCompiler.FrozenWorld()
GPUCompiler.compiler_world(@nospecialize(job::oneAPICompilerJob)) = initialization_world

GPUCompiler.runtime_module(::oneAPICompilerJob) = oneAPI
GPUCompiler.uses_exception_sites(::oneAPICompilerJob) = true

GPUCompiler.kernel_state_type(::oneAPICompilerJob) = KernelState

# Kernels read the addresses of the Julia values they use from a table that launches pass in
# the `KernelState`, so their SPIR-V is session-portable and can be cached in package images.
# Unoptimized jobs have no kernel state.
GPUCompiler.relocation_lowering(@nospecialize(job::oneAPICompilerJob)) =
    (job.config.kernel && job.config.optimize && LLVM.version() >= v"17") ?
        (:table) : (:bake)

function GPUCompiler.relocation_table_pointer(@nospecialize(job::oneAPICompilerJob),
                                              builder::LLVM.IRBuilder, fun::LLVM.Function)
    # parameter 1 points to the kernel state wrapped in a single-field struct (same offsets)
    fun in GPUCompiler.kernels(LLVM.parent(fun)) ||
        error("Function `$(LLVM.name(fun))` is not a kernel, so it cannot carry relocations")
    state_ptr = LLVM.parameters(fun)[1]
    state_ptr.value_type isa LLVM.PointerType ||
        error("Expected a kernel-state pointer argument, got $(state_ptr.value_type)")

    # by byte offset, as LLVM numbers the struct's fields differently than Julia
    T_word = LLVM.Int64Type()
    offset = fieldoffset(KernelState, findfirst(==(:reloc_table), fieldnames(KernelState)))
    field_ptr = LLVM.inbounds_gep!(builder, LLVM.Int8Type(), state_ptr,
                                   [LLVM.ConstantInt(LLVM.Int32Type(), offset)])
    word = LLVM.load!(builder, T_word, field_ptr, "reloc_table")
    word.alignment = sizeof(UInt64)
    return LLVM.inttoptr!(builder, word, LLVM.PointerType(AS.CrossWorkgroup))
end

# SPIR-V doesn't support 128-bit integers, so keep 64-bit integer math (e.g. `Rational`
# comparisons) that Base computes with them out of Int128. Some of Base's exceptions format
# their message with `string`, which doesn't compile, so throw those with a constant message.
function GPUCompiler.method_tables(job::oneAPICompilerJob)
    if job.config.target.supports_fp64
        (method_table, SPIRVIntrinsics.method_table, GPUToolbox.Overlays.int128_overrides,
         GPUToolbox.Overlays.throw_overrides)
    else
        # keep single-precision math that Base computes in Float64 out of double precision
        (method_table, SPIRVIntrinsics.method_table, GPUToolbox.Overlays.float64_overrides,
         GPUToolbox.Overlays.int128_overrides, GPUToolbox.Overlays.throw_overrides)
    end
end

# filter out OpenCL built-ins
# TODO: eagerly lower these using the translator API
GPUCompiler.isintrinsic(job::oneAPICompilerJob, fn::String) =
    invoke(GPUCompiler.isintrinsic,
           Tuple{CompilerJob{SPIRVCompilerTarget}, typeof(fn)},
           job, fn) ||
    in(fn, known_intrinsics) ||
    contains(fn, "__spirv_")

function GPUCompiler.finish_module!(job::oneAPICompilerJob, mod::LLVM.Module,
                                    entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CompilerJob{SPIRVCompilerTarget}, typeof(mod), typeof(entry)},
                   job, mod, entry)

    # require a sub-group size, instead of letting the compiler choose one
    if job.config.params.sub_group_size !== nothing
        entry.metadata["intel_reqd_sub_group_size"] = MDNode([ConstantInt(Int32(job.config.params.sub_group_size))])
    end

    # OpenCL 2.0
    push!(
        get!(mod.metadata, "opencl.ocl.version").operands,
          MDNode([ConstantInt(Int32(2)),
                  ConstantInt(Int32(0))]))

    # SPIR-V 1.5
    push!(
        get!(mod.metadata, "opencl.spirv.version").operands,
          MDNode([ConstantInt(Int32(1)),
                  ConstantInt(Int32(5))]))

    return entry
end

function GPUCompiler.finish_ir!(job::oneAPICompilerJob, mod::LLVM.Module,
                                entry::LLVM.Function)
    # GPUCompiler adds the kernel state parameter during optimization. Initialize the heap
    # before SPIR-V lowering converts the state to a reference.
    job.config.kernel && job.config.optimize && add_heap!(mod, entry)

    entry = invoke(GPUCompiler.finish_ir!,
                   Tuple{CompilerJob{SPIRVCompilerTarget}, typeof(mod), typeof(entry)},
                   job, mod, entry)

    return entry
end

# The matrix instruction needs an extension that only some kernels are compiled with (see
# `_subgroup_matrix_extension!`). Without it, LLVM's SPIR-V back-end fails with a fatal error,
# so reject the kernel before it gets there.
function GPUCompiler.validate_ir(job::oneAPICompilerJob, mod::LLVM.Module, callers)
    errors = invoke(GPUCompiler.validate_ir,
                    Tuple{CompilerJob{SPIRVCompilerTarget}, typeof(mod), typeof(callers)},
                    job, mod, callers)

    ext = "SPV_INTEL_subgroup_matrix_multiply_accumulate"
    if GPUCompiler.spirv_extension_enabled(job.config.target.extensions, ext) !== true
        for f in mod.functions
            startswith(f.name, "_Z45__spirv_SubgroupMatrixMultiplyAccumulateINTEL") || continue
            for inst in f.users
                inst isa LLVM.CallInst || continue
                push!(errors, ("sub-group matrix instruction without $ext, which is \
                                only enabled for supported devices and sub-group sizes",
                               GPUCompiler.backtrace(inst), string(inst)))
                GPUCompiler.record_callers!(callers, errors[end], inst)
            end
        end
    end

    return errors
end

# Reserve a private arena only when device code reads the heap pointer. At this point,
# GPUCompiler has threaded the state through callees as a leading by-value argument.
#
# The LLVM types are taken from that argument rather than converted from `KernelState`:
# with GPUCompiler's llvmgpu toolchain the IR can belong to libLLVMGPU, a newer LLVM than
# Julia's, whose context Julia's code generator cannot create types in.
function add_heap!(mod::LLVM.Module, entry::LLVM.Function)
    heap_field = Base.fieldindex(KernelState, :heap) - 1
    params = entry.parameters
    T_state = isempty(params) ? nothing : params[1].value_type
    if !(T_state isa LLVM.StructType &&
         length(T_state.elements) == fieldcount(KernelState) &&
         T_state.elements[heap_field+1] isa LLVM.PointerType)
        error("kernel `$(entry.name)` does not take the kernel state as its first argument")
    end
    uses_heap(mod, T_state, heap_field) || return false

    state = params[1]
    # collect the users now, before the insertvalue below becomes one of them
    users = collect(state.users)

    T_size = LLVM.IntType(8 * sizeof(Csize_t))
    T_heap = LLVM.StructType([T_size, T_size, LLVM.ArrayType(LLVM.Int8Type(), HEAP_SIZE)])
    T_ptr = T_state.elements[heap_field+1]
    @dispose builder = IRBuilder() begin
        position!(builder, LLVM.at_begin(entry.entry))

        heap = alloca!(builder, T_heap, "heap"; align = HEAP_ALIGNMENT)
        store!(builder, ConstantInt(T_size, 0), struct_gep!(builder, T_heap, heap, 0))
        store!(builder, ConstantInt(T_size, HEAP_SIZE), struct_gep!(builder, T_heap, heap, 1))

        # Replace the original uses, excluding the insertvalue that constructs the state.
        ptr = pointercast!(builder, heap, T_ptr)
        new_state = insert_value!(builder, state, ptr, heap_field, "state")
        for u in users
            replace!(u.operands, state => new_state)
        end
    end

    return true
end

# Inspect field reads rather than calls to malloc, which may already have been inlined.
function uses_heap(mod::LLVM.Module, T_state::LLVMType, heap_field::Integer)
    for f in mod.functions, bb in f.blocks, inst in bb.instructions
        inst isa LLVM.ExtractValueInst || continue
        inst.operands[1].value_type == T_state || continue
        first(inst.indices) == heap_field && return true
    end
    return false
end

## compiler implementation (configure, compile, and link)

# cache of compiler configurations, per device (but additionally configurable via kwargs)
const _toolchain = Ref{Any}()
const _compiler_configs = Dict{UInt, oneAPICompilerConfig}()
const compiler_config_lock = ReentrantLock()
function compiler_config(dev; kwargs...)
    # (as a `NamedTuple`: hashing the `Pairs` boxes each value, on every launch)
    h = hash(dev.driver, hash(dev, hash(values(kwargs))))
    Base.@lock compiler_config_lock begin
        get!(_compiler_configs, h) do
            _compiler_config(dev; kwargs...)
        end
    end
end

# Whether the driver's IGC rounds the results of bfloat16 arithmetic correctly. Before 2.43,
# IGC rounds those of additions, subtractions and multiplications towards zero on devices
# without native bfloat16 arithmetic (intel/intel-graphics-compiler@0a505024a, #783).
# libigc_jll carries a backport of that fix since 2.41.5+7, but NEO_jll's compat can't
# require that build, so check the version that is loaded (`jll_igc`, `nothing` when the
# driver isn't the one from the JLLs). For other drivers, require NEO 26.44 (build 40734),
# the first release with IGC 2.43; Level Zero reports the NEO build as the patch version of
# the driver. This assumes a driver's NEO build implies its IGC version, as in Intel's Linux
# releases; Intel's Windows drivers report NEO builds too, but don't name their IGC.
function _igc_rounds_bfloat16(jll_igc::Union{Nothing,VersionNumber}, driver_build::Integer)
    jll_igc === nothing && return driver_build >= 40734
    return v"2.41.5+7" <= jll_igc < v"2.41.6" || jll_igc >= v"2.43"
end

# Whether the driver's SPIR-V runtime accepts the SPV_KHR_bfloat16 extension.
#
# XXX: this mirrors IGC's platform table, because IGC terminates the process when a module
#      uses an extension it doesn't accept on the device, and Level Zero has no query for
#      the accepted extensions (intel/intel-graphics-compiler#452). IGC 2.41 accepts
#      SPV_KHR_bfloat16 on Xe-HPG and newer cores except Meteor Lake (`SPIRVExtensions.td`;
#      2.34 behaves the same), which corresponds to graphics IP 12.55 and up, excluding 12.70
#      and 12.71 (MTL, and the ARL-U/S parts that share its IP). Re-check with every IGC bump.
#      ZE_extension_bfloat16_conversions is no substitute: it covers the conversion
#      instructions of SPV_INTEL_bfloat16_conversion, which NEO 26.35 advertises everywhere.
function _driver_supports_bfloat16_spirv(dev=device())
    @static isdefined(Core, :BFloat16) || return false
    oneL0.LTS[] && return false
    _igc_rounds_bfloat16(oneL0.jll_igc_version(),
                         oneL0.properties(dev.driver).driverVersion.patch) || return false
    ip = oneL0.ip_version(dev)
    ip === nothing && return false
    arch_release = (Int(ip >> 22), Int((ip >> 14) & 0xff))
    return arch_release >= (12, 55) && arch_release ∉ ((12, 70), (12, 71))
end

"""
    oneAPI.subgroup_matrix_shapes(dev, TA, TC)

Return the shapes of sub-group matrix multiply-accumulate instructions on `dev`.

The result is a tuple of `(M, N, K)` shapes that kernels on device `dev` can use with this
version of oneAPI.jl and the selected driver, for inputs of element type `TA` and an
accumulator of element type `TC`, in order of preference. It is empty when there are none,
in which case kernels have to use another implementation.

A shape describes a single instruction executed by one sub-group, not a work-group tile.
`N` is the sub-group width it runs at: a kernel using a shape has to be launched with
`sub_group_size = N`.

On Data Center GPU Max devices on Linux with NEO build 33578 or newer and `ONEAPI_LTS`
disabled, `M` is 8, 4, 2 or 1 and `N` is 16 for these types:

| `TA`               | `TC`                          | `K` | function                                       |
|:-------------------|:------------------------------|:----|:-----------------------------------------------|
| `Float16`          | `Float32` or `Float16`        | 16  | [`oneAPI.sub_group_f16_f16_matrix_mad_k16`](@ref)   |
| `Core.BFloat16`    | `Float32` or `Core.BFloat16`  | 16  | [`oneAPI.sub_group_bf16_bf16_matrix_mad_k16`](@ref) |
| `Int8`             | `Int32`                       | 32  | [`oneAPI.sub_group_i8_i8_matrix_mad_k32`](@ref)     |
| `UInt8`            | `Int32`                       | 32  | [`oneAPI.sub_group_u8_u8_matrix_mad_k32`](@ref)     |

`Core.BFloat16` is only defined on Julia 1.11 and newer.

!!! warning
    This function is experimental, and may change or be removed in a minor release.
"""
function subgroup_matrix_shapes(dev, ::Type{TA}, ::Type{TC}) where {TA, TC}
    _subgroup_matrix_k(TA, TC) === nothing && return ()
    return _subgroup_matrix_shapes(_subgroup_matrix_widths(dev), TA, TC)
end
function _subgroup_matrix_shapes(widths, TA, TC)
    K = _subgroup_matrix_k(TA, TC)
    K === nothing && return ()
    return Tuple((M, N, K) for N in widths for M in _MATRIX_ROWS)
end

# The K of the instruction for inputs of type TA and an accumulator of type TC, or `nothing`
# if no form of it takes those types (cf. `_MATRIX_FORMS`).
_subgroup_matrix_k(::Type, ::Type) = nothing
_subgroup_matrix_k(::Type{Float16}, ::Type{Float32}) = 16
_subgroup_matrix_k(::Type{Float16}, ::Type{Float16}) = 16
_subgroup_matrix_k(::Type{Int8}, ::Type{Int32}) = 32
_subgroup_matrix_k(::Type{UInt8}, ::Type{Int32}) = 32
@static if isdefined(Core, :BFloat16)
    _subgroup_matrix_k(::Type{Core.BFloat16}, ::Type{Float32}) = 16
    _subgroup_matrix_k(::Type{Core.BFloat16}, ::Type{Core.BFloat16}) = 16
end

# The sub-group widths N at which kernels can use the instruction (in all of its forms),
# which both `subgroup_matrix_shapes` and `_compiler_config` go by.
#
# Level Zero doesn't report the supported shapes, and probing can terminate the
# process in IGC (intel/intel-graphics-compiler#452). Arc offers SIMD16 and DPAS,
# for example, but only supports the SIMD8 forms. Restrict the instruction to Xe-HPC.
#
# The oldest reported working stack is a Max 1550 with system NEO 25.18.33578
# and IGC 2.11.37 (JuliaGPU/oneAPI.jl#815, #848). Level Zero reports the NEO build
# as the patch version of the driver. It doesn't identify the paired IGC.
function _subgroup_matrix_widths(lts::Bool, ip, driver::VersionNumber, sub_group_sizes)
    (lts || ip === nothing) && return ()
    (Int(ip >> 22), Int((ip >> 14) & 0xff)) == (12, 60) || return ()
    driver.patch >= 33578 || return ()
    16 in sub_group_sizes || return ()
    return (16,)
end
function _subgroup_matrix_widths(dev, sub_group_sizes=nothing)
    Sys.islinux() || return ()
    sizes = @something(sub_group_sizes, oneL0.compute_properties(dev).subGroupSizes)
    return _subgroup_matrix_widths(oneL0.LTS[], oneL0.ip_version(dev),
                                   oneL0.properties(dev.driver).driverVersion, sizes)
end

# The instruction's N is the sub-group width, so only allow it in kernels that requested
# such a width: elsewhere, using it fails to compile instead of producing a module that IGC
# may reject or miscompile.
function _subgroup_matrix_extension!(extensions, widths, sub_group_size)
    if sub_group_size !== nothing && sub_group_size in widths
        push!(extensions, "SPV_INTEL_subgroup_matrix_multiply_accumulate")
    end
    return extensions
end

# The atomic operations that GPUCompiler may select SPIR-V instructions for; the others are
# implemented with compare-and-swap loops.
function _atomics_capabilities(dev, properties; supports_fp16, supports_fp64)
    int64 = properties.flags & oneL0.ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS ==
            oneL0.ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS

    fp_atomics = oneL0.float_atomic_properties(dev)
    fp_atomics === nothing && return SPIRVAtomics(; int64)
    has_add(flags, flag) = flags & flag == flag
    global_add = oneL0.ZE_DEVICE_FP_ATOMIC_EXT_FLAG_GLOBAL_ADD
    local_add = oneL0.ZE_DEVICE_FP_ATOMIC_EXT_FLAG_LOCAL_ADD

    # IGC rejects (and exits the process on) SPIR-V modules with half-precision atomic
    # additions on devices that don't report them, e.g. Xe-LP. Xe-LP does report
    # double-precision atomics without supporting double-precision arithmetic, though.
    return SPIRVAtomics(;
        int64,
        fadd_f16_global = supports_fp16 && has_add(fp_atomics.fp16flags, global_add),
        fadd_f16_local  = supports_fp16 && has_add(fp_atomics.fp16flags, local_add),
        fadd_f32_global = has_add(fp_atomics.fp32flags, global_add),
        fadd_f32_local  = has_add(fp_atomics.fp32flags, local_add),
        fadd_f64_global = supports_fp64 && has_add(fp_atomics.fp64flags, global_add),
        fadd_f64_local  = supports_fp64 && has_add(fp_atomics.fp64flags, local_add),
    )
end

@noinline function _compiler_config(dev::ZeDevice; kernel=true, name=nothing, always_inline=false,
                                    sub_group_size=nothing, register_file=:default,
                                    kernel_param_budget=nothing,
                                    debug_level=Base.JLOptions().debug_level, kwargs...)
    properties = oneL0.module_properties(dev)
    support = eltype_support(dev)
    supports_fp16 = support.float16
    supports_fp64 = support.float64

    sizes = nothing
    if sub_group_size !== nothing
        sizes = oneL0.compute_properties(dev).subGroupSizes
        sub_group_size in sizes ||
            throw(ArgumentError("Sub-group size $sub_group_size is not supported by this device, which supports $(join(sizes, ", "))"))
    end
    haskey(register_file_flags, register_file) ||
        throw(ArgumentError("Register-file mode $(repr(register_file)) is not one of $(join(map(repr, keys(register_file_flags)), ", "))"))

    # SPIR-V codegen path. The Aurora LTS NEO/IGC runtime only accepts SPIR-V from the
    # Khronos translator; the rolling stack uses the LLVM SPIR-V back-end. GPUCompiler picks
    # the tool from the target's `backend` field and loads the JLL lazily, so both can be
    # listed as deps and the choice is made here at compile time. Either way the extensions
    # below have to be declared explicitly; the ones that atomics need are added by
    # GPUCompiler based on `atomics`.
    # TODO: emit printf format strings in constant memory
    extensions = String[
        "SPV_EXT_relaxed_printf_string_address_space",
    ]
    if oneL0.LTS[]
        backend = :khronos
        # The LTS SPIR-V stack cannot codegen native bfloat in generic kernels (clamp! ->
        # InvalidIRError, and SPV_KHR_bfloat16 segfaults NEO), so keep bf16 off entirely on
        # this path; the test suite gates bf16 eltypes on `!oneL0.LTS[]` to match.
        supports_bfloat16 = false
    else
        backend = :llvm
        supports_bfloat16 = _driver_supports_bfloat16_spirv(dev)
        if supports_bfloat16
            push!(extensions, "SPV_KHR_bfloat16")
        end
        if sub_group_size !== nothing
            _subgroup_matrix_extension!(extensions, _subgroup_matrix_widths(dev, sizes),
                                        sub_group_size)
        end
    end
    extensions_str = join(map(ext -> "+$ext", extensions), ",")

    atomics = _atomics_capabilities(dev, properties; supports_fp16, supports_fp64)

    _compiler_config(nothing; kernel, name, always_inline, sub_group_size, register_file,
                     kernel_param_budget, debug_level, backend, extensions=extensions_str,
                     atomics, supports_fp16, supports_fp64, supports_bfloat16, kwargs...)
end

# A portable target for ahead-of-time compilation, independent of the build machine.
@noinline function _compiler_config(::Nothing; kernel=true, name=nothing, always_inline=false,
                                    sub_group_size=nothing, register_file=:default,
                                    kernel_param_budget=nothing,
                                    debug_level=Base.JLOptions().debug_level,
                                    backend=:llvm,
                                    extensions="+SPV_EXT_relaxed_printf_string_address_space",
                                    atomics=SPIRVAtomics(; int64=false),
                                    supports_fp16=false, supports_fp64=false,
                                    supports_bfloat16=false, kwargs...)
    haskey(register_file_flags, register_file) ||
        throw(ArgumentError("Register-file mode $(repr(register_file)) is not supported"))

    # create GPUCompiler objects
    # Level Zero supports generic pointers, which kernels need to pass arguments they take
    # through memory (see `kernel_param_budget`) to functions that aren't inlined
    target = SPIRVCompilerTarget(; backend, extensions, atomics,
                                   supports_fp16, supports_fp64, supports_bfloat16,
                                   supports_generic_pointers = true, driver = :intel,
                                   kwargs...)
    params = oneAPICompilerParams(; sub_group_size, register_file)
    CompilerConfig(target, params; kernel, name, always_inline, debug_level,
                   kernel_param_budget)
end

const CompiledResults = @NamedTuple{image::Vector{UInt8}, entry::String,
                                    relocations::GPUCompiler.Relocations,
                                    exception_sites::Vector{GPUCompiler.ExceptionSite},
                                    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}}

# compile to SPIR-V; the session-portable results are cached through precompilation
function compile_to_obj(@nospecialize(job::CompilerJob))
    return GPUCompiler.invoke_compiler(job) do job
        GPUCompiler.compile(:obj, job) do asm, meta
            CompiledResults((asm, meta.entry.name, meta.relocations, meta.exception_sites,
                             meta.param_spill))
        end
    end::CompiledResults
end

# Synchronous immediate command lists that upload relocation tables, so that linking never
# waits for work on a user's stream or queue. Protected by `zefunction_lock`.
const reloc_uploaders = Dict{Tuple{ZeContext, ZeDevice}, oneL0.ZeImmediateCommandList}()

# Materialize the relocation table of `kernel`, and store its address where launches pass it
# in the kernel state. Kernels declare indirect access, so every separate allocation would be
# made resident for every launch of every kernel; the table is sub-allocated from the device
# pool instead. It lives as long as the kernel.
function upload_reloc_table!(kernel::ZeKernel, relocs::GPUCompiler.Relocations,
                             ctx::ZeContext, dev::ZeDevice)
    words = GPUCompiler.resolved_relocation_table(relocs)
    # a chunk without outstanding work, so that linking doesn't wait for its previous user
    managed = alloc_managed(oneL0.DeviceBuffer, ctx, dev, sizeof(words), sizeof(UInt64);
                            clean=true)
    managed.owner = nothing
    finalizer(_ -> release(managed), kernel)

    list = get!(reloc_uploaders, (ctx, dev)) do
        oneL0.ZeImmediateCommandList(ctx, dev; mode=oneL0.ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS)
    end
    GC.@preserve words oneL0.append_copy!(list, pointer(managed.mem), pointer(words),
                                          sizeof(words))
    kernel.reloc_table = UInt(pointer(managed.mem)) % UInt64
    return
end

# link the SPIR-V bytes into a session-local `ZeKernel` on the given context and device.
function link_kernel(image::Vector{UInt8}, entry::String, relocs::GPUCompiler.Relocations,
                     exception_sites::Vector{GPUCompiler.ExceptionSite},
                     ctx::ZeContext, dev::ZeDevice; log::Bool=true, build_flags::String="")
    mod = ZeModule(ctx, dev, image; log, build_flags)
    kernel = kernels(mod)[entry]
    kernel.exception_sites = exception_sites
    isempty(relocs) || upload_reloc_table!(kernel, relocs, ctx, dev)

    # Kernels receive their arrays as `oneDeviceArray` structs, so to Level Zero every USM
    # pointer they dereference is an indirect access. Without declaring that, the driver
    # only maps the allocations we explicitly made resident, and a shared allocation that
    # reuses the address of a freed (but never evicted) one isn't visible to the kernel:
    # it reads zeros (JuliaGPU/oneAPI.jl#661). SYCL declares the same for all its kernels.
    oneL0.indirect_access!(
        kernel, oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE |
            oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST |
            oneL0.ZE_KERNEL_INDIRECT_ACCESS_FLAG_SHARED
    )

    return kernel
end
