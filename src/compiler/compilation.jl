## gpucompiler interface implementation

Base.@kwdef struct oneAPICompilerParams <: AbstractCompilerParams
    sub_group_size::Union{Nothing,Int} = nothing
end

const oneAPICompilerConfig = CompilerConfig{SPIRVCompilerTarget, oneAPICompilerParams}
const oneAPICompilerJob = CompilerJob{SPIRVCompilerTarget,oneAPICompilerParams}

"""
    oneAPIResults

Cached compilation results for a oneAPI kernel job, managed by
`GPUCompiler.cached_results`. Fields are populated through the compile pipeline:
`image` (SPIR-V bytes), `entry` and `exception_sites` after codegen, and `kernels` after the
session-local link onto a Level Zero module. The first three are session-portable (cached
through precompilation); `kernels` is session-local and never populated during
precompilation.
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
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    kernels::Vector{Tuple{ZeContext, ZeDevice, ZeKernel}}   # session-local; linear-scanned
    oneAPIResults() = new(nothing, nothing, GPUCompiler.ExceptionSite[],
                          Tuple{ZeContext, ZeDevice, ZeKernel}[])
end

GPUCompiler.runtime_module(::oneAPICompilerJob) = oneAPI
GPUCompiler.uses_exception_sites(::oneAPICompilerJob) = true

GPUCompiler.kernel_state_type(::oneAPICompilerJob) = KernelState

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
    ip = oneL0.ip_version(dev)
    ip === nothing && return false
    arch_release = (Int(ip >> 22), Int((ip >> 14) & 0xff))
    return arch_release >= (12, 55) && arch_release ∉ ((12, 70), (12, 71))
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

@noinline function _compiler_config(dev; kernel=true, name=nothing, always_inline=false,
                                    sub_group_size=nothing,
                                    debug_level=Base.JLOptions().debug_level, kwargs...)
    properties = oneL0.module_properties(dev)
    support = eltype_support(dev)
    supports_fp16 = support.float16
    supports_fp64 = support.float64

    if sub_group_size !== nothing
        sizes = oneL0.compute_properties(dev).subGroupSizes
        sub_group_size in sizes ||
            throw(ArgumentError("Sub-group size $sub_group_size is not supported by this device, which supports $(join(sizes, ", "))"))
    end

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
    end
    extensions_str = join(map(ext -> "+$ext", extensions), ",")

    atomics = _atomics_capabilities(dev, properties; supports_fp16, supports_fp64)

    # create GPUCompiler objects
    target = SPIRVCompilerTarget(; backend, extensions = extensions_str, atomics,
                                   supports_fp16, supports_fp64, supports_bfloat16,
                                   driver = :intel, kwargs...)
    params = oneAPICompilerParams(; sub_group_size)
    CompilerConfig(target, params; kernel, name, always_inline, debug_level)
end

# run inference + LLVM codegen + SPIR-V emission. returns `(image, entry, exception_sites)`,
# all session-portable so they survive precompilation when stored on a cached `CodeInstance`.
function compile_to_obj(@nospecialize(job::CompilerJob))
    return GPUCompiler.compile(:obj, job) do asm, meta
        (image = asm, entry = meta.entry.name, meta.exception_sites)
    end
end

# Whether a SPIR-V module can tell the sub-group width it is compiled for: it uses sub-group
# operations or built-in variables, or synchronizes or communicates at sub-group scope.
# Modules that can't behave the same at any width, which leaves the choice free (see
# `zefunction_link`). Anything that isn't known not to involve sub-groups counts: missing a
# use would let a kernel run at a width it doesn't expect. So every capability has to be one
# that adds no sub-group functionality, and the instructions that the remaining ones allow
# to take a scope have to use a constant one other than `Subgroup`.
function observes_sub_group_width(image::Vector{UInt8})
    length(image) % 4 == 0 || return true
    words = reinterpret(UInt32, image)
    length(words) >= 5 && words[1] == 0x07230203 || return true
    constants = Dict{UInt32, UInt32}()
    scopes = UInt32[]
    i = 6   # after the header
    while i <= length(words)
        count = Int(words[i] >> 16)
        opcode = words[i] & 0xffff
        count == 0 && return true
        i + count - 1 <= length(words) || return true
        operands = @view words[i+1:i+count-1]
        n = length(operands)
        if opcode == SpvOpCapability
            n >= 1 && operands[1] in width_agnostic_capabilities || return true
        elseif opcode == SpvOpDecorate
            n >= 2 || return true
            operands[2] == SpvDecorationBuiltIn &&
                (n < 3 || operands[3] in sub_group_builtins) && return true
        elseif opcode == SpvOpMemberDecorate
            n >= 3 || return true
            operands[3] == SpvDecorationBuiltIn &&
                (n < 4 || operands[4] in sub_group_builtins) && return true
        elseif opcode == SpvOpExecutionMode || opcode == SpvOpExecutionModeId
            n >= 2 && !(operands[2] in sub_group_execution_modes) || return true
        elseif opcode == SpvOpConstant
            n >= 3 || return true
            constants[operands[2]] = operands[3]
        elseif opcode in sub_group_queries
            return true
        else
            for pos in get(scope_operands, opcode, ())
                pos <= n || return true
                push!(scopes, operands[pos])
            end
        end
        i += count
    end
    # a scope that isn't a constant could be anything
    return any(scope -> get(constants, scope, SpvScopeSubgroup) == SpvScopeSubgroup, scopes)
end

const SpvOpExecutionMode = 16
const SpvOpCapability = 17
const SpvOpConstant = 43
const SpvOpDecorate = 71
const SpvOpMemberDecorate = 72
const SpvOpExecutionModeId = 331
const SpvDecorationBuiltIn = 11
const SpvScopeSubgroup = 3

# Capabilities that kernels use without sub-groups. `SubgroupDispatch` is the one that the
# required sub-group size itself needs; the instructions and execution modes it adds are
# checked separately.
const width_agnostic_capabilities = (
    4,      # Addresses
    5,      # Linkage
    6,      # Kernel
    7,      # Vector16
    8,      # Float16Buffer
    9,      # Float16
    10,     # Float64
    11,     # Int64
    12,     # Int64Atomics
    22,     # Int16
    38,     # GenericPointer
    39,     # Int8
    58,     # SubgroupDispatch
    5116,   # BFloat16TypeKHR
    5612,   # AtomicFloat32MinMaxEXT
    5613,   # AtomicFloat64MinMaxEXT
    5616,   # AtomicFloat16MinMaxEXT
    5629,   # ExpectAssumeKHR
    6033,   # AtomicFloat32AddEXT
    6034,   # AtomicFloat64AddEXT
    6095,   # AtomicFloat16AddEXT
    6115,   # BFloat16ConversionINTEL
)

# SubgroupSize, SubgroupMaxSize, NumSubgroups, NumEnqueuedSubgroups, SubgroupId,
# SubgroupLocalInvocationId, and Subgroup{Eq,Ge,Gt,Le,Lt}Mask
const sub_group_builtins = (36, 37, 38, 39, 40, 41, 4416, 4417, 4418, 4419, 4420)

# SubgroupsPerWorkgroup and SubgroupsPerWorkgroupId
const sub_group_execution_modes = (36, 37)

# The instructions that `SubgroupDispatch` allows, and the device-side enqueue ones that it
# implies, which include queries of a kernel's sub-group and preferred work-group sizes
const sub_group_queries = (35, 37, 291:304..., 325, 326)

# The (1-based) operands that are a scope, of the instructions the capabilities above allow
const scope_operands = Dict{UInt32, Tuple{Vararg{Int}}}(
    224 => (1, 2),      # OpControlBarrier
    225 => (1,),        # OpMemoryBarrier
    227 => (4,),        # OpAtomicLoad
    228 => (2,),        # OpAtomicStore
    (op => (4,) for op in 229:242)...,  # OpAtomicExchange through OpAtomicXor
    259 => (3,),        # OpGroupAsyncCopy
    260 => (1,),        # OpGroupWaitEvents
    318 => (4,),        # OpAtomicFlagTestAndSet
    319 => (2,),        # OpAtomicFlagClear
    5614 => (4,),       # OpAtomicFMinEXT
    5615 => (4,),       # OpAtomicFMaxEXT
    6035 => (4,),       # OpAtomicFAddEXT
)

# link the SPIR-V bytes into a session-local `ZeKernel` on the given context and device.
function link_kernel(image::Vector{UInt8}, entry::String,
                     exception_sites::Vector{GPUCompiler.ExceptionSite},
                     ctx::ZeContext, dev::ZeDevice)
    mod = ZeModule(ctx, dev, image)
    kernel = kernels(mod)[entry]
    kernel.exception_sites = exception_sites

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
