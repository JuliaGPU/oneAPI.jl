# Targets are policy, independent of the device on the build machine. Read preferences
# only here, so invalid prebuild preferences do not affect ordinary sessions.
function prebuilt_target()
    values = map((:prebuilt_fp16, :prebuilt_fp64, :prebuilt_int64_atomics)) do name
        value = Preferences.load_preference(@__MODULE__, string(name), name === :prebuilt_fp16)
        value isa Bool || throw(ArgumentError("invalid `$name` preference: expected `true` or `false`"))
        value
    end
    (; supports_fp16=values[1], supports_fp64=values[2],
       atomics=SPIRVAtomics(; int64=values[3]))
end

const PREBUILT_OPTIONS = (; always_inline=Bool, sub_group_size=Union{Nothing,Int},
                          narrow_on_spill=Bool, register_file=Symbol, name=Nothing)

struct PrebuiltKernel
    always_inline::Bool
    sized::Bool
    budget::Int
    spirv::Vector{UInt8}
    size_offset::Int                 # word index; zero for an unconstrained kernel
    entry::String
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}
    fp16::Bool
    fp64::Bool
    int64_atomics::Bool
    kernels::Vector{Tuple{ZeContext,ZeDevice,Int,String,ZeKernel}}
end

GPUCompiler.prebuilt_type(::Type{<:KernelLinker}) = Vector{PrebuiltKernel}

# Preferences describe what the compiler may use, not what every kernel needs. The
# driver's feature checks must follow the capabilities declared by each image.
function spirv_capabilities(image)
    words = reinterpret(UInt32, image)
    caps = UInt32[]
    i = 6
    while i <= length(words)
        count = Int(words[i] >> 16)
        count > 0 && i + count - 1 <= length(words) || error("invalid SPIR-V instruction")
        if words[i] & 0xffff == 17 && count == 2       # OpCapability
            push!(caps, words[i+1])
        end
        i += count
    end
    caps
end

# Find the literal of OpExecutionMode SubgroupSize. Only the entry carries this mode.
function subgroup_size_offset(image)
    words = reinterpret(UInt32, image)
    offset = 0
    i = 6
    while i <= length(words)
        count = Int(words[i] >> 16)
        count > 0 && i + count - 1 <= length(words) || error("invalid SPIR-V instruction")
        if words[i] & 0xffff == 16 && count == 4 && words[i+2] == 35
            offset == 0 || error("multiple SPIR-V sub-group sizes")
            offset = i + 3
        end
        i += count
    end
    offset != 0 || error("missing SPIR-V sub-group size")
    offset
end

function GPUCompiler.prebuild(::Type{<:KernelLinker}, ft::Type, tt::Type,
        ::Type{Tuple{ZeContext,ZeDevice,NamedTuple{names,types}}}) where {names,types}
    target = prebuilt_target()
    for (name, T) in zip(names, fieldtypes(types))
        haskey(PREBUILT_OPTIONS, name) && T <: PREBUILT_OPTIONS[name] ||
            throw(ArgumentError("trimmed programs don't support the compiler option `$name::$T`"))
    end
    inline_values = :always_inline in names ? (false, true) : (false,)
    size_type = :sub_group_size in names ? fieldtype(types, findfirst(==(:sub_group_size), names)) : Nothing
    sizes = size_type === Int ? (32,) : size_type === Nothing ? (nothing,) : (nothing, 32)
    argtypes = Any[kernel_argument_type(T) for T in (ft, tt.parameters...)]
    budgets = kernel_arguments_size(argtypes) > 1024 ? (2048, 1024) : (2048,)
    variants = PrebuiltKernel[]
    images = Dict{Vector{UInt8},Vector{UInt8}}()
    for always_inline in inline_values, size in sizes, budget in budgets
        config = _compiler_config(nothing; target..., always_inline,
                                  sub_group_size=size, kernel_param_budget=budget)
        job = CompilerJob(methodinstance(ft, tt), config)
        GPUCompiler.relocation_lowering(job) === :table ||
            throw(ArgumentError("trimmed programs don't support kernels that embed addresses of this session"))
        res = try
            compile_to_obj(job)
        catch err
            budget == 1024 && err isa GPUCompiler.ParamBudgetError && continue
            rethrow()
        end
        image = get!(images, res.image, res.image)
        offset = size === nothing ? 0 : subgroup_size_offset(image)
        spill = res.param_spill
        spill = spill === nothing || isempty(spill.spilled) ? nothing : spill
        caps = spirv_capabilities(image)
        push!(variants, PrebuiltKernel(always_inline, size !== nothing, budget, image, offset,
            res.entry, res.relocations, res.exception_sites, spill,
            0x9 in caps, 0xa in caps, 0xc in caps,
            Tuple{ZeContext,ZeDevice,Int,String,ZeKernel}[]))
    end
    variants
end

function check_prebuilt_device(kernel::PrebuiltKernel, dev)
    props = oneL0.module_properties(dev)
    version_word = reinterpret(UInt32, kernel.spirv)[2]
    version = VersionNumber((version_word >> 16) & 0xff, (version_word >> 8) & 0xff)
    props.spirvVersionSupported !== nothing && props.spirvVersionSupported >= version ||
        throw(ArgumentError("this device does not support the program's SPIR-V version"))
    support = eltype_support(dev)
    int64 = props.flags & oneL0.ZE_DEVICE_MODULE_FLAG_INT64_ATOMICS != 0
    for (required, available, feature) in
            ((kernel.fp16, support.float16, "Float16"),
             (kernel.fp64, support.float64, "Float64"),
             (kernel.int64_atomics, int64, "64-bit atomics"))
        required && !available && throw(ArgumentError(
            "this kernel uses $feature, which this device doesn't support"))
    end
    nothing
end

# Compiled once, independent of the option types at each launch site.
function load_variant(kernel::PrebuiltKernel, ctx::ZeContext, dev::ZeDevice,
                      size::Int, flags::String, log::Bool)
    Base.@lock zefunction_lock begin
        for (c, d, s, f, fun) in kernel.kernels
            c == ctx && d == dev && s == size && f == flags && return fun
        end
        image = kernel.spirv
        if kernel.sized
            image = copy(image)
            reinterpret(UInt32, image)[kernel.size_offset] = UInt32(size)
        end
        fun = link_kernel(image, kernel.entry, kernel.relocations, kernel.exception_sites,
                          ctx, dev; log, build_flags=flags)
        push!(kernel.kernels, (ctx, dev, size, flags, fun))
        fun
    end
end

function GPUCompiler.load_prebuilt(variants::Vector{PrebuiltKernel},
                                   (ctx, dev, kw)::Tuple{ZeContext,ZeDevice,NamedTuple})
    oneL0.LTS[] && throw(ArgumentError("trimmed programs don't support the LTS driver stack"))
    size = get(kw, :sub_group_size, nothing)
    if size !== nothing
        size in oneL0.sub_group_sizes_vector(oneL0.compute_properties(dev).subGroupSizes) ||
            throw(ArgumentError("Sub-group size $size is not supported by this device"))
    end
    register_file = get(kw, :register_file, :default)
    haskey(register_file_flags, register_file) ||
        throw(ArgumentError("Register-file mode $(repr(register_file)) is not supported"))
    flags = register_file_flags[register_file]
    limit = oneL0.module_properties(dev).maxArgumentsSize
    selected = PrebuiltKernel[k for k in variants if
        k.always_inline == get(kw, :always_inline, k.always_inline) &&
        k.sized == (size !== nothing) && (limit == 0 || k.budget <= limit)]
    isempty(selected) && throw(ArgumentError("no prebuilt kernel fits the device's argument limit"))
    Base.@lock zefunction_lock begin
        for (i, kernel) in enumerate(selected)
            check_prebuilt_device(kernel, dev)
            fun = try
                load_variant(kernel, ctx, dev, something(size, 0), flags, i == length(selected))
            catch err
                i < length(selected) && err isa oneL0.ZeError &&
                    err.code == oneL0.ZE_RESULT_ERROR_MODULE_BUILD_FAILURE && continue
                rethrow()
            end
            if get(kw, :narrow_on_spill, false) && size !== nothing && size > 16 &&
               oneL0.spill_mem_size(fun) > 0 && oneL0.max_group_size(fun) !== missing &&
               16 in oneL0.sub_group_sizes_vector(oneL0.compute_properties(dev).subGroupSizes)
                narrow = try
                    load_variant(kernel, ctx, dev, 16, flags, false)
                catch err
                    err isa oneL0.ZeError && err.code == oneL0.ZE_RESULT_ERROR_MODULE_BUILD_FAILURE || rethrow()
                    nothing
                end
                if narrow !== nothing && oneL0.spill_mem_size(narrow) < oneL0.spill_mem_size(fun) &&
                   narrow_kernel_fits(oneL0.max_group_size(fun), oneL0.max_group_size(narrow))
                    fun = narrow
                end
            end
            return LinkedKernel(fun, kernel.param_spill)
        end
    end
    error("no prebuilt kernel could be loaded")
end
