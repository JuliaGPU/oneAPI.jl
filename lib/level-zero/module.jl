

export ZeModule

mutable struct ZeModule
    handle::ze_module_handle_t

    context::ZeContext
    device::ZeDevice

    function ZeModule(ctx::ZeContext, dev::ZeDevice, image; build_flags="", log::Bool=true)
        build_flags = join(filter(!isempty, [module_build_flags[], build_flags]), ' ')
        log_ref = if log
            log_ref = Ref{ze_module_build_log_handle_t}()
        else
            C_NULL
        end

        constants = Ref(ze_module_constants_t(
            0,
            C_NULL,
            C_NULL
        ))

        # compile the module
        GC.@preserve image build_flags constants begin
            desc_ref = Ref(ze_module_desc_t(;
                format=ZE_MODULE_FORMAT_IL_SPIRV,
                inputSize=sizeof(image),
                pInputModule=pointer(image),
                pBuildFlags=pointer(build_flags),
                pConstants=Base.unsafe_convert(Ptr{ze_module_constants_t}, constants)
            ))
            handle_ref = Ref{ze_module_handle_t}()
            res = unchecked_zeModuleCreate(ctx, dev, desc_ref, handle_ref, log_ref)
        end

        # read the log
        if log_ref !== C_NULL
            log_size_ref = Ref{Csize_t}(0)
            zeModuleBuildLogGetString(log_ref[], log_size_ref, C_NULL)
            log_buf = Vector{UInt8}(undef, log_size_ref[])
            zeModuleBuildLogGetString(log_ref[], log_size_ref, pointer(log_buf))
            zeModuleBuildLogDestroy(log_ref[])

            log = String(log_buf)[1:end-1] # strip null terminator
            if !isempty(log)
                if res == ZE_RESULT_ERROR_MODULE_BUILD_FAILURE
                    @error """Module compilation failed:
                              $log"""
                else
                    @debug """Build log:
                              $log"""
                end
            end
        end

        if res != RESULT_SUCCESS
            throw_api_error(res)
        end

        retain(ctx)
        obj = new(handle_ref[], ctx, dev)
        finalizer(obj) do obj
            zeModuleDestroy(obj)
            release(obj.context)
        end
        return obj
    end
end

Base.unsafe_convert(::Type{ze_module_handle_t}, mod::ZeModule) = mod.handle

Base.:(==)(a::ZeModule, b::ZeModule) = a.handle == b.handle
Base.hash(e::ZeModule, h::UInt) = hash(e.handle, h)


## kernels

export ZeKernel

mutable struct ZeKernel
    mod::ZeModule
    handle::ze_kernel_handle_t
    lock::ReentrantLock

    # cached spillMemSize in bytes/thread, seeded by `properties`; -1 while unqueried.
    # Read on every launch by the scratch hedge, so it must not cost an API call.
    spill::Int

    # cached maxGroupSize, seeded by `properties`; -1 while unqueried, and 0 without the
    # MAX_GROUP_SIZE extension. Read on every KernelInterface launch.
    max_group_size::Int

    # cached localMemSize, the bytes of local memory the kernel allocates statically, seeded
    # by `properties`; -1 while unqueried.
    local_mem_size::Int

    # the throw sites of the kernel's code, which the exceptions it reports refer to
    exception_sites::Vector{ExceptionSite}

    # whether the last two arguments are the kernel's dynamic local memory and its size,
    # which launches have to set (see `oneAPI.set_dynamic_localmemory!`)
    dynamic_localmemory::Bool

    function ZeKernel(mod, name)
        GC.@preserve name begin
            desc_ref = Ref(ze_kernel_desc_t(; pKernelName=pointer(name)))
            handle_ref = Ref{ze_kernel_handle_t}()
            zeKernelCreate(mod, desc_ref, handle_ref)
        end
        obj = new(mod, handle_ref[], ReentrantLock(), -1, -1, -1, ExceptionSite[], false)

        finalizer(obj) do obj
            zeKernelDestroy(obj)
        end
        obj
    end
end

Base.lock(kernel::ZeKernel) = lock(getfield(kernel, :lock))
Base.lock(f::Function, kernel::ZeKernel) = lock(f, getfield(kernel, :lock))
Base.unlock(kernel::ZeKernel) = unlock(getfield(kernel, :lock))

Base.unsafe_convert(::Type{ze_kernel_handle_t}, kernel::ZeKernel) = kernel.handle

Base.:(==)(a::ZeKernel, b::ZeKernel) = a.handle == b.handle
Base.hash(e::ZeKernel, h::UInt) = hash(e.handle, h)


## kernel iteration

export kernels

struct ZeModuleKernelDict <: AbstractDict{String,ZeKernel}
    mod::ZeModule
    names::Vector{String}

    function ZeModuleKernelDict(mod)
        count_ref = Ref{UInt32}(0)
        zeModuleGetKernelNames(mod, count_ref, C_NULL)
        names_ref = Vector{Ptr{Cchar}}(undef, count_ref[])
        zeModuleGetKernelNames(mod, count_ref, names_ref)
        new(mod, unsafe_string.(names_ref))
    end
end

kernels(mod::ZeModule) = ZeModuleKernelDict(mod)

function Base.iterate(dict::ZeModuleKernelDict, i=1)
    i > length(dict.names) && return nothing
    name = dict.names[i]
    kernel = ZeKernel(dict.mod, name)
    return (Pair{String,ZeKernel}(name, kernel), i+1)
end

Base.length(dict::ZeModuleKernelDict) = length(dict.names)

function Base.get(dict::ZeModuleKernelDict, name::AbstractString, def)
    in(name, dict.names) || return def
    ZeKernel(dict.mod, name)
end


## group sizes

export ZeDim, suggest_groupsize, groupsize!

"""
    ZeDim3(x)

    ZeDim3((x,))
    ZeDim3((x, y))
    ZeDim3((x, y, x))

A type used to specify dimensions, consisting of 3 integers for respectively the `x`, `y`
and `z` dimension. Unspecified dimensions default to `1`.

Often accepted as argument through the `ZeDim` type alias, allowing to pass dimensions as a
plain integer or a tuple without having to construct an explicit `ZeDim3` object.
"""
struct ZeDim3
    x::Int
    y::Int
    z::Int
end

ZeDim3(dims::Integer)             = ZeDim3(dims,    1,       1)
ZeDim3(dims::NTuple{1,<:Integer}) = ZeDim3(dims[1], 1,       1)
ZeDim3(dims::NTuple{2,<:Integer}) = ZeDim3(dims[1], dims[2], 1)
ZeDim3(dims::NTuple{3,<:Integer}) = ZeDim3(dims[1], dims[2], dims[3])

# Type alias for conveniently specifying the dimensions
# (e.g. `(len, 2)` instead of `ZeDim3((len, 2))`)
const ZeDim = Union{Integer,
                    Tuple{Integer},
                    Tuple{Integer, Integer},
                    Tuple{Integer, Integer, Integer}}

function suggest_groupsize(kernel::ZeKernel, global_sz::ZeDim)
    global_sz = ZeDim3(global_sz)
    group_sz_x = Ref{UInt32}()
    group_sz_y = Ref{UInt32}()
    group_sz_z = Ref{UInt32}()
    zeKernelSuggestGroupSize(kernel, global_sz.x, global_sz.y, global_sz.z,
                             group_sz_x, group_sz_y, group_sz_z)
    return ZeDim3(group_sz_x[], group_sz_y[], group_sz_z[])
end

function groupsize!(kernel::ZeKernel, sz::ZeDim)
    sz = ZeDim3(sz)
    zeKernelSetGroupSize(kernel, sz.x, sz.y, sz.z)
end


## arguments

export arguments, set_local_memory_argument!

struct ZeKernelArgumentList
    kernel::ZeKernel
end

arguments(kernel::ZeKernel) = ZeKernelArgumentList(kernel)

function Base.setindex!(args::ZeKernelArgumentList, value::T, index::Integer) where {T}
    @assert isbitstype(T)
    ref = Base.RefValue(value)
    GC.@preserve ref begin
        ptr = Base.unsafe_convert(Ptr{Cvoid}, ref)
        set_argument_value!(args.kernel, Int(index), Core.sizeof(T), ptr)
    end
    return args
end

# kept out of `setindex!`, which is compiled for every argument type
@noinline function set_argument_value!(kernel::ZeKernel, index::Int, size::Int, ptr::Ptr{Cvoid})
    zeKernelSetArgumentValue(kernel, index-1, size, ptr)
end

"""
    set_local_memory_argument!(kernel::ZeKernel, index::Integer, bytes::Integer)

Size the local memory that argument `index` of `kernel` points to, a pointer to memory that
is shared by the work-items of a work-group. Such an argument doesn't take a value: its size
is the number of bytes of local memory that the driver allocates for every work-group of
the launches that follow (`zeKernelSetArgumentValue`: "If argument is SLM (size), then SLM
size in bytes for this resource is provided as argument size and argument value is null").
"""
function set_local_memory_argument!(kernel::ZeKernel, index::Integer, bytes::Integer)
    zeKernelSetArgumentValue(kernel, index-1, bytes, C_NULL)
end


## attributes

export indirect_access, indirect_access!, source_attributes

function indirect_access(kernel::ZeKernel)
    flags_ref = Ref{ze_kernel_indirect_access_flags_t}()
    zeKernelGetIndirectAccess(kernel, flags_ref)
    return flags_ref[]
end

indirect_access!(kernel::ZeKernel, flags) = zeKernelSetIndirectAccess(kernel, flags)

function source_attributes(kernel::ZeKernel)
    size_ref = Ref{UInt32}(0)
    zeKernelGetSourceAttributes(kernel, size_ref, C_NULL)

    data = Vector{UInt8}(undef, size_ref[])
    ptr_ref = Ref{Ptr{Cchar}}(pointer(data))
    zeKernelGetSourceAttributes(kernel, size_ref, ptr_ref)
    str = String(data)

    # the attribute string is null-terminated, with attributes separated by space
    return split(str[1:end-1])
end


## properties

export properties

function properties(kernel::ZeKernel)
    props_ref = Ref(ze_kernel_properties_t())
    preferred_group_size_props_ref = Ref(ze_kernel_preferred_group_size_properties_t())
    max_group_size_props_ref =
    if haskey(
            oneL0.extension_properties(kernel.mod.context.driver),
            "ZE_extension_kernel_max_group_size_properties"
        )
        Ref(ze_kernel_max_group_size_properties_ext_t())
    else
        nothing
    end

    # `link_extensions` chains these together with raw interior pointers stored into each
    # other's `pNext` field, which the GC cannot see: only `props_ref` is passed to the
    # query, and the driver reaches the rest by following those pointers. Hold them across
    # the call, as `device_alloc` does for its relaxed-allocation extension.
    GC.@preserve props_ref preferred_group_size_props_ref max_group_size_props_ref begin
        link_extensions(props_ref, preferred_group_size_props_ref)
        if max_group_size_props_ref !== nothing
            link_extensions(preferred_group_size_props_ref, max_group_size_props_ref)
        end
        zeKernelGetProperties(kernel, props_ref)
    end

    props = props_ref[]
    kernel.spill = Int(props.spillMemSize)
    kernel.local_mem_size = Int(props.localMemSize)
    kernel.max_group_size = max_group_size_props_ref === nothing ? 0 :
        Int(max_group_size_props_ref[].maxGroupSize)
    return (
        numKernelArgs=Int(props.numKernelArgs),
        requiredGroupSize=ZeDim3(props.requiredGroupSizeX,
                                 props.requiredGroupSizeY,
                                 props.requiredGroupSizeZ),
        requiredNumSubGroups=Int(props.requiredNumSubGroups),
        requiredSubgroupSize=Int(props.requiredSubgroupSize),
        maxSubgroupSize=Int(props.maxSubgroupSize),
        maxNumSubgroups=Int(props.maxNumSubgroups),
        localMemSize=Int(props.localMemSize),
        privateMemSize=Int(props.privateMemSize),
        spillMemSize=Int(props.spillMemSize),
        kernel_uuid=Base.UUID(reinterpret(UInt128, [props.uuid.kid...])[1]),
        module_uuid=Base.UUID(reinterpret(UInt128, [props.uuid.mid...])[1]),
        preferredGroupSize=Int(preferred_group_size_props_ref[].preferredMultiple),
        maxGroupSize=max_group_size_props_ref === nothing ? missing :
            Int(max_group_size_props_ref[].maxGroupSize)
    )
end

# Cached access to a kernel's spill (scratch) size for the launch path: one Int load
# after the first query. `properties` seeds the cache.
function spill_mem_size(kernel::ZeKernel)
    s = kernel.spill
    return s >= 0 ? s : Int(properties(kernel).spillMemSize)
end

# Cached access to the bytes of local memory a kernel allocates statically.
function local_mem_size(kernel::ZeKernel)
    s = kernel.local_mem_size
    return s >= 0 ? s : Int(properties(kernel).localMemSize)
end

# Cached access to a kernel's maxGroupSize, `missing` without the MAX_GROUP_SIZE extension.
function max_group_size(kernel::ZeKernel)
    s = kernel.max_group_size
    s < 0 && (s = coalesce(properties(kernel).maxGroupSize, 0))
    return s > 0 ? s : missing
end


## execution

export append_launch!

ze_group_count_t(dim::ZeDim3) = ze_group_count_t(dim.x, dim.y, dim.z)

function append_launch!(list, kernel, group_count::ZeDim, signal_event=nothing,
                        wait_events::ZeEvent...)
    group_count = ze_group_count_t(ZeDim3(group_count))
    zeCommandListAppendLaunchKernel(list, kernel, Ref(group_count),
                                    something(signal_event, C_NULL),
                                    length(wait_events), [wait_events...])
end
