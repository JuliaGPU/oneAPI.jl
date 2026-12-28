# Raw memory management

export device_alloc, host_alloc, shared_alloc, free, properties, lookup_alloc


#
# untyped buffers
#

abstract type AbstractBuffer end

Base.convert(T::Type{<:Union{Ptr,ZePtr}}, buf::AbstractBuffer) =
    throw(ArgumentError("Illegal conversion of a $(typeof(buf)) to a $T"))

# ccall integration
#
# taking the pointer of a buffer means returning the underlying pointer,
# and not the pointer of the buffer object itself.
Base.unsafe_convert(P::Type{<:Union{Ptr,ZePtr}}, buf::AbstractBuffer) = convert(P, buf)

function free(buf::AbstractBuffer; policy=nothing)
    ctx = context(buf)
    # untrack before freeing, as the address can be allocated again right after
    ptr = reinterpret(Ptr{Cvoid}, pointer(buf))
    tracked = with_allocations(allocs -> pop!(allocs, ptr, nothing), ctx) !== nothing
    try
        if policy === nothing
            zeMemFree(ctx, buf)
        else
            desc_ref = Ref(ze_memory_free_ext_desc_t(; freePolicy=policy))
            zeMemFreeExt(ctx, desc_ref, buf)
            if policy == ZE_DRIVER_MEMORY_FREE_POLICY_EXT_FLAG_DEFER_FREE
                @atomic deferred_frees.context = WeakRef(ctx)
            end
        end
    catch
        tracked && with_allocations(allocs -> push!(allocs, ptr), ctx)
        rethrow()
    end
    tracked && release(ctx)
    return
end

# memory allocated here keeps its context alive, see `ZeContext`
function track_alloc(ctx::ZeContext, ptr::Ptr{Cvoid})
    retain(ctx)
    with_allocations(allocs -> push!(allocs, ptr), ctx)
    return
end

# Memory freed with the DEFER_FREE policy is released by the driver once the GPU is done
# with it, but NEO only checks that when memory is freed again, so remember a context in
# which that happened.
mutable struct DeferredFrees
    @atomic context::WeakRef
end
const deferred_frees = DeferredFrees(WeakRef())

"""
    sweep_deferred_frees()

Have the driver release memory that was freed with the `DEFER_FREE` policy and that the
GPU is done with, by freeing memory again. Best effort: this does not wait for the GPU.
"""
function sweep_deferred_frees()
    ctx = (@atomic deferred_frees.context).value::Union{Nothing,ZeContext}
    ctx === nothing && return
    # unchecked, as running out of memory here should not reclaim memory again
    ptr_ref = Ref{Ptr{Cvoid}}()
    # freeing memory from NEO's pools doesn't release deferred frees, and NEO doesn't
    # pool allocations that request flags
    alloc_ref = Ref(ze_host_mem_alloc_desc_t(; flags=ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED))
    res = unchecked_zeMemAllocHost(ctx, alloc_ref, 64, 1, ptr_ref)
    res == RESULT_SUCCESS || return
    desc_ref = Ref(ze_memory_free_ext_desc_t(;
        freePolicy=ZE_DRIVER_MEMORY_FREE_POLICY_EXT_FLAG_DEFER_FREE))
    unchecked_zeMemFreeExt(ctx, desc_ref, ptr_ref[])
    return
end


## device buffer

"""
    DeviceBuffer

A buffer of device memory, owned by a specific device. Generally, may only be accessed by
the device that owns it.
"""
struct DeviceBuffer <: AbstractBuffer
    ptr::ZePtr{Cvoid}
    bytesize::Int
    context::ZeContext
    device::ZeDevice
end

function device_alloc(ctx::ZeContext, dev::ZeDevice, bytesize::Integer,
                      alignment::Integer=1; flags=0, ordinal::Integer=0)
    relaxed_allocation_ref = Ref(ze_relaxed_allocation_limits_exp_desc_t(;
        flags = ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE,
    ))
    GC.@preserve relaxed_allocation_ref begin
        if bytesize > properties(dev).maxMemAllocSize
            desc_ref = Ref(ze_device_mem_alloc_desc_t(; flags, ordinal))
            link_extensions(desc_ref, relaxed_allocation_ref)
        else
            desc_ref = Ref(ze_device_mem_alloc_desc_t(; flags, ordinal))
        end

        ptr_ref = Ref{Ptr{Cvoid}}()
        zeMemAllocDevice(ctx, desc_ref, bytesize, alignment, dev, ptr_ref)
        track_alloc(ctx, ptr_ref[])

        return DeviceBuffer(reinterpret(ZePtr{Cvoid}, ptr_ref[]), bytesize, ctx, dev)
    end
end

Base.pointer(buf::DeviceBuffer) = buf.ptr
Base.sizeof(buf::DeviceBuffer) = buf.bytesize
context(buf::DeviceBuffer) = buf.context
device(buf::DeviceBuffer) = buf.device

Base.show(io::IO, buf::DeviceBuffer) =
    @printf(io, "DeviceBuffer(%s at %p)", Base.format_bytes(sizeof(buf)), pointer(buf))

Base.convert(::Type{ZePtr{T}}, buf::DeviceBuffer) where {T} =
    convert(ZePtr{T}, pointer(buf))


## host buffer

"""
    HostBuffer

A buffer of memory on the host. May be accessed by the host, and all devices within the
host driver. Frequently used as staging areas to transfer data to or from devices.

Note that these buffers need to be made resident to the device, e.g., by using the
ZE_KERNEL_FLAG_FORCE_RESIDENCY module flag, the ZE_KERNEL_SET_ATTR_INDIRECT_HOST_ACCESS
kernel attribute, or by calling zeDeviceMakeMemoryResident.
"""
struct HostBuffer <: AbstractBuffer
    ptr::Ptr{Cvoid}
    bytesize::Int
    context::ZeContext
end

function host_alloc(ctx::ZeContext, bytesize::Integer, alignment::Integer=1;
                    flags=0)
    desc_ref = Ref(ze_host_mem_alloc_desc_t(; flags))

    ptr_ref = Ref{Ptr{Cvoid}}()
    zeMemAllocHost(ctx, desc_ref, bytesize, alignment, ptr_ref)
    track_alloc(ctx, ptr_ref[])

    return HostBuffer(ptr_ref[], bytesize, ctx)
end

Base.pointer(buf::HostBuffer) = buf.ptr
Base.sizeof(buf::HostBuffer) = buf.bytesize
context(buf::HostBuffer) = buf.context
device(buf::HostBuffer) = nothing

Base.show(io::IO, buf::HostBuffer) =
    @printf(io, "HostBuffer(%s at %p)", Base.format_bytes(sizeof(buf)), Int(pointer(buf)))

Base.convert(::Type{Ptr{T}}, buf::HostBuffer) where {T} =
    convert(Ptr{T}, pointer(buf))

Base.convert(::Type{ZePtr{T}}, buf::HostBuffer) where {T} =
    reinterpret(ZePtr{T}, pointer(buf))


## shared buffer

"""
    SharedBuffer

A managed buffer that is shared between the host and one or more devices.
"""
struct SharedBuffer <: AbstractBuffer
    ptr::ZePtr{Cvoid}
    bytesize::Int
    context::ZeContext
    device::Union{Nothing,ZeDevice}
end

function shared_alloc(ctx::ZeContext, dev::Union{Nothing,ZeDevice},
                      bytesize::Integer, alignment::Integer=1; host_flags=0,
                      device_flags=0, ordinal::Integer=0)
    relaxed_allocation_ref = Ref(ze_relaxed_allocation_limits_exp_desc_t(;
        flags = ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE,
    ))
    GC.@preserve relaxed_allocation_ref begin
        device_desc_ref = if dev !== nothing && bytesize > properties(dev).maxMemAllocSize
            pNext = Base.unsafe_convert(Ptr{Cvoid}, relaxed_allocation_ref)
            Ref(ze_device_mem_alloc_desc_t(; flags=device_flags, ordinal, pNext))
        else
            Ref(ze_device_mem_alloc_desc_t(; flags=device_flags, ordinal))
        end
        host_desc_ref = Ref(ze_host_mem_alloc_desc_t(; flags=host_flags))

        ptr_ref = Ref{Ptr{Cvoid}}()
        zeMemAllocShared(ctx, device_desc_ref, host_desc_ref, bytesize, alignment,
                        something(dev, C_NULL), ptr_ref)
        track_alloc(ctx, ptr_ref[])

        return SharedBuffer(reinterpret(ZePtr{Cvoid}, ptr_ref[]), bytesize, ctx, dev)
    end
end

Base.pointer(buf::SharedBuffer) = buf.ptr
Base.sizeof(buf::SharedBuffer) = buf.bytesize
context(buf::SharedBuffer) = buf.context
device(buf::SharedBuffer) = buf.device

Base.show(io::IO, buf::SharedBuffer) =
    @printf(io, "SharedBuffer(%s at %p)", Base.format_bytes(sizeof(buf)), Int(pointer(buf)))

Base.convert(::Type{Ptr{T}}, buf::SharedBuffer) where {T} =
    convert(Ptr{T}, reinterpret(Ptr{Cvoid}, pointer(buf)))

Base.convert(::Type{ZePtr{T}}, buf::SharedBuffer) where {T} =
    convert(ZePtr{T}, pointer(buf))


## properties

function properties(buf::AbstractBuffer)
    props_ref = Ref(ze_memory_allocation_properties_t())
    dev_ref = Ref(ze_device_handle_t())
    zeMemGetAllocProperties(buf.context, pointer(buf), props_ref, dev_ref)

    props = props_ref[]
    return (
        device=ZeDevice(dev_ref[], buf.context.driver),
        type=props.type,
        id=props.id,
    )
end

struct UnknownBuffer <: AbstractBuffer
    ptr::Ptr{Cvoid}
    bytesize::Int
    context::ZeContext
end

Base.pointer(buf::UnknownBuffer) = buf.ptr
Base.sizeof(buf::UnknownBuffer) = buf.bytesize
context(buf::UnknownBuffer) = buf.context

Base.show(io::IO, buf::UnknownBuffer) =
    @printf(io, "UnknownBuffer(%s at %p)", Base.format_bytes(sizeof(buf)), Int(pointer(buf)))

function lookup_alloc(ctx::ZeContext, ptr::Union{Ptr,ZePtr})
    base_ref = Ref{Ptr{Cvoid}}()
    bytesize_ref = Ref{Csize_t}()
    zeMemGetAddressRange(ctx, ptr, base_ref, bytesize_ref)

    buf = UnknownBuffer(base_ref[], bytesize_ref[], ctx)
    props = properties(buf)
    return if props.type == ZE_MEMORY_TYPE_HOST
        HostBuffer(pointer(buf), sizeof(buf), ctx)
    elseif props.type == ZE_MEMORY_TYPE_DEVICE
        DeviceBuffer(reinterpret(ZePtr{Cvoid}, pointer(buf)), sizeof(buf), ctx, props.device)
    elseif props.type == ZE_MEMORY_TYPE_SHARED
        SharedBuffer(reinterpret(ZePtr{Cvoid}, pointer(buf)), sizeof(buf), ctx, props.device)
    else
        buf
    end
end
