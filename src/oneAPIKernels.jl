module oneAPIKernels

using ..oneAPI
using ..oneAPI: @device_override, SPIRVIntrinsics, method_table, kernel_convert, zefunction

import KernelAbstractions as KA
import KernelInterface as KI

import Adapt


## Back-end Definition

export oneAPIBackend

"""
    oneAPIBackend(; prefer_blocks=false, always_inline=false)

KernelInterface back end for oneAPI, which KernelAbstractions uses to launch kernels on
Intel GPUs. `prefer_blocks=true` spreads small launches over more, smaller work-groups.
"""
struct oneAPIBackend <: KI.Backend
    prefer_blocks::Bool
    always_inline::Bool
end

oneAPIBackend(; prefer_blocks = false, always_inline = false) = oneAPIBackend(prefer_blocks, always_inline)

@inline KI.allocate(::oneAPIBackend, ::Type{T}, dims::Tuple; unified::Bool = false) where {T} = oneArray{T, length(dims), unified ? oneAPI.oneL0.SharedBuffer : oneAPI.oneL0.DeviceBuffer}(undef, dims)

KI.get_backend(::oneArray) = oneAPIBackend()
KI.synchronize(::oneAPIBackend) = oneAPI.oneL0.synchronize()
KI.supports_float64(::oneAPIBackend) = device_limits().supports_float64
KI.supports_unified(::oneAPIBackend) = true
KI.supports_atomics(::oneAPIBackend) = true
KI.supports_dynamic_localmemory(::oneAPIBackend) = true
KI.supports_subgroups(::oneAPIBackend) = device_limits().sub_group_size > 0
# Intel's GPU compiler forms sub-groups from consecutive work-items (which the KernelInterface
# testsuite checks), and they execute independently
KI.supports_linear_subgroups(backend::oneAPIBackend) = KI.supports_subgroups(backend)
KI.supports_independent_subgroups(backend::oneAPIBackend) = KI.supports_subgroups(backend)
# A sub-group is the SIMD lanes of one EU thread, so a segment of it executes the functions
# with a `width` together without the rest of the sub-group: the shuffles and the ballot are
# `OpGroupNonUniform*` instructions over the active lanes, and `KI.sub_group_barrier(width)`
# only has to order memory (see below).
KI.supports_partitionable_subgroups(backend::oneAPIBackend) = KI.supports_subgroups(backend)

# The types `sub_group_shuffle` supports; other types are shuffled as words. `Float16` and
# `Float64` are reported as unsupported on devices without them, rather than shuffled as
# words: the overrides below are selected by type, not by device.
const ShuffleTypes = Union{SPIRVIntrinsics.gentypes...}

function KI.supports_shuffle(backend::oneAPIBackend, ::Type{T}) where {T <: ShuffleTypes}
    KI.supports_subgroups(backend) || return false
    T === Float64 && return device_limits().supports_float64
    T === Float16 && return device_limits().supports_float16
    return true
end

KI.functional(::oneAPIBackend) = oneAPI.functional()

Adapt.adapt_storage(::oneAPIBackend, a::AbstractArray) = Adapt.adapt(oneArray, a)
Adapt.adapt_storage(::oneAPIBackend, a::oneArray) = a

# sparse arrays (oneMKL is only available on Linux)
@static if Sys.islinux()
    import GPUArrays
    KI.get_backend(::oneAPI.oneMKL.oneAbstractSparseMatrix) = oneAPIBackend()
    # without this, `adapt_storage(::oneAPIBackend, ::AbstractArray)` would densify sparse arrays
    Adapt.adapt_storage(::oneAPIBackend, a::GPUArrays.AbstractGPUSparseArray) = a
end


## Memory Operations

function KI.copyto!(::oneAPIBackend, A, B)
    length(A) == length(B) ||
        throw(ArgumentError("Arrays must have the same length, got $(length(A)) and $(length(B))"))
    copyto!(A, B)
    # TODO: Address device to host copies in jl being synchronizing
    return A
end

KI.unsafe_free!(A::oneArray) = oneAPI.unsafe_free!(A)


## Device Operations

function KI.ndevices(::oneAPIBackend)
    return length(oneAPI.devices())
end

function device_index(dev)::Int
    devs = oneAPI.devices()
    idx = findfirst(==(dev), devs)
    return idx === nothing ? 1 : idx
end
KI.device(::oneAPIBackend)::Int = device_index(oneAPI.device())
KI.device(::oneAPIBackend, A::oneArray)::Int = device_index(oneAPI.device(A))

function KI.device!(backend::oneAPIBackend, id::Int)
    oneAPI.device!(id)
    return
end


## Kernel Launch

KI.argconvert(::oneAPIBackend, arg) = kernel_convert(arg)

# a compiled kernel, and the callable it was compiled from: the converted callable only holds
# pointers to the arrays a closure captures, so the kernel has to keep the original alive
struct oneAPIKernel{F, H <: oneAPI.HostKernel}
    f::F
    host::H
end

function KI.kernel_function(backend::oneAPIBackend, f::F, tt::TT=Tuple{}; name = nothing, kwargs...) where {F,TT}
    # compile for the sub-group width that `KI.sub_group_size` promises
    sub_group_size = KI.sub_group_size(backend)
    if get(kwargs, :sub_group_size, sub_group_size) != sub_group_size
        throw(ArgumentError("KernelInterface kernels are compiled for a sub-group size of $sub_group_size, got $(kwargs[:sub_group_size])"))
    end
    host = if sub_group_size > 0
        zefunction(kernel_convert(f), tt; name, backend.always_inline, kwargs..., sub_group_size)
    else
        zefunction(kernel_convert(f), tt; name, backend.always_inline, kwargs...)
    end
    kern = oneAPIKernel(f, host)
    KI.Kernel{oneAPIBackend, typeof(kern)}(backend, kern)
end

# XXX: calling a `HostKernel` takes the arguments as varargs, so this splats them
function KI.launch(obj::KI.Kernel{oneAPIBackend}, groups::Dims{3}, items::Dims{3},
                   args::Tuple; kwargs...)
    # KernelInterface has validated the launch geometry
    if haskey(kwargs, :items) || haskey(kwargs, :groups)
        throw(ArgumentError("KernelInterface kernels take `numgroups`, `workgroupsize` or `ndrange`, not `items` or `groups`"))
    end
    # kernels are compiled for a context and device, and by default launched on the task's
    # stream for the active ones. `localmem`, which only launches asking for dynamic local
    # memory pass, is one of the launch options (see `oneAPI.set_dynamic_localmemory!`).
    (; f, host) = obj.kern
    check_target(host.fun.mod, get(kwargs, :queue, nothing))
    oneAPI.launch_managed(host, f, args; items, groups, kwargs...)
    return
end

function check_target(mod::oneAPI.oneL0.ZeModule, queue)
    ctx, dev = if queue === nothing
        context(), device()
    elseif queue isa oneAPI.oneStream
        queue.ctx, queue.dev
    else
        queue.context, queue.device
    end
    mod.context == ctx && mod.device == dev ||
        throw(ArgumentError("Cannot launch a kernel on another context or device than the one it was compiled for"))
    return
end

function KI.max_work_group_size(kernel::KI.Kernel{oneAPIBackend})::Int
    fun = kernel.kern.host.fun
    max_group_size = oneAPI.oneL0.max_group_size(fun)
    # without the MAX_GROUP_SIZE extension, the device limit is all we know
    max_group_size === missing || return max_group_size
    return device_limits(fun.mod.device).max_work_group_size
end

# what the device has, less the kernel's static local memory
KI.max_dynamic_localmemory(kernel::KI.Kernel{oneAPIBackend})::Int =
    let fun = kernel.kern.host.fun
        oneAPI.max_dynamic_localmemory(fun, device_limits(fun.mod.device).max_local_memory)
    end

# (the amount of local memory doesn't limit the work-group size)
function KI.launch_configuration(
        kernel::KI.Kernel{oneAPIBackend}; nitems::Union{Integer, Nothing} = nothing,
        max_work_group_size::Integer = typemax(Int), localmem = nothing
    )
    items = min(oneAPI.launch_configuration(kernel.kern.host), max_work_group_size)
    if kernel.backend.prefer_blocks && nitems !== nothing
        # prefer more, smaller work-groups: without an occupancy API that tells how many
        # work-groups fill the device, make sure that a small launch uses at least a few
        target_groups = 16
        if nitems < items * target_groups
            items = max(1, min(items, cld(nitems, target_groups)))
        end
    end
    return (; workgroupsize = Int(items))
end
# Cache device limits to avoid allocating on each launch. Cached lookups need no lock;
# adding a device replaces the immutable dictionary under a lock.
const DeviceLimits = @NamedTuple{
    max_work_group_size::Int, max_work_group_dims::NTuple{3, Int}, max_num_groups::NTuple{3, Int},
    sub_group_size::Int, supports_float16::Bool, supports_float64::Bool,
    max_local_memory::Int,
}
const DeviceLimitsDict = Base.ImmutableDict{oneAPI.oneL0.ZeDevice, DeviceLimits}
mutable struct DeviceLimitsCache
    @atomic limits::DeviceLimitsDict
end
const device_limits_cache = DeviceLimitsCache(DeviceLimitsDict())
const device_limits_lock = ReentrantLock()

function device_limits(dev::oneAPI.oneL0.ZeDevice = device())
    limits = get((@atomic :acquire device_limits_cache.limits), dev, nothing)
    limits === nothing || return limits
    return add_device_limits(dev)
end

@noinline function add_device_limits(dev::oneAPI.oneL0.ZeDevice)
    @lock device_limits_lock begin
        cache = @atomic :acquire device_limits_cache.limits
        limits = get(cache, dev, nothing)
        limits === nothing || return limits

        props = oneAPI.oneL0.compute_properties(dev)
        module_props = oneAPI.oneL0.module_properties(dev)
        # the sub-group width that `kernel_function` compiles for: 32, like a CUDA warp, if
        # the device supports it, and 0 if the device has no sub-groups. Only widths of up to
        # 64, so that `KI.sub_group_ballot` (a `UInt64` mask) covers every lane.
        sg_sizes = filter(<=(64), props.subGroupSizes)
        sub_group_size = 32 in sg_sizes ? 32 : maximum(sg_sizes; init = 0)
        limits = (; max_work_group_size = props.maxTotalGroupSize,
                    max_work_group_dims = (props.maxGroupSizeX, props.maxGroupSizeY, props.maxGroupSizeZ),
                    max_num_groups = (props.maxGroupCountX, props.maxGroupCountY, props.maxGroupCountZ),
                    sub_group_size,
                    supports_float16 = module_props.flags & oneAPI.oneL0.ZE_DEVICE_MODULE_FLAG_FP16 != 0,
                    supports_float64 = module_props.flags & oneAPI.oneL0.ZE_DEVICE_MODULE_FLAG_FP64 != 0,
                    max_local_memory = props.maxSharedLocalMemory)::DeviceLimits
        @atomic :release device_limits_cache.limits = DeviceLimitsDict(cache, dev, limits)
        return limits
    end
end
KI.max_work_group_size(::oneAPIBackend)::Int = device_limits().max_work_group_size
KI.max_work_group_dims(::oneAPIBackend)::NTuple{3, Int} = device_limits().max_work_group_dims
KI.max_num_groups(::oneAPIBackend)::NTuple{3, Int} = device_limits().max_num_groups
KI.sub_group_size(::oneAPIBackend)::Int = device_limits().sub_group_size
# Level Zero calls Xe cores sub-slices
function KI.multiprocessor_count(::oneAPIBackend)::Int
    props = oneAPI.oneL0.properties(device())
    return props.numSlices * props.numSubslicesPerSlice
end


## KernelAbstractions

Adapt.adapt_storage(::KA.CPU, a::oneArray) = convert(Array, a)

# sparse arrays (oneMKL is only available on Linux)
@static if Sys.islinux()
    import SparseArrays
    Adapt.adapt_storage(::KA.CPU, a::oneAPI.oneMKL.oneAbstractSparseMatrix) = SparseArrays.SparseMatrixCSC(a)
end

Adapt.adapt_storage(to::KA.ConstAdaptor, a::oneDeviceArray) = Base.Experimental.Const(a)


## Indexing Functions
## COV_EXCL_START

# computed with `% T`, which unlike `T(x)` has no error path

@device_override @inline function KI.get_local_id(::Type{T}) where {T}
    return (; x = get_local_id(1) % T, y = get_local_id(2) % T, z = get_local_id(3) % T)
end

@device_override @inline function KI.get_group_id(::Type{T}) where {T}
    return (; x = get_group_id(1) % T, y = get_group_id(2) % T, z = get_group_id(3) % T)
end

@device_override @inline function KI.get_local_size(::Type{T}) where {T}
    return (; x = get_local_size(1) % T, y = get_local_size(2) % T, z = get_local_size(3) % T)
end

@device_override @inline function KI.get_num_groups(::Type{T}) where {T}
    return (; x = get_num_groups(1) % T, y = get_num_groups(2) % T, z = get_num_groups(3) % T)
end

@device_override KI.get_sub_group_size(::Type{T}) where {T} = get_sub_group_size() % T

@device_override KI.get_max_sub_group_size(::Type{T}) where {T} = get_max_sub_group_size() % T

@device_override KI.get_num_sub_groups(::Type{T}) where {T} = get_num_sub_groups() % T

@device_override KI.get_sub_group_id(::Type{T}) where {T} = get_sub_group_id() % T

@device_override KI.get_sub_group_local_id(::Type{T}) where {T} = get_sub_group_local_id() % T


## Shared Memory

@device_override @inline function KI.localmemory(::Type{T}, ::Val{Dims}) where {T, Dims}
    ptr = oneAPI.emit_localmemory(T, Val(prod(Dims)))
    oneDeviceArray(Dims, ptr)
end

# every array is in the one block that the launch sized (see `oneAPI.dynamic_localmemory`)
@device_override Base.@propagate_inbounds function KI.dynamic_localmemory(
        ::Type{T}, dims::Dims{N}, offset::Int
    ) where {T, N}
    KI.check_dynamic_localmemory(T, dims, offset)
    ptr = reinterpret(Core.LLVMPtr{T, oneAPI.AS.Workgroup}, oneAPI.dynamic_localmemory() + offset)
    return oneDeviceArray{T, N, oneAPI.AS.Workgroup}(dims, ptr)
end

@device_override @inline KI.dynamic_localmemory_size() = oneAPI.dynamic_localmemory_size()


## Synchronization and Printing

@device_override @inline function KI.barrier()
    # Fence both local and global memory across the workgroup barrier, matching CUDA
    # `__syncthreads` semantics. `barrier(0)` lowers to `OpControlBarrier` with
    # `SequentiallyConsistent` but WITHOUT any storage-class bit, which the SPIR-V spec
    # treats as ordering *no* memory — so shared-local or global writes are not guaranteed
    # visible to other work-items after the barrier. `LOCAL_MEM_FENCE | GLOBAL_MEM_FENCE`
    # ORs in the WorkgroupMemory/CrossWorkgroupMemory fence bits.
    barrier(SPIRVIntrinsics.LOCAL_MEM_FENCE | SPIRVIntrinsics.GLOBAL_MEM_FENCE)
end

# `KI.LOCAL_MEM_FENCE` and `KI.GLOBAL_MEM_FENCE` have the bits of OpenCL's flags
@device_override @inline function KI.barrier(flags::KI.MemFenceFlags)
    barrier(flags.bits)
end

@device_override @inline function KI.sub_group_barrier()
    sub_group_barrier(SPIRVIntrinsics.LOCAL_MEM_FENCE | SPIRVIntrinsics.GLOBAL_MEM_FENCE)
end

# A sub-group `OpControlBarrier` has to be executed by the whole sub-group, so a narrower
# segment, whose lanes execute together anyway, only fences its memory accesses
@device_override @inline function KI.sub_group_barrier(width::Integer)
    if width == get_max_sub_group_size()
        KI.sub_group_barrier()
    else
        SPIRVIntrinsics.atomic_work_item_fence(
            SPIRVIntrinsics.LOCAL_MEM_FENCE | SPIRVIntrinsics.GLOBAL_MEM_FENCE,
            SPIRVIntrinsics.memory_order_acq_rel, SPIRVIntrinsics.memory_scope_sub_group)
    end
end

@device_override KI.shfl(val::T, lane::Integer) where {T <: ShuffleTypes} =
    sub_group_shuffle(val, lane)

# past the sub-group width, `shfl_down` and `shfl_up` return the work-item's own value, which
# `sub_group_shuffle` (like SPIR-V's `OpGroupNonUniformShuffleDown`) leaves undefined
@device_override function KI.shfl_down(val::T, offset::Integer) where {T <: ShuffleTypes}
    lane = get_sub_group_local_id()
    # compared before adding, so that large offsets don't overflow
    inside = offset <= get_max_sub_group_size() - lane
    return sub_group_shuffle(val, ifelse(inside, lane + offset, lane))
end

@device_override function KI.shfl_up(val::T, offset::Integer) where {T <: ShuffleTypes}
    lane = get_sub_group_local_id()
    return sub_group_shuffle(val, ifelse(lane > offset, lane - offset, lane))
end

@device_override KI.shfl_xor(val::T, mask::Integer) where {T <: ShuffleTypes} =
    sub_group_shuffle_xor(val, mask)

@device_override KI.sub_group_any(pred::Bool) = SPIRVIntrinsics.sub_group_any(pred)

@device_override KI.sub_group_all(pred::Bool) = SPIRVIntrinsics.sub_group_all(pred)

@device_override function KI.sub_group_ballot(pred::Bool)
    mask = SPIRVIntrinsics.sub_group_ballot(pred)
    return UInt64(mask[1].value) | (UInt64(mask[2].value) << 32)
end

# The native reductions and scans, for `+` on 32- and 64-bit integers and floats, and
# `min`/`max` on integers (OpenCL's `min` and `max` treat NaN and the sign of zero differently
# from Julia's).
const CollectiveIntTypes = Union{Int32, UInt32, Int64, UInt64}
const CollectiveTypes = Union{CollectiveIntTypes, Float16, Float32, Float64}

@device_override KI.sub_group_reduce(::typeof(+), val::CollectiveTypes) =
    SPIRVIntrinsics.sub_group_reduce_add(val)
@device_override KI.sub_group_reduce(::typeof(min), val::CollectiveIntTypes) =
    SPIRVIntrinsics.sub_group_reduce_min(val)
@device_override KI.sub_group_reduce(::typeof(max), val::CollectiveIntTypes) =
    SPIRVIntrinsics.sub_group_reduce_max(val)

@device_override KI.sub_group_scan(::typeof(+), val::CollectiveTypes) =
    SPIRVIntrinsics.sub_group_scan_inclusive_add(val)
@device_override KI.sub_group_scan(::typeof(min), val::CollectiveIntTypes) =
    SPIRVIntrinsics.sub_group_scan_inclusive_min(val)
@device_override KI.sub_group_scan(::typeof(max), val::CollectiveIntTypes) =
    SPIRVIntrinsics.sub_group_scan_inclusive_max(val)

# the native exclusive scans start from the identity, not from `init`
@device_override function KI.sub_group_exclusive_scan(::typeof(+), val::T, init::T) where {T <: CollectiveTypes}
    prefix = SPIRVIntrinsics.sub_group_scan_exclusive_add(val)
    return ifelse(get_sub_group_local_id() == 1, init, init + prefix)
end

@device_override @inline function KI._print(args...)
    oneAPI._print(args...)
end

## COV_EXCL_STOP


## Events

# Level Zero has no reusable timeline events, so every `record_event` creates a fresh
# one-shot event in its own host-visible pool. Its signal has `HOST` scope, the broadest:
# it flushes caches far enough for the host *and* other devices.
#
# `wait_event` waits for the event on the host, cooperatively: making the waiting task's
# stream wait for it on the device would require keeping the event alive until that stream
# has executed the wait. Recorded events are kept alive until they have been signaled, as
# destroying an event that the device still has to signal is undefined; not by the
# recording task, which may end before that.
const pending_events = oneAPI.oneL0.ZeEvent[]
const pending_events_lock = ReentrantLock()

function KI.record_event(::oneAPIBackend)
    ctx = oneAPI.context()
    dev = oneAPI.device()

    pool = oneAPI.oneL0.ZeEventPool(ctx, 1;
                                    flags = oneAPI.oneL0.ZE_EVENT_POOL_FLAG_HOST_VISIBLE)
    ev = oneAPI.oneL0.ZeEvent(pool, 1;
                              signal = oneAPI.oneL0.ZE_EVENT_SCOPE_FLAG_HOST,
                              wait = oneAPI.oneL0.ZE_EVENT_SCOPE_FLAG_HOST)

    @lock pending_events_lock begin
        filter!(!Base.isdone, pending_events)
        push!(pending_events, ev)
    end

    # the task's stream is an in-order immediate command list, so the signal fires once
    # everything appended before it has completed. `execute!` first drains any pending
    # oneMKL work on the companion queue (`mkl_wait!`), so that is captured as well.
    try
        oneAPI.oneL0.execute!(oneAPI.global_stream(ctx, dev)) do list
            oneAPI.oneL0.append_signal!(list, ev)
        end
    catch
        # the signal wasn't submitted, so nothing references the event
        @lock pending_events_lock filter!(!=(ev), pending_events)
        rethrow()
    end

    return ev
end

# the event can come from any device, also one of another driver
function KI.wait_event(::oneAPIBackend, ev::oneAPI.oneL0.ZeEvent)
    oneAPI.oneL0.nonblocking_synchronize(ev)
    return
end


## Other

KI.versioninfo(io::IO, ::oneAPIBackend) = oneAPI.versioninfo(io)

function KI.priority!(::oneAPIBackend, prio::Symbol)
    if !(prio in (:high, :normal, :low))
        error("priority must be one of :high, :normal, :low")
    end

    priority_enum = if prio == :high
        oneAPI.oneL0.ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH
    elseif prio == :low
        oneAPI.oneL0.ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW
    else
        oneAPI.oneL0.ZE_COMMAND_QUEUE_PRIORITY_NORMAL
    end

    ctx = oneAPI.context()
    dev = oneAPI.device()

    # drain the task's current stream before swapping it out, so operations submitted
    # to the new stream cannot overtake in-flight work on the old one
    oneAPI.oneL0.synchronize(oneAPI.global_stream(ctx, dev))

    # Replace the stream in task_local_storage. `create_stream` registers the
    # replacement so `synchronize_all_streams`/`release` can drain it before freeing a
    # buffer whose in-flight work it references; otherwise all work after `priority!`
    # runs on an unregistered stream and a freed buffer can be reused while its kernel
    # is still running (use-after-free → banned context on the LTS NEO stack). The old
    # stream stays registered until its task dies, like replaced queues before it.
    new_stream = oneAPI.create_stream(ctx, dev, priority_enum)
    task_local_storage((:oneStream, ctx, dev), new_stream)

    # the cached SYCL queue wraps the old stream's companion queue; drop it so the next
    # oneMKL call recreates it against the new stream (the old one was just drained)
    delete!(task_local_storage(), (:SYCLQueue, ctx, dev))

    return nothing
end

end
