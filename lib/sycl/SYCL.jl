module SYCL

using ..oneAPI

using ..oneL0

using ..Support

export syclPlatform, syclDevice, syclContext, syclQueue, syclEvent, SYCLError

mutable struct syclPlatform
  handle::syclPlatform_t

  function syclPlatform(drv::ZeDriver)
    handle = Ref{syclPlatform_t}()
    syclPlatformCreate(handle, drv)
    obj = new(handle[])
    finalizer(obj) do sycl_platform
      syclPlatformDestroy(sycl_platform)
    end
  end
end

Base.unsafe_convert(::Type{syclPlatform_t}, sycl_platform::syclPlatform) =
  sycl_platform.handle

mutable struct syclDevice
  handle::syclDevice_t
  ze_dev::ZeDevice

  function syclDevice(platform::syclPlatform, ze_dev::ZeDevice)
    handle = Ref{syclDevice_t}()
    syclDeviceCreate(handle, platform, ze_dev)
    obj = new(handle[], ze_dev)
    finalizer(obj) do dev
      syclDeviceDestroy(dev)
    end
  end
end

Base.unsafe_convert(::Type{syclDevice_t}, dev::syclDevice) =
  dev.handle

mutable struct syclContext
  handle::syclContext_t
  devs::Vector{syclDevice}
  ze_ctx::ZeContext

  function syclContext(devs::Vector{syclDevice}, ze_ctx::ZeContext)
    handle = Ref{syclContext_t}()
    syclContextCreate(handle, devs, length(devs), ze_ctx, true)
    obj = new(handle[], devs, ze_ctx)
    finalizer(obj) do ctx
      onemklDestroy()
      syclContextDestroy(ctx)
    end
  end
end

Base.unsafe_convert(::Type{syclContext_t}, ctx::syclContext) =
  ctx.handle

mutable struct syclQueue
  handle::syclQueue_t
  ctx::syclContext
  dev::syclDevice
  ze_queue::ZeImmediateCommandList

  function syclQueue(ctx::syclContext, dev::syclDevice, ze_queue::ZeImmediateCommandList)
    handle = Ref{syclQueue_t}()
    syclQueueCreate(handle, ctx, dev, ze_queue, true)
    obj = new(handle[], ctx, dev, ze_queue)
    finalizer(obj) do queue
      syclQueueDestroy(queue)
    end
  end
end

Base.unsafe_convert(::Type{syclQueue_t}, queue::syclQueue) =
  queue.handle

"""
    SYCLError

An asynchronous error reported by a SYCL queue, e.g. by oneMKL work that failed after the
call that submitted it returned.
"""
struct SYCLError <: Exception
  msg::String
end

Base.showerror(io::IO, err::SYCLError) = print(io, "SYCLError: ", err.msg)

# collect the asynchronous errors a queue reported, of which there are `n`
function take_errors(queue::syclQueue, n::Integer)
  n == 0 && return nothing
  msgs = String[]
  buf = Vector{UInt8}(undef, 1024)
  while syclQueueTakeError(queue, buf, length(buf)) >= 0
    push!(msgs, GC.@preserve buf unsafe_string(pointer(buf)))
  end
  # another task may have taken them in the meantime
  isempty(msgs) && return nothing
  return SYCLError(join(msgs, "\n"))
end

# wait for the work on a queue, returning a `SYCLError` if it reported errors
wait_errors(queue::syclQueue) = take_errors(queue, syclQueueWait(queue))

# wait for the work on a queue, leaving its errors to be reported by `wait_errors`
wait_quietly(queue::syclQueue) = (syclQueueWait(queue); nothing)

# return a `SYCLError` if the queue reported errors, without waiting for it
check_errors(queue::syclQueue) =
  Support._async_errors_ok[] ? take_errors(queue, syclQueueCheck(queue)) : nothing

mutable struct syclEvent
  handle::syclEvent_t
  ctx::syclContext
  ze_event::ZeEvent

  function syclEvent(ctx::syclContext, ze_event::ZeEvent)
    handle = Ref{syclEvent_t}()
    syclEventCreate(handle, ctx, ze_event, true)
    obj = new(handle[], ctx, ze_event)
    finalizer(obj) do event
      syclEventDestroy(event)
    end
  end
end

Base.unsafe_convert(::Type{syclEvent_t}, event::syclEvent) =
  event.handle

end
