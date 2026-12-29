# kernel arguments that are too large to pass by value
#
# Level Zero limits the total size of a kernel's arguments to the device's
# `maxArgumentsSize`, 2048 bytes on current Intel GPUs. On PVC that is a hardware limit, as
# the arguments are loaded into a block of registers when a thread starts, and IGC refuses
# to build a module with a kernel that exceeds it. Julia kernels pass their arguments by
# value, though, including large isbits structs like the expression trees of ExaModels.
#
# Kernels are therefore compiled with a `kernel_param_budget`, with which GPUCompiler passes
# the largest arguments that don't fit by reference instead: as a global pointer to a copy
# of the value in device memory (see `GPUCompiler.ParamSpillPlan`). The kernel reads most
# such arguments from that copy directly, passing them as generic pointers to functions
# that aren't inlined (on Julia 1.12 and later). Others, e.g. ones whose address the kernel
# uses as a `Ptr`, it copies to private memory when it starts, which counts against the
# kernel's scratch space.
#
# IGC can also fail to fit arguments that are within the limit into registers, so kernels
# with large arguments whose build fails are built again with half the limit (see
# `KernelLinker`).
#
# The copies are cached by value (see `argument_buffer`), as kernels are typically
# launched over and over with the same large argument, and a copy to device memory waits
# for the stream on discrete GPUs.

# The type of the kernel argument that Level Zero receives for a Julia argument of type
# `T`, or `nothing` if it isn't passed (see `call_arguments`).
function kernel_argument_type(@nospecialize(T))
    (isghosttype(T) || Core.Compiler.isconstType(T)) && return nothing
    return isbitstype(T) ? T : Ptr{Any}
end

# The size of the arguments of a kernel taking arguments of the given types, after the
# hidden kernel state. Each argument is aligned to its alignment, as IGC lays them out.
function kernel_arguments_size(types)
    size = sizeof(KernelState)
    for T in types
        T === nothing && continue
        align = Base.datatype_alignment(T)
        size = cld(size, align) * align + sizeof(T)
    end
    return size
end

# A short name for error messages, the full type of a kernel can be huge
function kernel_name(@nospecialize(F))
    name = F <: Function && isdefined(F, :instance) ? nameof(F.instance) : nameof(F)
    return string(name)
end

## host side

# Device copies of spilled arguments, by value. Never written to after the upload, so that
# a launch can use the copy while another launch with the same value is in flight.
#
# Values are compared with `===` and hashed with `objectid`, which, unlike their bytes,
# don't depend on the padding between fields: that isn't initialized, so equal values
# would otherwise miss the cache.
struct ArgumentBuffer
    hash::UInt
    value::Any
    buf::oneArray{UInt8, 1, oneL0.DeviceBuffer}
end

# per context and device, least recently used first
const argument_buffers = Dict{Tuple{ZeContext, ZeDevice}, Vector{ArgumentBuffer}}()
const argument_buffers_lock = ReentrantLock()

# how many copies to keep around, and how much memory they may take
const MAX_ARGUMENT_BUFFERS = 256
const MAX_ARGUMENT_BUFFER_BYTES = 64 * 2^20

# A device copy of the value `x`, padded with zeros to `nbytes` bytes and aligned to `align`
# bytes, from the cache or uploaded. Returns an array of its own, taken while holding the
# lock, so that another task evicting the copy from the cache doesn't free it before the
# launch has taken ownership.
#
# A launch on another stream or queue than the one that uploaded the copy takes ownership
# of it, which waits for the upload, so kernels never read a partially written copy.
function argument_buffer(ctx::ZeContext, dev::ZeDevice, x::T, nbytes::Int,
                         align::Int) where {T}
    nbytes >= sizeof(T) || error("Cannot pass a $T through memory as $nbytes bytes")
    h = objectid(x)

    @lock argument_buffers_lock begin
        cache = get!(Vector{ArgumentBuffer}, argument_buffers, (ctx, dev))
        for i in length(cache):-1:1
            entry = cache[i]
            if entry.hash == h && entry.value === x && length(entry.buf) == nbytes &&
               UInt(device_pointer(entry.buf)) % align == 0
                deleteat!(cache, i)
                push!(cache, entry)
                return oneArray{UInt8, 1}(entry.buf.data, size(entry.buf))
            end
        end
    end

    # upload outside of the lock, as this waits for the stream on discrete GPUs
    bytes = Base.zeros(UInt8, nbytes)
    GC.@preserve bytes unsafe_store!(convert(Ptr{T}, pointer(bytes)), x)
    data = DataRef(release, alloc_managed(oneL0.DeviceBuffer, ctx, dev, length(bytes),
                                          align))
    buf = oneArray{UInt8, 1}(data, (length(bytes),))
    unsafe_free!(data)
    unsafe_copyto!(ctx, dev, buf, 1, bytes, 1, length(bytes))

    ret = oneArray{UInt8, 1}(buf.data, size(buf))
    evicted = @lock argument_buffers_lock begin
        cache = argument_buffers[(ctx, dev)]
        push!(cache, ArgumentBuffer(h, x, buf))
        total = sum(entry -> length(entry.buf), cache)
        evicted = ArgumentBuffer[]
        while length(cache) > 1 && (length(cache) > MAX_ARGUMENT_BUFFERS ||
                                    total > MAX_ARGUMENT_BUFFER_BYTES)
            entry = popfirst!(cache)
            total -= length(entry.buf)
            push!(evicted, entry)
        end
        evicted
    end
    # (freeing memory can wait for the GPU, so not while holding the lock.) launches that
    # still use the memory keep it alive, as they do for any array.
    foreach(entry -> unsafe_free!(entry.buf), evicted)

    return ret
end

# `launch_managed` for a kernel that passes arguments through memory: replace those by
# pointers to their device copy, and launch the kernel with them. Not specialized, as the
# argument types depend on which arguments are passed through memory.
@noinline function launch_spilled(kernel, source, args::Tuple, converted::Tuple,
                                  refs::Vector{AnyDataRef}, queue, kwargs::NamedTuple)
    ctx = kernel.fun.mod.context
    dev = kernel.fun.mod.device
    vals = Any[kernel.f, converted...]
    buffers = oneArray{UInt8, 1, oneL0.DeviceBuffer}[]
    for param in (kernel.spill::GPUCompiler.ParamSpillPlan).spilled
        i = param.position
        buf = argument_buffer(ctx, dev, vals[i], param.size, param.align)
        push!(buffers, buf)
        # the launch takes ownership of the copy as it does of the arrays it uses
        push!(refs, buf.data)
        vals[i] = reinterpret(LLVMPtr{typeof(vals[i]), AS.CrossWorkgroup}, device_pointer(buf))
    end
    f = vals[1]
    call_args = Tuple(vals[2:end])
    call_tt = Tuple{map(Core.Typeof, call_args)...}
    call_kernel = HostKernel{Core.Typeof(f), call_tt}(f, kernel.fun)

    managed = AnyManaged[ref[] for ref in refs]
    ret = GC.@preserve source args @with_ownership queue managed begin
        call(call_kernel, call_args; queue, roots=refs, kwargs...)
    end
    # the submitted work owns the copies now, as it would after freeing any array
    foreach(unsafe_free!, buffers)
    release_pending!()
    return ret
end
