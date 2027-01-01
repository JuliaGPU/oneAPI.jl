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
@noinline Base.@nospecializeinfer function argument_buffer(ctx::ZeContext, dev::ZeDevice,
                         @nospecialize(x), nbytes::Int, align::Int,
                         ptr::Ptr{Cvoid}, value_size::Int)
    nbytes >= value_size ||
        error("Cannot pass a $(string(typeof(x))) through memory as $nbytes bytes")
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
    GC.@preserve bytes unsafe_copyto!(pointer(bytes), convert(Ptr{UInt8}, ptr), value_size)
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
# pointers to their device copy, and launch the kernel with them. Only boxing the values
# depends on the kernel's signature; the rest is compiled once for all kernels.
@noinline function launch_spilled(kernel, source, args::Tuple, converted::Tuple,
                                  refs::Vector{AnyDataRef}, queue, kwargs::NamedTuple)
    vals = Any[kernel.f, converted...]
    ret = GC.@preserve source args vals begin
        launch_spilled_values(kernel.fun, kernel.spill::GPUCompiler.ParamSpillPlan,
                              typeof(kernel), vals, refs, queue; kwargs...)
    end
    release_pending!()
    return ret
end

# the address of the value of an isbits argument, boxed in `vals` (which the caller preserves)
value_pointer(@nospecialize(x)) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)

@noinline function launch_spilled_values(fun::ZeKernel, plan::GPUCompiler.ParamSpillPlan,
                                         @nospecialize(K::Type), vals::Vector{Any},
                                         refs::Vector{AnyDataRef},
                                         queue::Union{oneStream, ZeCommandQueue};
                                         groups::ZeDim=1, items::ZeDim=1)
    # the types of `(f, args...)`, from the kernel's type `HostKernel{F,TT}`
    params = ((K::DataType).parameters[2]::DataType).parameters
    types = Vector{Any}(undef, length(params) + 1)
    types[1] = (K::DataType).parameters[1]
    for i in 1:length(params)
        types[i+1] = params[i]
    end

    # upload first, without holding any lock, as that waits for the stream on discrete GPUs
    ctx, dev = fun.mod.context, fun.mod.device
    buffers = oneArray{UInt8, 1, oneL0.DeviceBuffer}[]
    pointers = Base.zeros(UInt, length(vals))
    for param in plan.spilled
        i = param.position
        buf = argument_buffer(ctx, dev, vals[i], param.size, param.align,
                              value_pointer(vals[i]), sizeof(types[i]::DataType))
        push!(buffers, buf)
        # the launch takes ownership of the copy as it does of the arrays it uses
        push!(refs, buf.data)
        pointers[i] = UInt(device_pointer(buf))
    end

    # then set the arguments as `call` does, with the pointers in place of the spilled ones
    managed = AnyManaged[ref[] for ref in refs]
    ret = @with_ownership queue managed begin
        Base.@lock fun begin
            oneL0.arguments(fun)[1] = KernelState(queue, fun)
            index = 2
            for (i, T) in enumerate(types)
                kernel_argument_type(T) === nothing && continue
                if pointers[i] != 0
                    oneL0.arguments(fun)[index] = pointers[i]
                elseif isbitstype(T)
                    oneL0.set_argument_value!(fun, index, sizeof(T::DataType),
                                              value_pointer(vals[i]))
                else
                    oneL0.arguments(fun)[index] = C_NULL
                end
                index += 1
            end
            launch_kernel(fun, groups, items, queue, refs)
        end
    end
    # the submitted work owns the copies now, as it would after freeing any array
    foreach(unsafe_free!, buffers)
    return ret
end
