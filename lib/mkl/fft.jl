# oneMKL FFT (DFT) high-level Julia interface
# Inspired by AMDGPU ROCFFT interface style, adapted to oneMKL DFT C wrapper.

module FFT

using ..oneMKL
using ..oneMKL: oneAPI, SYCL, syclQueue_t
using ..Support
using ..SYCL
using LinearAlgebra
using GPUArrays
using AbstractFFTs
import AbstractFFTs: complexfloat, realfloat
import AbstractFFTs: plan_fft, plan_fft!, plan_bfft, plan_bfft!
import AbstractFFTs: plan_rfft, plan_brfft, plan_inv, normalization, ScaledPlan
import AbstractFFTs: fft, bfft, ifft, rfft, Plan, ScaledPlan
export MKLFFTPlan

# Import DFT enums and constants from Support module
using ..Support

abstract type MKLFFTPlan{T,K,inplace} <: AbstractFFTs.Plan{T} end

Base.eltype(::MKLFFTPlan{T}) where T = T
is_inplace(::MKLFFTPlan{<:Any,<:Any,inplace}) where inplace = inplace

# Forward / inverse flags
const MKLFFT_FORWARD = true
const MKLFFT_INVERSE = false

# A oneMKL DFT descriptor. Committing one allocates device memory outside the pool (tens of
# MiB for long transforms), so it has to be destroyed once no plan uses it any more; plans
# and the inverse plans made from them share one. Finalizers can't call into oneMKL, so
# like sparse handles, collected descriptors are queued and destroyed on a regular task:
# when creating a descriptor, and when memory is reclaimed. Compute calls wait for their
# work and pass the descriptor itself, which keeps it alive for the duration of the call,
# so an unreachable descriptor is not in use and can be destroyed without synchronizing.
mutable struct Descriptor
    handle::onemklDftDescriptor_t
    queue::SYCL.syclQueue
    workspace::Int

    function Descriptor(handle::onemklDftDescriptor_t, queue::SYCL.syclQueue)
        desc = new(handle, queue, 0)
        _retain(queue)
        finalizer(_defer_destroy, desc)
    end
end

# A descriptor executes on the queue it was committed to, the creating task's SYCL queue.
# That queue, and the SYCL context and Level Zero queue under it, are kept in task-local
# storage, so plans can outlive them. Keep them alive until the descriptor is destroyed,
# which a field of the descriptor doesn't: once the task, its plans and its queue are
# collected together, their finalizers run in no particular order.
const descriptor_queues = IdDict{SYCL.syclQueue,Int}()
const descriptor_queues_lock = ReentrantLock()

function _retain(queue::SYCL.syclQueue)
    @lock descriptor_queues_lock begin
        descriptor_queues[queue] = get(descriptor_queues, queue, 0) + 1
    end
    return
end

function _release(queue::SYCL.syclQueue)
    @lock descriptor_queues_lock begin
        n = descriptor_queues[queue] - 1
        n == 0 ? delete!(descriptor_queues, queue) : (descriptor_queues[queue] = n)
    end
    return
end

Base.unsafe_convert(::Type{onemklDftDescriptor_t}, desc::Descriptor) = desc.handle

const deferred_descriptors = Descriptor[]
# Never held across anything that can yield, and with finalizers disabled on regular tasks.
const deferred_descriptors_lock = Threads.SpinLock()

function flush_deferred_dft_releases()
    GC.enable_finalizers(false)
    descs = try
        lock(deferred_descriptors_lock) do
            descs = copy(deferred_descriptors)
            empty!(deferred_descriptors)
            descs
        end
    finally
        GC.enable_finalizers(true)
    end
    for desc in descs
        st = onemklDftDestroy(desc)
        if st == 0
            Threads.atomic_sub!(oneAPI._allocated_bytes, Int64(desc.workspace))
            _release(desc.queue)
        else
            @warn "Error destroying oneMKL DFT descriptor (status $st)"
        end
        desc.handle = C_NULL
    end
    return
end

function _defer_destroy(desc::Descriptor)
    # descriptors hold device memory outside the pool
    oneAPI.oneL0.register_reclaim_callback!(@cfunction(flush_deferred_dft_releases, Cvoid, ()))
    lock(deferred_descriptors_lock) do
        push!(deferred_descriptors, desc)
    end
    return
end

# The workspace that committing allocates is invisible to both garbage collectors, so a
# loop making plans and little else would fill the device before any of them is collected.
# Account for it like an allocation instead, so that the pool's proactive GC collects
# plans as the device fills up. Its size is only known after committing; before that,
# oneMKL gives a (generous) estimate.
function _commit!(desc::Descriptor)
    bytes = Ref{Int64}(0)
    onemklDftGetValueInt64(desc, ONEMKL_DFT_PARAM_WORKSPACE_ESTIMATE_BYTES, bytes)
    oneAPI._maybe_gc(oneAPI.device(), Int(bytes[]))
    flush_deferred_dft_releases()

    st = onemklDftCommit(desc, desc.queue)
    st == 0 || error("commit failed ($st)")

    if onemklDftGetValueInt64(desc, ONEMKL_DFT_PARAM_WORKSPACE_EXTERNAL_BYTES, bytes) == 0
        desc.workspace = bytes[]
        Threads.atomic_add!(oneAPI._allocated_bytes, Int64(desc.workspace))
    end
    return
end

mutable struct cMKLFFTPlan{T,K,inplace,N,R,B} <: MKLFFTPlan{T,K,inplace}
    handle::Descriptor
    sz::NTuple{N,Int}
    osz::NTuple{N,Int}
    realdomain::Bool
    region::NTuple{R,Int}
    # oneMKL descriptors have a single batch distance, so batch dimensions on both sides
    # of the transformed region require repeated executions at shifted offsets
    nloop::Int
    loopstride::Int
    buffer::B
    pinv::Any
end

# Real transforms use separate struct (mirroring AMDGPU style) for buffer staging
mutable struct rMKLFFTPlan{T,K,inplace,N,R,B} <: MKLFFTPlan{T,K,inplace}
    handle::Descriptor
    sz::NTuple{N,Int}
    osz::NTuple{N,Int}
    xtype::Symbol
    region::NTuple{R,Int}
    buffer::B
    pinv::Any
end

# Inverse plan constructors (derive from existing plan)
function normalization_factor(sz, region)
    # AbstractFFTs expects inverse to scale by 1/prod(lengths along region)
    prod(ntuple(i-> sz[region[i]], length(region)))
end

function plan_inv(p::cMKLFFTPlan{T,MKLFFT_FORWARD,inplace,N,R,B}) where {T,inplace,N,R,B}
    q = cMKLFFTPlan{T, MKLFFT_INVERSE, inplace, N, R, B}(p.handle, p.sz, p.osz, p.realdomain, p.region, p.nloop, p.loopstride, p.buffer, p)
    p.pinv = q
    ScaledPlan(q, normalization(real(T), p.sz, p.region))
end
function plan_inv(p::cMKLFFTPlan{T,MKLFFT_INVERSE,inplace,N,R,B}) where {T,inplace,N,R,B}
    q = cMKLFFTPlan{T, MKLFFT_FORWARD, inplace, N, R, B}(p.handle, p.sz, p.osz, p.realdomain, p.region, p.nloop, p.loopstride, p.buffer, p)
    p.pinv = q
    ScaledPlan(q, normalization(real(T), p.sz, p.region))
end

function plan_inv(p::rMKLFFTPlan{T,MKLFFT_FORWARD,inplace,N,R,B}) where {T,inplace,N,R,B}
    q = rMKLFFTPlan{T,MKLFFT_INVERSE,inplace,N,R,B}(p.handle,p.sz,p.osz,:brfft,p.region,p.buffer,p)
    p.pinv = q
    ScaledPlan(q, normalization(real(T), p.sz, p.region))
end
function plan_inv(p::rMKLFFTPlan{T,MKLFFT_INVERSE,inplace,N,R,B}) where {T,inplace,N,R,B}
    q = rMKLFFTPlan{T,MKLFFT_FORWARD,inplace,N,R,B}(p.handle,p.sz,p.osz,:rfft,p.region,p.buffer,p)
    p.pinv = q
    ScaledPlan(q, normalization(real(T), p.sz, p.region))
end

function Base.show(io::IO, p::MKLFFTPlan{T,K,inplace}) where {T,K,inplace}
    print(io, inplace ? "oneMKL FFT in-place " : "oneMKL FFT ", K ? "forward" : "inverse", " plan for ")
    if isempty(p.sz); print(io, "0-dimensional") else print(io, join(p.sz, "×")) end
    print(io, " oneArray of ", T)
end

# Plan constructors
function _create_descriptor(sz::NTuple{N,Int}, T::Type, complex::Bool) where {N}
    prec = T<:Float64 || T<:ComplexF64 ? ONEMKL_DFT_PRECISION_DOUBLE : ONEMKL_DFT_PRECISION_SINGLE
    dom = complex ? ONEMKL_DFT_DOMAIN_COMPLEX : ONEMKL_DFT_DOMAIN_REAL
    flush_deferred_dft_releases()
    # Use the task-local cached SYCL queue wrapping the global Level Zero queue, like the
    # other oneMKL wrappers do. Creating fresh syclContext/syclQueue objects per plan is
    # unsound: once they become garbage their finalizers (syclQueueDestroy etc.) tear down
    # SYCL runtime state for the still-in-use underlying queue, corrupting later DFT
    # commits and crashing at process exit.
    ze_ctx = oneAPI.context(); ze_dev = oneAPI.device()
    q = oneAPI.sycl_queue(oneAPI.global_queue(ze_ctx, ze_dev))
    desc_ref = Ref{onemklDftDescriptor_t}()
    # Create descriptor for the full array dimensions. `lengths` must stay rooted
    # across the ccall: oneMKL copies the dimensions out of `pointer(lengths)`, and
    # without GC.@preserve the array can be collected first, leaving the descriptor
    # with garbage dimensions (commit then fails with FFT_INVALID_DESCRIPTOR).
    lengths = collect(Int64, sz)
    st = GC.@preserve lengths (length(lengths) == 1 ?
        onemklDftCreate1D(desc_ref, prec, dom, lengths[1]) :
        onemklDftCreateND(desc_ref, prec, dom, length(lengths), pointer(lengths)))
    st == 0 || error("onemkl DFT create failed (status $st)")
    # Do not program descriptor scaling; we'll perform inverse normalization manually.
    # Set placement explicitly based on plan type later
    return Descriptor(desc_ref[], q)
end

# Normalize a user-provided region (integer, tuple, range, vector) to a sorted tuple.
# oneMKL descriptors describe one dense transform block, so only contiguous runs of
# dimensions can be expressed; reject anything else with a clear error.
function _check_region(region, N::Int)
    reg = region isa Integer ? Int[region] : sort!(collect(Int, region))
    isempty(reg) && throw(ArgumentError("FFT region must not be empty"))
    allunique(reg) || throw(ArgumentError("FFT region $region contains repeated dimensions"))
    (1 <= reg[1] && reg[end] <= N) || throw(ArgumentError("FFT region $region out of bounds for $N-dimensional array"))
    if reg != reg[1]:reg[end]
        error("Non-contiguous FFT region $region not supported by oneMKL. Transform dimensions must form a contiguous range.")
    end
    return (reg...,)
end

# Complex plans: a transform over a contiguous region j:k of an N-dimensional array is
# expressed as an R-dimensional transform with explicit column-major strides. Dimensions
# outside the region are batched: trailing dimensions via NUMBER_OF_TRANSFORMS with the
# block length as distance, leading dimensions as interleaved transforms with distance 1.
# When batch dimensions exist on both sides, the trailing ones become repeated executions
# at shifted pointer offsets since a descriptor only has one distance parameter.
function _plan_cfft(X::oneAPI.oneArray{T, N}, region, K::Bool, inplace::Bool) where {T <: Union{ComplexF32, ComplexF64}, N}
    reg = _check_region(region, N)
    R = length(reg)
    sz = size(X)
    j, k = reg[1], reg[end]
    lead = prod(sz[1:(j - 1)])    # batch count before the region (1 if j == 1)
    trail = prod(sz[(k + 1):N])   # batch count after the region (1 if k == N)
    tlen = prod(sz[j:k])        # elements per transform block

    desc = _create_descriptor(ntuple(i -> sz[j + i - 1], R), T, true)
    onemklDftSetValueConfigValue(
        desc, ONEMKL_DFT_PARAM_PLACEMENT,
        inplace ? ONEMKL_DFT_VALUE_INPLACE : ONEMKL_DFT_VALUE_NOT_INPLACE
    )

    # Column-major strides for the transformed dimensions; the leading batch dimensions
    # contribute a factor of `lead` to every stride. strides[1] is the offset (0).
    strides = Vector{Int64}(undef, R + 1)
    strides[1] = 0
    s = lead
    @inbounds for i in 1:R
        strides[i + 1] = s
        s *= sz[j + i - 1]
    end
    GC.@preserve strides begin
        onemklDftSetValueInt64Array(desc, ONEMKL_DFT_PARAM_FWD_STRIDES, pointer(strides), length(strides))
        onemklDftSetValueInt64Array(desc, ONEMKL_DFT_PARAM_BWD_STRIDES, pointer(strides), length(strides))
    end

    if j == 1
        # No leading batch: batch the trailing dimensions in a single execution.
        nbatch, dist = trail, tlen
        nloop, loopstride = 1, 0
    else
        # Leading batch dimensions are interleaved transforms at distance 1; any trailing
        # dimensions are covered by repeated executions offset by a full block.
        nbatch, dist = lead, 1
        nloop, loopstride = trail, lead * tlen
    end
    if nbatch > 1
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_NUMBER_OF_TRANSFORMS, Int64(nbatch))
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_FWD_DISTANCE, Int64(dist))
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_BWD_DISTANCE, Int64(dist))
    end

    _commit!(desc)
    return cMKLFFTPlan{T, K, inplace, N, R, Nothing}(desc, sz, sz, false, reg, nloop, loopstride, nothing, nothing)
end

plan_fft(X::oneAPI.oneArray{T, N}, region) where {T <: Union{ComplexF32, ComplexF64}, N} =
    _plan_cfft(X, region, MKLFFT_FORWARD, false)
plan_bfft(X::oneAPI.oneArray{T, N}, region) where {T <: Union{ComplexF32, ComplexF64}, N} =
    _plan_cfft(X, region, MKLFFT_INVERSE, false)

# In-place (provide separate methods)
plan_fft!(X::oneAPI.oneArray{T, N}, region) where {T <: Union{ComplexF32, ComplexF64}, N} =
    _plan_cfft(X, region, MKLFFT_FORWARD, true)
plan_bfft!(X::oneAPI.oneArray{T, N}, region) where {T <: Union{ComplexF32, ComplexF64}, N} =
    _plan_cfft(X, region, MKLFFT_INVERSE, true)

# Real input methods - convert to complex like FFTW does
function plan_fft(X::oneAPI.oneArray{T,N}, region) where {T<:Union{Float32,Float64},N}
    CT = Complex{T}
    # Create a complex plan by converting the real array to complex
    X_complex = oneAPI.oneArray{CT}(undef, size(X))
    plan_fft(X_complex, region)
end

function plan_bfft(X::oneAPI.oneArray{T,N}, region) where {T<:Union{Float32,Float64},N}
    CT = Complex{T}
    # Create a complex plan by converting the real array to complex
    X_complex = oneAPI.oneArray{CT}(undef, size(X))
    plan_bfft(X_complex, region)
end

function plan_fft!(X::oneAPI.oneArray{T,N}, region) where {T<:Union{Float32,Float64},N}
    error("In-place FFT not supported for real input arrays. Use plan_fft instead.")
end

function plan_bfft!(X::oneAPI.oneArray{T,N}, region) where {T<:Union{Float32,Float64},N}
    error("In-place FFT not supported for real input arrays. Use plan_bfft instead.")
end

# Real forward (out-of-place) - supports multi-dimensional transforms
function plan_rfft(X::oneAPI.oneArray{T,N}, region) where {T<:Union{Float32,Float64},N}
    # Convert region to tuple if it's a range
    if isa(region, AbstractUnitRange)
        region = tuple(region...)
    end
    R = length(region); reg = NTuple{R,Int}(region)

    # For single dimension transforms, use the optimized oneMKL real FFT
    if R == 1 && reg[1] == 1
        # Only support transform along first dimension for 1D case
        return _plan_rfft_1d(X, reg)
    end

    # For multi-dimensional transforms, use complex FFT approach
    # This is mathematically equivalent and works around oneMKL limitations
    return _plan_rfft_nd(X, reg)
end

# Single-dimension real FFT using oneMKL (optimized path)
function _plan_rfft_1d(X::oneAPI.oneArray{T,N}, reg::NTuple{1,Int}) where {T<:Union{Float32,Float64},N}
    # Create 1D descriptor for the transform dimension
    desc = _create_descriptor((size(X, reg[1]),), T, false)
    xdims = size(X)
    # output along first dim becomes N/2+1
    ydims = Base.setindex(xdims, div(xdims[1],2)+1, 1)
    buffer = oneAPI.oneArray{Complex{T}}(undef, ydims)
    onemklDftSetValueConfigValue(desc, ONEMKL_DFT_PARAM_PLACEMENT, ONEMKL_DFT_VALUE_NOT_INPLACE)

    # Set up for batched 1D transforms along first dimension
    if N > 1
        # Number of 1D transforms = product of all other dimensions
        num_transforms = prod(xdims[2:end])
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_NUMBER_OF_TRANSFORMS, Int64(num_transforms))
        # Distance between consecutive transforms (stride along batching dimension)
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_FWD_DISTANCE, Int64(xdims[1]))
        onemklDftSetValueInt64(desc, ONEMKL_DFT_PARAM_BWD_DISTANCE, Int64(ydims[1]))
    end

    _commit!(desc)
    R = length(reg)
    rMKLFFTPlan{T,MKLFFT_FORWARD,false,N,R,typeof(buffer)}(desc,xdims,ydims,:rfft,reg,buffer,nothing)
end

# Multi-dimensional real FFT using complex FFT approach
struct ComplexBasedRealFFTPlan{T,N,R} <: MKLFFTPlan{T,MKLFFT_FORWARD,false}
    complex_plan::cMKLFFTPlan{Complex{T},MKLFFT_FORWARD,false,N,R,Nothing}
    sz::NTuple{N,Int}
    osz::NTuple{N,Int}
    region::NTuple{R,Int}
end

function _plan_rfft_nd(X::oneAPI.oneArray{T,N}, reg::NTuple{R,Int}) where {T<:Union{Float32,Float64},N,R}
    # Create complex version for planning
    X_complex = oneAPI.oneArray{Complex{T}}(undef, size(X))
    complex_plan = plan_fft(X_complex, reg)

    # Calculate output dimensions (real FFT output size)
    xdims = size(X)
    ydims = ntuple(N) do i
        if i in reg && i == minimum(reg)  # First dimension in region gets reduced
            div(xdims[i], 2) + 1
        else
            xdims[i]
        end
    end

    ComplexBasedRealFFTPlan{T,N,R}(complex_plan, xdims, ydims, reg)
end

# Show method for complex-based plan
function Base.show(io::IO, p::ComplexBasedRealFFTPlan{T}) where {T}
    print(io, "oneMKL FFT forward plan for ")
    if isempty(p.sz); print(io, "0-dimensional") else print(io, join(p.sz, "×")) end
    print(io, " oneArray of ", T, " (multi-dimensional via complex FFT)")
end

# Execution for complex-based real FFT plan
function Base.:*(p::ComplexBasedRealFFTPlan{T,N,R}, X::oneAPI.oneArray{T}) where {T,N,R}
    # Convert to complex
    X_complex = Complex{T}.(X)

    # Perform complex FFT
    Y_complex = p.complex_plan * X_complex

    # Extract appropriate portion for real FFT result
    # For real FFT, we only need roughly half the output due to conjugate symmetry
    indices = ntuple(N) do i
        if i in p.region && i == minimum(p.region)
            # First dimension in region: take 1:(N÷2+1)
            1:(div(p.sz[i], 2) + 1)
        else
            # Other dimensions: take all
            1:p.sz[i]
        end
    end

    Y = Y_complex[indices...]
    return Y
end



# Real inverse (complex->real) requires complex input shape - supports multi-dimensional transforms
function plan_brfft(X::oneAPI.oneArray{T,N}, d::Integer, region) where {T<:Union{ComplexF32,ComplexF64},N}
    # Convert region to tuple if it's a range
    if isa(region, AbstractUnitRange)
        region = tuple(region...)
    end
    R = length(region); reg = NTuple{R,Int}(region)

    # For 1D arrays, use the optimized oneMKL real backward path. Multi-dimensional
    # arrays go through the complex path: the 1D descriptor is committed without
    # batching and would only transform the first column.
    if R == 1 && reg[1] == 1 && N == 1
        return _plan_brfft_1d(X, d, reg)
    end

    # For multi-dimensional transforms, use complex FFT approach
    return _plan_brfft_nd(X, d, reg)
end

# Single-dimension real inverse FFT using oneMKL (optimized path)
function _plan_brfft_1d(X::oneAPI.oneArray{T,N}, d::Integer, reg::NTuple{1,Int}) where {T<:Union{ComplexF32,ComplexF64},N}
    # Extract underlying real type R from Complex{R}
    @assert T <: Complex
    RT = T.parameters[1]

    # Create 1D descriptor for the transform dimension
    desc = _create_descriptor((d,), RT, false)
    xdims = size(X)
    ydims = Base.setindex(xdims, d, 1)
    buffer = oneAPI.oneArray{T}(undef, xdims) # copy for safety
    onemklDftSetValueConfigValue(desc, ONEMKL_DFT_PARAM_PLACEMENT, ONEMKL_DFT_VALUE_NOT_INPLACE)

    # For now, disable batching for real inverse FFTs due to oneMKL parameter conflicts
    # Use loop-based approach instead for multi-dimensional arrays
    if N > 1
        @info "Batched real inverse FFTs not yet supported by oneMKL - please use loop-based approach or 1D arrays"
    end

    _commit!(desc)
    R = length(reg)
    rMKLFFTPlan{T,MKLFFT_INVERSE,false,N,R,typeof(buffer)}(desc,xdims,ydims,:brfft,reg,buffer,nothing)
end

# Multi-dimensional real inverse FFT using complex FFT approach
struct ComplexBasedRealIFFTPlan{T,N,R} <: MKLFFTPlan{T,MKLFFT_INVERSE,false}
    complex_plan::cMKLFFTPlan{T,MKLFFT_INVERSE,false,N,R,Nothing}
    sz::NTuple{N,Int}
    osz::NTuple{N,Int}
    region::NTuple{R,Int}
    d::Int  # Original size of the reduced dimension
end

function _plan_brfft_nd(X::oneAPI.oneArray{T,N}, d::Integer, reg::NTuple{R,Int}) where {T<:Union{ComplexF32,ComplexF64},N,R}
    # Calculate the full complex array size (before real FFT reduction)
    xdims = size(X)
    full_complex_dims = ntuple(N) do i
        if i in reg && i == minimum(reg)  # First dimension in region was reduced
            d  # Restore original size
        else
            xdims[i]
        end
    end

    # Create complex version for planning - use the full size
    X_complex_full = oneAPI.oneArray{T}(undef, full_complex_dims)
    complex_plan = plan_bfft(X_complex_full, reg)

    ComplexBasedRealIFFTPlan{T,N,R}(complex_plan, xdims, full_complex_dims, reg, d)
end

# Show method for complex-based inverse plan
function Base.show(io::IO, p::ComplexBasedRealIFFTPlan{T}) where {T}
    print(io, "oneMKL FFT inverse plan for ")
    if isempty(p.sz); print(io, "0-dimensional") else print(io, join(p.sz, "×")) end
    print(io, " oneArray of ", T, " (multi-dimensional via complex FFT)")
end

# Execution for complex-based real inverse FFT plan
function Base.:*(p::ComplexBasedRealIFFTPlan{T,N,R}, X::oneAPI.oneArray{T}) where {T,N,R}
    # Reconstruct the full complex spectrum from the half-spectrum by conjugate symmetry:
    # X_full[i] = conj(X[wrap(-i)]) where the reflection applies to every transformed
    # dimension (wrap(j) = j == 1 ? 1 : n - j + 2), then run a plain complex inverse FFT.
    r = minimum(p.region)
    d = p.d
    h = size(X, r)  # number of stored bins along the reduced dimension (d ÷ 2 + 1)

    X_full = oneAPI.oneArray{T}(undef, p.osz)
    front = ntuple(i -> i == r ? (1:h) : Colon(), N)
    X_full[front...] = X

    if d > h
        # Missing bins h+1:d along dim r reflect onto stored bins d-h+1 down to 2.
        src = ntuple(i -> i == r ? ((d - h + 1):-1:2) : Colon(), N)
        tail = conj.(X[src...])
        # Reflect the other transformed dimensions: index 1 stays, 2:n reverses.
        # Indexing with a negative-step range keeps this on the GPU (Base's
        # `reverse(A; dims)` falls back to scalar indexing for oneArray).
        for i in p.region
            (i == r || size(tail, i) == 1) && continue
            n = size(tail, i)
            head_slice = ntuple(j -> j == i ? (1:1) : Colon(), N)
            rest_slice = ntuple(j -> j == i ? (n:-1:2) : Colon(), N)
            tail = cat(tail[head_slice...], tail[rest_slice...]; dims = i)
        end
        back = ntuple(i -> i == r ? ((h + 1):d) : Colon(), N)
        X_full[back...] = tail
    end

    # Perform complex inverse FFT
    Y_complex = p.complex_plan * X_full

    # Extract real part (this is where the real output comes from)
    return real.(Y_complex)
end

# Inverse plan for complex-based real FFT plans
function plan_inv(p::ComplexBasedRealFFTPlan{T,N,R}) where {T,N,R}
    # For real FFT inverse, we need plan_brfft functionality
    # The first dimension in the region should be the one that was reduced
    first_dim = minimum(p.region)
    d = p.sz[first_dim]  # Original size of the reduced dimension

    # Create inverse plan using our new multi-dimensional brfft
    brfft_plan = _plan_brfft_nd(oneAPI.oneArray{Complex{T}}(undef, p.osz), d, p.region)
    ScaledPlan(brfft_plan, 1/normalization_factor(p.sz, p.region))
end

# Inverse plan for complex-based real inverse FFT plans
function plan_inv(p::ComplexBasedRealIFFTPlan{T,N,R}) where {T,N,R}
    # Create forward plan
    forward_plan = _plan_rfft_nd(oneAPI.oneArray{real(T)}(undef, p.osz), p.region)
    ScaledPlan(forward_plan, 1/normalization_factor(p.osz, p.region))
end



# Convenience no-region methods use all dimensions in order
plan_fft(X::oneAPI.oneArray) = plan_fft(X, ntuple(identity, ndims(X)))
plan_bfft(X::oneAPI.oneArray) = plan_bfft(X, ntuple(identity, ndims(X)))
plan_fft!(X::oneAPI.oneArray) = plan_fft!(X, ntuple(identity, ndims(X)))
plan_bfft!(X::oneAPI.oneArray) = plan_bfft!(X, ntuple(identity, ndims(X)))
plan_rfft(X::oneAPI.oneArray) = plan_rfft(X, ntuple(identity, ndims(X)))  # default all dims like Base.rfft
plan_brfft(X::oneAPI.oneArray, d::Integer) = plan_brfft(X, d, ntuple(identity, ndims(X)))

# Alias names to mirror AMDGPU / AbstractFFTs style
const plan_ifft = plan_bfft
const plan_ifft! = plan_bfft!
# plan_irfft should be normalized, unlike plan_brfft
plan_irfft(X::oneAPI.oneArray{T,N}, d::Integer, region) where {T,N} = begin
    p = plan_brfft(X, d, region)
    ScaledPlan(p, 1/normalization_factor(p.sz, p.region))
end
plan_irfft(X::oneAPI.oneArray{T, N}, d::Integer) where {T, N} = plan_irfft(X, d, ntuple(identity, N))

# Inversion
Base.inv(p::MKLFFTPlan) = plan_inv(p)

# High-level wrappers operating like CPU FFTW versions.
function fft(X::oneAPI.oneArray{T}) where {T<:Union{ComplexF32,ComplexF64}}
    (plan_fft(X) * X)
end
function ifft(X::oneAPI.oneArray{T}) where {T<:Union{ComplexF32,ComplexF64}}
    p = plan_bfft(X)
    # Apply normalization for ifft (unlike bfft which is unnormalized)
    scaling = one(T) / normalization_factor(size(X), ntuple(identity, ndims(X)))
    scaling * (p * X)
end
function fft!(X::oneAPI.oneArray{T}) where {T<:Union{ComplexF32,ComplexF64}}
    (plan_fft!(X) * X; X)
end
function ifft!(X::oneAPI.oneArray{T}) where {T<:Union{ComplexF32,ComplexF64}}
    p = plan_bfft!(X)
    # Apply normalization for ifft! (unlike bfft! which is unnormalized)
    scaling = one(T) / normalization_factor(size(X), ntuple(identity, ndims(X)))
    p * X
    X .*= scaling
    X
end
function rfft(X::oneAPI.oneArray{T}) where {T<:Union{Float32,Float64}}
    (plan_rfft(X) * X)
end
function irfft(X::oneAPI.oneArray{T}, d::Integer) where {T<:Union{ComplexF32,ComplexF64}}
    # Use the normalized plan_irfft instead of unnormalized plan_brfft
    (plan_irfft(X, d) * X)
end

# Execution helpers
_rawptr(a::oneAPI.oneArray{T}) where T = reinterpret(Ptr{Cvoid}, pointer(a))

# NOTE: plans capture their SYCL queue at construction and thus bypass `sycl_queue` —
# the usual Julia → MKL ordering boundary — at execution time, so every _exec! method
# must run `_boundary!` itself before handing work to oneMKL. A plan used by another task
# than the one that created it submits to another queue than this task's, so that also
# waits for this task's oneMKL work, whose calls return without waiting for it, as does
# oneMKL work this task submitted to another device (see `sycl_queue`).
function _boundary!(p)
    s = oneAPI.global_stream(oneAPI.context(), oneAPI.device())
    local_queue = (Base.@atomic s.sycl) === p.handle.queue
    (local_queue && (Base.@atomic s.mkl_foreign) === nothing) || oneAPI.mkl_wait!(s)
    oneAPI.mkl_boundary!(s)
end

function _exec!(p::cMKLFFTPlan{T, K, true}, X::oneAPI.oneArray{T}) where {T, K}
    _boundary!(p)
    compute = K == MKLFFT_FORWARD ? onemklDftComputeForward : onemklDftComputeBackward
    for t in 0:(p.nloop - 1)
        off = t * p.loopstride * sizeof(T)
        st = compute(p.handle, _rawptr(X) + off); st == 0 || error("FFT failed ($st)")
    end
    return X
end
function _exec!(p::cMKLFFTPlan{T,K,false}, X::oneAPI.oneArray{T}, Y::oneAPI.oneArray{T}) where {T,K}
    _boundary!(p)
    compute = K == MKLFFT_FORWARD ? onemklDftComputeForwardOutOfPlace : onemklDftComputeBackwardOutOfPlace
    for t in 0:(p.nloop - 1)
        off = t * p.loopstride * sizeof(T)
        st = compute(p.handle, _rawptr(X) + off, _rawptr(Y) + off); st == 0 || error("FFT failed ($st)")
    end
    return Y
end

# Real forward
function _exec!(p::rMKLFFTPlan{T,MKLFFT_FORWARD,false}, X::oneAPI.oneArray{T}, Y::oneAPI.oneArray{Complex{T}}) where T
    _boundary!(p)
    st = onemklDftComputeForwardOutOfPlace(p.handle, _rawptr(X), _rawptr(Y)); st==0 || error("rfft failed ($st)"); Y
end
# Real inverse (complex -> real)
function _exec!(p::rMKLFFTPlan{T,MKLFFT_INVERSE,false}, X::oneAPI.oneArray{T}, Y::oneAPI.oneArray{R}) where {R,T<:Complex{R}}
    _boundary!(p)
    st = onemklDftComputeBackwardOutOfPlace(p.handle, _rawptr(X), _rawptr(Y)); st==0 || error("brfft failed ($st)"); Y
end

# Public API similar to AMDGPU
function Base.:*(p::cMKLFFTPlan{T,K,true}, X::oneAPI.oneArray{T}) where {T,K}
    _exec!(p,X)
end
function Base.:*(p::cMKLFFTPlan{T,K,false}, X::oneAPI.oneArray{T}) where {T,K}
    Y = oneAPI.oneArray{T}(undef, p.osz); _exec!(p,X,Y)
end
function LinearAlgebra.mul!(Y::oneAPI.oneArray{T}, p::cMKLFFTPlan{T,K,false}, X::oneAPI.oneArray{T}) where {T,K}
    _exec!(p,X,Y)
end

# Real forward
function Base.:*(p::rMKLFFTPlan{T,MKLFFT_FORWARD,false}, X::oneAPI.oneArray{T}) where {T<:Union{Float32,Float64}}
    Y = oneAPI.oneArray{Complex{T}}(undef, p.osz); _exec!(p,X,Y)
end
function LinearAlgebra.mul!(Y::oneAPI.oneArray{Complex{T}}, p::rMKLFFTPlan{T,MKLFFT_FORWARD,false}, X::oneAPI.oneArray{T}) where {T<:Union{Float32,Float64}}
    _exec!(p,X,Y)
end
# Real inverse
function Base.:*(p::rMKLFFTPlan{T,MKLFFT_INVERSE,false}, X::oneAPI.oneArray{T}) where {R,T<:Complex{R}}
    Y = oneAPI.oneArray{R}(undef, p.osz); _exec!(p,X,Y)
end
function LinearAlgebra.mul!(Y::oneAPI.oneArray{R}, p::rMKLFFTPlan{T,MKLFFT_INVERSE,false}, X::oneAPI.oneArray{T}) where {R,T<:Complex{R}}
    _exec!(p,X,Y)
end

# Support for applying complex plans to real arrays (convert real to complex first)
function Base.:*(p::cMKLFFTPlan{T,K,false}, X::oneAPI.oneArray{R}) where {T,K,R<:Union{Float32,Float64}}
    # Only allow if T is the complex version of R
    if T != Complex{R}
        error("Type mismatch: plan expects $(T) but got $(R)")
    end
    # Convert real input to complex
    X_complex = complex.(X)
    p * X_complex
end

function LinearAlgebra.mul!(Y::oneAPI.oneArray{T}, p::cMKLFFTPlan{T,K,false}, X::oneAPI.oneArray{R}) where {T,K,R<:Union{Float32,Float64}}
    # Only allow if T is the complex version of R
    if T != Complex{R}
        error("Type mismatch: plan expects $(T) but got $(R)")
    end
    # Convert real input to complex
    X_complex = complex.(X)
    _exec!(p, X_complex, Y)
end

end # module FFT
