export oneArray, oneVector, oneMatrix, oneVecOrMat,
       is_device, is_shared, is_host


## array type

function hasfieldcount(@nospecialize(dt))
    try
        fieldcount(dt)
    catch
        return false
    end
    return true
end

# evaluated at compile time: trimmed programs can't resolve the recursion over field types
@generated contains_eltype(::Type{T}, ::Type{X}) where {T, X} = _contains_eltype(T, X)
function _contains_eltype(T, X)
    if T === X
      return true
    elseif T isa Union
        for U in Base.uniontypes(T)
            _contains_eltype(U, X) && return true
        end
    elseif hasfieldcount(T)
        for U in fieldtypes(T)
            _contains_eltype(U, X) && return true
        end
    end
    return false
end

function _device_supports_bfloat16(dev=device())
    # check the driver extension first
    if haskey(
            oneL0.extension_properties(dev.driver),
            oneL0.ZE_BFLOAT16_CONVERSIONS_EXT_NAME
        )
        return true
    end
    # some drivers (e.g. older versions on PVC/Max) don't advertise the extension,
    # but the hardware supports BFloat16 natively. fall back to checking device ID.
    dev_id = oneL0.properties(dev).deviceId
    # Intel Data Center GPU Max (Ponte Vecchio): device IDs 0x0BD0-0x0BDB
    if 0x0BD0 <= dev_id <= 0x0BDB
        return true
    end
    return false
end

# `check_eltype` runs for every array, and querying the device allocates, so cache what it
# needs. Device handles are process-local, so `__init__` empties this.
const EltypeSupport = @NamedTuple{float16::Bool, float64::Bool, bfloat16::Bool}
const eltype_support_cache = Dict{ZeDevice, EltypeSupport}()
const eltype_support_lock = ReentrantLock()

function eltype_support(dev::ZeDevice=device())
  Base.@lock eltype_support_lock begin
    get!(eltype_support_cache, dev) do
      flags = oneL0.module_properties(dev).flags
      (; float16 = flags & oneL0.ZE_DEVICE_MODULE_FLAG_FP16 != 0,
         float64 = flags & oneL0.ZE_DEVICE_MODULE_FLAG_FP64 != 0,
         bfloat16 = _device_supports_bfloat16(dev))
    end
  end
end

function check_eltype(::Type{T}) where {T}
  Base.allocatedinline(T) || error("oneArray only supports element types that are stored inline")
  support = eltype_support()
  if !support.float16
    contains_eltype(T, Float16) && error("Float16 is not supported on this device")
  end
  if !support.float64
    contains_eltype(T, Float64) && error("Float64 is not supported on this device")
  end
  @static if isdefined(Core, :BFloat16)
    if !support.bfloat16
      contains_eltype(T, Core.BFloat16) && error("BFloat16 is not supported on this device")
    end
  end
  return
end

"""
    oneArray{T,N,B} <: AbstractGPUArray{T,N}

N-dimensional dense array type for Intel GPU programming using oneAPI and Level Zero.

# Type Parameters
- `T`: Element type (must be stored inline)
- `N`: Number of dimensions
- `B`: Buffer type, one of:
  - `oneL0.DeviceBuffer`: GPU device memory (default, not CPU-accessible)
  - `oneL0.SharedBuffer`: Unified shared memory (CPU and GPU accessible)
  - `oneL0.HostBuffer`: Pinned host memory (CPU-accessible, GPU-visible)

# Memory Types

- **Device memory** (default): Fastest GPU access, not directly accessible from CPU
- **Shared memory**: Accessible from both CPU and GPU, with unified virtual addressing
- **Host memory**: CPU memory that's visible to the GPU, useful for staging

Use [`is_device`](@ref), [`is_shared`](@ref), [`is_host`](@ref) to query memory type.

# Examples
```julia
# Create arrays with different memory types
A = oneArray{Float32,2}(undef, 10, 10)                    # Device memory (default)
B = oneArray{Float32,2,oneL0.SharedBuffer}(undef, 10, 10) # Shared memory
C = oneArray{Float32,2,oneL0.HostBuffer}(undef, 10, 10)   # Host memory

# From existing array
D = oneArray(rand(Float32, 10, 10))  # Creates device memory array

# Using do-block for automatic cleanup
result = oneArray{Float32}(100) do arr
    # Use arr...
    Array(arr)  # Copy result back before cleanup
end
```

See also: [`oneVector`](@ref), [`oneMatrix`](@ref), [`is_device`](@ref), [`is_shared`](@ref)
"""
mutable struct oneArray{T,N,B} <: AbstractGPUArray{T,N}
  data::DataRef{Managed{B}}

  # size of the data in the buffer, in bytes. arrays of isbits unions keep one selector byte
  # per element past the data; for those, this is where the array's first selector byte
  # is (see `typetagdata`).
  maxsize::Int
  offset::Int   # offset of the data in the buffer, in bytes
  dims::Dims{N}

  function oneArray{T,N,B}(::UndefInitializer, dims::Dims{N}) where {T,N,B}
    check_eltype(T)
    maxsize = prod(dims) * aligned_sizeof(T)
    bufsize = Base.isbitsunion(T) ? maxsize + prod(dims) : maxsize

    ctx = context()
    dev = device()
    alignment = element_alignment(T)
    data = GPUArrays.cached_alloc((oneArray, B, ctx, dev, bufsize, alignment)) do
        DataRef(release, alloc_managed(B, ctx, dev, bufsize, alignment))
    end
    obj = new{T,N,B}(data, maxsize, 0, dims)
    finalizer(unsafe_free!, obj)
  end

  function oneArray{T,N}(data::DataRef{Managed{B}}, dims::Dims{N};
                         maxsize::Int=prod(dims) * aligned_sizeof(T),
                         offset::Int=0) where {T,N,B}
    check_eltype(T)
    if sizeof(T) == 0
      offset == 0 || error("Singleton arrays cannot have a nonzero offset")
      # (a union of singletons still needs `maxsize` to find its selector bytes)
      Base.isbitsunion(T) || maxsize == 0 || error("Singleton arrays cannot have a size")
    end
    obj = new{T,N,B}(copy(data), maxsize, offset, dims)
    finalizer(unsafe_free!, obj)
  end
end

GPUArrays.storage(a::oneArray) = a.data

# the alignment of the elements of an array of `T`
element_alignment(::Type{T}) where {T} =
  Base.isbitsunion(T) ? Base.uniontype_layout(T)[3] : Base.datatype_alignment(T)


## alias detection

# GPUArrays implements `Base.dataids` and `Base.mightalias` from where an array lives
GPUArrays.memory_location(A::oneArray) = (UInt(convert(ZePtr{Cvoid}, A.data[].mem)), A.offset)

Base.unaliascopy(A::oneArray) = copy(A)


## convenience constructors

const oneVector{T} = oneArray{T,1}
const oneMatrix{T} = oneArray{T,2}
const oneVecOrMat{T} = Union{oneVector{T},oneMatrix{T}}

# default to non-unified memory
oneArray{T,N}(::UndefInitializer, dims::Dims{N}) where {T,N} =
  oneArray{T,N,oneL0.DeviceBuffer}(undef, dims)

# buffer, type and dimensionality specified
oneArray{T,N,B}(::UndefInitializer, dims::NTuple{N,Integer}) where {T,N,B} =
  oneArray{T,N,B}(undef, convert(Tuple{Vararg{Int}}, dims))
oneArray{T,N,B}(::UndefInitializer, dims::Vararg{Integer,N}) where {T,N,B} =
  oneArray{T,N,B}(undef, convert(Tuple{Vararg{Int}}, dims))

# type and dimensionality specified
oneArray{T,N}(::UndefInitializer, dims::NTuple{N,Integer}) where {T,N} =
  oneArray{T,N}(undef, convert(Tuple{Vararg{Int}}, dims))
oneArray{T,N}(::UndefInitializer, dims::Vararg{Integer,N}) where {T,N} =
  oneArray{T,N}(undef, convert(Tuple{Vararg{Int}}, dims))

# only type specified
oneArray{T}(::UndefInitializer, dims::NTuple{N,Integer}) where {T,N} =
  oneArray{T,N}(undef, convert(Tuple{Vararg{Int}}, dims))
oneArray{T}(::UndefInitializer, dims::Vararg{Integer,N}) where {T,N} =
  oneArray{T,N}(undef, convert(Tuple{Vararg{Int}}, dims))

# empty vector constructor
oneArray{T,1,B}() where {T,B} = oneArray{T,1,B}(undef, 0)
oneArray{T,1}() where {T} = oneArray{T,1}(undef, 0)

# do-block constructors
for (ctor, tvars) in (:oneArray => (),
                      :(oneArray{T}) => (:T,),
                      :(oneArray{T,N}) => (:T, :N),
                      :(oneArray{T,N,B}) => (:T, :N, :B))
  @eval begin
    function $ctor(f::Function, args...) where {$(tvars...)}
      xs = $ctor(args...)
      try
        f(xs)
      finally
        unsafe_free!(xs)
      end
    end
  end
end

Base.similar(a::oneArray{T,N,B}) where {T,N,B} =
  oneArray{T,N,B}(undef, size(a))
Base.similar(a::oneArray{T,<:Any,B}, dims::Base.Dims{N}) where {T,N,B} =
  oneArray{T,N,B}(undef, dims)
Base.similar(a::oneArray{<:Any,<:Any,B}, ::Type{T}, dims::Base.Dims{N}) where {T,N,B} =
  oneArray{T,N,B}(undef, dims)

function Base.copy(a::oneArray{T,N}) where {T,N}
  b = similar(a)
  @inbounds copyto!(b, a)
end


## array interface

Base.elsize(::Type{<:oneArray{T}}) where {T} = aligned_sizeof(T)

Base.size(x::oneArray) = x.dims
Base.sizeof(x::oneArray) = Base.elsize(x) * length(x)

function context(A::oneArray)
  return oneL0.context(A.data[].mem)
end

function device(A::oneArray)
  return oneL0.device(A.data[].mem)
end

buftype(x::oneArray) = buftype(typeof(x))
buftype(::Type{<:oneArray{<:Any,<:Any,B}}) where {B} = @isdefined(B) ? B : Any

"""
    is_device(a::oneArray) -> Bool

Check if the array is stored in device memory (not directly CPU-accessible).

Device memory provides the fastest GPU access but cannot be directly accessed from the CPU.

See also: [`is_shared`](@ref), [`is_host`](@ref)
"""
is_device(a::oneArray) = isa(a.data[].mem, oneL0.DeviceBuffer)

"""
    is_shared(a::oneArray) -> Bool

Check if the array is stored in shared (unified) memory.

Shared memory is accessible from both CPU and GPU with unified virtual addressing.

See also: [`is_device`](@ref), [`is_host`](@ref)
"""
is_shared(a::oneArray) = isa(a.data[].mem, oneL0.SharedBuffer)

"""
    is_host(a::oneArray) -> Bool

Check if the array is stored in pinned host memory.

Host memory resides on the CPU but is visible to the GPU, useful for staging data.

See also: [`is_device`](@ref), [`is_shared`](@ref)
"""
is_host(a::oneArray) = isa(a.data[].mem, oneL0.HostBuffer)

## derived types

export oneDenseArray, oneDenseVector, oneDenseMatrix, oneDenseVecOrMat,
       oneStridedArray, oneStridedVector, oneStridedMatrix, oneStridedVecOrMat,
       oneWrappedArray, oneWrappedVector, oneWrappedMatrix, oneWrappedVecOrMat

# dense arrays: stored contiguously in memory
#
# all common dense wrappers are currently represented as oneArray objects.
# this simplifies common use cases, and greatly improves load time.
const oneDenseArray{T,N} = oneArray{T,N}
const oneDenseVector{T} = oneDenseArray{T,1}
const oneDenseMatrix{T} = oneDenseArray{T,2}
const oneDenseVecOrMat{T} = Union{oneDenseVector{T}, oneDenseMatrix{T}}
# XXX: these dummy aliases (oneDenseArray=oneArray) break alias printing, as
#      `Base.print_without_params` only handles the case of a single alias.

# strided arrays
const oneStridedSubArray{T,N,I<:Tuple{Vararg{Union{Base.RangeIndex, Base.ReshapedUnitRange,
                                             Base.AbstractCartesianIndex}}}} =
  SubArray{T,N,<:oneArray,I}
const oneStridedArray{T,N} = Union{oneArray{T,N}, oneStridedSubArray{T,N}}
const oneStridedVector{T} = oneStridedArray{T,1}
const oneStridedMatrix{T} = oneStridedArray{T,2}
const oneStridedVecOrMat{T} = Union{oneStridedVector{T}, oneStridedMatrix{T}}

@inline function Base.pointer(x::oneStridedArray{T}, i::Integer=1; type=oneL0.DeviceBuffer) where T
    PT = if type == oneL0.DeviceBuffer
      ZePtr{T}
    elseif type == oneL0.HostBuffer
      Ptr{T}
    else
      error("unknown memory type")
    end
    Base.unsafe_convert(PT, x) + Base._memory_offset(x, i)
end

# anything that's (secretly) backed by a oneArray
const oneWrappedArray{T,N} = Union{oneArray{T,N}, WrappedArray{T,N,oneArray,oneArray{T,N}}}
const oneWrappedVector{T} = oneWrappedArray{T,1}
const oneWrappedMatrix{T} = oneWrappedArray{T,2}
const oneWrappedVecOrMat{T} = Union{oneWrappedVector{T}, oneWrappedMatrix{T}}


## interop with other arrays

@inline function oneArray{T,N,B}(xs::AbstractArray{<:Any,N}) where {T,N,B}
  A = oneArray{T,N,B}(undef, size(xs))
  copyto!(A, convert(Array{T}, xs))
  return A
end

@inline oneArray{T,N}(xs::AbstractArray{<:Any,N}) where {T,N} =
  oneArray{T,N,oneL0.DeviceBuffer}(xs)

@inline oneArray{T,N}(xs::oneArray{<:Any,N,B}) where {T,N,B} =
  oneArray{T,N,B}(xs)

# underspecified constructors
oneArray{T}(xs::AbstractArray{S,N}) where {T,N,S} = oneArray{T,N}(xs)
(::Type{oneArray{T,N} where T})(x::AbstractArray{S,N}) where {S,N} = oneArray{S,N}(x)
oneArray(A::AbstractArray{T,N}) where {T,N} = oneArray{T,N}(A)

# idempotency
oneArray{T,N,B}(xs::oneArray{T,N,B}) where {T,N,B} = xs
oneArray{T,N}(xs::oneArray{T,N,B}) where {T,N,B} = xs

# Level Zero references
oneL0.ZeRef(x::Any) = oneL0.ZeRefArray(oneArray([x]))
oneL0.ZeRef{T}(x) where {T} = oneL0.ZeRefArray{T}(oneArray(T[x]))
oneL0.ZeRef{T}() where {T} = oneL0.ZeRefArray(oneArray{T}(undef, 1))


## conversions

Base.convert(::Type{T}, x::T) where T <: oneArray = x


## interop with libraries

# host pointers wait for outstanding work on the memory, so that the host sees its results
# and doesn't race with it
function Base.unsafe_convert(::Type{Ptr{T}}, x::oneArray{T}) where {T}
  if is_device(x)
    throw(ArgumentError("cannot take the CPU address of a $(typeof(x))"))
  end
  managed = x.data[]
  maybe_synchronize(managed)
  convert(Ptr{T}, managed.mem) + x.offset
end

# device pointers record the task's stream as the memory's user, assuming the pointer is
# used by work submitted there. operations that know their submission target take
# ownership themselves, and use `device_pointer` instead.
function Base.unsafe_convert(::Type{ZePtr{T}}, x::oneArray{T}) where {T}
  managed = x.data[]
  @lock managed.lock take_ownership!(managed, global_stream(context(x), device()))
  device_pointer(x)
end

device_pointer(x::oneArray{T}, i::Integer=1) where {T} =
  convert(ZePtr{T}, x.data[].mem) + x.offset + (i-1) * Base.elsize(x)


## indexing

# Host-accessible arrays can be indexed from CPU, bypassing GPUArrays restrictions.
# Taking the host pointer waits for outstanding work on the memory.
function Base.getindex(x::oneArray{T, <:Any, <:Union{oneL0.HostBuffer, oneL0.SharedBuffer}}, I::Int) where {T}
    @boundscheck checkbounds(x, I)
    if Base.isbitsunion(T)
        # a union can't be loaded from a pointer; copy the element and its selector byte
        y = Array{T}(undef, 1)
        copyto!(y, 1, x, I, 1)
        return y[1]
    end
    return unsafe_load(pointer(x, I; type = oneL0.HostBuffer))
end

function Base.setindex!(x::oneArray{T, <:Any, <:Union{oneL0.HostBuffer, oneL0.SharedBuffer}}, v, I::Int) where {T}
    @boundscheck checkbounds(x, I)
    if Base.isbitsunion(T)
        copyto!(x, I, T[v], 1, 1)
        return x
    end
    return unsafe_store!(pointer(x, I; type = oneL0.HostBuffer), v)
end


## interop with GPU arrays

function Base.unsafe_convert(::Type{oneDeviceArray{T,N,AS.CrossWorkgroup}}, a::oneArray{T,N}) where {T,N}
  ptr = pointer(a)
  check_alignment(a, ptr)
  oneDeviceArray{T,N,AS.CrossWorkgroup}(size(a), reinterpret(LLVMPtr{T,AS.CrossWorkgroup}, ptr),
                                a.maxsize - a.offset)
end

# a `oneArray` can point at memory that is not aligned for its element type, e.g., after
# `reinterpret` of a view. that is fine for copies, but element accesses in kernels assume
# the alignment of the element type (see `alignment`).
function check_alignment(a::oneArray{T}, ptr) where {T}
  align = alignment(T)
  if UInt(ptr) % align != 0 && !isempty(a)
    alignment_error(T, ptr, align)
  end
end
@noinline alignment_error(T, ptr, align) =
  throw(ArgumentError("cannot use a $T array at $ptr in a kernel, which requires $align-byte alignment. Such arrays result from `reinterpret`ing a view that doesn't start at a multiple of the alignment; use `copy` to get an aligned array."))


## memory copying

# arrays of isbits unions keep one selector byte per element past the data, like `Array`
# does: the zero-based index of the element's type in `Base.uniontypes(T)`.

@static if VERSION >= v"1.11.0-DEV.753"
function typetagdata(a::Array, i=1)
  # for memory of isbits unions, the reference holds the offset of the data in elements
  ptr_or_offset = Int(a.ref.ptr_or_offset)
  @ccall(jl_genericmemory_typetagdata(a.ref.mem::Any)::Ptr{UInt8}) + ptr_or_offset + i - 1
end
else
typetagdata(a::Array, i=1) = ccall(:jl_array_typetagdata, Ptr{UInt8}, (Any,), a) + i - 1
end

# the selector byte of element `i`. the host pointer of a host-accessible array doesn't wait
# for outstanding work, unlike `pointer`.
function typetagdata(a::oneArray, i=1; type=oneL0.DeviceBuffer)
  PT = if type == oneL0.DeviceBuffer
    ZePtr{UInt8}
  elseif type == oneL0.HostBuffer
    Ptr{UInt8}
  else
    error("unknown memory type")
  end
  return convert(PT, a.data[].mem) + a.maxsize + i - 1
end

function Base.copyto!(dest::oneArray{T}, doffs::Integer, src::Array{T}, soffs::Integer,
                      n::Integer) where T
  n==0 && return dest
  @boundscheck checkbounds(dest, doffs)
  @boundscheck checkbounds(dest, doffs+n-1)
  @boundscheck checkbounds(src, soffs)
  @boundscheck checkbounds(src, soffs+n-1)
  unsafe_copyto!(context(dest), device(), dest, doffs, src, soffs, n)
  return dest
end

Base.copyto!(dest::oneDenseArray{T}, src::Array{T}) where {T} =
    copyto!(dest, 1, src, 1, length(src))

function Base.copyto!(dest::Array{T}, doffs::Integer, src::oneDenseArray{T}, soffs::Integer,
                      n::Integer) where T
  n==0 && return dest
  @boundscheck checkbounds(dest, doffs)
  @boundscheck checkbounds(dest, doffs+n-1)
  @boundscheck checkbounds(src, soffs)
  @boundscheck checkbounds(src, soffs+n-1)
  unsafe_copyto!(context(src), device(), dest, doffs, src, soffs, n)
  return dest
end

Base.copyto!(dest::Array{T}, src::oneDenseArray{T}) where {T} =
    copyto!(dest, 1, src, 1, length(src))

function Base.copyto!(dest::oneDenseArray{T}, doffs::Integer, src::oneDenseArray{T}, soffs::Integer,
                      n::Integer) where T
  n==0 && return dest
  @boundscheck checkbounds(dest, doffs)
  @boundscheck checkbounds(dest, doffs+n-1)
  @boundscheck checkbounds(src, soffs)
  @boundscheck checkbounds(src, soffs+n-1)
  @assert context(dest) == context(src)
  unsafe_copyto!(context(dest), device(), dest, doffs, src, soffs, n)
  return dest
end

Base.copyto!(dest::oneDenseArray{T}, src::oneDenseArray{T}) where {T} =
    copyto!(dest, 1, src, 1, length(src))

function Base.unsafe_copyto!(ctx::ZeContext, dev::ZeDevice,
                             dest::oneDenseArray{T}, doffs, src::Array{T}, soffs, n) where T
  stream = global_stream(ctx, dev)
  bytes = n * aligned_sizeof(T)
  GC.@preserve src dest begin
    # the copy reads the source when it executes, by which time the source may have
    # changed or been freed. small uploads copy it first if the device stages them and
    # there's room, others wait for the copy. (unions aren't staged, as their selector
    # bytes would need a staged copy of their own.)
    staged = 0 < bytes <= MAX_STAGED && !Base.isbitsunion(T) && stages_uploads(dev) &&
             (@with_ownership stream AnyManaged[dest.data[]] begin
      execute!(stream) do list
        stage_upload!(list, ctx, dev, device_pointer(dest, doffs), pointer(src, soffs), bytes)
      end
    end)::Bool
    if !staged
      @with_ownership stream AnyManaged[dest.data[]] begin
        unsafe_copyto!(ctx, dev, device_pointer(dest, doffs), pointer(src, soffs), n)
        if Base.isbitsunion(T)
          unsafe_copyto!(ctx, dev, typetagdata(dest, doffs), typetagdata(src, soffs), n)
        end
      end
      synchronize(stream)
    end
  end

  return dest
end

function Base.unsafe_copyto!(ctx::ZeContext, dev::ZeDevice,
                             dest::Array{T}, doffs, src::oneDenseArray{T}, soffs, n) where T
  stream = global_stream(ctx, dev)
  GC.@preserve src dest begin
    @with_ownership stream AnyManaged[src.data[]] begin
      unsafe_copyto!(ctx, dev, pointer(dest, doffs), device_pointer(src, soffs), n)
      if Base.isbitsunion(T)
        unsafe_copyto!(ctx, dev, typetagdata(dest, doffs), typetagdata(src, soffs), n)
      end
    end
  end

  # copies to the host are synchronizing
  synchronize(stream)

  return dest
end

function Base.unsafe_copyto!(ctx::ZeContext, dev::ZeDevice,
                             dest::oneDenseArray{T}, doffs, src::oneDenseArray{T}, soffs, n) where T
  GC.@preserve src dest begin
    @with_ownership global_stream(ctx, dev) AnyManaged[dest.data[], src.data[]] begin
      unsafe_copyto!(ctx, dev, device_pointer(dest, doffs), device_pointer(src, soffs), n)
      if Base.isbitsunion(T)
        unsafe_copyto!(ctx, dev, typetagdata(dest, doffs), typetagdata(src, soffs), n)
      end
    end
  end
  return dest
end

# between Array and host-accessible oneArray

function Base.unsafe_copyto!(ctx::ZeContext, dev::ZeDevice,
                             dest::oneDenseArray{T,<:Any,<:Union{oneL0.SharedBuffer,oneL0.HostBuffer}}, doffs, src::Array{T}, soffs, n) where T
  # the host pointer waits for outstanding work; hold the lock so that no new work is
  # submitted while copying
  GC.@preserve src dest @with_managed_locks AnyManaged[dest.data[]] begin
    unsafe_copyto!(pointer(dest, doffs; type=oneL0.HostBuffer), pointer(src, soffs), n)
    if Base.isbitsunion(T)
      unsafe_copyto!(typetagdata(dest, doffs; type=oneL0.HostBuffer), typetagdata(src, soffs), n)
    end
  end

  return dest
end

function Base.unsafe_copyto!(ctx::ZeContext, dev::ZeDevice,
                             dest::Array{T}, doffs, src::oneDenseArray{T,<:Any,<:Union{oneL0.SharedBuffer,oneL0.HostBuffer}}, soffs, n) where T
  # the host pointer waits for outstanding work; hold the lock so that no new work is
  # submitted while copying
  GC.@preserve src dest @with_managed_locks AnyManaged[src.data[]] begin
    unsafe_copyto!(pointer(dest, doffs), pointer(src, soffs; type=oneL0.HostBuffer), n)
    if Base.isbitsunion(T)
      unsafe_copyto!(typetagdata(dest, doffs), typetagdata(src, soffs; type=oneL0.HostBuffer), n)
    end
  end

  return dest
end


## gpu array adaptor

# We don't convert isbits types in `adapt`, since they are already
# considered GPU-compatible.

# Type parameters that are specified are preserved, the others are taken from the source
# array (or the default buffer type). Any subset can be given, e.g. `oneArray{<:Any,<:Any,B}`.
adapt_eltype(::Type{<:oneArray{T}}, xs) where {T} = T
adapt_eltype(::Type{<:oneArray}, xs) = eltype(xs)
adapt_ndims(::Type{<:oneArray{<:Any,N}}, xs) where {N} = N
adapt_ndims(::Type{<:oneArray}, xs) = ndims(xs)
adapt_buftype(::Type{<:oneArray{<:Any,<:Any,B}}, xs) where {B} = B
adapt_buftype(::Type{<:oneArray}, xs) =
  xs isa oneArray ? buftype(xs) : oneL0.DeviceBuffer

function Adapt.adapt_storage(::Type{A}, xs::AT) where {A<:oneArray,AT<:AbstractArray}
  isbitstype(AT) && return xs
  B = oneArray{adapt_eltype(A, xs),adapt_ndims(A, xs),adapt_buftype(A, xs)}
  # parameters taken from the source may violate bounds in `A`, e.g. `oneArray{<:Real}`
  B <: A || throw(ArgumentError("cannot adapt a $AT to $A"))
  return convert(B, xs)
end


## utilities

zeros(T::Type, dims...) = fill!(oneArray{T}(undef, dims...), zero(T))
ones(T::Type, dims...) = fill!(oneArray{T}(undef, dims...), one(T))
zeros(dims...) = zeros(Float64, dims...)
ones(dims...) = ones(Float64, dims...)
fill(v, dims...) = fill!(oneArray{typeof(v)}(undef, dims...), v)
fill(v, dims::Dims) = fill!(oneArray{typeof(v)}(undef, dims...), v)

# NOTE: `Base.fill!` is deliberately not specialized here. GPUArrays' generic definition
# lowers to a single fill kernel, whereas the Level Zero memory-fill command requires the
# pattern to live in USM memory: a host allocation, a residency call and a free around
# every call, plus a full queue synchronize to keep the pattern alive until the
# asynchronous fill has read it.


## derived arrays

function GPUArrays.derive(::Type{T}, a::oneArray, dims::Dims{N}, offset::Int) where {T,N}
  if sizeof(T) == 0
    Base.elsize(a) == 0 || error("Cannot derive a singleton array from non-singleton inputs")
  end
  # the selector bytes are indexed by element, so advance them here: the byte offset can't
  # tell how many elements of zero size (like unions of singletons) were skipped. arrays of
  # unions only derive arrays of the same element type, as `reinterpret` rejects them.
  maxsize = Base.isbitsunion(T) ? a.maxsize + offset : a.maxsize
  offset = a.offset + offset * aligned_sizeof(T)
  # The derived array constructor copies `a.data`, but merely loading that field does not
  # keep `a` alive. Without this preserve, `a` may be finalized between the field load and
  # the DataRef copy, causing its finalizer to mark the reference as freed.
  GC.@preserve a oneArray{T,N}(a.data, dims; maxsize, offset)
end


## views

device(a::SubArray) = device(parent(a))
context(a::SubArray) = context(parent(a))

# pointer conversions
function Base.unsafe_convert(::Type{ZePtr{T}}, V::SubArray{T,N,P,<:Tuple{Vararg{Base.RangeIndex}}}) where {T,N,P}
    return Base.unsafe_convert(ZePtr{T}, parent(V)) +
           Base._memory_offset(V.parent, map(first, V.indices)...)
end
function Base.unsafe_convert(::Type{ZePtr{T}}, V::SubArray{T,N,P,<:Tuple{Vararg{Union{Base.RangeIndex,Base.ReshapedUnitRange}}}}) where {T,N,P}
   return Base.unsafe_convert(ZePtr{T}, parent(V)) +
          (Base.first_index(V)-1)*aligned_sizeof(T)
end


## PermutedDimsArray

device(a::Base.PermutedDimsArray) = device(parent(a))
context(a::Base.PermutedDimsArray) = context(parent(a))

Base.unsafe_convert(::Type{ZePtr{T}}, A::PermutedDimsArray) where {T} =
    Base.unsafe_convert(ZePtr{T}, parent(A))


## unsafe_wrap

"""
    unsafe_wrap(Array, arr::oneArray{_,_,<:Union{oneL0.SharedBuffer,oneL0.HostBuffer}})

Wrap a Julia `Array` around the buffer that backs a `oneArray`, without copying. This is
only possible if the GPU array is backed by memory that is accessible from the host, i.e.,
a shared buffer (as created by `oneArray{T}(undef, ...)`) or a host buffer.

!!! warning

    The returned `Array` does **not** keep `arr` alive. The caller has to keep a reference
    to `arr` for as long as the `Array`, or anything derived from it, is used; otherwise
    the `Array` may end up referring to freed memory. Wrapping waits for device
    operations that use `arr`, but operations submitted afterwards execute
    asynchronously: before accessing the returned array again, wait for them by
    synchronizing the stream or queue they were submitted to, or by taking the host
    pointer of `arr`, e.g., with `pointer(arr; type=oneL0.HostBuffer)`.
"""
function Base.unsafe_wrap(::Type{Array},
                          arr::oneArray{T,N,<:Union{oneL0.SharedBuffer,oneL0.HostBuffer}}) where {T,N}
  # an `Array` keeps its selector bytes elsewhere than a `oneArray` does
  Base.isbitsunion(T) && throw(ArgumentError(
    "unsafe_wrap(Array, ...) does not support isbits-union element types like $T"))
  # TODO: can we make this more convenient by increasing the buffer's refcount and using
  #       a finalizer on the Array? does that work when taking views etc of the Array?
  ptr = pointer(arr; type=oneL0.HostBuffer)
  unsafe_wrap(Array, ptr, size(arr))
end


## resizing

"""
  resize!(a::oneVector, n::Integer)

Resize `a` to contain `n` elements. If `n` is smaller than the current collection length,
the first `n` elements will be retained. If `n` is larger, the new elements are not
guaranteed to be initialized.
"""
function Base.resize!(a::oneVector{T}, n::Integer) where {T}
    # TODO: add additional space to allow for quicker resizing
    maxsize = n * aligned_sizeof(T)
    bufsize = Base.isbitsunion(T) ? maxsize + n : maxsize

    # replace the data with a new one. this 'unshares' the array.
    # as a result, we can safely support resizing unowned buffers.
    ctx = context(a)
    dev = device(a)
    new_data = DataRef(release, alloc_managed(buftype(a), ctx, dev, bufsize,
                                              element_alignment(T)))
    m = min(length(a), n)
    if m > 0
        @with_ownership global_stream(ctx, dev) AnyManaged[new_data[], a.data[]] begin
            unsafe_copyto!(ctx, dev, convert(ZePtr{T}, new_data[].mem), device_pointer(a), m)
            if Base.isbitsunion(T)
                unsafe_copyto!(ctx, dev, convert(ZePtr{UInt8}, new_data[].mem) + maxsize,
                               typetagdata(a), m)
            end
        end
    end
    unsafe_free!(a)

    a.data = new_data
    a.dims = (n,)
    a.maxsize = maxsize
    a.offset = 0

    a
end
