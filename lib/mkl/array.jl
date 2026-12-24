# sparse arrays: names for GPUArrays' types with `oneVector` storage
#
# oneMKL requires pointers and indices of the same type. Matrices with different types aren't
# instances of these aliases, and use GPUArrays' portable products.

export oneSparseVector, oneSparseMatrixCSR, oneSparseMatrixCSC, oneSparseMatrixCOO

using GPUArrays: GPUSparseVector, GPUSparseMatrixCSR, GPUSparseMatrixCSC, GPUSparseMatrixCOO
using SparseArrays: nnz, nonzeros
import Adapt
import Adapt: adapt

"""
    oneSparseVector{Tv,Ti}

A sparse vector with values of type `Tv` and indices of type `Ti` stored in `oneVector`s.

`oneSparseVector(x)` converts a dense or sparse vector. `oneSparseVector(nzInd, nzVal, n)`
borrows its `oneVector` buffers, and requires sorted, unique indices.
"""
const oneSparseVector{Tv, Ti} = GPUSparseVector{Tv, Ti, <:oneVector{Ti}, <:oneVector{Tv}}

"""
    oneSparseMatrixCSR{Tv,Ti}

A sparse matrix in compressed sparse row format, oneMKL's native format.

`oneSparseMatrixCSR(A)` and `oneSparseMatrixCSR{Tv,Ti}(A)` convert a dense or sparse matrix.
`oneSparseMatrixCSR(rowPtr, colVal, nzVal, dims)` borrows its `oneVector` buffers. The column
indices must be sorted and unique within each row.
"""
const oneSparseMatrixCSR{Tv, Ti} =
    GPUSparseMatrixCSR{Tv, Ti, <:oneVector{Ti}, <:oneVector{Ti}, <:oneVector{Tv}}

"""
    oneSparseMatrixCSC{Tv,Ti}

A sparse matrix in compressed sparse column format, the layout of `SparseMatrixCSC`.

`oneSparseMatrixCSC(A)` and `oneSparseMatrixCSC{Tv,Ti}(A)` convert a dense or sparse matrix.
`oneSparseMatrixCSC(colPtr, rowVal, nzVal, dims)` borrows its `oneVector` buffers. The row
indices must be sorted and unique within each column.
"""
const oneSparseMatrixCSC{Tv, Ti} =
    GPUSparseMatrixCSC{Tv, Ti, <:oneVector{Ti}, <:oneVector{Ti}, <:oneVector{Tv}}

"""
    oneSparseMatrixCOO{Tv,Ti}

A sparse matrix in coordinate format.

`oneSparseMatrixCOO(A)` and `oneSparseMatrixCOO{Tv,Ti}(A)` convert a dense or sparse matrix.
`oneSparseMatrixCOO(rowInd, colInd, nzVal, dims)` borrows its `oneVector` buffers. The
coordinates must be unique, and sorted by row and then by column. For other coordinates, use
`sparse(I, J, V, m, n; fmt=:coo)`.
"""
const oneSparseMatrixCOO{Tv, Ti} = GPUSparseMatrixCOO{Tv, Ti, <:oneVector{Ti}, <:oneVector{Tv}}

const oneAbstractSparseMatrix{Tv, Ti} =
    Union{oneSparseMatrixCSR{Tv, Ti}, oneSparseMatrixCSC{Tv, Ti}, oneSparseMatrixCOO{Tv, Ti}}

# including matrices whose pointers and indices have different types
const oneStoredMatrix{Tv, Ti} =
    Union{GPUSparseMatrixCSR{Tv, Ti, <:oneVector, <:oneVector{Ti}, <:oneVector{Tv}},
          GPUSparseMatrixCSC{Tv, Ti, <:oneVector, <:oneVector{Ti}, <:oneVector{Tv}},
          oneSparseMatrixCOO{Tv, Ti}}

const oneStoredWrapped{Tv} =
    Union{Transpose{Tv, <:oneStoredMatrix}, Adjoint{Tv, <:oneStoredMatrix},
          Symmetric{Tv, <:oneStoredMatrix}, Hermitian{Tv, <:oneStoredMatrix}}
const oneStoredTriangular{Tv} = LinearAlgebra.UpperOrLowerTriangular{Tv, 
    <:Union{oneStoredMatrix, Transpose{<:Any, <:oneStoredMatrix}, Adjoint{<:Any, <:oneStoredMatrix}}}

for (alias, generic) in ((:oneSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:oneSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:oneSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(i::oneVector, j::oneVector, v::oneVector, dims::NTuple{2, Integer}) =
            $generic(compat_ptr($generic, i, dims), j, v, dims)
        $alias{Tv, Ti}(i::oneVector{Ti}, j::oneVector{Ti}, v::oneVector{Tv},
                       dims::NTuple{2, Integer}) where {Tv, Ti} =
            $generic(compat_ptr($generic, i, dims), j, v, dims)
    end
end
oneSparseVector(i::oneVector, v::oneVector, n::Integer) = GPUSparseVector(i, v, n)

# accept the empty pointer vector that oneAPI 2.12 allowed for matrices without entries
function compat_ptr(::Type{S}, ptr::oneVector, dims) where {S <: Union{GPUSparseMatrixCSR, GPUSparseMatrixCSC}}
    isempty(ptr) || return ptr
    n = S <: GPUSparseMatrixCSR ? dims[1] : dims[2]
    Base.depwarn("Constructing a sparse matrix with an empty pointer vector is deprecated; " *
                 "pass a vector of $(n + 1) ones instead.", :compat_ptr)
    return fill!(similar(ptr, n + 1), one(eltype(ptr)))
end
compat_ptr(::Type, ind::oneVector, dims) = ind

# the other fields of the oneAPI 2.12 types, where `A.nnz` had the index type
@inline function Base.getproperty(A::oneAbstractSparseMatrix, name::Symbol)
    if name === :nnz
        Base.depwarn("`A.nnz` is deprecated, use `nnz(A)` instead.", :getproperty)
        return SparseArrays.indtype(A)(nnz(A))
    elseif name === :handle
        Base.depwarn("`A.handle` is deprecated, use `oneMKL.sparse_matrix_handle(A)` instead.", :getproperty)
        return GPUArrays.sparse_cache(A).handle
    end
    return getfield(A, name)
end
Base.propertynames(A::oneAbstractSparseMatrix) = (fieldnames(typeof(A))..., :nnz, :handle)

# Constructors on the aliases upload the input, and then convert its format on the device. Host
# values are converted to the requested type first, as the device may not support theirs.
# `sparse` widens the indices of some wrappers
input_indtype(A::AbstractSparseArray) = SparseArrays.indtype(A)
input_indtype(A::AbstractArray) = input_indtype(parent(A))
function keep_indtype(A::Union{SparseMatrixCSC, SparseVector}, ::Type{Ti}) where {Ti}
    max(size(A)..., nnz(A) + 1) <= typemax(Ti) || return A
    return A isa SparseVector ? SparseVector{eltype(A), Ti}(A) : SparseMatrixCSC{eltype(A), Ti}(A)
end
# Wrapped host arrays are materialized, without making sparse ones dense.
function upload(::Type{Tv}, A::AbstractArray) where {Tv}
    Adapt.unwrap_type(typeof(A)) <: Union{AbstractGPUArray, GPUArrays.AbstractGPUSparseArray} &&
        return adapt(oneArray, A)
    A isa Union{Diagonal, SparseVector, SparseMatrixCSC} && return adapt(oneArray{Tv}, A)
    issparse(A) && return adapt(oneArray{Tv}, keep_indtype(sparse(A), input_indtype(A)))
    A isa Union{Bidiagonal, Tridiagonal, SymTridiagonal} &&
        return adapt(oneArray{Tv}, dropzeros!(sparse(AbstractMatrix{Tv}(A))))
    return oneArray{Tv}(Array{Tv}(A))
end
for (alias, generic) in ((:oneSparseVector, :GPUSparseVector),
                         (:oneSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:oneSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:oneSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(A::AbstractArray) = $alias{eltype(A)}(A)
        $alias{Tv}(A::AbstractArray) where {Tv} = $generic{Tv}(upload(Tv, A))
        $alias{Tv, Ti}(A::AbstractArray) where {Tv, Ti} = $generic{Tv, Ti}(upload(Tv, A))
    end
end

# densify on the device (the generic constructor converts through the host)
densifiable(A) = A
densifiable(A::oneStoredTriangular) = sparse(A)
for (N, Sparse) in ((1, :oneSparseVector), (2, :oneStoredMatrix), (2, :oneStoredWrapped),
                    (2, :oneStoredTriangular))
    @eval oneAPI.oneArray{T, $N, B}(A::$Sparse) where {T, B} =
        copyto!(oneArray{T, $N, B}(undef, size(A)), densifiable(A))
end
