# interfacing with other packages

_mkl_supported(::Union{oneSparseMatrixCSR, oneSparseMatrixCOO}) = true
_mkl_supported(::oneSparseMatrixCSC) = csc_supported()

# oneMKL's sparse symv only reads the referenced triangle, so it also handles real Hermitian
# matrices, but not complex ones (it doesn't conjugate the mirrored triangle)
_use_symv(tA::AbstractChar, ::Type{T}) where {T} = tA in ('S', 's') || (T <: Real && tA in ('H', 'h'))

function GPUArrays.sparse_mv!(
        tA, α::Union{Bool, T},
        A::oneAbstractSparseMatrix{T, <:onemklSparseInt},
        x::oneVector{T}, β::Union{Bool, T}, y::oneVector{T}
    ) where {T <: onemklSparseFloat}
    if _mkl_supported(A)
        tA in ('N', 'T', 'C') && return sparse_gemv!(tA, α, A, x, β, y)
        if _use_symv(tA, T) && !(A isa oneSparseMatrixCOO)
            return sparse_symv!(isuppercase(tA) ? 'U' : 'L', α, A, x, β, y)
        end
    end
    return GPUArrays.generic_spmv!(y, tA, A, x, α, β)
end

function GPUArrays.sparse_mm!(
        tA, tB, α::Union{Bool, T},
        A::Union{oneSparseMatrixCSR{T, <:onemklSparseInt}, oneSparseMatrixCSC{T, <:onemklSparseInt}},
        B::oneMatrix{T}, β::Union{Bool, T}, C::oneMatrix{T}
    ) where {T <: onemklSparseFloat}
    if _mkl_supported(A) && tA in ('N', 'T', 'C') && tB == 'N'
        return sparse_gemm!(tA, tB, α, A, B, β, C)
    end
    return GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β)
end


## sparse * sparse

# oneMKL multiplies CSR matrices. The buffers of a CSC matrix describe its transpose in CSR, so
# compute the product of two CSC matrices as (A * B)ᵀ = Bᵀ * Aᵀ.
_csr_transpose(A::oneSparseMatrixCSC) = oneSparseMatrixCSR(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))
_csc_transpose(A::oneSparseMatrixCSR) = oneSparseMatrixCSC(A.rowPtr, A.colVal, A.nzVal, reverse(size(A)))

GPUArrays.sparse_gemm(
    A::oneSparseMatrixCSR{T, Ti}, B::oneSparseMatrixCSR{T, Ti}
) where {T <: onemklSparseFloat, Ti <: onemklSparseInt} = sparse_matmat(A, B)
GPUArrays.sparse_gemm(
    A::oneSparseMatrixCSC{T, Ti}, B::oneSparseMatrixCSC{T, Ti}
) where {T <: onemklSparseFloat, Ti <: onemklSparseInt} =
    _csc_transpose(sparse_matmat(_csr_transpose(B), _csr_transpose(A)))
GPUArrays.sparse_gemm(
    A::oneSparseMatrixCSR{T, Ti}, B::oneSparseMatrixCSC{T, Ti}
) where {T <: onemklSparseFloat, Ti <: onemklSparseInt} = GPUArrays.sparse_gemm(A, oneSparseMatrixCSR(B))
GPUArrays.sparse_gemm(
    A::oneSparseMatrixCSC{T, Ti}, B::oneSparseMatrixCSR{T, Ti}
) where {T <: onemklSparseFloat, Ti <: onemklSparseInt} = GPUArrays.sparse_gemm(A, oneSparseMatrixCSC(B))


## triangular solves

function GPUArrays.sparse_sv!(
        uplo, tA, diag, A::oneSparseMatrixCSR{T, <:onemklSparseInt}, x::oneVector{T}, y::oneVector{T}
    ) where {T <: onemklSparseFloat}
    return sparse_trsv!(uplo, tA, diag, one(T), A, x, y)
end

function GPUArrays.sparse_sm!(
        uplo, tA, diag, A::oneSparseMatrixCSR{T, <:onemklSparseInt}, X::oneMatrix{T}, Y::oneMatrix{T}
    ) where {T <: onemklSparseFloat}
    # oneMKL doesn't solve with a transposed matrix and multiple right-hand sides
    if tA != 'N'
        A = oneSparseMatrixCSR(tA == 'T' ? transpose(A) : adjoint(A))
        uplo = flip_uplo(uplo)
    end
    return sparse_trsm!(uplo, 'N', 'N', diag, one(T), A, X, Y)
end
