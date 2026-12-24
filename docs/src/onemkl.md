# oneMKL Integration

oneAPI.jl provides bindings to the Intel oneMKL library, enabling high-performance linear algebra operations on Intel GPUs.

## Dense Linear Algebra (BLAS/LAPACK)

Standard BLAS and LAPACK operations are automatically accelerated when using `oneArray`.

```julia
using oneAPI, LinearAlgebra

A = oneArray(rand(Float32, 100, 100))
B = oneArray(rand(Float32, 100, 100))

# Matrix multiplication (GEMM)
C = A * B

# Linear solve (AX = B)
X = A \ B
```

Like kernels, most dense oneMKL calls return as soon as their work is submitted, and later
operations wait for it as needed. Calls that produce a value on the host wait for it: `dot`,
`norm` and the factorizations whose `info` `cholesky`, `lu` and `bunchkaufman` check. The
sparse and FFT functions also wait. An error that oneMKL reports after a call returned is
thrown as a `SYCLError` by the task's next oneMKL call, or by the next operation that waits
for the call's work, such as `synchronize()` or copying its result to the host.

## Sparse Linear Algebra

oneAPI.jl supports sparse matrix operations via oneMKL's sparse BLAS functionality. These integrate with Julia's `SparseArrays` standard library.

```julia
using oneAPI, oneAPI.oneMKL, SparseArrays, LinearAlgebra

# Create a sparse matrix on CPU
A = sprand(Float32, 100, 100, 0.1)

# Move to GPU (converts to oneMKL format)
dA = oneMKL.oneSparseMatrixCSR(A)

# Create a dense vector
x = oneArray(rand(Float32, 100))

# Sparse matrix-vector multiplication
y = dA * x

# Product of two CSR or CSC matrices with the same element and index types,
# returning a sparse matrix in the format of the left operand
dB = dA' * dA
```

oneAPI.jl provides `oneSparseVector` and three matrix formats: `oneSparseMatrixCSR`,
`oneSparseMatrixCSC` and `oneSparseMatrixCOO`. These are GPUArrays.jl's sparse arrays with `oneVector`
storage.

`oneSparseMatrixCSR(A)` converts a dense or sparse matrix, from the host or the device, to CSR
format on the GPU. `adapt(oneArray, A)` moves a `SparseMatrixCSC` to the GPU as a
`oneSparseMatrixCSC` with the same element and index types.

`sparse(I, J, V, m, n; fmt=:csc)` builds a matrix from `oneVector`s of row indices, column indices
and values, in any order. `fmt` is `:csr`, `:csc` or `:coo`. Repeated coordinates are combined as in
`SparseArrays.sparse`.

Buffer constructors, such as `oneSparseMatrixCSR(rowPtr, colVal, nzVal, dims)`, borrow their
arguments. Indices must be sorted and unique within each row (CSR) or column (CSC). COO coordinates
must be unique, and sorted by row and then by column. The GPUArrays.jl documentation has the rules on
sharing and changing buffers.

Conversions, arithmetic, reductions, norms, slices and broadcasts run on the device. Broadcasts
that preserve zeros return a sparse array, others a dense one. Scalar indexing requires
`GPUArrays.@allowscalar`.

```julia
dA = oneSparseMatrixCSR(sprand(Float32, 100, 100, 0.1))
dB = dA .* 2f0                      # oneSparseMatrixCSR
dC = dA .+ 1f0                      # dense oneMatrix
sum(dA; dims=1)                     # row vector
dAt = oneSparseMatrixCSC(dA)        # format conversion, on the device
dS = dA + transpose(dA)             # sparse addition
dT = sparse(oneVector([1, 2, 2]), oneVector([1, 1, 1]), oneVector([1f0, 2f0, 3f0]); fmt=:csr)
```

Products use oneMKL where it supports them, with `Float32`, `Float64`, `ComplexF32` or `ComplexF64`
values and `Int32` or `Int64` indices. Other products use GPUArrays.jl's portable kernels, including
those with a transposed dense matrix on the right, or a dense matrix on the left.

oneMKL also requires pointers and indices of the same type. `oneSparseMatrixCSR` accepts buffers with
different types, e.g. `Int64` pointers and `Int32` indices, but then returns a `GPUSparseMatrixCSR`
that isn't a `oneSparseMatrixCSR` and uses the portable kernels.

Triangular solves always use oneMKL, so they require a CSR matrix with these types. The
`oneMKL.sparse_*!` wrappers only accept operands that oneMKL supports. For CSC matrices, they pass
oneMKL the transpose in CSR format, which currently requires oneMKL 2025.3 or later, and
`sparse_trmv!`, `sparse_trsv!` and `sparse_trsm!` throw an `ArgumentError`.

A matrix gets a oneMKL handle on first use. You can change its values afterwards, with a broadcast
like `A .*= 2` or through `nonzeros(A)`. After writing to its pointer or index buffers directly, call
`GPUArrays.reset_sparse_cache!(A)`.

The `oneMKL.sparse_optimize_*!` functions prepare a matrix for repeated operations, such as several
solves with the same matrix:

```julia
dA = oneSparseMatrixCSR(sprand(Float32, 100, 100, 0.1) + 5I)
xs = [oneArray(rand(Float32, 100)) for _ in 1:10]
oneMKL.sparse_optimize_trsv!('U', 'N', 'N', dA)
ys = [UpperTriangular(dA) \ x for x in xs]
```

Except for `sparse_optimize_gemm!`, these functions can make oneMKL copy the values, so call
`GPUArrays.reset_sparse_cache!(A)` after changing those of an optimized matrix.

## FFTs

Fast Fourier Transforms are supported through `AbstractFFTs.jl` interface integration with oneMKL DFTs. oneAPI.jl depends on AbstractFFTs.jl, so no separate FFT package is required.

```julia
using oneAPI, AbstractFFTs

a = oneArray(rand(ComplexF32, 1024))

# Forward FFT
b = fft(a)

# Inverse FFT
c = ifft(b)
```

