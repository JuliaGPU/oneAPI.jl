# Deferred release queue for sparse matrix handles.
# Finalizers run on the GC thread, but onemklXsparse_release_matrix_handle submits
# work to the SYCL queue. Using the same queue from the GC thread and the main thread
# concurrently is not safe and causes ZE_RESULT_ERROR_DEVICE_LOST / ZE_RESULT_ERROR_UNKNOWN.
# Instead, finalizers push handles here and they are released on the main thread.
const _deferred_sparse_handles = Vector{matrix_handle_t}()
const _deferred_sparse_handles_lock = Threads.SpinLock()  # finalizers must not yield

function flush_deferred_sparse_releases()
    handles = lock(_deferred_sparse_handles_lock) do
        if isempty(_deferred_sparse_handles)
            return matrix_handle_t[]
        end
        h = copy(_deferred_sparse_handles)
        empty!(_deferred_sparse_handles)
        return h
    end
    isempty(handles) && return
    dev = device()
    ctx = context()
    queue = global_queue(ctx, dev)
    for handle in handles
        try
            handle_ptr = Ref{matrix_handle_t}(handle)
            _check_status(onemklXsparse_release_matrix_handle(sycl_queue(queue), handle_ptr),
                          "release_matrix_handle")
        catch err
            @warn "Error releasing sparse matrix handle" exception = err
        end
    end
    return synchronize(queue)
end

function _defer_release(handle::matrix_handle_t)
    # handles hold memory in oneMKL
    oneL0.register_reclaim_callback!(flush_deferred_sparse_releases)
    return lock(_deferred_sparse_handles_lock) do
        push!(_deferred_sparse_handles, handle)
    end
end

# The CSC setters are exported by the support library unconditionally, but compile to
# unsupported stubs when the library was built against an oneMKL without the wide sparse
# API (2025.2 and older); turn that into a clear error instead of a silent no-op.
csc_supported() = version() >= v"2025.3"
function _check_csc_support()
    csc_supported() && return
    error(
        "oneSparseMatrixCSC requires a support library built against oneMKL 2025.3 or " *
        "later; the loaded one was built against oneMKL $(version())."
    )
end


## lazy oneMKL matrix handles

# oneMKL operations are only defined for these element and index types; matrices with other
# types can still be created and used with the generic GPUArrays functionality.
const onemklSparseFloat = onemklFloat
const onemklSparseInt = Union{Int32, Int64}

_check_status(status::Cint, name) =
    iszero(status) || error("oneMKL sparse operation $name failed (status $status)")

# Call oneMKL with the handle of `A`, which doesn't keep the matrix buffers alive. The lock
# keeps other tasks from releasing the handle, or using it at the same time.
macro sparse_call(A, call)
    name = string(call.args[1])
    return esc(quote
        @lock GPUArrays.sparse_cache($A).lock GC.@preserve $A _check_status($call, $name)
    end)
end

"""
    oneSparseMatrixCache

The oneMKL handle and transposed storage of a sparse matrix, both created on first use.
GPUArrays resets the cache before changing the sparsity pattern or freeing the matrix.
"""
mutable struct oneSparseMatrixCache
    handle::Union{Nothing, matrix_handle_t}
    # see `with_transposed`
    transposed::Any
    const lock::ReentrantLock

    oneSparseMatrixCache() = finalizer(release_handle!, new(nothing, nothing, ReentrantLock()))
end

GPUArrays.sparse_cache(::Type{<:oneVector}) = oneSparseMatrixCache()

function GPUArrays.reset_sparse_cache!(cache::oneSparseMatrixCache)
    @lock cache.lock begin
        release_handle!(cache)
        if cache.transposed !== nothing
            foreach(unsafe_free!, cache.transposed)
            cache.transposed = nothing
        end
    end
    return
end

function release_handle!(cache::oneSparseMatrixCache)
    handle = cache.handle
    handle === nothing && return
    cache.handle = nothing
    _defer_release(handle)
    return
end

# matrices without stored entries never get a handle: the operations short-circuit instead
_mkl_empty(A::oneAbstractSparseMatrix) = nnz(A) == 0 || any(iszero, size(A))

# `mul!` ignores the output when beta is zero, and callers pass uninitialized memory (e.g.
# from `similar`), but oneMKL computes beta * y regardless in some cases (gemv with a
# transposed CSR matrix, and gemm on older releases), letting NaNs into the result (#703).
function _clear_ignored_output!(beta::Number, y::AbstractArray)
    iszero(beta) && fill!(y, zero(eltype(y)))
    return y
end

# result of op(A) * x for an empty A
function _scale_output!(beta::Number, y::AbstractArray)
    if iszero(beta)
        fill!(y, zero(eltype(y)))
    else
        y .*= beta
    end
    return y
end

# an empty triangular matrix is the identity if it has a unit diagonal, and singular otherwise
# (unless it has no rows or columns, in which case there is nothing to compute)
_empty_triangular_is_identity(diag::Char, A::oneAbstractSparseMatrix) =
    diag == 'U' || any(iszero, size(A))

# result of op(A) * x for an empty triangular A
function _empty_trmv!(diag::Char, alpha::Number, x::AbstractVector, beta::Number, y::AbstractVector)
    _scale_output!(beta, y)
    diag == 'U' && (y .+= alpha .* x)
    return y
end

# result of op(A) \ alpha * op(X) for an empty triangular A
function _empty_trsm!(
        diag::Char, A::oneAbstractSparseMatrix, alpha::Number, transX::Char,
        X::AbstractArray, Y::AbstractArray
    )
    _empty_triangular_is_identity(diag, A) || throw(LinearAlgebra.SingularException(1))
    opX = transX == 'N' ? X : transX == 'T' ? permutedims(X) : conj.(permutedims(X))
    Y .= alpha .* opX
    return Y
end

"""
    sparse_matrix_handle(A::oneAbstractSparseMatrix)

Return the oneMKL handle for `A`, creating it on first use. The handle refers to the buffers of
`A`: keep `A` alive while using it, and get a new handle after changing the sparsity pattern or
resetting the cache. A matrix without stored entries has no handle.
"""
function sparse_matrix_handle(A::oneAbstractSparseMatrix)
    # oneMKL gets the buffers through the handle, so oneAPI.jl doesn't see that they are used.
    # Converting them to pointers waits for work on them by other tasks.
    foreach(pointer, GPUArrays.sparse_buffers(A))
    cache = GPUArrays.sparse_cache(A)
    @lock cache.lock begin
        handle = cache.handle
        handle === nothing || return handle
        _mkl_empty(A) && throw(ArgumentError("cannot create a oneMKL handle for an empty sparse matrix"))

        flush_deferred_sparse_releases()
        Support._check_sparse_abi()
        handle_ptr = Ref{matrix_handle_t}()
        onemklXsparse_init_matrix_handle(handle_ptr)
        try
            _set_matrix_data!(A, handle_ptr[])
        catch
            _defer_release(handle_ptr[])
            rethrow()
        end
        return cache.handle = handle_ptr[]
    end
end

function _set_matrix_data!(A::oneAbstractSparseMatrix, handle::matrix_handle_t)
    throw(
        ArgumentError(
            "oneMKL sparse operations only support Float32, Float64, ComplexF32 and ComplexF64 " *
                "matrices with Int32 or Int64 indices, got $(typeof(A))"
        )
    )
end

for (fname, elty, intty) in ((:onemklSsparse_set_csr_data   , :Float32   , :Int32),
                             (:onemklSsparse_set_csr_data_64, :Float32   , :Int64),
                             (:onemklDsparse_set_csr_data   , :Float64   , :Int32),
                             (:onemklDsparse_set_csr_data_64, :Float64   , :Int64),
                             (:onemklCsparse_set_csr_data   , :ComplexF32, :Int32),
                             (:onemklCsparse_set_csr_data_64, :ComplexF32, :Int64),
                             (:onemklZsparse_set_csr_data   , :ComplexF64, :Int32),
                             (:onemklZsparse_set_csr_data_64, :ComplexF64, :Int64))
    @eval function _set_csr_data!(
            handle::matrix_handle_t, m::Integer, n::Integer,
            ptr::oneVector{$intty}, ind::oneVector{$intty}, val::oneVector{$elty}
        )
        queue = global_queue(context(val), device(val))
        _check_status($fname(sycl_queue(queue), handle, m, n, length(val), 'O', ptr, ind, val),
                      $(string(fname)))
        return
    end
end
_set_matrix_data!(
    A::oneSparseMatrixCSR{<:onemklSparseFloat, <:onemklSparseInt}, handle::matrix_handle_t
) = _set_csr_data!(handle, size(A)..., A.rowPtr, A.colVal, A.nzVal)
function _set_matrix_data!(
        A::oneSparseMatrixCSC{<:onemklSparseFloat, <:onemklSparseInt}, handle::matrix_handle_t
    )
    _check_csc_support()
    # CSC of A is CSR of Aᵀ
    return _set_csr_data!(handle, reverse(size(A))..., A.colPtr, A.rowVal, A.nzVal)
end

for (fname, elty, intty) in ((:onemklSsparse_set_coo_data   , :Float32   , :Int32),
                             (:onemklSsparse_set_coo_data_64, :Float32   , :Int64),
                             (:onemklDsparse_set_coo_data   , :Float64   , :Int32),
                             (:onemklDsparse_set_coo_data_64, :Float64   , :Int64),
                             (:onemklCsparse_set_coo_data   , :ComplexF32, :Int32),
                             (:onemklCsparse_set_coo_data_64, :ComplexF32, :Int64),
                             (:onemklZsparse_set_coo_data   , :ComplexF64, :Int32),
                             (:onemklZsparse_set_coo_data_64, :ComplexF64, :Int64))
    @eval begin
        function _set_matrix_data!(A::oneSparseMatrixCOO{$elty, $intty}, handle::matrix_handle_t)
            m, n = size(A)
            queue = global_queue(context(A.nzVal), device(A.nzVal))
            _check_status($fname(sycl_queue(queue), handle, m, n, nnz(A), 'O', A.rowInd, A.colInd, A.nzVal),
                          $(string(fname)))
            return
        end
    end
end

## transposed products

# oneMKL's gemm with a transposed CSR matrix caches a copy that goes stale when the values change.
# Instead, cache the structure of a transposed copy and the permutation of its entries ourselves,
# and gather the current values for every product. `f` is called with that copy, a CSR matrix that
# represents `transpose(A)` or, with `conjugate`, `adjoint(A)` if `A` is CSR, and `A` if it is CSC.
function with_transposed(f, A::Union{oneSparseMatrixCSR, oneSparseMatrixCSC}; conjugate::Bool = false)
    cache = GPUArrays.sparse_cache(A)
    @lock cache.lock begin
        if cache.transposed === nothing
            # a surrounding `GPUArrays.@cached` block would recycle these buffers
            cache.transposed = GPUArrays.@uncached _transposed_structure(A)
        end
        B, perm = cache.transposed
        if conjugate
            B.nzVal .= conj.(getindex.(Ref(A.nzVal), perm))
        else
            B.nzVal .= getindex.(Ref(A.nzVal), perm)
        end
        return f(B)
    end
end

# The matrix for `with_transposed`, without values, and the permutation of its entries. Converting
# a matrix of entry positions gives both.
function _transposed_structure(A::oneSparseMatrixCSR)
    B = oneSparseMatrixCSC(oneSparseMatrixCSR(A.rowPtr, A.colVal, _positions(A), size(A)))
    return oneSparseMatrixCSR(B.colPtr, B.rowVal, similar(A.nzVal), reverse(size(A))), B.nzVal
end
function _transposed_structure(A::oneSparseMatrixCSC)
    B = oneSparseMatrixCSR(oneSparseMatrixCSC(A.colPtr, A.rowVal, _positions(A), size(A)))
    return oneSparseMatrixCSR(B.rowPtr, B.colVal, similar(A.nzVal), size(A)), B.nzVal
end
_positions(A) = oneVector{SparseArrays.indtype(A)}(undef, nnz(A)) .= 1:nnz(A)


## operations

# oneMKL can abort the process when it gets an unsupported transpose flag
_check_nontrans(trans::Char, operand) =
    trans == 'N' || throw(ArgumentError("oneMKL does not support this operation with a transposed $operand"))

for SparseMatrix in (:oneSparseMatrixCSR, :oneSparseMatrixCOO)
    for (fname, elty) in ((:onemklSsparse_gemv, :Float32),
                          (:onemklDsparse_gemv, :Float64),
                          (:onemklCsparse_gemv, :ComplexF32),
                          (:onemklZsparse_gemv, :ComplexF64))
        @eval begin
            function sparse_gemv!(trans::Char,
                                  alpha::Number,
                                  A::$SparseMatrix{$elty},
                                  x::oneStridedVector{$elty},
                                  beta::Number,
                                  y::oneStridedVector{$elty})

                _mkl_empty(A) && return _scale_output!(beta, y)
                _clear_ignored_output!(beta, y)
                queue = global_queue(context(x), device(x))
                @sparse_call A $fname(sycl_queue(queue), trans, alpha, sparse_matrix_handle(A), x, beta, y)
                y
            end
        end
    end

    @eval begin
        function sparse_optimize_gemv!(trans::Char, A::$SparseMatrix)
            _mkl_empty(A) && return A
            queue = global_queue(context(A.nzVal), device(A.nzVal))
            @sparse_call A onemklXsparse_optimize_gemv(sycl_queue(queue), trans, sparse_matrix_handle(A))
            return A
        end
    end
end

for SparseMatrix in (:oneSparseMatrixCSC,)
    # The handle of a CSC matrix describes Aᵀ in CSR, so the transpose flags are reversed.
    for (fname, elty) in ((:onemklSsparse_gemv, :Float32),
                          (:onemklDsparse_gemv, :Float64))
        @eval begin
            function sparse_gemv!(trans::Char,
                                  alpha::Number,
                                  A::$SparseMatrix{$elty},
                                  x::oneStridedVector{$elty},
                                  beta::Number,
                                  y::oneStridedVector{$elty})

                _mkl_empty(A) && return _scale_output!(beta, y)
                queue = global_queue(context(x), device(x))
                m, n = size(A)
                if m != 0 && n != 0
                    _clear_ignored_output!(beta, y)
                    @sparse_call A $fname(sycl_queue(queue), flip_trans(trans), alpha, sparse_matrix_handle(A), x, beta, y)
                end
                y
            end
        end
    end

    for (fname, elty) in (
            (:onemklCsparse_gemv, :ComplexF32),
            (:onemklZsparse_gemv, :ComplexF64),
        )
        @eval begin
            function sparse_gemv!(
                    trans::Char,
                    alpha::Number,
                    A::$SparseMatrix{$elty},
                    x::oneStridedVector{$elty},
                    beta::Number,
                    y::oneStridedVector{$elty}
                )

                _mkl_empty(A) && return _scale_output!(beta, y)
                # for Aᴴ * x, use conj(Aᵀ * conj(x))
                if trans == 'C'
                    iszero(beta) || (y .= conj.(y))
                    x = conj.(x)
                    alpha = conj(alpha)
                    beta = conj(beta)
                end

                _clear_ignored_output!(beta, y)
                queue = global_queue(context(x), device(x))
                @sparse_call A $fname(sycl_queue(queue), flip_trans(trans), alpha, sparse_matrix_handle(A), x, beta, y)

                if trans == 'C'
                    y .= conj.(y)
                end
                return y
            end
        end
    end
    @eval begin
        function sparse_optimize_gemv!(trans::Char, A::$SparseMatrix)
            _mkl_empty(A) && return A
            # complex 'C' case is implemented using op='N' on S=A^T with conjugation trick
            queue = global_queue(context(A.nzVal), device(A.nzVal))
            @sparse_call A onemklXsparse_optimize_gemv(sycl_queue(queue), flip_trans(trans), sparse_matrix_handle(A))
            return A
        end
    end
end

for (fname, elty) in ((:onemklSsparse_gemm, :Float32),
        (:onemklDsparse_gemm, :Float64),
        (:onemklCsparse_gemm, :ComplexF32),
        (:onemklZsparse_gemm, :ComplexF64),
    )
    @eval begin
        function sparse_gemm!(transa::Char,
                transb::Char,
                alpha::Number,
                A::oneSparseMatrixCSR{$elty},
                B::oneStridedMatrix{$elty},
                beta::Number,
                C::oneStridedMatrix{$elty}
            )

            _mkl_empty(A) && return _scale_output!(beta, C)
            mB, nB = size(B)
            mC, nC = size(C)
            _check_nontrans(transb, "dense operand")
            nB == nC || throw(ArgumentError("B and C must have the same number of columns."))
            if transa in ('T', 'C')
                return with_transposed(A; conjugate = transa == 'C') do At
                    sparse_gemm!('N', 'N', alpha, At, B, beta, C)
                end
            end
            nrhs = size(B, 2)
            ldb = max(1,stride(B,2))
            ldc = max(1,stride(C,2))
            queue = global_queue(context(C), device(C))
            _clear_ignored_output!(beta, C)
            @sparse_call A $fname(sycl_queue(queue), 'C', transa, transb, alpha, sparse_matrix_handle(A), B, nrhs, ldb, beta, C, ldc)
            C
        end
    end
end

"""
    sparse_matmat(A::oneSparseMatrixCSR, B::oneSparseMatrixCSR)

Compute the sparse product `A * B` with oneMKL, returning a new `oneSparseMatrixCSR`. Like the
other sparse operations, this requires the column indices of `B` to be sorted within each row;
those of the result are.
"""
function sparse_matmat(
        A::oneSparseMatrixCSR{T, Ti}, B::oneSparseMatrixCSR{T, Ti}
    ) where {T <: onemklSparseFloat, Ti <: onemklSparseInt}
    m, k = size(A)
    l, n = size(B)
    k == l || throw(DimensionMismatch("A has $k columns, but B has $l rows"))
    (_mkl_empty(A) || _mkl_empty(B)) && return similar(A, T, m, n)

    # lock like `@sparse_call`, but in a stable order, so that `A * B` and `B * A` can't deadlock
    first, second = sort!([GPUArrays.sparse_cache(A), GPUArrays.sparse_cache(B)]; by = objectid)
    return @lock first.lock @lock second.lock _sparse_matmat(A, B)
end

function _sparse_matmat(
        A::oneSparseMatrixCSR{T, Ti}, B::oneSparseMatrixCSR{T, Ti}
    ) where {T, Ti}
    m, n = size(A, 1), size(B, 2)
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    hA, hB = sparse_matrix_handle(A), sparse_matrix_handle(B)

    # the row pointers of C are computed first, its column indices and values are only
    # allocated once the number of entries is known
    rowPtr, colVal, nzVal = oneVector{Ti}(undef, m + 1), oneVector{Ti}(undef, 0), oneVector{T}(undef, 0)
    handle_ref = Ref{matrix_handle_t}()
    onemklXsparse_init_matrix_handle(handle_ref)
    hC = handle_ref[]

    descr_ref = Ref{matmat_descr_t}()
    onemklXsparse_init_matmat_descr(descr_ref)
    # oneMKL accesses the storage of A, B and C through their handles
    GC.@preserve A B rowPtr colVal nzVal try
        _set_csr_data!(hC, m, n, rowPtr, colVal, nzVal)
        onemklXsparse_set_matmat_data(
            descr_ref[], ONEMKL_MATRIX_VIEW_GENERAL, 'N',
            ONEMKL_MATRIX_VIEW_GENERAL, 'N', ONEMKL_MATRIX_VIEW_GENERAL
        )
        matmat(req, out, buffer = oneL0.ZE_NULL) =
            onemklXsparse_matmat(sycl_queue(queue), hA, hB, hC, req, descr_ref[], out, buffer)

        # buffer sizes and the number of entries are written to host-accessible memory
        out = oneArray{Int64, 1, oneL0.HostBuffer}(undef, 1)
        matmat(ONEMKL_MATMAT_REQUEST_GET_WORK_ESTIMATION_BUF_SIZE, out)
        estimation_buffer = oneVector{UInt8}(undef, out[])
        matmat(ONEMKL_MATMAT_REQUEST_WORK_ESTIMATION, out, estimation_buffer)
        matmat(ONEMKL_MATMAT_REQUEST_GET_COMPUTE_BUF_SIZE, out)
        compute_buffer = oneVector{UInt8}(undef, out[])
        matmat(ONEMKL_MATMAT_REQUEST_COMPUTE, out, compute_buffer)
        matmat(ONEMKL_MATMAT_REQUEST_GET_NNZ, out)
        nnzC = out[]

        if nnzC == 0
            fill!(rowPtr, one(Ti))
        else
            colVal = oneVector{Ti}(undef, nnzC)
            nzVal = oneVector{T}(undef, nnzC)
            _set_csr_data!(hC, m, n, rowPtr, colVal, nzVal)
            matmat(ONEMKL_MATMAT_REQUEST_FINALIZE, C_NULL)
            # matmat doesn't guarantee sorted column indices
            onemklXsparse_sort_matrix(sycl_queue(queue), hC) == 0 ||
                error("oneMKL failed to sort the product of two sparse matrices")
        end
        # the work buffers are needed until here, so free them only now
        unsafe_free!(estimation_buffer)
        unsafe_free!(compute_buffer)

        C = oneSparseMatrixCSR(rowPtr, colVal, nzVal, (m, n))
        nnzC == 0 ? _defer_release(hC) : (GPUArrays.sparse_cache(C).handle = hC)
        return C
    catch
        _defer_release(hC)
        rethrow()
    finally
        onemklXsparse_release_matmat_descr(descr_ref)
    end
end

function sparse_optimize_gemm!(trans::Char, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    if trans in ('T', 'C')
        with_transposed(B -> sparse_optimize_gemm!('N', B), A)
        return A
    end
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_gemm(sycl_queue(queue), trans, sparse_matrix_handle(A))
    return A
end

function sparse_optimize_gemm!(trans::Char, transB::Char, nrhs::Int, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    if trans in ('T', 'C')
        with_transposed(B -> sparse_optimize_gemm!('N', transB, nrhs, B), A)
        return A
    end
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_gemm_advanced(sycl_queue(queue), 'C', trans, transB, sparse_matrix_handle(A), nrhs)
    return A
end

for (fname, elty) in ((:onemklSsparse_gemm, :Float32),
                      (:onemklDsparse_gemm, :Float64))
    @eval begin
        function sparse_gemm!(transa::Char,
                              transb::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSC{$elty},
                              B::oneStridedMatrix{$elty},
                              beta::Number,
                              C::oneStridedMatrix{$elty})

            _mkl_empty(A) && return _scale_output!(beta, C)
            mB, nB = size(B)
            mC, nC = size(C)
            _check_nontrans(transb, "dense operand")
            nB == nC || throw(ArgumentError("B and C must have the same number of columns."))
            if transa == 'N'
                return with_transposed(A) do Ar
                    sparse_gemm!('N', 'N', alpha, Ar, B, beta, C)
                end
            end
            nrhs = size(B, 2)
            ldb = max(1,stride(B,2))
            ldc = max(1,stride(C,2))
            queue = global_queue(context(C), device(C))
            _clear_ignored_output!(beta, C)
            @sparse_call A $fname(sycl_queue(queue), 'C', flip_trans(transa), transb, alpha, sparse_matrix_handle(A), B, nrhs, ldb, beta, C, ldc)
            C
        end
    end
end

# Special handling for CSC matrices since they are stored as transposed CSR (S = A^T)
for (fname, elty) in (
        (:onemklCsparse_gemm, :ComplexF32),
        (:onemklZsparse_gemm, :ComplexF64),
    )
    @eval begin
        function sparse_gemm!(
                transa::Char,
                transb::Char,
                alpha::Number,
                A::oneSparseMatrixCSC{$elty},
                B::oneStridedMatrix{$elty},
                beta::Number,
                C::oneStridedMatrix{$elty}
            )

            _mkl_empty(A) && return _scale_output!(beta, C)
            mB, nB = size(B)
            mC, nC = size(C)
            _check_nontrans(transb, "dense operand")
            nB == nC || throw(ArgumentError("B and C must have the same number of columns."))
            if transa == 'N'
                return with_transposed(A) do Ar
                    sparse_gemm!('N', 'N', alpha, Ar, B, beta, C)
                end
            end
            queue = global_queue(context(C), device(C))

            # the handle describes Aᵀ, so for Aᴴ * B, use conj(Aᵀ * conj(B))
            if transa == 'C'
                iszero(beta) || (C .= conj.(C))
                B = conj.(B)
                α, β = conj(alpha), conj(beta)
            else
                α, β = alpha, beta
            end
            nrhs = size(B, 2)
            ldb = max(1, stride(B, 2))
            ldc = max(1, stride(C, 2))

            _clear_ignored_output!(beta, C)
            @sparse_call A $fname(sycl_queue(queue), 'C', 'N', 'N', α, sparse_matrix_handle(A), B, nrhs, ldb, β, C, ldc)

            if transa == 'C'
                C .= conj.(C)
            end
            return C
        end
    end
end

function sparse_optimize_gemm!(trans::Char, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    if trans == 'N'
        with_transposed(B -> sparse_optimize_gemm!('N', B), A)
        return A
    end
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_gemm(sycl_queue(queue), flip_trans(trans), sparse_matrix_handle(A))
    return A
end

function sparse_optimize_gemm!(trans::Char, transB::Char, nrhs::Int, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    if trans == 'N'
        with_transposed(B -> sparse_optimize_gemm!('N', transB, nrhs, B), A)
        return A
    end
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_gemm_advanced(sycl_queue(queue), 'C', flip_trans(trans), transB, sparse_matrix_handle(A), nrhs)
    return A
end

for (fname, elty) in ((:onemklSsparse_symv, :Float32),
                      (:onemklDsparse_symv, :Float64),
                      (:onemklCsparse_symv, :ComplexF32),
                      (:onemklZsparse_symv, :ComplexF64))
    @eval begin
        function sparse_symv!(uplo::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSR{$elty},
                              x::oneStridedVector{$elty},
                              beta::Number,
                              y::oneStridedVector{$elty})

            _mkl_empty(A) && return _scale_output!(beta, y)
            queue = global_queue(context(y), device(y))
            _clear_ignored_output!(beta, y)
            @sparse_call A $fname(sycl_queue(queue), uplo, alpha, sparse_matrix_handle(A), x, beta, y)
            y
        end
    end
end

for (fname, elty) in ((:onemklSsparse_symv, :Float32),
        (:onemklDsparse_symv, :Float64),
        (:onemklCsparse_symv, :ComplexF32),
        (:onemklZsparse_symv, :ComplexF64),
    )
    @eval begin
        function sparse_symv!(uplo::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSC{$elty},
                              x::oneStridedVector{$elty},
                              beta::Number,
                              y::oneStridedVector{$elty})

            _mkl_empty(A) && return _scale_output!(beta, y)
            queue = global_queue(context(y), device(y))
            _clear_ignored_output!(beta, y)
            @sparse_call A $fname(sycl_queue(queue), flip_uplo(uplo), alpha, sparse_matrix_handle(A), x, beta, y)
            y
        end
    end
end

for (fname, elty) in ((:onemklSsparse_trmv, :Float32),
                      (:onemklDsparse_trmv, :Float64),
                      (:onemklCsparse_trmv, :ComplexF32),
                      (:onemklZsparse_trmv, :ComplexF64))
    @eval begin
        function sparse_trmv!(uplo::Char,
                              trans::Char,
                              diag::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSR{$elty},
                              x::oneStridedVector{$elty},
                              beta::Number,
                              y::oneStridedVector{$elty})

            _mkl_empty(A) && return _empty_trmv!(diag, alpha, x, beta, y)
            queue = global_queue(context(y), device(y))
            _clear_ignored_output!(beta, y)
            @sparse_call A $fname(sycl_queue(queue), uplo, trans, diag, alpha, sparse_matrix_handle(A), x, beta, y)
            y
        end
    end
end

function sparse_optimize_trmv!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_trmv(sycl_queue(queue), uplo, trans, diag, sparse_matrix_handle(A))
    return A
end

# Special handling for CSC matrices since they are stored as transposed CSR
for (fname, elty) in (
        (:onemklSsparse_trmv, :Float32),
        (:onemklDsparse_trmv, :Float64),
        (:onemklCsparse_trmv, :ComplexF32),
        (:onemklZsparse_trmv, :ComplexF64),
    )
    @eval begin
        function sparse_trmv!(
                uplo::Char,
                trans::Char,
                diag::Char,
                alpha::Number,
                A::oneSparseMatrixCSC{$elty},
                x::oneStridedVector{$elty},
                beta::Number,
                y::oneStridedVector{$elty}
            )

            _mkl_empty(A) && return _empty_trmv!(diag, alpha, x, beta, y)
            # Intel oneAPI sparse trmv only supports nontrans operations.
            # Since CSC(A) is stored as CSR(A^T), we cannot map CSC operations
            # to CSR operations for triangular operations without transpose support.
            throw(
                ArgumentError(
                    "sparse_trmv! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                        "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                        "Convert to oneSparseMatrixCSR format instead."
                )
            )
        end
    end
end

function sparse_optimize_trmv!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    throw(
        ArgumentError(
            "sparse_optimize_trmv! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                "Convert to oneSparseMatrixCSR format instead."
        )
    )
end

for (fname, elty) in ((:onemklSsparse_trsv, :Float32),
                      (:onemklDsparse_trsv, :Float64),
                      (:onemklCsparse_trsv, :ComplexF32),
                      (:onemklZsparse_trsv, :ComplexF64))
    @eval begin
        function sparse_trsv!(uplo::Char,
                              trans::Char,
                              diag::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSR{$elty},
                              x::oneStridedVector{$elty},
                              y::oneStridedVector{$elty})

            _mkl_empty(A) && return _empty_trsm!(diag, A, alpha, 'N', x, y)
            queue = global_queue(context(y), device(y))
            if trans == 'C' && $elty <: Complex
                # oneMKL doesn't conjugate the diagonal, so solve A^T * conj(y) = conj(alpha * x)
                y .= conj.(alpha .* x)
                @sparse_call A $fname(sycl_queue(queue), uplo, 'T', diag, true, sparse_matrix_handle(A), y, y)
                y .= conj.(y)
            else
                @sparse_call A $fname(sycl_queue(queue), uplo, trans, diag, alpha, sparse_matrix_handle(A), x, y)
            end
            y
        end
    end
end

function sparse_optimize_trsv!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    # `sparse_trsv!` solves with the transpose
    trans == 'C' && eltype(A) <: Complex && (trans = 'T')
    @sparse_call A onemklXsparse_optimize_trsv(sycl_queue(queue), uplo, trans, diag, sparse_matrix_handle(A))
    return A
end

for (fname, elty) in (
        (:onemklSsparse_trsv, :Float32),
        (:onemklDsparse_trsv, :Float64),
        (:onemklCsparse_trsv, :ComplexF32),
        (:onemklZsparse_trsv, :ComplexF64),
    )
    @eval begin
        function sparse_trsv!(
                uplo::Char,
                trans::Char,
                diag::Char,
                alpha::Number,
                A::oneSparseMatrixCSC{$elty},
                x::oneStridedVector{$elty},
                y::oneStridedVector{$elty}
            )

            _mkl_empty(A) && return _empty_trsm!(diag, A, alpha, 'N', x, y)
            throw(
                ArgumentError(
                    "sparse_trsv! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                        "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                        "Convert to oneSparseMatrixCSR format instead."
                )
            )
        end
    end
end

function sparse_optimize_trsv!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    throw(
        ArgumentError(
            "sparse_optimize_trsv! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                "Convert to oneSparseMatrixCSR format instead."
        )
    )
end

for (fname, elty) in ((:onemklSsparse_trsm, :Float32),
                      (:onemklDsparse_trsm, :Float64),
                      (:onemklCsparse_trsm, :ComplexF32),
                      (:onemklZsparse_trsm, :ComplexF64))
    @eval begin
        function sparse_trsm!(uplo::Char,
                              transA::Char,
                              transX::Char,
                              diag::Char,
                              alpha::Number,
                              A::oneSparseMatrixCSR{$elty},
                              X::oneStridedMatrix{$elty},
                              Y::oneStridedMatrix{$elty})

            _mkl_empty(A) && return _empty_trsm!(diag, A, alpha, transX, X, Y)
            _check_nontrans(transA, "sparse matrix")
            _check_nontrans(transX, "dense operand")
            mX, nX = size(X)
            mY, nY = size(Y)
            mX == mY || throw(ArgumentError("X and Y must have the same number of rows."))
            nX == nY || throw(ArgumentError("X and Y must have the same number of columns."))
            nrhs = size(X, 2)
            ldx = max(1,stride(X,2))
            ldy = max(1,stride(Y,2))
            queue = global_queue(context(Y), device(Y))
            @sparse_call A $fname(sycl_queue(queue), 'C', transA, transX, uplo, diag, alpha, sparse_matrix_handle(A), X, nrhs, ldx, Y, ldy)
            Y
        end
    end
end

function sparse_optimize_trsm!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_trsm(sycl_queue(queue), uplo, trans, diag, sparse_matrix_handle(A))
    return A
end

function sparse_optimize_trsm!(uplo::Char, trans::Char, diag::Char, nrhs::Int, A::oneSparseMatrixCSR)
    _mkl_empty(A) && return A
    queue = global_queue(context(A.nzVal), device(A.nzVal))
    @sparse_call A onemklXsparse_optimize_trsm_advanced(sycl_queue(queue), 'C', uplo, trans, diag, sparse_matrix_handle(A), nrhs)
    return A
end

# Only transA = 'N' is supported with oneSparseMatrixCSR.
# We can't use any trick to support sparse "trsm" for oneSparseMatrixCSC.
for (fname, elty) in (
        (:onemklSsparse_trsm, :Float32),
        (:onemklDsparse_trsm, :Float64),
        (:onemklCsparse_trsm, :ComplexF32),
        (:onemklZsparse_trsm, :ComplexF64),
    )
    @eval begin
        function sparse_trsm!(
                uplo::Char,
                transA::Char,
                transX::Char,
                diag::Char,
                alpha::Number,
                A::oneSparseMatrixCSC{$elty},
                X::oneStridedMatrix{$elty},
                Y::oneStridedMatrix{$elty}
            )

            _mkl_empty(A) && return _empty_trsm!(diag, A, alpha, transX, X, Y)
            # Intel oneAPI sparse trsm only supports nontrans operations for the matrix A.
            # Since CSC(A) is stored as CSR(A^T), we cannot map CSC operations
            # to CSR operations for triangular solve operations without transpose support.
            throw(
                ArgumentError(
                    "sparse_trsm! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                        "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                        "Convert to oneSparseMatrixCSR format instead."
                )
            )
        end
    end
end

function sparse_optimize_trsm!(uplo::Char, trans::Char, diag::Char, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    throw(
        ArgumentError(
            "sparse_optimize_trsm! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                "Convert to oneSparseMatrixCSR format instead."
        )
    )
end

function sparse_optimize_trsm!(uplo::Char, trans::Char, diag::Char, nrhs::Int, A::oneSparseMatrixCSC)
    _mkl_empty(A) && return A
    throw(
        ArgumentError(
            "sparse_optimize_trsm! is not supported for oneSparseMatrixCSC due to Intel oneAPI limitations. " *
                "Intel sparse library only supports nontrans operations for triangular matrix operations. " *
                "Convert to oneSparseMatrixCSR format instead."
        )
    )
end
