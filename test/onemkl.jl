using oneAPI
using oneAPI.oneMKL: band, bandex, oneSparseMatrixCSR, oneSparseMatrixCOO, oneSparseMatrixCSC, oneSparseVector

using SparseArrays
using LinearAlgebra

m = 20
n = 35
k = 13

# CSC construction requires a support library built against oneMKL 2025.3+ (wide sparse ABI)
csc_supported = oneMKL.csc_supported()
csr_csc_matrices = csc_supported ? (oneSparseMatrixCSR, oneSparseMatrixCSC) :
    (oneSparseMatrixCSR,)
coo_csr_csc_matrices = csc_supported ? (oneSparseMatrixCOO, oneSparseMatrixCSR, oneSparseMatrixCSC) :
    (oneSparseMatrixCOO, oneSparseMatrixCSR)

@testset "Version" begin
    version_onemkl = oneMKL.version()
    @test version_onemkl ≥ v"2025.2.0"
end

############################################################################################
@testset "level 1" begin
    @testset for T in intersect(eltypes, [Float32, Float64, ComplexF32, ComplexF64])
        @testset "copy" begin
            A = oneArray(rand(T, m))
            B = oneArray{T}(undef, m)
            oneMKL.copy!(m,A,B)
            @test Array(A) == Array(B)
        end

        @testset "axpy" begin
            alpha = rand(T)
            @test testf(axpy!, alpha, rand(T,m), rand(T,m))
        end

        @testset "axpby" begin
            alpha = rand(T)
            beta = rand(T)
            @test testf(axpby!, alpha, rand(T,m), beta, rand(T,m))
        end

        @testset "rotate" begin
            @test testf(rotate!, rand(T, m), rand(T, m), rand(real(T)), rand(real(T)))
            @test testf(rotate!, rand(T, m), rand(T, m), rand(real(T)), rand(T))
        end

        @testset "reflect" begin
            @test testf(reflect!, rand(T, m), rand(T, m), rand(real(T)), rand(real(T)))
            @test testf(reflect!, rand(T, m), rand(T, m), rand(real(T)), rand(T))
        end

        @testset "scal" begin
            # Test scal primitive [alpha/x: F32, F64, CF32, CF64]
            alpha = rand(T,1)
            @test testf(rmul!, rand(T,m), alpha[1])

            # Test scal primitive [alpha - F32, F64, x - CF32, CF64]
            A = rand(T,m)
            gpuA = oneArray(A)
            if T === ComplexF32
                alphaf32 = rand(Float32, 1)
                oneMKL.scal!(m, alphaf32[1], gpuA)
                @test Array(A .* alphaf32[1]) ≈ Array(gpuA)
            end

            if T === ComplexF64
                alphaf64 = rand(Float64, 1)
                oneMKL.scal!(m, alphaf64[1], gpuA)
                @test Array(A .* alphaf64[1]) ≈ Array(gpuA)
            end
        end

        @testset "nrm2" begin
            @test testf(norm, rand(T,m))
        end

        @testset "iamax/iamin" begin
            a = convert.(T, [1.0, 2.0, -0.8, 5.0, 3.0])
            ca = oneArray(a)
            @test BLAS.iamax(a) == oneMKL.iamax(ca)
            @test oneMKL.iamin(ca) == 3
        end

        @testset "swap" begin
            x = rand(T, m)
            y = rand(T, m)
            dx = oneArray(x)
            dy = oneArray(y)
            oneMKL.swap!(m, dx, dy)
            @test Array(dx) == y
            @test Array(dy) == x
        end

        @testset "dot" begin
            @test testf(dot, rand(T,m), rand(T,m))
            if T == ComplexF32 || T == ComplexF64
                @test testf(oneMKL.dotu, m,
                            oneArray(rand(T,m)),
                            oneArray(rand(T,m)))
            end
        end

        @testset "asum" begin
            @test testf(BLAS.asum, rand(T,m))

        end
    end

    @testset for T in [Float16, ComplexF16]
        alpha = rand(T,1)
        A = oneArray(rand(T, m))
        B = oneArray{T}(undef, m)
        oneMKL.copy!(m,A,B)
        @test Array(A) == Array(B)

        @test testf(axpy!, alpha[1], rand(T,m), rand(T,m))
        @test testf(norm, rand(T,m))
        @test testf(dot, rand(T, m), rand(T, m))
        @test testf(*, transpose(rand(T, m)), rand(T,m))
        @test testf(*, rand(T, m)', rand(T,m))
        @test testf(rmul!, rand(T,m), alpha[1])

        if T <: ComplexF16
            @test testf(dot, rand(T, m), rand(T, m))
            x = rand(T, m)
            y = rand(T, m)
            dx = oneArray(x)
            dy = oneArray(y)
            dz = dot(dx, dy)
            z = dot(x, y)
            @test dz ≈ z
        end
    end
end

# BLAS-1 methods on a view of a matrix that skips rows cannot pass it to oneMKL as a
# vector, and fall back to generic code (#712)
@testset "views oneMKL can't address as a vector" begin
    A, B = rand(Float32, 3, 4), rand(Float32, 3, 4)
    dA, dB = oneArray(A), oneArray(B)
    rows(X) = view(X, 1:2, :)
    @test norm(rows(dA)) ≈ norm(rows(A))
    for f! in ((x, y) -> rmul!(x, 2f0),
               (x, y) -> axpy!(2f0, y, x),
               (x, y) -> axpby!(2f0, y, 3f0, x),
               (x, y) -> rotate!(x, y, 0.5f0, 0.25f0),
               (x, y) -> reflect!(x, y, 0.5f0, 0.25f0))
        a, b, da, db = copy(A), copy(B), copy(dA), copy(dB)
        f!(vec(rows(a)), vec(rows(b)))
        f!(rows(da), rows(db))
        @test Array(da) ≈ a
        @test Array(db) ≈ b
    end

    # BLAS pairs elements linearly, so the shapes needn't match: a contiguous view of a
    # matrix with a vector, and a row-skipping view with a vector
    C = rand(Float32, 2, 4); v = rand(Float32, 8)
    dC, dv = oneArray(C), oneArray(v)
    @test Array(axpy!(2f0, view(dC, :, :), copy(dv))) ≈ axpy!(2f0, vec(C), copy(v))
    @test Array(axpy!(2f0, view(dA, 1:2, :), copy(dv))) ≈ axpy!(2f0, vec(A[1:2, :]), copy(v))
    @test Array(axpby!(2f0, view(dA, 1:2, :), 3f0, copy(dv))) ≈ axpby!(2f0, vec(A[1:2, :]), 3f0, copy(v))
    dst = view(copy(dA), 1:2, :)
    @test axpy!(2f0, view(dC, 1:2, 1:4), dst) === dst
    @test axpby!(2f0, view(dC, 1:2, 1:4), 3f0, dst) === dst

    # ComplexF16 is computed in ComplexF32 and written back
    if ComplexF16 in eltypes
        x, y = rand(ComplexF16, m), rand(ComplexF16, m)
        dx, dy = oneArray(x), oneArray(y)
        oneMKL.axpy!(m ÷ 2, ComplexF16(2), view(dx, 1:2:m), view(dy, 1:2:m))
        axpy!(ComplexF16(2), view(x, 1:2:m), view(y, 1:2:m))
        @test Array(dy) ≈ y
        oneMKL.scal!(m ÷ 2, 3f0, view(dx, 1:2:m))
        rmul!(view(x, 1:2:m), 3f0)
        @test Array(dx) ≈ x
    end
end

# BLAS walks a negative increment from the lowest address (#712)
@testset "negative strides $T" for T in intersect(eltypes, [Float16, ComplexF16, Float32, Float64, ComplexF32, ComplexF64])
    rev(a) = view(a, lastindex(a):-2:1)
    fwd(a) = view(a, 1:2:lastindex(a))
    x, y = rand(T, m), rand(T, m)
    dx, dy = oneArray(x), oneArray(y)

    @test norm(rev(dx)) ≈ norm(rev(x))
    @test dot(rev(dx), fwd(dy)) ≈ dot(rev(x), fwd(y))
    @test dot(rev(dx), rev(dy)) ≈ dot(rev(x), rev(y))
    if T <: oneMKL.onemklFloat
        @test BLAS.asum(rev(dx)) ≈ BLAS.asum(rev(x))
        # BLAS compares |re| + |im|
        @test oneMKL.iamax(rev(dx)) == argmax(abs.(real.(rev(x))) .+ abs.(imag.(rev(x))))
        @test oneMKL.iamin(rev(dx)) == argmin(abs.(real.(rev(x))) .+ abs.(imag.(rev(x))))
        # the first of several extrema, in the view's order, and 0 for an empty vector
        ties = oneArray(T[9, 1, 9, 1])
        @test oneMKL.iamax(view(ties, 4:-1:1)) == 2
        @test oneMKL.iamin(view(ties, 4:-1:1)) == 1
        @test oneMKL.iamax(view(ties, 1:-1:2)) == 0
        @test oneMKL.iamin(view(ties, 1:-1:2)) == 0
    end

    # the LinearAlgebra methods for axpy! and rmul! don't cover ComplexF16
    fs = Any[]
    T <: Union{Float16, oneMKL.onemklFloat} && push!(fs, (x, y) -> axpy!(T(2), rev(x), fwd(y)),
                                                        (x, y) -> axpy!(T(2), fwd(x), rev(y)),
                                                        (x, y) -> rmul!(rev(y), T(3)))
    if T <: oneMKL.onemklFloat
        c, s = rand(real(T)), rand(T)
        push!(fs, (x, y) -> axpby!(T(2), rev(x), T(3), rev(y)),
                  (x, y) -> rotate!(rev(y), fwd(x), c, s),
                  (x, y) -> reflect!(rev(y), fwd(x), c, s))
    end
    for f! in fs
        a, b, da, db = copy(x), copy(y), copy(dx), copy(dy)
        f!(a, b)
        f!(da, db)
        @test Array(da) ≈ a
        @test Array(db) ≈ b
    end

    if T <: oneMKL.onemklFloat
        a, da = copy(y), copy(dy)
        copyto!(fwd(a), rev(x))
        oneMKL.copy!(m ÷ 2, rev(dx), fwd(da))
        @test Array(da) == a

        a, b, da, db = copy(x), copy(y), copy(dx), copy(dy)
        a[1:2:end], b[end:-2:1] = b[end:-2:1], a[1:2:end]
        oneMKL.swap!(m ÷ 2, fwd(da), rev(db))
        @test Array(da) == a
        @test Array(db) == b
    end
end

@testset "level 2" begin
    @testset for T in intersect(eltypes, [Float32, Float64, ComplexF32, ComplexF64])
        alpha = rand(T)
        beta = rand(T)

        @testset "gemv" begin
            @test testf(*, rand(T, m, n), rand(T, n))
            @test testf(*, transpose(rand(T, m, n)), rand(T, m))
            @test testf(*, rand(T, m, n)', rand(T, m))
            x = rand(T, m)
            A = rand(T, m, m + 1 )
            y = rand(T, m)
            dx = oneArray(x)
            dA = oneArray(A)
            dy = oneArray(y)
            @test_throws DimensionMismatch mul!(dy, dA, dx)
            A = rand(T, m + 1, m )
            dA = oneArray(A)
            @test_throws DimensionMismatch mul!(dy, dA, dx)
            x = rand(T, m)
            A = rand(T, n, m)
            dx = oneArray(x)
            dA = oneArray(A)
            alpha = rand(T)
            dy = oneMKL.gemv('N', alpha, dA, dx)
            hy = collect(dy)
            @test hy ≈ alpha * A * x
            dy = oneMKL.gemv('N', dA, dx)
            hy = collect(dy)
            @test hy ≈ A * x
        end

        @testset "banded methods" begin
            # bands
            ku = 2
            kl = 3
            # generate banded matrix
            A = rand(T, m,n)
            A = bandex(A, kl, ku)

            # get packed format
            Ab = band(A, kl, ku)
            d_Ab = oneArray(Ab)
            x = rand(T, n)
            d_x = oneArray(x)
            synchronize()

            @testset "gbmv!" begin
                # Test: y = alpha * A * x + beta * y
                y = rand(T, m)
                d_y = oneArray(y)
                synchronize()
                oneMKL.gbmv!('N', m, kl, ku, alpha, d_Ab, d_x, beta, d_y)
                BLAS.gbmv!('N', m, kl, ku, alpha, Ab, x, beta, y)
                h_y = Array(d_y)
                @test y ≈ h_y

                # Test: y = alpha * transpose(A) * x + beta * y
                x = rand(T, n)
                d_x = oneArray(x)
                y = rand(T,m)
                d_y = oneArray(y)
                synchronize()
                oneMKL.gbmv!('T', m, kl, ku, alpha, d_Ab, d_y, beta, d_x)
                BLAS.gbmv!('T', m, kl, ku, alpha, Ab, y, beta, x)
                h_x = Array(d_x)
                @test x ≈ h_x

                # Test: y = alpha * A'*x + beta * y
                x = rand(T,n)
                d_x = oneArray(x)
                y = rand(T,m)
                d_y = oneArray(y)
                synchronize()
                oneMKL.gbmv!('C', m, kl, ku, alpha, d_Ab, d_y, beta, d_x)
                BLAS.gbmv!('C', m, kl, ku, alpha, Ab, y, beta, x)
                h_x = Array(d_x)
                @test x ≈ h_x

                # Test: alpha=1 version without y
                d_y = oneMKL.gbmv('N', m, kl, ku, d_Ab, d_x)
                y = BLAS.gbmv('N', m, kl, ku, Ab, x)
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "gbmv" begin
                # test y = alpha*A*x
                x = rand(T,n)
                d_x = oneArray(x)
                d_y = oneMKL.gbmv('N', m, kl, ku, alpha, d_Ab, d_x)
                y = zeros(T,m)
                y = BLAS.gbmv('N',m,kl,ku,alpha,Ab,x)
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            A = rand(T,m,m)
            A = A + A'
            nbands = 3
            @test m >= 1+nbands
            A = bandex(A,nbands,nbands)
            # convert to 'upper' banded storage format
            AB = band(A,0,nbands)
            # construct x
            x = rand(T,m)
            d_AB = oneArray(AB)
            d_x = oneArray(x)
            if T <:Union{ComplexF32,ComplexF64}
                @testset "hbmv!" begin
                    y = rand(T,m)
                    d_y = oneArray(y)
                    # hbmv!
                    oneMKL.hbmv!('U',nbands,alpha,d_AB,d_x,beta,d_y)
                    y = alpha*(A*x) + beta*y
                    # compare
                    h_y = Array(d_y)
                    @test y ≈ h_y
                end
                @testset "hbmv" begin
                    d_y = oneMKL.hbmv('U',nbands,d_AB,d_x)
                    y = A*x
                    # compare
                    h_y = Array(d_y)
                    @test y ≈ h_y
                end
            else
                @testset "sbmv!" begin
                    y = rand(T,m)
                    d_y = oneArray(y)
                    # sbmv!
                    oneMKL.sbmv!('U',nbands,alpha,d_AB,d_x,beta,d_y)
                    y = alpha*(A*x) + beta*y
                    # compare
                    h_y = Array(d_y)
                    @test y ≈ h_y
                end
                @testset "sbmv" begin
                    d_y = oneMKL.sbmv('U',nbands,d_AB,d_x)
                    y = A*x
                    # compare
                    h_y = Array(d_y)
                    @test y ≈ h_y
                end
            end
            # generate triangular matrix
            A = rand(T,m,m)
            # restrict to 3 bands
            nbands = 3
            @test m >= 1+nbands
            A = bandex(A,0,nbands)
            # convert to 'upper' banded storage format
            AB = band(A,0,nbands)
            d_AB = oneArray(AB)
            @testset "tbmv!" begin
                y = rand(T, m)
                # move to host
                d_y = oneArray(y)
                # tbmv!
                oneMKL.tbmv!('U','N','N',nbands,d_AB,d_y)
                y = A*y
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end
            @testset "tbmv" begin
                # tbmv
                d_y = oneMKL.tbmv('U','N','N',nbands,d_AB,d_x)
                y = A*x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

        end

        @testset "ger!" begin
            A = rand(T,m,m)
            x = rand(T,m)
            y = rand(T,m)
            dA = oneArray(A)
            dx = oneArray(x)
            dy = oneArray(y)
            # perform rank one update
            dB = copy(dA)
            oneMKL.ger!(alpha,dx,dy,dB)
            B = (alpha*x)*y' + A
            # move to host and compare
            hB = Array(dB)
            @test B ≈ hB
        end

        @testset "Triangular" begin
            @testset "trmv!" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = copy(dx)
                # execute trmv!
                oneMKL.trmv!('U','N','N',dA,d_y)
                y = A*x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "trmv" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = copy(dx)
                d_y = oneMKL.trmv('U','N','N',dA,dx)
                y = A*x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "trsv!" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = copy(dx)
                # execute trsv!
                oneMKL.trsv!('U','N','N',dA,d_y)
                y = A\x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "trsv" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = oneMKL.trsv('U','N','N',dA,dx)
                y = A\x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "trsv (adjoint)" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = oneMKL.trsv('U','C','N',dA,dx)
                y = adjoint(A)\x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end

            @testset "trsv (transpose)" begin
                sA = rand(T,m,m)
                sA = sA + transpose(sA)
                A = triu(sA)
                dA = oneArray(A)
                x = rand(T, m)
                dx = oneArray(x)
                d_y = oneMKL.trsv('U','T','N',dA,dx)
                y = transpose(A)\x
                # compare
                h_y = Array(d_y)
                @test y ≈ h_y
            end
        end
    end

    @testset for T in intersect(eltypes, [ComplexF32, ComplexF64])
        alpha = rand(T)
        beta = rand(T)
        @testset "hemv!" begin
            A = rand(T,m,n)
            dA = oneArray(A)
            sA = rand(T,m,m)
            sA = sA + transpose(sA)
            dsA = oneArray(sA)
            hA = rand(T,m,m)
            hA = hA + hA'
            dhA = oneArray(hA)
            x = rand(T,m)
            dx = oneArray(x)
            y = rand(T,m)
            dy = oneArray(y)
            synchronize()

            # execute on host
            BLAS.hemv!('U',alpha,hA,x,beta,y)
            # execute on device
            oneMKL.hemv!('U',alpha,dhA,dx,beta,dy)

            # compare results
            hy = Array(dy)
            @test y ≈ hy
        end

        @testset "hemv" begin
            A = rand(T,m,n)
            dA = oneArray(A)
            sA = rand(T,m,m)
            sA = sA + transpose(sA)
            dsA = oneArray(sA)
            hA = rand(T,m,m)
            hA = hA + hA'
            dhA = oneArray(hA)
            x = rand(T,m)
            dx = oneArray(x)
            y = rand(T,m)
            dy = oneArray(y)
            synchronize()

            y = BLAS.hemv('U',hA,x)
            # execute on device
            dy = oneMKL.hemv('U',dhA,dx)
            # compare results
            hy = Array(dy)
            @test y ≈ hy
        end

        @testset "her!" begin
            A = rand(T,m,n)
            dA = oneArray(A)
            sA = rand(T,m,m)
            sA = sA + transpose(sA)
            dsA = oneArray(sA)
            hA = rand(T,m,m)
            hA = hA + hA'
            dhA = oneArray(hA)
            x = rand(T,m)
            dx = oneArray(x)
            dB = copy(dhA)
            # perform rank one update
            oneMKL.her!('U',real(alpha),dx,dB)
            B = (real(alpha)*x)*x' + hA
            # move to host and compare upper triangles
            hB = Array(dB)
            B = triu(B)
            hB = triu(hB)
            @test B ≈ hB
        end

        @testset "her2!" begin
            A = rand(T,m,n)
            dA = oneArray(A)
            sA = rand(T,m,m)
            sA = sA + transpose(sA)
            dsA = oneArray(sA)
            hA = rand(T,m,m)
            hA = hA + hA'
            dhA = oneArray(hA)
            x = rand(T,m)
            dx = oneArray(x)
            y = rand(T,m)
            dy = oneArray(y)
            dB = copy(dhA)
            oneMKL.her2!('U',real(alpha),dx,dy,dB)
            B = (real(alpha)*x)*y' + y*(real(alpha)*x)' + hA
            # move to host and compare upper triangles
            hB = Array(dB)
            B = triu(B)
            hB = triu(hB)
            @test B ≈ hB
        end
    end

    @testset "symmetric" begin
        @testset for T in intersect(eltypes, [Float32, Float64])
            alpha = rand(T)
            beta = rand(T)
            A = rand(T,m,m)
            A = A + A'
            nbands = 3
            @test m >= 1+nbands
            A = bandex(A,nbands,nbands)
            # convert to 'upper' banded storage format
            AB = band(A,0,nbands)
            # construct x
            x = rand(T,m)
            d_AB = oneArray(AB)
            d_x = oneArray(x)
            @testset "symv tests" begin
                x = rand(T,m)
                sA = rand(T, m, m)
                sA = sA + transpose(sA)
                dsA = oneArray(sA)
                dx = oneArray(x)
                synchronize()

                @testset "symv!" begin
                    # generate vectors
                    y = rand(T,m)
                    # copy to device
                    dy = oneArray(y)
                    synchronize()
                    # execute on host
                    BLAS.symv!('U',alpha,sA,x,beta,y)
                    # execute on device
                    oneMKL.symv!('U',alpha,dsA,dx,beta,dy)
                    # compare results
                    hy = Array(dy)
                    @test y ≈ hy
                end

                @testset "symv" begin
                    y = BLAS.symv('U',sA,x)
                    # execute on device
                    dy = oneMKL.symv('U',dsA,dx)
                    # compare results
                    hy = Array(dy)
                    @test y ≈ hy
                end
            end

            @testset "syr!" begin
                x = rand(T,m)
                sA = rand(T, m, m)
                sA = sA + transpose(sA)
                dsA = oneArray(sA)
                dx = oneArray(x)
                dB = copy(dsA)
                oneMKL.syr!('U',alpha,dx,dB)
                B = (alpha*x)*transpose(x) + sA
                # move to host and compare upper triangles
                hB = Array(dB)
                B = triu(B)
                hB = triu(hB)
                @test B ≈ hB
            end
        end
    end
end

@testset "level 3" begin
    @testset for T in intersect(eltypes, [Float32, Float64, ComplexF32, ComplexF64])
        alpha = rand(T)
        beta = rand(T)
        B = rand(T,m,n)
        C = rand(T,m,n)
        Bbad = rand(T,m+1,n+1)
        d_B = oneArray(B)
        d_C = oneArray(C)
        d_Bbad = oneArray(Bbad)
        sA = rand(T,m,m)
        sA = sA + transpose(sA)
        dsA = oneArray(sA)

        @testset "symm!" begin
            oneMKL.symm!('L','U',alpha,dsA,d_B,beta,d_C)
            C = (alpha*sA)*B + beta*C
            # compare
            h_C = Array(d_C)
            @test C ≈ h_C
            @test_throws DimensionMismatch oneMKL.symm!('L','U',alpha,dsA,d_Bbad,beta,d_C)
        end

        @testset "symm" begin
            d_C = oneMKL.symm('L','U',dsA,d_B)
            C = sA*B
            # compare
            h_C = Array(d_C)
            @test C ≈ h_C
            @test_throws DimensionMismatch oneMKL.symm('L','U',dsA,d_Bbad)
        end

        @testset "syrk" begin
            A = rand(T,m,k)
            d_A = oneArray(A)
            d_C = oneMKL.syrk('U','N',d_A)
            C = A*transpose(A)
            C = triu(C)
            # move to host and compare
            h_C = Array(d_C)
            h_C = triu(C)
            @test C ≈ h_C
        end

        A = rand(T,m,k)
        B = rand(T,m,k)
        Bbad = rand(T,m+1,k+1)
        C = rand(T,m,m)
        C = C + transpose(C)
        # move to device
        d_A = oneArray(A)
        d_B = oneArray(B)
        d_Bbad = oneArray(Bbad)
        d_C = oneArray(C)
        @testset "syr2k!" begin
            # compute
            C = alpha*(A*transpose(B) + B*transpose(A)) + beta*C
            oneMKL.syr2k!('U','N',alpha,d_A,d_B,beta,d_C)
            # move back to host and compare
            C = triu(C)
            h_C = Array(d_C)
            h_C = triu(h_C)
            @test C ≈ h_C
            @test_throws DimensionMismatch oneMKL.syr2k!('U','N',alpha,d_A,d_Bbad,beta,d_C)
        end

        @testset "syr2k" begin
            C = alpha*(A*transpose(B) + B*transpose(A))
            d_C = oneMKL.syr2k('U','N',alpha,d_A,d_B)
            # move back to host and compare
            C = triu(C)
            h_C = Array(d_C)
            h_C = triu(h_C)
            @test C ≈ h_C
        end

        @testset "trmm!" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*A*B
            oneMKL.trmm!('L','U','N','N',alpha,dA,dB)
            # move to host and compare
            h_C = Array(dB)
            @test C ≈ h_C

            dB = oneArray(B)  # the in-place call above overwrote dB
            C = rand(T,m,n)
            dC = oneArray(C)
            beta = rand(T)
            oneMKL.trmm!('L','U','N','N',alpha,beta,dA,dB,dC)
            h_C = Array(dC)
            D = alpha*A*B + beta*C
            @test D ≈ h_C
            @test B == Array(dB)

            # with beta = 0, the contents of C must not matter
            dC = oneArray(fill(T(NaN), m, n))
            oneMKL.trmm!('L','U','N','N',alpha,dA,dB,dC)
            @test alpha*A*B ≈ Array(dC)
        end

        @testset "right trmm!" begin
            A = rand(T,m,m)
            B = triu(rand(T, m, m))
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*A*B
            dC = copy(dA)
            oneMKL.trmm!('R','U','N','N',alpha,dB,dC)
            @test C ≈ Array(dC)

            C = rand(T,m,m)
            dC = oneArray(C)
            beta = rand(T)
            oneMKL.trmm!('R','U','T','N',alpha,beta,dB,dA,dC)
            h_C = Array(dC)
            D = alpha*A*transpose(B) + beta*C
            @test D ≈ h_C
        end

        @testset "trmm" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*A*B
            dC = oneMKL.trmm('L','U','N','N',alpha,dA,dB)
            # move to host and compare
            h_C = Array(dC)
            @test C ≈ h_C
        end

        @testset "left trsm!" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*(A\B)
            dC = copy(dB)
            oneMKL.trsm!('L','U','N','N',alpha,dA,dC)
            @test C ≈ Array(dC)

            C = rand(T,m,n)
            dC = oneArray(C)
            beta = rand(T)
            oneMKL.trsm!('L','U','N','N',alpha,beta,dA,dB,dC)
            h_C = Array(dC)
            D = alpha*(A\B) + beta*C
            @test D ≈ h_C
            @test B == Array(dB)

            # with beta = 0, the contents of C must not matter
            dC = oneArray(fill(T(NaN), m, n))
            oneMKL.trsm!('L','U','N','N',alpha,dA,dB,dC)
            @test alpha*(A\B) ≈ Array(dC)

            # C may be B itself
            dC = copy(dB)
            oneMKL.trsm!('L','U','N','N',alpha,beta,dA,dC,dC)
            @test alpha*(A\B) + beta*B ≈ Array(dC)
            dC = copy(dB)
            oneMKL.trsm!('L','U','N','N',alpha,zero(T),dA,dC,dC)
            @test alpha*(A\B) ≈ Array(dC)

            # C partially overlapping B
            for b in (zero(T), beta)
                dP = oneArray(hcat(B, C[:, 1]))
                P = Array(dP)
                oneMKL.trsm!('L','U','N','N',alpha,b,dA,view(dP,:,1:n),view(dP,:,2:n+1))
                @test alpha*(A\P[:,1:n]) + b*P[:,2:n+1] ≈ Array(dP)[:,2:n+1]
            end

            # C with a row stride oneMKL can't address; with beta = 0, its contents must not
            # matter either
            for b in (zero(T), beta)
                dP = oneArray(fill(T(NaN), 2m, n))
                Cv = iszero(b) ? fill(T(Inf), m, n) : Array(dC)
                dP[1:2:end, :] = oneArray(Cv)
                oneMKL.trsm!('L','U','N','N',alpha,b,dA,dB,view(dP,1:2:2m,:))
                @test (iszero(b) ? alpha*(A\B) : alpha*(A\B) + b*Cv) ≈ Array(dP)[1:2:end,:]
                @test all(isnan, Array(dP)[2:2:end,:])
            end

            # the temporaries are allocated with the operands, not in the task's context, and
            # their stream is done when the call returns, as the task doesn't wait for it
            ctx = oneL0.ZeContext(oneAPI.driver())
            s = oneAPI.global_stream(context(dA), oneAPI.device(dA))
            for b in (zero(T), beta)
                dC = oneArray(C)
                synchronize()
                task_local_storage(:ZeContext, ctx) do
                    oneMKL.trsm!('L','U','N','N',alpha,b,dA,dB,dC)
                end
                @test Base.isdone(s.immediate) && Base.isdone(oneAPI.stream_queue(s))
                @test alpha*(A\B) + b*C ≈ Array(dC)
            end
        end

        @testset "left trsm" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*(A\B)
            dC = oneMKL.trsm('L','U','N','N',alpha,dA,dB)
            @test C ≈ Array(dC)
        end

        @testset "left trsm (adjoint)" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*(adjoint(A)\B)
            dC = oneMKL.trsm('L','U','C','N',alpha,dA,dB)
            @test C ≈ Array(dC)
        end

        @testset "left trsm (transpose)" begin
            A = triu(rand(T, m, m))
            B = rand(T,m,n)
            dA = oneArray(A)
            dB = oneArray(B)
            C = alpha*(transpose(A)\B)
            dC = oneMKL.trsm('L','U','T','N',alpha,dA,dB)
            @test C ≈ Array(dC)
        end

        let A = rand(T, m,m), B = triu(rand(T, m, m)), alpha = rand(T)
            dA = oneArray(A)
            dB = oneArray(B)

            @testset "right trsm!" begin
                C = alpha*(A/B)
                dC = copy(dA)
                oneMKL.trsm!('R','U','N','N',alpha,dB,dC)
                @test C ≈ Array(dC)

                C = rand(T,m,m)
                dC = oneArray(C)
                beta = rand(T)
                oneMKL.trsm!('R','U','N','N',alpha,beta,dB,dA,dC)
                h_C = Array(dC)
                D = alpha*(A/B) + beta*C
                @test D ≈ h_C
            end

            @testset "right trsm! (rectangular)" begin
                R = rand(T, n, m)
                dR = oneArray(R)
                dC = oneArray(fill(T(NaN), n, m))
                oneMKL.trsm!('R','U','N','N',alpha,zero(T),dB,dR,dC)
                @test alpha*(R/B) ≈ Array(dC)
                @test R == Array(dR)
            end

            @testset "right trsm" begin
                C = alpha*(A/B)
                dC = oneMKL.trsm('R','U','N','N',alpha,dB,dA)
                @test C ≈ Array(dC)
            end
            @testset "right trsm (adjoint)" begin
                C = alpha*(A/adjoint(B))
                dC = oneMKL.trsm('R','U','C','N',alpha,dB,dA)
                @test C ≈ Array(dC)
            end
            @testset "right trsm (transpose)" begin
                C = alpha*(A/transpose(B))
                dC = oneMKL.trsm('R','U','T','N',alpha,dB,dA)
                @test C ≈ Array(dC)
            end
        end
        if T <:Union{ComplexF32,ComplexF64}
            @testset "hemm!" begin
                B = rand(T,m,n)
                C = rand(T,m,n)
                d_B = oneArray(B)
                d_C = oneArray(C)
                hA = rand(T,m,m)
                hA = hA + hA'
                dhA = oneArray(hA)
                # compute
                C = alpha*(hA*B) + beta*C
                oneMKL.hemm!('L','L',alpha,dhA,d_B,beta,d_C)
                # move to host and compare
                h_C = Array(d_C)
                @test C ≈ h_C
            end

            @testset "hemm" begin
                B = rand(T,m,n)
                C = rand(T,m,n)
                d_B = oneArray(B)
                d_C = oneArray(C)
                hA = rand(T,m,m)
                hA = hA + hA'
                dhA = oneArray(hA)

                C = hA*B
                d_C = oneMKL.hemm('L','U',dhA,d_B)
                # move to host and compare
                h_C = Array(d_C)
                @test C ≈ h_C
            end

            @testset "herk!" begin
                B = rand(T,m,n)
                C = rand(T,m,n)
                d_B = oneArray(B)
                d_C = oneArray(C)
                hA = rand(T,m,m)
                hA = hA + hA'
                dhA = oneArray(hA)
                A = rand(T,m,k)
                d_A = oneArray(A)
                d_C = oneArray(dhA)
                oneMKL.herk!('U','N',real(alpha),d_A,real(beta),d_C)
                C = real(alpha)*(A*A') + real(beta)*hA
                C = triu(C)
                # move to host and compare
                h_C = Array(d_C)
                h_C = triu(C)
                @test C ≈ h_C
            end

            @testset "herk" begin
                B = rand(T,m,n)
                C = rand(T,m,n)
                d_B = oneArray(B)
                d_C = oneArray(C)
                hA = rand(T,m,m)
                hA = hA + hA'
                dhA = oneArray(hA)
                A = rand(T,m,k)
                d_A = oneArray(A)
                d_C = oneMKL.herk('U','N',d_A)
                C = A*A'
                C = triu(C)
                # move to host and compare
                h_C = Array(d_C)
                h_C = triu(C)
                @test C ≈ h_C
            end

            @testset "her2k!" begin
                A = rand(T,m,k)
                B = rand(T,m,k)
                Bbad = rand(T,m+1,k+1)
                C = rand(T,m,m)
                C = C + transpose(C)
                # move to device
                d_A = oneArray(A)
                d_B = oneArray(B)
                d_Bbad = oneArray(Bbad)
                d_C = oneArray(C)
                elty1 = T
                elty2 = real(T)
                # generate parameters
                α = rand(elty1)
                β = rand(elty2)
                C = C + C'
                d_C = oneArray(C)
                C = α*(A*B') + conj(α)*(B*A') + β*C
                oneMKL.her2k!('U','N',α,d_A,d_B,β,d_C)
                # move back to host and compare
                C = triu(C)
                h_C = Array(d_C)
                h_C = triu(h_C)
                @test C ≈ h_C
                @test_throws DimensionMismatch oneMKL.her2k!('U','N',α,d_A,d_Bbad,β,d_C)
            end

            @testset "her2k" begin
                A = rand(T,m,k)
                B = rand(T,m,k)
                Bbad = rand(T,m+1,k+1)
                C = rand(T,m,m)
                C = C + transpose(C)
                # move to device
                d_A = oneArray(A)
                d_B = oneArray(B)
                d_Bbad = oneArray(Bbad)
                d_C = oneArray(C)
                C = A*B' + B*A'
                d_C = oneMKL.her2k('U','N',d_A,d_B)
                # move back to host and compare
                C = triu(C)
                h_C = Array(d_C)
                h_C = triu(h_C)
                @test C ≈ h_C
            end
        end
    end

    @testset for T in intersect(eltypes, [Float16, Float32, Float64, ComplexF32, ComplexF64])
        @testset "gemm!" begin
            alpha = rand(T)
            beta = rand(T)
            A = rand(T,m,k)
            B = rand(T,k,n)
            Bbad = rand(T,k+1,n+1)
            C1 = rand(T,m,n)
            C2 = copy(C1)
            d_A = oneArray(A)
            d_B = oneArray(B)
            d_Bbad = oneArray(Bbad)
            d_C1 = oneArray(C1)
            d_C2 = oneArray(C2)
            hA = rand(T,m,m)
            hA = hA + hA'
            dhA = oneArray(hA)
            sA = rand(T,m,m)
            sA = sA + transpose(sA)
            dsA = oneArray(sA)
            oneMKL.gemm!('N','N',alpha,d_A,d_B,beta,d_C1)
            mul!(d_C2, d_A, d_B)
            h_C1 = Array(d_C1)
            h_C2 = Array(d_C2)
            C1 = (alpha*A)*B + beta*C1
            C2 = A*B
            # compare
            @test C1 ≈ h_C1
            @test C2 ≈ h_C2
            @test_throws ArgumentError mul!(dhA, dhA, dsA)
            @test_throws DimensionMismatch mul!(d_C1, d_A, dsA)

            d_c = oneMKL.gemm('N', 'N', d_A, d_B)
            C = A * B
            C2 = d_A * d_B
            h_C = Array(d_c)
            h_C2 = Array(C2)
            @test C ≈ h_C
            @test C ≈ h_C2
        end
    end
end

# storage-level mul! only calls oneMKL for operands it can address (#700)
@testset "storage-level mul! falls back where oneMKL can't go" begin
    A = rand(Float32, 8, 6); B = rand(Float32, 6, 5); x = rand(Float32, 6)
    dA, dB, dx = oneArray(A), oneArray(B), oneArray(x)

    # columns that aren't contiguous (row step 2)
    C = oneArray(zeros(Float32, 4, 5))
    mul!(C, 'N', 'N', view(dA, 1:2:8, :), dB, true, false)
    @test Array(C) ≈ A[1:2:8, :] * B
    y = oneArray(zeros(Float32, 4))
    mul!(y, 'N', view(dA, 1:2:8, :), dx, true, false)
    @test Array(y) ≈ A[1:2:8, :] * x

    # reversed views, which oneMKL would get as a negative leading dimension or increment
    C = oneArray(zeros(Float32, 8, 5))
    mul!(C, 'N', 'N', view(dA, :, 6:-1:1), dB, true, false)
    @test Array(C) ≈ A[:, 6:-1:1] * B
    y = oneArray(zeros(Float32, 8))
    mul!(y, 'N', view(dA, :, 6:-1:1), dx, true, false)
    @test Array(y) ≈ A[:, 6:-1:1] * x
    mul!(y, 'N', dA, view(dx, 6:-1:1), true, false)
    @test Array(y) ≈ A * reverse(x)
    mul!(view(y, 8:-1:1), 'N', dA, dx, true, false)
    @test Array(y) ≈ reverse(A * x)
    S = rand(ComplexF32, 6, 6); dS = oneArray(S)
    dBc, dxc = oneArray(ComplexF32.(B)), oneArray(ComplexF32.(x))
    for (tA, wrapper) in (('S', Symmetric), ('H', Hermitian))
        Cc = oneArray(zeros(ComplexF32, 6, 5))
        mul!(Cc, tA, 'N', view(dS, :, 6:-1:1), dBc, true, false)
        @test Array(Cc) ≈ wrapper(S[:, 6:-1:1]) * B
        yc = oneArray(zeros(ComplexF32, 6))
        mul!(yc, tA, dS, view(dxc, 6:-1:1), true, false)
        @test Array(yc) ≈ wrapper(S) * reverse(x)
    end

    # element types oneMKL has no symm/hemm for
    S16 = rand(Float16, 4, 4); B16 = rand(Float16, 2, 3)
    C16 = oneArray(zeros(Float16, 2, 3))
    mul!(C16, 'S', 'N', view(oneArray(S16), 1:2, 1:2), oneArray(B16), true, false)
    @test Array(C16) ≈ Symmetric(S16[1:2, 1:2]) * B16
    if Float64 in eltypes
        S32 = rand(Float32, 4, 4); B64 = rand(Float64, 4, 3)
        C64 = oneArray(zeros(Float64, 4, 3))
        mul!(C64, 'S', 'N', oneArray(S32), oneArray(B64), true, false)
        @test Array(C64) ≈ Symmetric(S32) * B64
    end

    # an empty inner dimension only scales C, which needn't be addressable by oneMKL
    C = oneArray(fill(NaN32, 3, 2))
    mul!(view(C, :, 2:-1:1), 'N', 'N', oneArray(zeros(Float32, 3, 0)), oneArray(zeros(Float32, 0, 2)), true, false)
    @test all(iszero, Array(C))
end

@testset "triangular products and solves into uninitialized outputs" begin
    S = rand(Float32, 4, 4) + 4I; B = rand(Float32, 4, 5)
    dS, dB = oneArray(S), oneArray(B)
    for (f, g) in ((mul!, *), (ldiv!, \))
        C = oneArray(fill(NaN32, 4, 5))
        f(C, UpperTriangular(dS), dB)
        @test Array(C) ≈ g(UpperTriangular(S), B)
    end
end

@testset "triangular products and solves with reversed views" begin
    S = rand(Float32, 4, 4) + 4I; B = rand(Float32, 4, 5); x = rand(Float32, 4)
    dS = oneArray(S)
    U, dU = UpperTriangular(S[:, 4:-1:1]), UpperTriangular(view(dS, :, 4:-1:1))

    # reversed vectors
    z = oneArray(x)
    lmul!(UpperTriangular(dS), view(z, 4:-1:1))
    @test Array(z) ≈ reverse(UpperTriangular(S) * reverse(x))
    z = oneArray(x)
    ldiv!(UpperTriangular(dS), view(z, 4:-1:1))
    @test Array(z) ≈ reverse(UpperTriangular(S) \ reverse(x))

    # reversed triangular matrix
    z = oneArray(x)
    @test Array(lmul!(dU, z)) ≈ U * x
    z = oneArray(x)
    @test Array(ldiv!(dU, z)) ≈ U \ x
    Z = oneArray(B)
    @test Array(lmul!(dU, Z)) ≈ U * B
    Z = oneArray(B)
    @test Array(ldiv!(dU, Z)) ≈ U \ B
    Z = oneArray(copy(B'))
    @test Array(rmul!(Z, dU)) ≈ B' * U
    Z = oneArray(copy(B'))
    @test Array(rdiv!(Z, dU)) ≈ B' / U

    # reversed right-hand side
    Z = oneArray(B)
    lmul!(UpperTriangular(dS), view(Z, :, 5:-1:1))
    @test Array(Z) ≈ (UpperTriangular(S) * B[:, 5:-1:1])[:, 5:-1:1]
    Z = oneArray(B)
    ldiv!(UpperTriangular(dS), view(Z, :, 5:-1:1))
    @test Array(Z) ≈ (UpperTriangular(S) \ B[:, 5:-1:1])[:, 5:-1:1]
    Z = oneArray(copy(B'))
    rmul!(view(Z, 5:-1:1, :), UpperTriangular(dS))
    @test Array(Z) ≈ (B'[5:-1:1, :] * UpperTriangular(S))[5:-1:1, :]
    Z = oneArray(copy(B'))
    rdiv!(view(Z, 5:-1:1, :), UpperTriangular(dS))
    @test Array(Z) ≈ (B'[5:-1:1, :] / UpperTriangular(S))[5:-1:1, :]
end

@testset "Batch Primitives" begin
    @testset for T in intersect(eltypes, [Float16, Float32, Float64, ComplexF32, ComplexF64])
        alpha = rand(T)
        beta = rand(T)
        group_count = 10
        @testset "Gemm Batch" begin
            # generate matrices
            bA = [rand(T,m,k) for i in 1:group_count]
            bB = [rand(T,k,n) for i in 1:group_count]
            bC = [rand(T,m,n) for i in 1:group_count]
            # move to device
            bd_A = oneArray{T, 2}[]
            bd_B = oneArray{T, 2}[]
            bd_C = oneArray{T, 2}[]
            bd_bad = oneArray{T, 2}[]
            for i in 1:length(bA)
                push!(bd_A,oneArray(bA[i]))
                push!(bd_B,oneArray(bB[i]))
                push!(bd_C,oneArray(bC[i]))
                if i < length(bA) - 2
                    push!(bd_bad,oneArray(bC[i]))
                end
            end

            @testset "gemm_batched!" begin
                # C = (alpha*A)*B + beta*C
                oneMKL.gemm_batched!('N','N',alpha,bd_A,bd_B,beta,bd_C)
                for i in 1:length(bd_C)
                    bC[i] = (alpha*bA[i])*bB[i] + beta*bC[i]
                    h_C = Array(bd_C[i])
                    #compare
                    @test bC[i] ≈ h_C
                end
                @test_throws DimensionMismatch oneMKL.gemm_batched!('N','N',alpha,bd_A,bd_bad,beta,bd_C)
            end

            @testset "gemm_batched" begin
                bd_C = oneMKL.gemm_batched('N','N',bd_A,bd_B)
                for i in 1:length(bA)
                    bC = bA[i]*bB[i]
                    h_C = Array(bd_C[i])
                    @test bC ≈ h_C
                end
                @test_throws DimensionMismatch oneMKL.gemm_batched('N','N',alpha,bd_A,bd_bad)
            end
        end

        if T <:Union{Float32, Float64, ComplexF32, ComplexF64}
            @testset "Trsm Batch" begin
                @testset "trsm_batched!" begin
                    bA = [rand(T,m,m) for i in 1:group_count]
                    map!((x) -> triu(x), bA, bA)
                    bB = [rand(T,m,n) for i in 1:group_count]
                    bBbad = [rand(T,m,n) for i in 1:(group_count-1)]
                    # move to device
                    bd_A = oneArray{T, 2}[]
                    bd_B = oneArray{T, 2}[]
                    bd_Bbad = oneArray{T, 2}[]
                    for i in 1:length(bA)
                        push!(bd_A,oneArray(bA[i]))
                        push!(bd_B,oneArray(bB[i]))
                    end
                    for i in 1:length(bBbad)
                        push!(bd_Bbad,oneArray(bBbad[i]))
                    end
                    # compute
                    oneMKL.trsm_batched!('L','U','N','N',alpha,bd_A,bd_B)
                    @test_throws DimensionMismatch oneMKL.trsm_batched!('L','U','N','N',alpha,bd_A,bd_Bbad)
                    # move to host and compare
                    for i in 1:length(bd_B)
                        bC = alpha*(bA[i]\bB[i])
                        h_C = Array(bd_B[i])
                        #compare
                        @test bC ≈ h_C
                    end
                end

                @testset "trsm_batched" begin
                    # generate parameter alpha = rand(elty)
                    # generate matrices
                    bA = [rand(T,m,m) for i in 1:group_count]
                    map!((x) -> triu(x), bA, bA)
                    bB = [rand(T,m,n) for i in 1:group_count]
                    # move to device
                    bd_A = oneArray{T, 2}[]
                    bd_B = oneArray{T, 2}[]
                    for i in 1:length(bA)
                        push!(bd_A,oneArray(bA[i]))
                        push!(bd_B,oneArray(bB[i]))
                    end
                    # compute
                    bd_C = oneMKL.trsm_batched('L','U','N','N',alpha,bd_A,bd_B)
                    # move to host and compare
                    for i in 1:length(bd_C)
                        bC = alpha*(bA[i]\bB[i])
                        h_C = Array(bd_C[i])
                        @test bC ≈ h_C
                    end
                end
            end
        end
    end
end

@testset "gemm_batch_strided" begin
    @testset for elty in intersect(eltypes, [Float16, Float32, Float64, ComplexF32, ComplexF64])
        nbatch = 10
        alpha = rand(elty)
        beta = rand(elty)
        @testset "gemm_strided_batched!" begin
            bA = rand(elty, m, k, nbatch)
            bB = rand(elty, k, n, nbatch)
            bC = rand(elty, m, n, nbatch)
            bbad = rand(elty, m+1, n+1, nbatch)
            # move to device
            bd_A = oneArray{elty, 3}(bA)
            bd_B = oneArray{elty, 3}(bB)
            bd_C = oneArray{elty, 3}(bC)
            bd_bad = oneArray{elty, 3}(bbad)

            oneMKL.gemm_strided_batched!('N', 'N', alpha, bd_A, bd_B, beta, bd_C)
            for i in 1:nbatch
                bC[:, :, i] = (alpha * bA[:, :, i]) * bB[:, :, i] + beta * bC[:, :, i]
            end
            h_C = Array(bd_C)
            @test bC ≈ h_C

            @test_throws DimensionMismatch oneMKL.gemm_strided_batched!('N', 'N', alpha, bd_A, bd_B, beta, bd_bad)
        end

        @testset "gemm_strided_batched" begin
            # Host buffers
            bA = rand(elty, m, k, nbatch)
            bB = rand(elty, k, n, nbatch)
            bC = rand(elty, m, n, nbatch)
            bbad = rand(elty, m+1, n+1, nbatch)
            # Move host data to device
            bd_A = oneArray{elty, 3}(bA)
            bd_B = oneArray{elty, 3}(bB)
            bd_C = oneArray{elty, 3}(bC)
            bd_bad = oneArray{elty, 3}(bbad)
            # Compute oneMKL strided batch
            bd_C = oneMKL.gemm_strided_batched('N', 'N', bd_A, bd_B)
            #Compute Host
            for i in 1:nbatch
                bC[:, :, i] = bA[:, :, i] * bB[:, :, i]
            end
            h_C = Array(bd_C)
            @test bC ≈ h_C

            # generate matrices
            bA = rand(elty, k, m, nbatch)
            bB = rand(elty, k, n, nbatch)
            bC = zeros(elty, m, n, nbatch)
            # move to device
            bd_A = oneArray{elty, 3}(bA)
            bd_B = oneArray{elty, 3}(bB)
            bd_C = oneMKL.gemm_strided_batched('T', 'N', bd_A, bd_B)
            for i in 1:nbatch
                bC[:, :, i] = transpose(bA[:, :, i]) * bB[:, :, i]
            end
            h_C = Array(bd_C)
            @test bC ≈ h_C
            @test_throws DimensionMismatch oneMKL.gemm_strided_batched('N', 'N', alpha, bd_A, bd_bad)
        end
    end
end

@testset "oneSparseMatrix constructors with wrapped inputs" for S in (oneSparseMatrixCSR, oneSparseMatrixCSC, oneSparseMatrixCOO)
    H = sprand(Float64, 6, 6, 0.4) + I
    H[1, 2], H[2, 1] = 2, 3
    for f in (transpose, adjoint, Symmetric, Hermitian, UpperTriangular, X -> view(X, 2:4, :))
        for A in (f(H), f(Matrix(H)))
            dA = S{Float32}(A)
            @test dA isa S{Float32}
            @test Array(dA) == Float32.(Matrix(A))
        end
    end
    # the dense equivalent wouldn't fit in memory
    B = SymTridiagonal(ones(Float32, 200_000), ones(Float32, 199_999))
    @test SparseMatrixCSC(S(B)) == sparse(B)
    A = view(SparseMatrixCSC{Float32,Int32}(H), :, 1)
    @test oneSparseVector(A) isa oneSparseVector{Float32,Int32}

    # to dense arrays, on the device
    C = sprand(ComplexF32, 6, 6, 0.4) + im * I
    C[1, 2], C[2, 1] = 1 + 2im, 3 + 4im
    for f in (transpose, adjoint, Symmetric, Hermitian, X -> Symmetric(X, :L),
              X -> Hermitian(X, :L), UpperTriangular, UnitLowerTriangular,
              X -> UpperTriangular(X'))
        dC = oneArray(f(S(C)))
        @test dC isa oneArray{ComplexF32,2}
        @test Array(dC) == Array(f(C))
    end
end

@testset "oneSparseVector of host ranges and views" begin
    x = sprand(Float64, 20, 0.3)
    @test Array(oneSparseVector{Float32}(0.0:2.0)) == 0:2
    @test Array(oneSparseVector{Float32}(view(x, 1:10))) == Float32.(Vector(x)[1:10])
end

@testset "SPARSE" begin
        @testset "$T" for T in intersect(eltypes, [Float32, Float64, ComplexF32, ComplexF64])
        @testset "oneSparseMatrixCSR" begin
            for S in (Int32, Int64)
                A = sprand(T, 20, 10, 0.5)
                A = SparseMatrixCSC{T, S}(A)
                B = oneSparseMatrixCSR(A)
                A2 = SparseMatrixCSC(B)
                @test A == A2
                    C = oneSparseMatrixCSR(B.rowPtr, B.colVal, B.nzVal, size(B))
                    A3 = SparseMatrixCSC(C)
                    @test A == A3
                    D = oneSparseMatrixCSR(oneVector(S[1]), oneVector(S[]), oneVector(T[]), (0, 0)) # empty matrix
                    @test size(@test_deprecated(oneSparseMatrixCSR(oneVector(S[]), oneVector(S[]), oneVector(T[]), (0, 0)))) == (0, 0)
            end
        end

            @testset "oneSparseMatrixCSC" begin
                for S in (Int32, Int64)
                    A = sprand(T, 20, 10, 0.5)
                    A = SparseMatrixCSC{T, S}(A)
                    B = oneSparseMatrixCSC(A)
                    A2 = SparseMatrixCSC(B)
                    @test A == A2
                    C = oneSparseMatrixCSC(A.colptr |> oneVector, A.rowval |> oneVector, A.nzval |> oneVector, size(A))
                    A3 = SparseMatrixCSC(C)
                    @test A == A3
                    D = oneSparseMatrixCSC(oneVector(S[1]), oneVector(S[]), oneVector(T[]), (0, 0)) # empty matrix
                    @test size(@test_deprecated(oneSparseMatrixCSC(oneVector(S[]), oneVector(S[]), oneVector(T[]), (0, 0)))) == (0, 0)
                end
            end

        @testset "oneSparseMatrixCOO" begin
            for S in (Int32, Int64)
                A = sprand(T, 20, 10, 0.5)
                A = SparseMatrixCSC{T, S}(A)
                B = oneSparseMatrixCOO(A)
                A2 = SparseMatrixCSC(B)
                @test A == A2
                    C = oneSparseMatrixCOO(B.rowInd, B.colInd, B.nzVal, size(B))
                    @test SparseMatrixCSC(C) == A
                    D = oneSparseMatrixCOO(oneVector(S[]), oneVector(S[]), oneVector(T[]), (0, 0)) # empty matrix
            end
        end

        @testset "triplet constructor" begin
            formats = ((:csc, oneSparseMatrixCSC), (:csr, oneSparseMatrixCSR), (:coo, oneSparseMatrixCOO))
            for S in (Int32, Int64)
                # unsorted, with duplicate entries
                I = S[3, 1, 4, 1, 5, 2, 6, 5, 3, 5, 6, 1]
                J = S[2, 7, 1, 7, 2, 8, 1, 2, 3, 7, 8, 1]
                V = rand(T, length(I))
                A = sparse(I, J, V, 6, 9)
                dI, dJ, dV = oneVector(I), oneVector(J), oneVector(V)

                @testset "fmt = $fmt" for (fmt, Mat) in formats
                    B = sparse(dI, dJ, dV, 6, 9; fmt)
                    @test B isa Mat{T, S}
                    @test nnz(B) == nnz(A)
                    @test SparseMatrixCSC(B) ≈ A
                end
                @test sparse(dI, dJ, dV) isa oneSparseMatrixCSC{T, S}
                @test SparseMatrixCSC(sparse(dI, dJ, dV)) ≈ sparse(I, J, V)
                @test SparseMatrixCSC(sparse(dI, dJ, dV; combine = *)) ≈ sparse(I, J, V, 6, 8, *)

                # COO matrices are kept in row-major order
                C = sparse(dI, dJ, dV, 6, 9; fmt = :coo)
                @test issorted(collect(zip(Array(C.rowInd), Array(C.colInd))))

                @testset "empty, fmt = $fmt" for (fmt, Mat) in formats
                    E = sparse(oneVector(S[]), oneVector(S[]), oneVector(T[]); fmt)
                    @test E isa Mat{T, S}
                    @test size(E) == (0, 0)
                    @test size(sparse(oneVector(S[]), oneVector(S[]), oneVector(T[]), 3, 4; fmt)) == (3, 4)
                end
            end

            # mixed index types are promoted
            I, J, V = Int32[1, 2], Int64[2, 1], T[1, 2]
            @test sparse(oneVector(I), oneVector(J), oneVector(V)) isa oneSparseMatrixCSC{T, Int64}

            dI, dJ, dV = oneVector([1, 2]), oneVector([2, 3]), oneVector(T[1, 2])
            @test_throws ArgumentError sparse(dI, dJ, dV; fmt = :bsr)
            @test_throws ArgumentError sparse(dI, dJ, oneVector(T[1]))
            @test_throws ArgumentError sparse(dI, dJ, dV, 1, 3)
            @test_throws ArgumentError sparse(dI, dJ, dV, 2, 2)
            @test_throws ArgumentError sparse(oneVector(Int[]), oneVector(Int[]), oneVector(T[]), -1, 2)
        end


            sparse_matrices = (oneSparseMatrixCSR, oneSparseMatrixCSC, oneSparseMatrixCOO)

            @testset "GPUArrays interface" begin
                @testset "$SparseMatrix" for SparseMatrix in sparse_matrices
                    A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.5))
                    B = SparseMatrix(A)
                    @test B isa GPUArrays.AbstractGPUSparseMatrix{T, Int32}
                    @test size(B) == (20, 10)
                    @test size(B, 1) == 20
                    @test size(B, 2) == 10
                    @test size(B, 3) == 1
                    @test nnz(B) == nnz(A)
                    @test collect(B) == collect(A)
                    @test Array(B) == Array(A)
                    @test Array(oneArray(B)) == Array(A)
                    @test SparseMatrixCSC(copy(B)) == A
                    @test similar(B) isa SparseMatrix{T, Int32}
                    @test nnz(similar(B)) == nnz(A)
                    @test similar(B, Float32) isa SparseMatrix{Float32, Int32}
                    @test similar(B, Float32, 3, 4) isa SparseMatrix{Float32, Int32}
                    @test size(similar(B, Float32, (3, 4))) == (3, 4)
                    @test SparseMatrixCSC(similar(B, (3, 4))) == spzeros(T, 3, 4)
                    @test similar(B, T, (5,)) isa oneSparseVector{T, Int32}
                    @test SparseMatrixCSC(SparseMatrix(sparsevec(A[:, 1]))) == A[:, 1:1]
                    @test SparseMatrix{T, Int64}(A) isa SparseMatrix{T, Int64}
                    @test SparseMatrix{T}(SparseMatrixCSC{T, Int64}(A)) isa SparseMatrix{T, Int64}
                    @allowscalar begin
                        @test B[2, 3] == A[2, 3]
                        @test all(B[i, j] == A[i, j] for i in 1:20, j in 1:10)
                        @test Array(B[:, 2]) == A[:, 2]
                    end
                    @test_throws BoundsError B[0, 1]
                    @test_throws BoundsError B[21, 1]
                end
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.5))
                @test adapt(oneArray, A) isa oneSparseMatrixCSC{T, Int32}
                @test SparseMatrixCSC(adapt(oneArray, A)) == A
                @test adapt(oneArray{T}, SparseMatrixCSC{T, Int64}(A)) isa oneSparseMatrixCSC{T, Int64}
                @test adapt(Array, oneSparseMatrixCSR(A)) == A
            end

            @testset "conversion of unsupported host values" begin
                # devices without Float64 support can't convert these themselves
                A = sprand(T <: Complex ? ComplexF64 : Float64, 20, 10, 0.3)
                @testset "$SparseMatrix" for SparseMatrix in sparse_matrices
                    for B in (A, transpose(A), A', Matrix(A), Diagonal(Vector(A[:, 1])), A[:, 1])
                        ref = Matrix{T}(reshape(B, size(B, 1), size(B, 2)))
                        for S in (SparseMatrix{T}, SparseMatrix{T, Int32})
                            @test S(B) isa S
                            @test Array(S(B)) == ref
                        end
                    end
                end
                @test SparseVector(oneSparseVector{T}(A[:, 1])) == SparseVector{T}(A[:, 1])
            end

            @testset "conversions" begin
                for S in (Int32, Int64)
                    A = SparseMatrixCSC{T, S}(sprand(T, 20, 10, 0.3))
                    # include empty rows and columns
                    A[3, :] .= 0
                    A[:, 5] .= 0
                    dropzeros!(A)
                    @testset "$src -> $dst" for src in sparse_matrices, dst in sparse_matrices
                        B = dst(src(A))
                        @test B isa dst{T, S}
                        @test SparseMatrixCSC(B) == A
                    end
                    @testset "transpose $SparseMatrix" for SparseMatrix in sparse_matrices
                        B = SparseMatrix(A)
                        @test SparseMatrixCSC(copy(transpose(B))) == transpose(A)
                        @test SparseMatrixCSC(copy(adjoint(B))) == adjoint(A)
                        @test SparseMatrixCSC(SparseMatrix(transpose(B))) == transpose(A)
                        @test SparseMatrixCSC(SparseMatrix(adjoint(B))) == adjoint(A)
                        @test SparseMatrixCSC(SparseMatrix(transpose(A))) == transpose(A)
                        @test SparseMatrixCSC(SparseMatrix(adjoint(A))) == adjoint(A)
                    end
                    Z = spzeros(T, S, 5, 7)
                    @testset "empty $src -> $dst" for src in sparse_matrices, dst in sparse_matrices
                        @test SparseMatrixCSC(dst(src(Z))) == Z
                    end
                end
            end

            @testset "broadcast and reductions" begin
                @testset "$SparseMatrix" for SparseMatrix in (oneSparseMatrixCSR, oneSparseMatrixCSC)
                    A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                    B = SparseMatrix(A)
                    C = B .* T(2)
                    @test C isa SparseMatrix{T, Int32}
                    @test SparseMatrixCSC(C) == A .* T(2)
                    D = B .+ T(1)
                    @test D isa oneMatrix{T}
                    @test Array(D) ≈ Array(A .+ T(1))
                    @test SparseMatrixCSC(B .* B) ≈ A .* A
                    @test sum(B) ≈ sum(A)
                    @test Array(sum(B; dims = 1)) ≈ sum(A; dims = 1)
                    @test Array(sum(B; dims = 2)) ≈ sum(A; dims = 2)
                    @test opnorm(B, 1) ≈ opnorm(A, 1)
                    @test opnorm(B, Inf) ≈ opnorm(A, Inf)
                    @test !iszero(B)
                    @test iszero(B .* T(0))
                    I, J, V = findnz(B)
                    @test (Array(I), Array(J), Array(V)) == findnz(A)

                    Asq = SparseMatrixCSC{T, Int32}(sprand(T, 10, 10, 0.3))
                    Bsq = SparseMatrix(Asq)
                    @test SparseMatrixCSC(Bsq + Bsq) == Asq + Asq
                    @test SparseMatrixCSC(Bsq - transpose(Bsq)) == Asq - transpose(Asq)
                    @test SparseMatrixCSC(adjoint(Bsq) + Bsq) == adjoint(Asq) + Asq
                    @test !issymmetric(Bsq)
                    @test issymmetric(SparseMatrix(Asq + transpose(Asq)))
                    @test SparseMatrixCSC(triu(Bsq)) == triu(Asq)
                    @test SparseMatrixCSC(tril(Bsq, -1)) == tril(Asq, -1)

                    # a Float64 tolerance, which the device may not support, close to values
                    # that it doesn't round to exactly
                    v = real(T)(0.3)
                    Atol = sparse([1, 2, 3, 4], [1, 2, 3, 4], T[v, prevfloat(v), nextfloat(v), 1], 4, 4)
                    Btol = SparseMatrix(Atol)
                    @test droptol!(Btol, 0.3) === Btol
                    @test SparseMatrixCSC(Btol) == droptol!(copy(Atol), 0.3)
                end
            end

            @testset "broadcast with transposed and adjoint operands (#819)" begin
                @testset "$SparseMatrix" for SparseMatrix in (oneSparseMatrixCSR, oneSparseMatrixCSC)
                    A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                    B = SparseMatrixCSC{T, Int32}(sprand(T, 10, 20, 0.3))
                    dA, dB = SparseMatrix(A), SparseMatrix(B)
                    α = rand(T)
                    @testset "opa = $(nameof(opa))" for opa in (transpose, adjoint)
                        C = α * opa(dA)
                        @test C isa SparseMatrix{T, Int32}
                        @test SparseMatrixCSC(C) ≈ α * opa(A)
                        @test SparseMatrixCSC(opa(dA) * α) ≈ opa(A) * α
                        @test SparseMatrixCSC(opa(dA) / α) ≈ opa(A) / α
                        @test SparseMatrixCSC(conj.(opa(dA))) == conj.(opa(A))
                        @test SparseMatrixCSC(opa(dA) .* dB) ≈ opa(A) .* B
                        @test Array(opa(dA) .+ oneArray(Matrix(B))) ≈ opa(A) .+ Matrix(B)
                    end
                end
            end

            @testset "lazy oneMKL handles" begin
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                x = oneArray(rand(T, 10))
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    B = SparseMatrix(A)
                    @test GPUArrays.sparse_cache(B).handle === nothing
                    @test Array(B * x) ≈ A * Array(x)
                    handle = GPUArrays.sparse_cache(B).handle
                    @test handle !== nothing
                    @test oneMKL.sparse_optimize_gemv!('N', B) === B
                    @test Array(B * x) ≈ A * Array(x)
                    @test oneMKL.sparse_matrix_handle(B) === GPUArrays.sparse_cache(B).handle === handle
                    # matrices produced by generic code
                    C = B .* T(2)
                    @test Array(C * x) ≈ (A .* T(2)) * Array(x)
                    @test Array(SparseMatrix(oneSparseMatrixCOO(A)) * x) ≈ A * Array(x)
                    # copyto! discards the handle, even if the number of entries stays the same
                    copyto!(C, B)
                    @test GPUArrays.sparse_cache(C).handle === nothing
                    @test Array(C * x) ≈ A * Array(x)
                    # empty matrices do not need a handle
                    E = similar(B, T, 20, 10)
                    @test Array(E * x) == zeros(T, 20)
                    y = oneArray(ones(T, 20))
                    @test Array(mul!(y, E, x, true, T(2))) == fill(T(2), 20)
                    oneAPI.unsafe_free!(B)
                    @test GPUArrays.sparse_cache(B).handle === nothing
                end
                if !csc_supported
                    @test Array(oneSparseMatrixCSC(A) * x) ≈ A * Array(x)
                end
                # any element type can be stored, but oneMKL only operates on BLAS types
                F = oneSparseMatrixCSR(sprand(Float16, 10, 10, 0.3))
                @test F isa oneSparseMatrixCSR{Float16, Int}
                @test_throws ArgumentError oneMKL.sparse_matrix_handle(F)
            end

            @testset "changing values in place" begin
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 20, 0.3) + 5I)
                x, X = rand(T, 20), rand(T, 20, 4)
                dx, dX = oneArray(x), oneArray(X)
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    dA = SparseMatrix(A)
                    dB = SparseMatrix(T(2) * A)
                    for (α, change!) in (
                            (1, identity), (3, M -> (nonzeros(M) .*= 3; M)), (6, M -> (M .*= 2)),
                            (12, M -> rmul!(M, 2)), (2, M -> copyto!(M, dB)),
                        )
                        change!(dA)
                        for op in (identity, transpose, adjoint)
                            @test Array(op(dA) * dx) ≈ α * op(A) * x
                            @test Array(op(dA) * dX) ≈ α * op(A) * X
                        end
                        @test Array(Symmetric(dA) * dx) ≈ α * Symmetric(A) * x
                        @test SparseMatrixCSC(dA * dA) ≈ α^2 * A * A
                        if SparseMatrix == oneSparseMatrixCSR
                            @test Array(UpperTriangular(dA) \ dx) ≈ UpperTriangular(α * A) \ x
                            @test Array(UpperTriangular(dA) \ dX) ≈ UpperTriangular(α * A) \ X
                        end
                    end
                end
                # other coordinates, with the same number of entries
                A1 = SparseMatrixCSC{T, Int32}(sparse([1, 2, 3], [1, 2, 3], T[1, 2, 3], 20, 20))
                A2 = SparseMatrixCSC{T, Int32}(sparse([1, 2, 4], [3, 1, 2], T[4, 5, 6], 20, 20))
                @testset "$SparseMatrix, $op" for SparseMatrix in csr_csc_matrices, op in (identity, transpose, adjoint)
                    dA = SparseMatrix(A1)
                    @test Array(op(dA) * dX) ≈ op(A1) * X
                    copyto!(dA, SparseMatrix(A2))
                    @test Array(op(dA) * dX) ≈ op(A2) * X
                end
                # after `sparse_optimize_gemm!`, products still use the current values
                @testset "$SparseMatrix, $trans" for SparseMatrix in csr_csc_matrices,
                        (trans, op) in (('N', identity), ('T', transpose), ('C', adjoint))
                    dA = SparseMatrix(A)
                    oneMKL.sparse_optimize_gemm!(trans, dA)
                    @test Array(op(dA) * dX) ≈ op(A) * X
                    nonzeros(dA) .*= 3
                    @test Array(op(dA) * dX) ≈ 3 * op(A) * X
                end
                # optimizing for a triangular solve copies the values, so changing them requires a reset
                dA = oneSparseMatrixCSR(A)
                oneMKL.sparse_optimize_trsv!('U', 'N', 'N', dA)
                @test Array(UpperTriangular(dA) \ dx) ≈ UpperTriangular(A) \ x
                nonzeros(dA) .*= 3
                GPUArrays.reset_sparse_cache!(dA)
                @test Array(UpperTriangular(dA) \ dx) ≈ UpperTriangular(3A) \ x
            end

            @testset "first product inside `GPUArrays.@cached`" begin
                n = 200
                A = SparseMatrixCSC{T, Int32}(sprand(T, n, n, 0.05))
                X = rand(T, n, 4)
                dX = oneArray(X)
                @testset "$SparseMatrix, $op" for SparseMatrix in csr_csc_matrices, op in (identity, transpose, adjoint)
                    dA = SparseMatrix(A)
                    dY = oneArray(zeros(T, n, 4))
                    cache = GPUArrays.AllocCache()
                    GPUArrays.@cached cache mul!(dY, op(dA), dX)
                    @test Array(dY) ≈ op(A) * X
                    # overwrite the memory that the block recycles
                    GPUArrays.@cached cache begin
                        for S in (Int32, T), len in (n + 1, nnz(A)), _ in 1:3
                            fill!(oneVector{S}(undef, len), one(S))
                        end
                    end
                    @test Array(mul!(dY, op(dA), dX)) ≈ op(A) * X
                end
            end

            @testset "used by several tasks" begin
                A = SparseMatrixCSC{T, Int32}(sprand(T, 200, 200, 0.05))
                x, X = rand(T, 200), rand(T, 200, 4)
                dx, dX = oneArray(x), oneArray(X)
                # occupies the device for a while, without changing the values
                function delay(v)
                    s = zero(real(v))
                    for _ in 1:5_000_000
                        s = sin(s + real(v))
                    end
                    return ifelse(s == 2, zero(v), v)
                end
                # run `f` in a task that stays alive, without waiting for the work it submits
                function submit(f)
                    submitted, finish = Base.Event(), Base.Event()
                    task = @async try
                        f()
                        notify(submitted)
                        wait(finish)
                    finally
                        notify(submitted)
                    end
                    wait(submitted)
                    return () -> (notify(finish); wait(task))
                end
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    # a product waits for another task that changes the values
                    dA = SparseMatrix(A)
                    @test Array(dA * dx) ≈ A * x
                    finish = submit() do
                        nonzeros(dA) .= delay.(nonzeros(dA))
                        nonzeros(dA) .*= 3
                    end
                    @test Array(dA * dx) ≈ 3 * A * x
                    finish()

                    # resetting the cache waits for a product that uses the handle. taking the lock
                    # of `dy` makes the product wait after it got the handle.
                    cache = GPUArrays.sparse_cache(dA)
                    dy = copy(dx)
                    managed = dy.data[]
                    lock(managed.lock)
                    product = @async Array(dA * dy)
                    reset = try
                        @test timedwait(() -> islocked(cache.lock), 60) === :ok
                        reset = @async GPUArrays.reset_sparse_cache!(dA)
                        yield()
                        @test !istaskdone(reset)
                        reset
                    finally
                        unlock(managed.lock)
                    end
                    @test fetch(product) ≈ 3 * A * x
                    wait(reset)
                    @test cache.handle === nothing

                    # a product doesn't change its operands, not even temporarily
                    dA * dx
                    for (dB, B) in ((dx, x), (dX, X))
                        dC = similar(dB)
                        lock(cache.lock)
                        product = @async mul!(dC, dA', dB)
                        try
                            sleep(0.2)  # let the product wait for the lock
                            @test Array(dB) == B
                        finally
                            unlock(cache.lock)
                        end
                        @test Array(fetch(product)) ≈ 3 * A' * B
                    end
                end
            end

            @testset "64-bit pointers and 32-bit indices" begin
                # oneMKL takes a single type, so these matrices use GPUArrays' kernels
                A = SparseMatrixCSC{T, Int32}(sprand(T, 30, 30, 0.2))
                x = rand(T, 30)
                @testset "$Generic" for (Alias, Generic) in (
                        (oneSparseMatrixCSR, GPUArrays.GPUSparseMatrixCSR),
                        (oneSparseMatrixCSC, GPUArrays.GPUSparseMatrixCSC),
                    )
                    ptr, ind, val = GPUArrays.sparse_buffers(Alias(A))
                    dA = Generic(oneVector{Int64}(ptr), ind, val, size(A))
                    @test !(dA isa Alias)

                    @test Array(dA * oneArray(x)) ≈ A * x
                    @test GPUArrays.sparse_cache(dA).handle === nothing
                    for (dB, B) in (
                            (dA + dA, A + A), (GPUArrays.GPUSparseMatrixCSC(dA), A),
                            (GPUArrays.GPUSparseMatrixCSR(dA), A), (dA * dA, A * A),
                            (copy(transpose(dA)), transpose(A)),
                        )
                        GPUArrays.check_structure(dB)
                        @test map(eltype, GPUArrays.sparse_buffers(dB)) == (Int64, Int32, T)
                        @test SparseMatrixCSC(dB) ≈ B
                    end

                    # only an explicit index type changes the pointer type
                    for S in (oneSparseMatrixCSR, oneSparseMatrixCSC)
                        for (dB, B) in (
                                (S(dA), A), (S{ComplexF32}(dA), A), (S(transpose(dA)), transpose(A)),
                                (S(adapt(Array, dA)), A),
                            )
                            GPUArrays.check_structure(dB)
                            ptr, ind, _ = GPUArrays.sparse_buffers(dB)
                            @test ptr isa oneVector{Int64} && ind isa oneVector{Int32}
                            @test SparseMatrixCSC(dB) ≈ B
                        end
                        @test S{T, Int32}(dA) isa S{T, Int32}
                        @test SparseMatrixCSC(S{T, Int32}(dA)) == A
                    end

                    # KernelAbstractions' CPU back-end always gets a SparseMatrixCSC
                    for dB in (dA, Alias(A))
                        B = adapt(GPUArrays.KernelAbstractions.CPU(), dB)
                        @test B isa SparseMatrixCSC{T}
                        @test B == A
                    end

                    @test which(oneArray{T, 2, oneL0.DeviceBuffer}, Tuple{typeof(dA)}).module === oneMKL
                    @test oneArray(dA) isa oneMatrix{T}
                    @test Array(oneArray(dA)) == A
                    @test Array(oneMatrix{ComplexF32}(dA)) ≈ A
                end
            end

            @testset "deprecated fields" begin
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                @testset "$SparseMatrix" for SparseMatrix in sparse_matrices
                    B = SparseMatrix(A)
                    @test (@test_deprecated B.nnz) === Int32(nnz(A))
                    @test (@test_deprecated B.handle) === nothing
                    @test B isa GPUArrays.AbstractGPUSparseMatrix{T, Int32}
                    C = SparseMatrix{T, Int32}(GPUArrays.sparse_buffers(B)..., size(B))
                    @test C isa SparseMatrix{T, Int32}
                    @test SparseMatrixCSC(C) == A
                end
            end

            @testset "shared storage" begin
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                x = oneArray(rand(T, 10))
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    B = SparseMatrix(A)
                    @test Array(B * x) ≈ A * Array(x)
                    # freeing the result of a broadcast or conversion leaves the input usable
                    C = B .* T(2)
                    oneAPI.unsafe_free!(C)
                    @test SparseMatrixCSC(B) == A
                    @test Array(B * x) ≈ A * Array(x)
                    D = SparseMatrix{T, Int64}(B)
                    oneAPI.unsafe_free!(D)
                    @test SparseMatrixCSC(B) == A
                    @test Array(B * x) ≈ A * Array(x)
                end
            end

            @testset "copyto! with different types" begin
                A = SparseMatrixCSC{T, Int64}(sprand(T, 20, 10, 0.3))
                x = oneArray(rand(T, 10))
                @testset "$SparseMatrix" for SparseMatrix in coo_csr_csc_matrices
                    src = SparseMatrix(A)
                    dst = SparseMatrix(SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.1)))
                    dst * x # create a handle
                    copyto!(dst, src)
                    @test dst isa SparseMatrix{T, Int32}
                    @test GPUArrays.sparse_cache(dst).handle === nothing
                    @test SparseMatrixCSC(dst) == A
                    @test Array(dst * x) ≈ A * Array(x)
                end
            end

            @testset "empty triangular matrices" begin
                E = oneSparseMatrixCSR(spzeros(T, 10, 10))
                x = rand(T, 10)
                y = rand(T, 10)
                alpha = rand(T)
                beta = rand(T)
                # with a unit diagonal, an empty triangular matrix is the identity
                dy = oneVector(y)
                oneMKL.sparse_trmv!('L', 'N', 'U', alpha, E, oneVector(x), beta, dy)
                @test collect(dy) ≈ alpha * x + beta * y
                dy = oneVector(y)
                oneMKL.sparse_trmv!('L', 'N', 'N', alpha, E, oneVector(x), beta, dy)
                @test collect(dy) ≈ beta * y
                dy = oneVector(y)
                oneMKL.sparse_trsv!('L', 'N', 'U', alpha, E, oneVector(x), dy)
                @test collect(dy) ≈ alpha * x
                @test_throws SingularException oneMKL.sparse_trsv!('L', 'N', 'N', alpha, E, oneVector(x), dy)
                X = rand(T, 10, 4)
                dY = oneMatrix(zeros(T, 10, 4))
                oneMKL.sparse_trsm!('U', 'N', 'N', 'U', alpha, E, oneMatrix(X), dY)
                @test collect(dY) ≈ alpha * X
                dY = oneMatrix(zeros(T, 10, 4))
                oneMKL.sparse_trsm!('U', 'N', 'C', 'U', alpha, E, oneMatrix(collect(X')), dY)
                @test collect(dY) ≈ alpha * X
                @test_throws SingularException oneMKL.sparse_trsm!('U', 'N', 'N', 'N', alpha, E, oneMatrix(X), dY)
                @test collect(UnitLowerTriangular(E) \ oneVector(x)) ≈ x
            end

            @testset "beta = 0 ignores the output" begin
                # empty rows and columns produce outputs without any contribution
                A = SparseMatrixCSC{T, Int32}(sprand(T, 20, 10, 0.3))
                A[2, :] .= 0
                A[:, 3] .= 0
                dropzeros!(A)
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    dA = SparseMatrix(A)
                    @testset "opa = $(nameof(opa))" for opa in (identity, transpose, adjoint)
                        x = rand(T, size(opa(A), 2))
                        y = oneVector(fill(T(NaN), size(opa(A), 1)))
                        mul!(y, opa(dA), oneVector(x))
                        @test collect(y) ≈ opa(A) * x
                        X = rand(T, size(opa(A), 2), 2)
                        Y = oneMatrix(fill(T(NaN), size(opa(A), 1), 2))
                        mul!(Y, opa(dA), oneMatrix(X))
                        @test collect(Y) ≈ opa(A) * X
                    end
                end
            end

        @testset "sparse gemv" begin
                @testset  "$SparseMatrix" for SparseMatrix in coo_csr_csc_matrices
                    @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    A = sprand(T, 20, 10, 0.5)
                    x = transa == 'N' ? rand(T, 10) : rand(T, 20)
                    y = transa == 'N' ? rand(T, 20) : rand(T, 10)

                    dA = SparseMatrix(A)
                    dx = oneVector{T}(x)
                    dy = oneVector{T}(y)

                    alpha = rand(T)
                    beta = rand(T)
                    oneMKL.sparse_optimize_gemv!(transa, dA)
                    oneMKL.sparse_gemv!(transa, alpha, dA, dx, beta, dy)
                        @test alpha * opa(A) * x + beta * y ≈ collect(dy)
                end
            end
        end

        @testset "sparse gemm" begin
                @testset  "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                        @testset "transb = $transb" for (transb, opb) in [('N', identity), ('T', transpose), ('C', adjoint)]
                            (transb == 'N') || continue
                            A = sprand(T, 10, 10, 0.5)
                            B = transb == 'N' ? rand(T, 10, 2) : rand(T, 2, 10)
                            C = rand(T, 10, 2)

                            dA = SparseMatrix(A)
                            dB = oneMatrix{T}(B)
                            dC = oneMatrix{T}(C)

                            alpha = rand(T)
                            beta = rand(T)
                            oneMKL.sparse_optimize_gemm!(transa, dA)
                            oneMKL.sparse_gemm!(transa, transb, alpha, dA, dB, beta, dC)

                            @test alpha * opa(A) * opb(B) + beta * C ≈ collect(dC)
                            oneMKL.sparse_optimize_gemm!(transa, transb, 2, dA)
                        end
                end
            end
        end

            @testset "invalid transpose flags" begin
                dA = oneSparseMatrixCSR(sprand(T, 10, 10, 0.5))
                dB, dC = oneMatrix(rand(T, 10, 2)), oneMatrix(rand(T, 10, 2))
                @test_throws ArgumentError oneMKL.sparse_gemm!('X', 'N', one(T), dA, dB, zero(T), dC)
                @test_throws ArgumentError oneMKL.sparse_optimize_gemm!('X', dA)
                @test_throws ArgumentError oneMKL.sparse_optimize_gemm!('X', 'N', 2, dA)
            end

            # GPUArrays' hooks, which map operations to the wrappers tested above
            @testset "sparse LinearAlgebra mul" begin
                @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    A = sprand(T, 10, 10, 0.5)
                    x = rand(T, 10)
                    y = rand(T, 10)
                    B = rand(T, 10, 2)
                    C = rand(T, 10, 2)

                    dA = SparseMatrix(A)
                    dx = oneVector{T}(x)
                    dB = oneMatrix{T}(B)

                    @testset "opa = $(nameof(opa))" for opa in (identity, transpose, adjoint)
                        @test opa(A) * x ≈ collect(opa(dA) * dx)
                        @test opa(A) * B ≈ collect(opa(dA) * dB)
                    end

                    alpha = rand(T)
                    beta = rand(T)
                    @test alpha * A * x + beta * y ≈ collect(mul!(oneVector{T}(y), dA, dx, alpha, beta))
                    @test alpha * A * B + beta * C ≈ collect(mul!(oneMatrix{T}(C), dA, dB, alpha, beta))

                    # oneMKL doesn't support a transposed dense operand
                    D = rand(T, 2, 10)
                    @test A * transpose(D) ≈ collect(dA * transpose(oneMatrix{T}(D)))
                    @test A * D' ≈ collect(dA * oneMatrix{T}(D)')
                    @test_throws ArgumentError oneMKL.sparse_gemm!('N', 'T', alpha, dA, oneMatrix{T}(D), beta, oneMatrix{T}(C))
                end
            end

            @testset "sparse LinearAlgebra solves" begin
                # a real diagonal would hide missing conjugation in the adjoint solves
                A = sprand(T, 10, 10, 0.3) + T(T <: Complex ? 3 + 4im : 5) * I
                x, X = rand(T, 10), rand(T, 10, 3)
                dA = oneSparseMatrixCSR(A)
                @testset "$(nameof(op)), $wrap" for op in (identity, transpose, adjoint),
                        wrap in (UpperTriangular, UnitUpperTriangular, LowerTriangular, UnitLowerTriangular)
                    @test collect(op(wrap(dA)) \ oneArray(x)) ≈ op(wrap(A)) \ x
                    @test collect(op(wrap(dA)) \ oneArray(X)) ≈ op(wrap(A)) \ X
                    @test collect(ldiv!(op(wrap(dA)), oneArray(X))) ≈ op(wrap(A)) \ X
                end
            end

            @testset "sparse * sparse (#825)" begin
                ops = (identity, transpose, adjoint)
                @testset "$MA * $MB" for MA in csr_csc_matrices, MB in csr_csc_matrices
                    for Ti in (Int32, Int64)
                        @testset "$(nameof(opa)), $(nameof(opb))" for opa in ops, opb in ops
                            A = SparseMatrixCSC{T, Ti}(opa === identity ? sprand(T, 15, 10, 0.3) : sprand(T, 10, 15, 0.3))
                            B = SparseMatrixCSC{T, Ti}(opb === identity ? sprand(T, 10, 12, 0.3) : sprand(T, 12, 10, 0.3))
                            C = opa(MA(A)) * opb(MB(B))
                            @test C isa MA{T, Ti}
                            @test SparseMatrixCSC(C) ≈ opa(A) * opb(B)
                            # the indices within each row (CSR) or column (CSC) are sorted
                            ptr, idx = Array.(GPUArrays.sparse_buffers(C)[1:2])
                            @test all(j -> issorted(view(idx, ptr[j]:(ptr[j + 1] - 1))), 1:(length(ptr) - 1))
                        end
                    end

                    A = SparseMatrixCSC{T, Int32}(sprand(T, 15, 10, 0.3))
                    @test_throws DimensionMismatch MA(A) * MB(A)
                    # the product is usable in further oneMKL operations
                    C = MA(A) * MB(SparseMatrixCSC{T, Int32}(sprand(T, 10, 12, 0.3)))
                    x = rand(T, 12)
                    @test Array(C * oneArray(x)) ≈ SparseMatrixCSC(C) * x
                    # and as an operand of another product
                    D = SparseMatrixCSC{T, Int32}(sprand(T, 12, 8, 0.3))
                    @test SparseMatrixCSC(C * MB(D)) ≈ SparseMatrixCSC(C) * D
                end

                @testset "empty products" begin
                    @testset "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                        A = SparseMatrixCSC{T, Int32}(sprand(T, 15, 10, 0.3))
                        Z = spzeros(T, Int32, 10, 12)
                        C = SparseMatrix(A) * SparseMatrix(Z)
                        @test size(C) == (15, 12) && nnz(C) == 0
                        @test all(isone, Array(GPUArrays.sparse_buffers(C)[1]))
                        # nonzero operands whose product has no entries
                        D1 = SparseMatrixCSC{T, Int32}(sparse([1], [1], T[1], 3, 3))
                        D2 = SparseMatrixCSC{T, Int32}(sparse([2], [2], T[1], 3, 3))
                        C = SparseMatrix(D1) * SparseMatrix(D2)
                        @test nnz(C) == 0
                        @test all(isone, Array(GPUArrays.sparse_buffers(C)[1]))
                        @test SparseMatrixCSC(C) == D1 * D2
                    end
                end
            end

            @testset "products with HermOrSym operands (#718)" begin
                # not symmetric, so that ignoring the wrapper changes the result
                A = sprand(T, 10, 10, 0.5)
                D = rand(T, 10, 10)
                x = rand(T, 10)
                B = rand(T, 10, 2)
                dx = oneVector{T}(x)
                dB = oneMatrix{T}(B)
                dD = oneMatrix{T}(D)
                @testset "$SparseMatrix" for SparseMatrix in coo_csr_csc_matrices
                    dA = SparseMatrix(A)
                    for wrap in (Symmetric, Hermitian), uplo in (:U, :L)
                        Aw = Matrix(wrap(A, uplo))
                        @test collect(sparse(wrap(dA, uplo))) ≈ Aw
                        SparseMatrix == oneSparseMatrixCOO && continue

                        @test collect(wrap(dA, uplo) * dx) ≈ Aw * x
                        @test collect(wrap(dA, uplo) * dB) ≈ Aw * B
                        alpha = rand(T)
                        beta = rand(T)
                        y = rand(T, 10)
                        C = rand(T, 10, 2)
                        @test alpha * Aw * x + beta * y ≈ collect(mul!(oneVector{T}(y), wrap(dA, uplo), dx, alpha, beta))
                        @test alpha * Aw * B + beta * C ≈ collect(mul!(oneMatrix{T}(C), wrap(dA, uplo), dB, alpha, beta))

                        # symmetric dense operand
                        @test collect(dA * wrap(dD, uplo)) ≈ A * wrap(D, uplo)
                        E = rand(T, 10, 10)
                        @test alpha * Aw * wrap(D, uplo) + beta * E ≈
                            collect(mul!(oneMatrix{T}(E), wrap(dA, uplo), wrap(dD, uplo), alpha, beta))
                    end
                end
            end

        @testset "sparse symv" begin
                @testset  "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    @testset "uplo = $uplo" for uplo in ('L', 'U')
                    A = sprand(T, 10, 10, 0.5)
                    A = A + transpose(A)
                    x = rand(T, 10)
                    y = rand(T, 10)

                    dA = uplo == 'L' ? SparseMatrix(A |> tril) : SparseMatrix(A |> triu)
                    dx = oneVector{T}(x)
                    dy = oneVector{T}(y)

                    alpha = rand(T)
                    beta = rand(T)
                    oneMKL.sparse_symv!(uplo, alpha, dA, dx, beta, dy)
                        @test alpha * A * x + beta * y ≈ collect(dy)
                end
            end
        end

            @testset "sparse trmv" begin
                @testset  "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                        for (uplo, diag, wrapper) in [
                                ('L', 'N', LowerTriangular), ('L', 'U', UnitLowerTriangular),
                                ('U', 'N', UpperTriangular), ('U', 'U', UnitUpperTriangular),
                            ]
                            (transa == 'N') || continue
                            A = sprand(T, 10, 10, 0.5)
                            x = rand(T, 10)
                            y = rand(T, 10)

                            B = uplo == 'L' ? tril(A) : triu(A)
                            B = diag == 'U' ? B - Diagonal(B) + I : B
                            dA = SparseMatrix(B)
                            dx = oneVector{T}(x)
                            dy = oneVector{T}(y)

                            alpha = rand(T)
                            beta = rand(T)

                            if SparseMatrix == oneSparseMatrixCSC
                                @test_broken sparse_optimize_trmv!(uplo, transa, diag, dA) # Intel oneAPI limitation: CSC triangular operations not supported
                                @test_throws ArgumentError oneMKL.sparse_optimize_trmv!(uplo, transa, diag, dA)
                                @test_throws ArgumentError oneMKL.sparse_trmv!(uplo, transa, diag, alpha, dA, dx, beta, dy)
                            else
                                oneMKL.sparse_optimize_trmv!(uplo, transa, diag, dA)
                                oneMKL.sparse_trmv!(uplo, transa, diag, alpha, dA, dx, beta, dy)
                                @test alpha * wrapper(opa(A)) * x + beta * y ≈ collect(dy)
                            end
                        end
                end
            end
        end

            @testset "sparse trsv" begin
                @testset  "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    for (uplo, diag, wrapper) in [('L', 'N', LowerTriangular), ('L', 'U', UnitLowerTriangular),
                                ('U', 'N', UpperTriangular), ('U', 'U', UnitUpperTriangular),
                            ]
                            (transa == 'N') || continue
                        alpha = rand(T)
                        A = rand(T, 10, 10) + I
                        A = sparse(A)
                            x = rand(T, 10)
                            y = rand(T, 10)

                        B = uplo == 'L' ? tril(A) : triu(A)
                        B = diag == 'U' ? B - Diagonal(B) + I : B
                            dA = SparseMatrix(B)
                            dx = oneVector{T}(x)
                            dy = oneVector{T}(y)

                            if SparseMatrix == oneSparseMatrixCSC
                                @test_broken sparse_optimize_trsv!(uplo, transa, diag, dA) # Intel oneAPI limitation: CSC triangular operations not supported
                                @test_throws ArgumentError oneMKL.sparse_optimize_trsv!(uplo, transa, diag, dA)
                                @test_throws ArgumentError oneMKL.sparse_trsv!(uplo, transa, diag, alpha, dA, dx, dy)
                            else
                                oneMKL.sparse_optimize_trsv!(uplo, transa, diag, dA)
                                oneMKL.sparse_trsv!(uplo, transa, diag, alpha, dA, dx, dy)
                                y = wrapper(opa(A)) \ (alpha * x)
                                @test y ≈ collect(dy)
                            end
                        end
                    end
                end
            end

            @testset "sparse trsm" begin
                @testset  "$SparseMatrix" for SparseMatrix in csr_csc_matrices
                    @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                        @testset "transx = $transx" for (transx, opx) in [('N', identity), ('T', transpose), ('C', adjoint)]
                            (transx != 'N') && continue
                            for (uplo, diag, wrapper) in [
                                    ('L', 'N', LowerTriangular), ('L', 'U', UnitLowerTriangular),
                                    ('U', 'N', UpperTriangular), ('U', 'U', UnitUpperTriangular),
                                ]
                                (transa == 'N') || continue
                                alpha = rand(T)
                                A = rand(T, 10, 10) + I
                                A = sparse(A)
                                X = transx == 'N' ? rand(T, 10, 4) : rand(T, 4, 10)
                                Y = rand(T, 10, 4)

                                B = uplo == 'L' ? tril(A) : triu(A)
                                B = diag == 'U' ? B - Diagonal(B) + I : B
                                dA = SparseMatrix(B)
                                dX = oneMatrix{T}(X)
                                dY = oneMatrix{T}(Y)

                                if SparseMatrix == oneSparseMatrixCSC
                                    @test_broken sparse_optimize_trsm!(uplo, transa, diag, dA) # Intel oneAPI limitation: CSC triangular operations not supported
                                    @test_throws ArgumentError oneMKL.sparse_optimize_trsm!(uplo, transa, diag, dA)
                                    @test_throws ArgumentError oneMKL.sparse_trsm!(uplo, transa, transx, diag, alpha, dA, dX, dY)
                                    @test_throws ArgumentError oneMKL.sparse_optimize_trsm!(uplo, transa, diag, 4, dA)
                                else
                                    oneMKL.sparse_optimize_trsm!(uplo, transa, diag, dA)
                                    oneMKL.sparse_trsm!(uplo, transa, transx, diag, alpha, dA, dX, dY)
                                    Y = wrapper(opa(A)) \ (alpha * opx(X))
                                    @test Y ≈ collect(dY)

                                    oneMKL.sparse_optimize_trsm!(uplo, transa, diag, 4, dA)
                                end
                            end
                    end
                end
            end
        end
    end
end

@testset "LAPACK" begin
    @testset "$elty" for elty in intersect(eltypes, [Float32, Float64, ComplexF32, ComplexF64])
        m = 15
        n = 10
        p = 5

        @testset "geqrf!" begin
            A = rand(elty, m, n)
            d_A = oneArray(A)
            d_A, tau = oneMKL.geqrf!(d_A)
            tau_c = zeros(elty, n)
            LinearAlgebra.LAPACK.geqrf!(A, tau_c)
            @test tau_c ≈ Array(tau)
        end

        @testset "geqrf! -- orgqr!" begin
            A = rand(elty, m, n)
            dA = oneArray(A)
            dA, τ = oneMKL.geqrf!(dA)
            oneMKL.orgqr!(dA, τ)
            @test dA' * dA ≈ I
        end

        @testset "ormqr!" begin
            @testset "side = $side" for side in ['L', 'R']
                @testset "trans = $trans" for (trans, op) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    (trans == 'T') && (elty <: Complex) && continue
                    A = rand(elty, m, n)
                    dA = oneArray(A)
                    dA, dτ = oneMKL.geqrf!(dA)

                    hI = Matrix{elty}(I, m, m)
                    dI = oneArray(hI)
                    dH = oneMKL.ormqr!(side, 'N', dA, dτ, dI)
                    @test dH' * dH ≈ I

                    C = side == 'L' ? rand(elty, m, n) : rand(elty, n, m)
                    dC = oneArray(C)
                    dD = side == 'L' ? op(dH) * dC : dC * op(dH)

                    oneMKL.ormqr!(side, trans, dA, dτ, dC)
                    @test dC ≈ dD
                end
            end
        end

        @testset "potrf! -- potrs!" begin
            A = rand(elty,n,n)
            A = A*A' + I
            B = rand(elty,n,p)
            d_A = oneArray(A)
            d_B = oneArray(B)

            oneMKL.potrf!('L',d_A)
            oneMKL.potrs!('U',d_A,d_B)
            LAPACK.potrf!('L',A)
            LAPACK.potrs!('U',A,B)
            @test B ≈ collect(d_B)
        end

        @testset "LAPACK.potrf! info -- cholesky" begin
            A = rand(elty, n, n)
            A = A*A' + n*I
            d_A, info = LAPACK.potrf!('L', oneArray(A))
            @test info == 0
            @test tril(collect(d_A)) ≈ tril(LAPACK.potrf!('L', copy(A))[1])
            C = cholesky(Hermitian(oneArray(A), :L))
            @test issuccess(C)
            @test tril(collect(C.factors)) ≈ cholesky(Hermitian(A, :L)).L

            # not positive definite at column j: info == j, as LAPACK
            N = 100
            G = rand(elty, N, N)
            H = Matrix(Hermitian(G*G' + N*I))
            for j in (1, 17, 32)
                Hj = copy(H); Hj[j, j] = -one(elty)
                @test LAPACK.potrf!('L', oneArray(Hj))[2] == j
                @test LAPACK.potrf!('U', oneArray(Hj))[2] == j
                @test !issuccess(cholesky(Hermitian(oneArray(Hj), :L); check = false))
            end
            # oneMKL before 2026.3 names the failing column relative to its 32-wide panel
            # beyond column 32 (column 50 comes back as 18, or as 1042 for complex types);
            # the factor's diagonal still holds the failed pivot at column j
            for j in (33, 50, N)
                Hj = copy(H); Hj[j, j] = -one(elty)
                d_Hj, info = LAPACK.potrf!('L', oneArray(Hj))
                @test info == j broken=(oneMKL.version() < v"2026.3")
                d = real.(diag(collect(d_Hj)))
                @test findfirst(x -> !(isfinite(x) && x > 0), d) == j
            end
        end

        # @testset "sytrf!" begin
        #     A = rand(elty,n,n)
        #     A = A + A'
        #     d_A = oneArray(A)
        #     d_A, d_ipiv = oneMKL.sytrf!('U',d_A)
        #     h_A = collect(d_A)
        #     h_ipiv = collect(d_ipiv)
        #     A, ipiv = LAPACK.sytrf!('U',A)
        #     @test ipiv == h_ipiv
        #     @test A ≈ h_A
        # end

        @testset "getrf! -- getri!" begin
            A = rand(elty, m, m)
            d_A = oneArray(A)
            d_A, d_ipiv = oneMKL.getrf!(d_A)
            h_A, ipiv = LAPACK.getrf!(A)
            @test h_A ≈ Array(d_A)

            d_A = oneMKL.getri!(d_A, d_ipiv)
            h_A = LAPACK.getri!(h_A, ipiv)
            @test h_A ≈ Array(d_A)
        end

        @testset "LAPACK.getrf! info -- lu" begin
            A = rand(elty, m, m) + m*I
            d_A, d_ipiv, info = LAPACK.getrf!(oneArray(A))
            h_A, ipiv, h_info = LAPACK.getrf!(copy(A))
            @test info == h_info == 0
            @test collect(d_A) ≈ h_A
            @test collect(d_ipiv) == ipiv
            F = lu(oneArray(A))
            @test issuccess(F)
            @test collect(F.factors) ≈ h_A
            @test collect(F.ipiv) == ipiv

            # exactly singular: info is the zero pivot, as LAPACK
            S = copy(A); S[:, 3] .= 0
            @test LAPACK.getrf!(oneArray(S))[3] == LAPACK.getrf!(copy(S))[3] == 3
            @test !issuccess(lu(oneArray(S); check = false))
        end

        @testset "getrf_batched! -- getri_batched!" begin
            bA = [rand(elty, m, m) for i in 1:p]
            d_bA = oneMatrix{elty}[]
            for i in 1:p
                push!(d_bA, oneMatrix(bA[i]))
            end

            d_ipiv, d_bA = oneMKL.getrf_batched!(d_bA)
            h_bA = [collect(d_bA[i]) for i in 1:p]

            ipiv = Vector{Int64}[]
            for i = 1:p
                _, ipiv_i, info = LAPACK.getrf!(bA[i])
                push!(ipiv, ipiv_i)
                @test bA[i] ≈ h_bA[i]
            end

            d_ipiv, d_bA = oneMKL.getri_batched!(d_bA, d_ipiv)
            h_bA = [collect(d_bA[i]) for i in 1:p]
            for i = 1:p
                LAPACK.getri!(bA[i], ipiv[i])
                @test bA[i] ≈ h_bA[i]
            end
        end

        # @testset "getrs_batched!" begin
        #     bA = [rand(elty, m, m) for i in 1:p]
        #     bB = [rand(elty, m, n) for i in 1:p]
        #     d_bA = oneMatrix{elty}[]
        #     d_bB = oneMatrix{elty}[]
        #     for i in 1:p
        #         push!(d_bA, oneMatrix(bA[i]))
        #         push!(d_bB, oneMatrix(bB[i]))
        #     end

        #     d_ipiv, d_bA = oneMKL.getrf_batched!(d_bA)
        #     d_bX = oneMKL.getrs_batched!(d_bA, d_ipiv, d_bB)
        #     h_bX = [collect(d_bX[i]) for i in 1:p]
        #     for i = 1:p
        #         @test bA[i] * hbX[i] ≈ bB[i]
        #     end
        # end

        @testset "potrf_batched! -- potrs_batched!" begin
            A = [rand(elty,n,n) for i = 1:p]
            A = [A[i]' * A[i] + I for i = 1:p]
            B = [rand(elty,n,p) for i = 1:p]
            d_A = oneMatrix{elty}[]
            d_B = oneMatrix{elty}[]
            for i in 1:p
                push!(d_A, oneMatrix(A[i]))
                push!(d_B, oneMatrix(B[i]))
            end

            oneMKL.potrf_batched!(d_A)
            oneMKL.potrs_batched!(d_A, d_B)
            for i = 1:p
                LAPACK.potrf!('L', A[i])
                LAPACK.potrs!('L', A[i], B[i])
                @test B[i] ≈ collect(d_B[i])
            end
        end

        @testset "geqrf_batched! -- -- orgqr_batched!" begin
            A = [rand(elty,m,n) for i in 1:p]
            d_A = oneMatrix{elty}[]
            for i in 1:p
                push!(d_A, oneMatrix(A[i]))
            end

            d_tau, d_A = oneMKL.geqrf_batched!(d_A)
            oneMKL.orgqr_batched!(d_A, d_tau)
            for d_Ai in d_A
                @test d_Ai' * d_Ai ≈ I
            end
        end

        @testset "gebrd!" begin
            A = rand(elty,m,n)
            d_A = oneArray(A)
            d_A, d_D, d_E, d_tauq, d_taup = oneMKL.gebrd!(d_A)
            h_A = collect(d_A)
            h_D = collect(d_D)
            h_E = collect(d_E)
            h_tauq = collect(d_tauq)
            h_taup = collect(d_taup)
            A,d,e,q,p = LAPACK.gebrd!(A)
            @test A ≈ h_A
            @test d ≈ h_D
            @test e[min(m,n)-1] ≈ h_E[min(m,n)-1]
            @test q ≈ h_tauq
            @test p ≈ h_taup
        end

        @testset "gesvd!" begin
            A = rand(elty,m,n)
            d_A = oneMatrix(A)
            U, Σ, Vt = oneMKL.gesvd!('A', 'A', d_A)
            @test A ≈ collect(U[:,1:n] * Diagonal(Σ) * Vt)

            for jobu in ('A', 'S', 'N', 'O')
                for jobvt in ('A', 'S', 'N', 'O')
                    (jobu == 'A') && (jobvt == 'A') && continue
                    (jobu == 'O') && (jobvt == 'O') && continue
                    d_A = oneMatrix(A)
                    U2, Σ2, Vt2 = oneMKL.gesvd!(jobu, jobvt, d_A)
                    @test Σ ≈ Σ2
                end
            end
        end

        @testset "syevd! -- heevd!" begin
            @testset "uplo = $uplo" for uplo in ('L', 'U')
                A = rand(elty,n,n)
                B = A + A'
                A = uplo == 'L' ? tril(B) : triu(B)
                d_A = oneMatrix(A)
                W, V = elty <: Real ? oneMKL.syevd!('V', uplo, d_A) : oneMKL.heevd!('V', uplo, d_A)
                @test B ≈ collect(V * Diagonal(W) * V')

                d_A = oneMatrix(A)
                d_W = elty <: Real ? oneMKL.syevd!('N', uplo, d_A) : oneMKL.heevd!('N', uplo, d_A)
            end
        end

        @testset "eigen -- eigvals" begin
            @testset "$wrapper, uplo = $uplo" for wrapper in (elty <: Real ? (Symmetric, Hermitian) : (Hermitian,)),
                                                  uplo in (:L, :U)
                A = rand(elty,n,n)
                B = A + A'
                # only the triangle named by `uplo` may be read
                C = copy(B)
                uplo == :U ? (C[n,1] = 42) : (C[1,n] = 42)
                d_C = oneMatrix(C)
                F = eigen(wrapper(d_C, uplo))
                @test F.values isa oneVector{real(elty)}
                @test F.vectors isa oneMatrix{elty}
                @test collect(F.values) ≈ eigvals(wrapper(B, uplo))
                @test B ≈ collect(F.vectors * Diagonal(F.values) * F.vectors')
                # the input is left as it was
                @test collect(d_C) == C
                @test collect(eigvals(wrapper(d_C, uplo))) ≈ eigvals(wrapper(B, uplo))

                F = eigen(wrapper(d_C, uplo); sortby = abs)
                @test collect(F.values) ≈ eigvals(wrapper(B, uplo); sortby = abs)
                @test B ≈ collect(F.vectors * Diagonal(F.values) * F.vectors')
                @test collect(eigvals(wrapper(d_C, uplo); sortby = abs)) ≈ eigvals(wrapper(B, uplo); sortby = abs)
            end
        end

        @testset "sygvd! -- hegvd!" begin
            A = rand(elty,m,m)
            B = rand(elty,m,m)
            A = A*A' + I
            B = B*B' + I
            d_A = oneArray(A)
            d_B = oneArray(B)
            d_W, d_VA, d_VB = elty <: Real ? oneMKL.sygvd!(1, 'V','U', d_A, d_B) : oneMKL.hegvd!(1, 'V','U', d_A, d_B)
            h_W = collect(d_W)
            h_VA = collect(d_VA)
            h_VB = collect(d_VB)
            Eig = eigen(Hermitian(A), Hermitian(B))
            @test Eig.values ≈ h_W
            @test A * h_VA ≈ B * h_VA * Diagonal(h_W) rtol=1e-4
            @test h_VA' * B * h_VA ≈ I
        end
    end
end

@testset "stream interleave" begin
    # Julia kernels run on the task's immediate command list, oneMKL work on the
    # companion queue; the boundary in `sycl_queue`/`mkl_wait!` must order the two.
    # Broadcast → gemm → broadcast, iterated with no intermediate synchronization.
    T = Float32
    interleave_n = 64
    A0 = rand(T, interleave_n, interleave_n)
    B0 = rand(T, interleave_n, interleave_n)
    A = oneArray(A0)
    B = oneArray(B0)
    C = oneAPI.zeros(T, interleave_n, interleave_n)
    hA = copy(A0)
    hC = zeros(T, interleave_n, interleave_n)
    for i in 1:100
        A .= A .+ T(1 / i)
        mul!(C, A, B)
        C .= C .+ T(1)

        hA .= hA .+ T(1 / i)
        hC .= hA * B0 .+ T(1)
    end
    @test Array(C) ≈ hC rtol=1e-4

    # the dirty flag makes the next Julia-side submission wait on oneMKL work
    s = oneAPI.global_stream(oneAPI.context(), oneAPI.device())
    mul!(C, A, B)
    @test s.mkl_dirty
    oneAPI.oneL0.synchronize()
    @test !s.mkl_dirty

    # scalar-result path (synchronizes inside the support library) between kernels
    x = oneArray(rand(T, 1000))
    y = oneArray(rand(T, 1000))
    x .= x .+ T(1)
    d = dot(x, y)
    z = x .* y
    @test d ≈ sum(Array(z)) rtol=1e-3
end

@testset "LinearAlgebra edge cases" begin

@testset "triangular operations on strided views" begin
    T, n = Float32, 4
    # the first n rows can be addressed by BLAS, every other row can't
    @testset "rows $rows" for rows in (1:n, 1:2:2n)
        # the CPU reference uses copies: before 1.10.13, LinearAlgebra rejects these views
        # or passes them to LAPACK as if they were contiguous
        v(X) = X isa oneArray ? view(X, rows, 1:n) : X[rows, 1:n]

        A = rand(T, 2n, 2n)
        for i in 1:n
            A[rows[i], i] += 4
        end
        B = rand(T, 2n, n)

        @test testf((A, B) -> UpperTriangular(v(A)) \ v(B), A, B)
        @test testf((A, B) -> LowerTriangular(v(A))' \ v(B), A, B)
        @test testf((A, B) -> UnitUpperTriangular(v(A)) \ v(B)', A, B)
        @test testf((A, B) -> v(B) / UpperTriangular(v(A)), A, B)
        @test testf((A, B) -> v(B)' / transpose(LowerTriangular(v(A))), A, B)

        @test testf((A, B) -> UpperTriangular(v(A)) * v(B), A, B)
        @test testf((A, B) -> transpose(LowerTriangular(v(A))) * v(B), A, B)
        @test testf((A, B) -> v(B) * UnitUpperTriangular(v(A)), A, B)
        @test testf((A, B) -> v(B) * LowerTriangular(v(A))', A, B)

        @test testf((A, B) -> copy(ldiv!(LowerTriangular(v(A)), v(B))), A, B)
        @test testf((A, B) -> copy(lmul!(UpperTriangular(v(A)), v(B))), A, B)
        @test testf((A, B) -> copy(rdiv!(v(B), UnitLowerTriangular(v(A)))), A, B)

        @test testf(A -> triu(parent(inv(UpperTriangular(v(A))))), A)
        @test testf(A -> tril(parent(inv(LowerTriangular(v(A))))), A)

        # LinearAlgebra's BLAS calls only take views with contiguous columns
        if step(rows) == 1
            @test testf((A, B) -> Symmetric(v(A)) * v(B), A, B)
            @test testf((A, B) -> v(B)' * Hermitian(v(A), :L), A, B)
        end

        @testset "vector $vrows" for vrows in (1:n, 1:2:2n, n:-1:1)
            w(x) = x isa oneArray ? view(x, vrows) : x[vrows]
            b = rand(T, 2n)
            @test testf((A, b) -> UpperTriangular(v(A)) \ w(b), A, b)
            @test testf((A, b) -> LowerTriangular(v(A))' \ w(b), A, b)
            @test testf((A, b) -> copy(ldiv!(UpperTriangular(v(A)), w(b))), A, b)
            @test testf((A, b) -> v(A) * w(b), A, b)
            if step(rows) == 1
                @test testf((A, b) -> UnitLowerTriangular(v(A)) * w(b), A, b)
                @test testf((A, b) -> Symmetric(v(A)) * w(b), A, b)
                @test testf((A, b) -> Hermitian(v(A))' * w(b), A, b)
            end
        end
    end
end

@testset "false is a strong zero, $T" for T in (Float32, ComplexF32)
    n = 4
    nan(d...) = fill(T(NaN), d...)
    A, B, x = rand(T, n, n), rand(T, n, n), rand(T, n)

    @test testf((C, A, B) -> mul!(C, A, B, false, true), rand(T, n, n), nan(n, n), B)
    @test testf((C, A, B) -> mul!(C, A, B, true, false), nan(n, n), A, B)
    @test testf((y, A, x) -> mul!(y, A, x, false, true), rand(T, n), nan(n, n), x)
    @test testf((y, A, x) -> mul!(y, A, x, true, false), nan(n), A, x)
    @test testf((C, A, B) -> mul!(C, Symmetric(A), B, true, false), nan(n, n), A, B)
    @test testf((y, A, x) -> mul!(y, Symmetric(A), x, true, false), nan(n), A, x)
    @test testf((C, A) -> mul!(C, A', A, true, false), nan(n, n), A)
    @test testf((C, A) -> transpose!(C, A), nan(n, n), A)
    @test testf((C, x, A) -> mul!(C, Diagonal(x), A), nan(n, n), x, A)
    @test testf((C, A, B) -> mul!(C, UpperTriangular(A), B), nan(n, n), A, B)

    @testset "$(isnothing(rows) ? "dense" : "rows $rows")" for rows in (nothing, 1:2:12)
        v(x) = isnothing(rows) ? x : view(x, rows)
        m = isnothing(rows) ? 6 : 12
        x, y = rand(T, m), rand(T, m)
        @test testf(x -> rmul!(v(x), false), nan(m))
        @test testf((x, y) -> axpby!(T(2), v(x), false, v(y)), x, nan(m))
        @test testf((x, y) -> axpby!(false, v(x), T(3), v(y)), nan(m), y)
        @test testf((x, y) -> copy(first(rotate!(v(x), v(y), false, true))), nan(m), y)
    end
end

@testset "Diagonal" begin
    @testset "norm(::Diagonal, $p)" for p in (2, 1, Inf, -Inf, 0, -1)
        @test testf(d -> norm(Diagonal(d), p), rand(Float32, 4))
    end
    @test_throws SingularException inv(Diagonal(oneArray(Float32[1, 0, 2])))
end

@testset "dot of strided views, $T" for T in (Float32, ComplexF32)
    x, y = rand(T, 12), rand(T, 12)
    @test testf((x, y) -> dot(view(x, 1:2:12), view(y, 1:2:12)), x, y)
    @test testf((x, y) -> dot(view(x, 12:-2:1), view(y, 1:2:12)), x, y)
    T <: Complex && @test testf((x, y) -> transpose(view(x, 1:2:12)) * view(y, 1:2:12), x, y)
end

@testset "unit triangular products, $T" for T in (Float32, ComplexF32)
    S, R = rand(T, 4, 4), rand(T, 4, 4)
    @test testf((S, R) -> UnitLowerTriangular(S) * UnitUpperTriangular(R), S, R)
end

end

@testset "asynchronous execution" begin
    # most wrappers return once oneMKL has submitted its work. keep the companion queue
    # busy with large products, and check whether a call returns before they complete.
    T = Float32
    queue = oneAPI.global_queue(oneAPI.context(), oneAPI.device())
    big = oneAPI.rand(T, 4096, 4096)
    big_out = similar(big)
    function returns_early(f)
        f(); oneAPI.synchronize()   # compile and allocate first
        for _ in 1:8
            mul!(big_out, big, big)
        end
        f()
        early = !Base.isdone(queue)
        oneAPI.synchronize()
        return early
    end

    n = 32
    A = oneArray(rand(T, n, n))
    B = oneArray(rand(T, n, n))
    C = oneArray(rand(T, n, n))
    L = oneArray(Matrix(LowerTriangular(rand(T, n, n))) + n*I)
    S = oneArray(Matrix(Hermitian(rand(T, n, n))) + n*I)
    F = cholesky(Hermitian(S, :L)).factors
    x = oneArray(rand(T, n))
    @test returns_early(() -> oneMKL.gemm!('N', 'N', one(T), A, B, zero(T), C))
    @test returns_early(() -> mul!(C, A, B))
    @test returns_early(() -> oneMKL.syrk!('L', 'N', one(T), A, zero(T), C))
    @test returns_early(() -> oneMKL.trsm!('L', 'L', 'N', 'N', one(T), L, B))
    @test returns_early(() -> oneMKL.potrs!('L', F, B))
    # host results, and the factorizations returning `info`, wait
    @test !returns_early(() -> dot(x, x))
    @test !returns_early(() -> oneMKL._potrf!('L', S))

    # chains of dependent calls, read back from this task and from another one
    hA = Array(A)
    function chain()
        X, Y = copy(A), similar(A)
        for _ in 1:20
            oneMKL.gemm!('N', 'N', T(1/n), X, A, zero(T), Y)
            X, Y = Y, X
        end
        return X
    end
    hX = copy(hA)
    for _ in 1:20
        hX = T(1/n) * hX * hA
    end
    @test Array(chain()) ≈ hX rtol=1e-3
    X = chain()
    @test fetch(Threads.@spawn Array(X)) ≈ hX rtol=1e-3

    # failures are reported when the factorization runs after queued work
    D = Matrix{T}(I, n, n)
    D[3, 3] = -1
    for _ in 1:4
        mul!(big_out, big, big)
    end
    @test_throws PosDefException cholesky(Hermitian(oneArray(D), :L))
    @test !issuccess(cholesky(Hermitian(oneArray(D), :L); check = false))
end

@testset "reclaiming sparse matrix handles" begin
    A = oneSparseMatrixCSR(sparse(Float32[1 2; 0 3]))
    handle = oneMKL.sparse_matrix_handle(A)     # created on first use
    finalize(GPUArrays.sparse_cache(A))         # which owns the handle
    @test handle in oneMKL._deferred_sparse_handles
    oneL0._run_reclaim_callbacks()
    @test isempty(oneMKL._deferred_sparse_handles)
end
