using Test, FeastKit, Krylov, LinearAlgebra, SparseArrays, Logging, Random

if !isdefined(@__MODULE__, :FeastTestFixtures)
    include(joinpath(@__DIR__, "..", "support", "fixtures.jl"))
end
using .FeastTestFixtures: matrix_around_start_block

@testset "Completeness of an interval or contour solve" begin
    @testset "Full basis with distant outliers" begin
        # A distant value must not pull an exterior eigenvalue onto either
        # endpoint. Also include the exact endpoint to check multiplicity.
        for (T, outlier) in ((Float32, 5000f0), (Float64, 1e12)), side in (-1, 1)
            d = T[0.5, side, side * 1.001, outlier]
            interval = (-one(T), one(T))
            expected = sort(T[0.5, side])
            for storage in (Matrix, sparse), backend in (Threads.nthreads() > 1 ? (:serial, :threads) : (:serial,))
                r = feast(storage(Diagonal(d)), interval; backend)
                @test r.converged && r.M == 2 && r.values ≈ expected
            end
            for S in (T, Complex{T})
                r = feast_banded(reshape(S.(d), 1, :), 0, interval)
                @test r.converged && r.M == 2 && r.values ≈ expected
            end
        end
        # An interval can itself be extremely wide. Only the terms in a
        # candidate's quotient can justify rounding onto the smaller endpoint.
        for (T, outlier) in ((Float32, 5000f0), (Float64, 1e12)), S in (T, Complex{T})
            A = diagm(S[0.5, 1.001, outlier])
            r = feast(A, (-outlier, one(T)))
            @test r.converged && r.M == 1 && only(r.values) ≈ T(0.5)
            A = diagm(S[0.5, -0.001, outlier])
            r = feast(A, (zero(T), outlier))
            @test r.converged && r.M == 2 && first(r.values) ≈ T(0.5) && last(r.values) ≈ outlier
        end
        f = feastinit().fpm
        f[16], f[2] = 2, 4
        for T in (Float32, ComplexF32), storage in (Matrix, sparse)
            A = storage(Diagonal(T[0.99, 1e6, 1e6]))
            r = feast(A, (-1f0, 1f0); M0=3, fpm=copy(f))
            @test r.converged && r.M == 1 && only(r.values) ≈ 0.99f0
        end
    end

    @testset "Rotated eigenvectors at the boundary with a distant outlier" begin
        # The outlier now contributes to every row. A genuine endpoint
        # needs a rounding allowance, but the exterior root is resolvable.
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            R = real(T)
            outlier = R === Float32 ? 5000.0 : 1e12
            Q = Matrix(qr(randn(MersenneTwister(961), T <: Real ? Float64 : ComplexF64, 10, 10)).Q)
            for edge in (1.0, 1.001), m in (6, 10)
                d = [0.5, edge, outlier, (3.0:9.0)...]
                A = Matrix{T}(Hermitian(Q * Diagonal(d) * Q'))
                r = feast(A, (-one(R), one(R)); M0=m)
                expected = edge == 1.0 ? [0.5, 1.0] : [0.5]
                @test r.converged && r.M == length(expected) &&
                      isapprox(r.values, expected; atol=5e-4) && last(r.values) <= 1
            end
        end
    end

    @testset "Partial basis with distant outliers" begin
        # A partial projection can put an exterior pair just inside the
        # interval. Its residual must also resolve the distance to the edge.
        f = feastinit().fpm
        f[16] = 2
        for T in (Float32, ComplexF32)
            A = diagm(T[0.5, 1.001, 1e12, fill(10, 13)...])
            r = feast(A, (-1f0, 1f0); M0=8, fpm=copy(f))
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
                  (r.converged && r.M == 1 && only(r.values) ≈ 0.5f0)
            A = diagm(T[-1e-5, 1e12, fill(1e4, 14)...])
            r = feast(A, (0f0, 5000f0); M0=4, fpm=copy(f))
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) || (r.converged && r.M == 0)
        end
    end

    @testset "An endpoint and a nearby exterior root in the same partial basis" begin
        f = feastinit().fpm
        f[16] = 2
        for T in (Float32, ComplexF32, Float64, ComplexF64)
            R = real(T)
            # Both Ritz vectors can contain some of the exterior direction.
            # Their separate quotients can then both be just outside.
            for edge in (0, 1)
                d = T[0.5, edge, edge == 0 ? -1e-5 : 1.00001, 5000, fill(10, 12)...]
                r = feast(diagm(d), (zero(R), one(R)); M0=5, fpm=copy(f))
                @test r.converged && r.M == 2 && r.values ≈ sort(R[0.5, edge])
            end
        end
        # When discarding a spurious pair, the distant eigenvalue must
        # not hide the only genuine pair in the interval.
        d = ComplexF32[2.5, 12, 9, 1e12, 6, 10, 7, 15, 5, 13, 1.003, 11, 4, 1, 14, 8]
        r = feast(diagm(d), (-1f0, 1f0); M0=8, fpm=f)
        @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
              (r.converged && r.M == 1 && only(r.values) ≈ 1f0)
    end

    @testset "Projected cancellation at a zero endpoint" begin
        # The projected equation can already have rounded away a zero
        # eigenvalue even when its reduced eigenvector is a coordinate axis.
        Q = Matrix(qr(randn(MersenneTwister(421), 24, 24)).Q)
        for T in (Float32, Float64, ComplexF32, ComplexF64), m in (8, 24)
            A = Matrix{T}(Hermitian(Q * Diagonal(0.0:23.0) * Q'))
            r = feast(A, (zero(real(T)), real(T)(3.5)); M0=m)
            @test r.converged && r.M == 4 && r.values ≈ 0:3
            @test !isempty(r.values) && 0 <= first(r.values) <= 100eps(real(T))
        end
    end

    @testset "A full-width general seed still needs a projection" begin
        A = diagm(ComplexF64[0, 10])
        op = LinearOperator{ComplexF64}((y, x) -> mul!(y, A, x), size(A))
        for δ in (1e-5, 0.0)
            # Invertible but nearly parallel, then exactly repeated.
            seed = [δ 0.0; 1.0 1.0]
            for r in (feast_general(A, 0.0im, 1.0; initial_subspace=seed),
                      feast_general(sparse(A), 0.0im, 1.0; initial_subspace=seed),
                      feast_general(op, 0.0im, 1.0; initial_subspace=seed, solver_opts=(restart=2,)),
                      feast_scsrev_complex!(sparse(A), 0.0im, 1.0, 2, feastinit().fpm;
                                            initial_subspace=seed))
                @test r.converged && r.M == 1 && abs(only(r.values)) < 1e-12
            end
        end
    end

    @testset "An exact seed and an unresolved second direction" begin
        for T in (Float64, ComplexF64), storage in (Matrix, sparse)
            A = storage(Diagonal(T[0.0, 0.99, fill(1.01, 8)...]))
            seed = Matrix{T}(I, 10, 1)
            short = feast(A, (-1.0, 1.0); M0=3, maxiter=1, initial_subspace=seed)
            @test short.info == Int(Feast_ERROR_NO_CONVERGENCE)
            r = feast(A, (-1.0, 1.0); M0=3, maxiter=80, initial_subspace=seed)
            @test r.converged && r.M == 2 && r.values ≈ [0.0, 0.99]

            # The absolute change after filtering can be tiny on both sides
            # of an endpoint. The search still needs to separate them.
            close = storage(Diagonal(T[0.0, 0.99999, fill(1.00001, 8)...]))
            r = feast(close, (-1.0, 1.0); M0=3, maxiter=8, initial_subspace=seed)
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
                  (r.converged && r.M == 2 && r.values ≈ [0.0, 0.99999])

            # Small B-norm can conceal a direction even when the remaining
            # Ritz values are well outside the interval.
            A = storage(Diagonal(T[0.5, 1e-9, 2.3, 2.3, 2.3]))
            B = storage(Diagonal(T[1, 1e-9, 1, 1, 1]))
            r = feast(A, B, (0.0, 2.0); M0=3, initial_subspace=Matrix{T}(I, 5, 1))
            @test r.converged && r.M == 2 && r.values ≈ [0.5, 1.0]
        end
        # In a larger space the first random probe has small overlap even
        # with a direction that the filter will retain on later sweeps.
        n = 1000
        A = spdiagm([0.5, 1e-9, fill(2.3, n-2)...])
        B = spdiagm([1.0, 1e-9, ones(n-2)...])
        r = feast(A, B, (0.0, 2.0); M0=3, initial_subspace=Matrix{Float64}(I, n, 1))
        @test r.converged && r.M == 2 && r.values ≈ [0.5, 1.0]
    end

    @testset "Slowly separating directions without a seed" begin
        A = diagm(Float32[0, 0.999, fill(1.001, 48)...])
        for backend in (Threads.nthreads() > 1 ? (:serial, :threads) : (:serial,))
            r = feast(A, (-1f0, 1f0); M0=3, backend)
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
                  (r.converged && r.M == 2 && r.values ≈ Float32[0, 0.999])
            r = feast(A, (-1f0, 1f0); M0=3, maxiter=200, backend)
            @test r.converged && r.M == 2 && r.values ≈ Float32[0, 0.999]
        end
    end

    @testset "The only interior eigenvalue starts behind an exterior cluster" begin
        for T in (Float32, ComplexF32), storage in (Matrix, sparse)
            A = storage(Diagonal(T[0.999; fill(1.001, 49)]))
            for backend in (T === Float32 && Threads.nthreads() > 1 ? (:serial, :threads) : (:serial,))
                short = feast(A, (-1f0, 1f0); M0=3, maxiter=2, backend)
                @test short.info == Int(Feast_ERROR_NO_CONVERGENCE)
                r = feast(A, (-1f0, 1f0); M0=3, maxiter=200, backend)
                @test r.converged && r.M == 1
                @test only(r.values) ≈ 0.999f0 atol=4eps(Float32)
            end
        end
    end

    @testset "Screening spurious Ritz pairs still verifies the seed" begin
        for T in (Float64, ComplexF64), storage in (Matrix, sparse)
            # Each pair of opposite eigenvalues has a zero Rayleigh
            # quotient, but the seed has no component along the true zero.
            A = storage(Diagonal(T[0, -2, 2, -2, 2]))
            seed = T[0 0; 1 0; 1 0; 0 1; 0 1]
            short = feast(A, (-1., 1.); M0=2, initial_subspace=seed, maxiter=2)
            @test short.info == Int(Feast_ERROR_NO_CONVERGENCE)
            r = feast(A, (-1., 1.); M0=2, initial_subspace=seed)
            @test r.converged && r.M == 1 && abs(only(r.values)) < 1e-12

            # Keep the genuine pair while looking for the second one.
            A = storage(Diagonal(T[0, 0.5, -2, 2, -2, 2]))
            seed = T[1 0 0; 0 0 0; 0 1 0; 0 1 0; 0 0 1; 0 0 1]
            for r in (feast(A, (-1., 1.); M0=3, initial_subspace=seed),
                      feast_general(A, 0.0im, 1.; M0=3, initial_subspace=seed))
                @test r.converged && r.M == 2 && sort(r.values; by=real) ≈ [0., 0.5]
            end
        end
    end

    @testset "One exact eigenvector in a disk containing two" begin
        c = feast_circle(0., 1.; n=16)
        A = diagm(ComplexF64[0.; 0.99; fill(1.2, 48)])
        seed = Matrix{ComplexF64}(I, 50, 1)
        f = feastinit().fpm
        FeastKit.with_custom_contour(f, c) do
            for r in (feast(A, c; M0=3, initial_subspace=seed),
                      feast(sparse(A), c; M0=3, initial_subspace=seed),
                      feast_scsrev_complex!(sparse(A), 0.0im, 1., 3, f; initial_subspace=seed))
                @test r.converged && r.M == 2 && sort(r.values; by=real) ≈ [0., 0.99]
            end
        end
    end

    @testset "Small probe overlap in a large sparse subspace" begin
        n = 3000
        seed = Matrix{Float64}(I, n, 1)
        interval = spdiagm([0.; 0.99; fill(1.04, n-2)])
        disk = spdiagm(ComplexF64[0.; 0.99; fill(1.2, n-2)])
        c = feast_circle(0., 1.; n=16)
        for (A, region) in ((interval, (-1., 1.)), (disk, c))
            short = feast(A, region; M0=3, initial_subspace=seed, maxiter=2)
            @test short.info == Int(Feast_ERROR_NO_CONVERGENCE)
            r = feast(A, region; M0=3, initial_subspace=seed, maxiter=40)
            @test r.converged && r.M == 2 && sort(r.values; by=real) ≈ [0., 0.99]
        end
    end

    @testset "A resolved strong exterior pair leaves another direction available" begin
        f = feastinit().fpm
        f[2], f[16], f[18] = 2, 0, 30
        # The filter amplifies 1.001 more than 0, but its response at 4 is
        # far below its minimum over the interval.
        for T in (Float64, ComplexF64), storage in (Matrix, sparse)
            A = storage(Diagonal(T[0, 1.001, 4, 4, 4]))
            for backend in (T === Float64 && Threads.nthreads() > 1 ? (:serial, :threads) : (:serial,))
                r = feast(A, (-1., 1.); M0=3, fpm=copy(f), backend)
                @test r.converged && r.M == 1 && abs(only(r.values)) < 1e-12
            end
        end
    end

    @testset "Exterior eigenvalues near quadrature nodes" begin
        c = feast_circle(0.0, 1.0; n=16)
        z = c.Zne
        A = diagm([0, 0.99z[1], 1.01z[3], 1.01z[6]])
        expected = [0, 0.99z[1]]
        # Both exterior directions are amplified more strongly than the
        # eigenvector at zero. An accurate single pair is inconclusive.
        f = feastinit().fpm
        FeastKit.with_custom_contour(f, c) do
            for r in (feast(A, c; M0=3),
                      feast(sparse(A), c; M0=3),
                      feast_geev_complex_sym!(A, 0.0im, 1.0, 3, f),
                      feast_scsrev_complex!(sparse(A), 0.0im, 1.0, 3, f),
                      feast_sbev_complex!(FeastKit.full_to_banded(A, 0), 0, 0.0im, 1.0, 3, f))
                @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
                      (r.converged && r.M == 2 && sort(r.values; by=abs) ≈ expected)
            end
        end
        full = feast(A, c; M0=4)
        @test full.converged && full.M == 2 && sort(full.values; by=abs) ≈ expected

        # Every eigenvalue is outside but close enough to a pole to
        # amplify all three directions. A full basis cannot be saturated.
        outside = diagm(1.001 .* z[1:3])
        FeastKit.with_custom_contour(f, c) do
            for r in (feast(outside, c; M0=3), feast(sparse(outside), c; M0=3),
                      feast_geev_complex_sym!(outside, 0.0im, 1., 3, f),
                      feast_scsrev_complex!(sparse(outside), 0.0im, 1., 3, f),
                      feast_sbev_complex!(FeastKit.full_to_banded(outside, 0), 0, 0.0im, 1., 3, f))
                @test r.converged && isempty(r.values)
            end
        end
    end

    @testset "Eigenvalues on an endpoint belong to the interval" begin
        # Rounding computes an eigenvalue on either side of the endpoint it lies
        # on, which must not decide whether it is found.
        n = 60
        Q = Matrix(qr([sin(i * j + j^2 / 7) for i in 1:n, j in 1:n]).Q)
        L = LowerTriangular([i == j ? 1.0 : 0.2 / (i + j) for i in 1:n, j in 1:n])
        threads = Threads.nthreads() > 1
        for T in (Float32, Float64, ComplexF32, ComplexF64), storage in (Matrix, sparse)
            RT = real(T)
            U = Diagonal(T <: Real ? ones(n) : cispi.(range(0, 1; length=n))) * Q
            A = Matrix{T}(Hermitian(U * Diagonal(1.0:n) * U'))
            K, M = Matrix{T}(Hermitian(L * A * L')), Matrix{T}(Hermitian(L * L'))
            for backend in (T <: Real && threads ? (:serial, :threads) : (:serial,))
                for r in (feast(storage(A), (RT(5), RT(12)); M0=14, backend),
                          feast(storage(K), storage(M), (RT(5), RT(12)); M0=14, backend))
                    @test r.converged && r.M == 8
                    @test all(λ -> 5 <= λ <= 12, r.values)
                    @test r.values ≈ 5:12 rtol = 200eps(RT)
                end
            end
        end
        # Rotated pairs give a banded matrix with the same eigenvalues.
        c, s = cospi(0.2), sinpi(0.2)
        band = zeros(2, n)
        for j in 1:2:n
            band[2, j], band[2, j+1], band[1, j+1] = c^2 * j + s^2 * (j+1), s^2 * j + c^2 * (j+1), c * s
        end
        for T in (Float64, ComplexF64)
            r = feast_banded(T.(band), 1, (5.0, 12.0); M0=14)
            @test r.converged && r.M == 8 && all(λ -> 5 <= λ <= 12, r.values)
        end
        # The allowance is a few rounding errors wide.
        A = Matrix(Symmetric(Q * Diagonal(1.0:n) * Q'))
        for δ in (1e-11, 1e-8, 1e-5)
            @test feast(A, (5 - δ, 12 + δ); M0=14).M == 8
            r = feast(A, (5 + δ, 12 - δ); M0=14)
            @test r.converged && r.values ≈ 6:11
        end
        # A singular Laplacian searched from zero.
        for n in (200, 2000)
            path = spdiagm(-1 => fill(-1.0, n-1), 0 => [1.0; fill(2.0, n-2); 1.0], 1 => fill(-1.0, n-1))
            r = feast(path, (0.0, 2 - 2cospi(7.5 / n)); M0=16)
            @test r.converged && r.M == 8 && 0 <= first(r.values) < 1e-13
        end
    end

    @testset "Zolotarev filters with few nodes" begin
        # With 4 nodes the response is 0.15 everywhere outside, however far.
        n = 60
        d = collect(1.0:n)
        Q = Matrix(qr([sin(i * j + j^2 / 7) for i in 1:n, j in 1:n]).Q)
        A = Matrix(Symmetric(Q * Diagonal(d) * Q'))
        for nodes in (2, 3, 4, 5, 8), T in (Float64, ComplexF64)
            f = feastinit().fpm
            f[16], f[2] = 2, nodes
            solve(interval, m; options...) = feast(T.(A), interval; M0=m, fpm=f, options...)
            r = solve((9.5, 15.5), 10)
            @test r.converged && r.values ≈ 10:15
            r = solve((9.5, 15.5), 10; initial_subspace=T.(Q[:, 10:15]))
            @test r.converged && r.values ≈ 10:15
            r = solve((9.25, 9.75), 6)
            @test r.converged && r.M == 0
            # Mixtures of equally damped eigenvectors keep a value inside. They
            # must not use up the loops.
            D = spdiagm(0 => T.(((1:120) .- 60.5) ./ 6))
            for m in (18, 24, 36)
                r = feast(D, (-1.0, 1.0); M0=m, fpm=f)
                @test r.converged && r.values ≈ ((55:66) .- 60.5) ./ 6
            end
        end
        # A single node takes about 20 loops, more than the default.
        f = feastinit().fpm
        f[16], f[2], f[4] = 2, 1, 60
        r = feast(A, (9.5, 15.5); M0=12, fpm=f)
        @test r.converged && r.values ≈ 10:15
        # The filters for 1 to 3 nodes are those closest to 1 on the middle half of
        # the interval and to 0 beyond twice its width.
        for (nodes, error) in ((1, 1/8), (2, 0.0080666151680), (3, 0.000512347109))
            f = feastdefault!(setindex!(setindex!(feastinit().fpm, 2, 16), nodes, 2))
            c = feast_contour(-1.0, 1.0, f)
            offset = FeastKit._feast_filter_offset(Float64, f, false)
            ρ(x) = offset + 2real(FeastKit._feast_filter_value(x, c.Zne, c.Wne, false; offset=0))
            @test ρ(1.0) ≈ ρ(-1.0) ≈ 1/2
            @test maximum(x -> abs(ρ(x) - 1), range(-0.5, 0.5; length=1001)) ≈ error rtol = 1e-4
            @test maximum(x -> abs(ρ(2 / x)), range(-1, 1; length=1000)) ≈ error rtol = 1e-4
        end
    end

    @testset "Ordinary single-precision problems" begin
        # Rounding errors of dense shifted solves grow with the matrix size.
        n = 400
        Q = Matrix(qr([sin(i * j + j^2 / 7) for i in 1:n, j in 1:n]).Q)
        d = sort([mod(0.7548776662 * j^2, 1) for j in 1:n]) .* 2 .- 1
        for T in (Float32, ComplexF32)
            U = Diagonal(T <: Real ? ones(n) : cispi.(range(0, 1; length=n))) * Q
            A = Matrix{T}(Hermitian(U * Diagonal(d) * U'))
            for i in 10:40:370
                r = feast(A, Float32.((d[i] + d[i+1], d[i+9] + d[i+10]) ./ 2); M0=16)
                @test r.converged && r.M == 9
            end
        end
    end

    @testset "A lone eigenvalue next to an endpoint" begin
        # Early Ritz values can lie inside the interval by accident, while the
        # one that approaches the enclosed eigenvalue is still just outside.
        cases = (([-0.99999999, 1.1, 1.000001, -1.3, -11.0, -11.0],
                  [-0.7 0.2 2.0; -0.5 2.3 -0.9; 0.5 1.1 -1.4; -0.3 -1.5 0.0; -0.1 -0.7 0.6; 0.7 1.6 -0.9], 0, 6, 1),
                 ([-0.999999, 101.0, -2.0, 1.01, 2.0],
                  [-1.7 1.0 -0.1 -0.0; 0.5 0.2 -0.6 1.0; 0.5 -0.0 -0.3 -0.7; -0.3 1.4 -0.2 0.3; 1.3 0.1 0.1 0.8], 2, 4, 1),
                 ([-0.9999, 0.99999999, 2.0, -2.0, -2.0],
                  [-0.4 0.7 0.6; -1.0 0.6 1.4; 1.3 0.4 0.4; 1.2 -1.4 1.7; 0.6 -0.6 -0.8], 1, 3, 2))
        for (λ, C, rule, nodes, inside) in cases, T in (Float64, ComplexF64), storage in (Matrix, sparse)
            A = storage(matrix_around_start_block(T.(λ), C))
            T <: Real || (A = storage(Matrix(Hermitian(Matrix(A)))))
            f = feastinit().fpm
            f[16], f[2] = rule, nodes
            for backend in (T <: Real && Threads.nthreads() > 1 ? (:serial, :threads) : (:serial,))
                r = feast(A, (-1.0, 1.0); M0=size(C, 2), fpm=f, backend)
                @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) || (r.converged && r.M == inside)
            end
        end
    end

    @testset "A cluster across an endpoint, as narrow as the tolerance" begin
        # One pair can converge in the first sweep with the other enclosed eigenvalue
        # still missing. All columns are weak then, because random ones hardly overlap
        # with any single eigenvector. That is no evidence of a complete search.
        for T in (Float32, Float64)
            rng = MersenneTwister(1)
            results = map(1:300) do _
                d = fill(T(3), 60)
                d[randperm(rng, 60)[1:4]] = 1 .+ T[-7, -1, 1, 4] ./ 10^4
                feast(sparse(Diagonal(d)), (T(0.97), T(1)); M0=3, tol=1e-4)
            end
            @test !any(r -> r.converged && r.M != 2, results)
            @test count(r -> r.converged, results) > 280
        end
    end

    @testset "An enclosed eigenvalue next to a contour node" begin
        # The filter amplifies it by many orders of magnitude, which must not
        # make the other enclosed eigenvectors look negligible.
        n = 40
        outside = [(2 + mod(0.618j, 1)) * cispi(2 * mod(0.414j, 1)) for j in 1:n-4]
        Q = Matrix(qr([sin(i * j + j^2 / 7) for i in 1:n, j in 1:n]).Q)
        V = I + 0.4 .* [sin(i * j + 1.0) for i in 1:n, j in 1:n] ./ sqrt(n)
        c = feast_circle(0.0, 1.0; n=16)
        gauss = feast_gcontour(0.0im, 1.0, feastdefault!(feastinit().fpm))
        for δ in (1e-3, 1e-6, 1e-9, 1e-11, 1e-13), (nodes, region) in ((c.Zne, (c,)), (gauss.Zne, (0.0im, 1.0)))
            λ = ComplexF64[(1 - δ) * nodes[2], 0.3, -0.4im, 0.5 + 0.2im, outside...]
            G = V * Diagonal(λ) / V
            S = Q * Diagonal(λ) * transpose(Q)
            S = (S + transpose(S)) / 2
            solve(A) = length(region) == 1 ? feast(A, region...; M0=8) : feast_general(A, region...; M0=8)
            results = Any[solve(G), solve(sparse(G))]
            if length(region) == 2
                push!(results, feast_geev_complex_sym!(copy(S), region..., 8, feastinit().fpm),
                      feast_scsrev_complex!(sparse(S), region..., 8, feastinit().fpm),
                      feast_sbev_complex!(FeastKit.full_to_banded(S, n - 1), n - 1, region..., 8, feastinit().fpm))
            end
            for r in results
                @test r.converged && r.M == 4
                @test all(x -> minimum(abs, r.values .- x) < 1e-9, λ[1:4])
            end
        end
    end

    @testset "An eigenvalue on a contour node" begin
        # It hides the others behind its rounding errors. That may end the
        # search, but must not pass for a complete one.
        n = 30
        z = feast_gcontour(0.0im, 1.0, feastdefault!(feastinit().fpm)).Zne[2]
        V = I + 0.4 .* [sin(i * j + 1.0) for i in 1:n, j in 1:n] ./ sqrt(n)
        inner = ComplexF64[0.3, -0.4im, 0.5 + 0.2im]
        λ = [z; inner; [(2 + mod(0.618j, 1)) * cispi(2 * mod(0.414j, 1)) for j in 1:n-4]]
        for A in (Matrix(Diagonal(λ)), V * Diagonal(λ) / V), storage in (Matrix, sparse), M0 in (6, 10)
            r = with_logger(() -> feast_general(storage(A), 0.0im, 1.0; M0), NullLogger())
            @test !r.converged || all(x -> minimum(abs, r.values .- x) < 1e-9, inner)
        end
        # The refusal comes with advice.
        A = V * Diagonal(λ) / V
        @test_logs (:warn, r"Move the contour") match_mode = :any feast_general(A, 0.0im, 1.0; M0=10)
    end

    @testset "Strong directions hide no enclosed eigenvector" begin
        node = -0.9980452332983684 + 0.062335482595433526im
        cases = ((ComplexF64[node, -0.87im, 1.0788638084435536 + 0.21459935421774112im,
                             0.38651026668874067 + 0.9331183278363996im, 84 - 56im, -0.7778 - 0.7778im,
                             -1.0788638084435536 + 0.21459935421774112im, -0.7141778489984131 + 0.714177848998413im],
                  [-3 1 -3 -1; -4 2 -4 -4; 0 1 -3 -4; -2 -3 -2 -2; -4 2 0 -3; 3 -1 3 -4; -3 -4 0 4; -4 3 -4 1]),
                 (ComplexF64[node, 0.5586 - 0.5586im, 0.7778 - 0.7778im,
                             -0.38651026668874067 + 0.9331183278363996im, -0.7141778489984131 - 0.714177848998413im],
                  [-2 4 3; -2 -1 -4; -4 -4 3; 1 1 -4; 2 0 3]),
                 (ComplexF64[0.2841676397340049 - 0.9587735668701994im, -0.3061 - 0.7391im,
                             -0.7141778489984131 - 0.714177848998413im, 20 - 99im, -93 - 39im],
                  [-1.6 0.7 0.9; -0.5 1.6 1.0; 0.0 -1.3 -0.7; -2.6 -0.7 1.0; 1.5 1.8 -2.2]))
        for (λ, C) in cases, storage in (Matrix, sparse)
            # Two eigenvalues are enclosed, and one of them is next to a node.
            A = storage(matrix_around_start_block(λ, C; orthogonal=false))
            r = feast_general(A, 0.0im, 1.0; M0=size(C, 2), backend=:serial)
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) || (r.converged && r.M == 2)
            r = feast_general(A, 0.0im, 1.0; M0=length(λ), backend=:serial)
            @test r.converged && r.M == 2
        end
    end

    @testset "Moment iterations next to a contour node" begin
        cases = ((ComplexF64[-0.28413950710953845 + 0.9586786481921606im, 0.088 + 0.2125im,
                             -0.9331183278363996 + 0.38651026668874067im, 0.7141778489984131 - 0.714177848998413im,
                             -0.7141778489984131 + 0.714177848998413im],
                  [-0.6 1.1 -0.2; 1.3 -0.2 0.8; -0.3 -0.3 0.7; -0.1 1.8 0.4; -2.2 -0.8 -0.7]),
                 (ComplexF64[-0.7348164497615568 + 0.6781185701334403im, -0.4804 + 0.199im,
                             -0.7141778489984131 - 0.714177848998413im, -0.7141778489984131 - 0.714177848998413im,
                             -10.79 + 2.146im],
                  [-0.3 -2.0 2.2; -0.2 -0.4 -0.0; 0.4 0.0 1.4; -0.6 -0.7 0.3; -3.2 0.6 -0.8]))
        for (λ, C) in cases
            A = matrix_around_start_block(λ, C; orthogonal=false)
            coeffs = [-A, Matrix{ComplexF64}(I, 5, 5)]
            r = feast_grcipev!(coeffs, 1, 0.0im, 1.0, 3, feastinit().fpm)
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) || (r.converged && r.M == 2)
            r = feast_grcipev!(coeffs, 1, 0.0im, 1.0, 5, feastinit().fpm)
            @test r.converged && r.M == 2
            # On a node, only its own eigenvalue can be computed.
            on_node = copy(λ)
            on_node[1] = feast_gcontour(0.0im, 1.0, feastdefault!(feastinit().fpm)).Zne[3]
            A = matrix_around_start_block(on_node, C; orthogonal=false)
            r = feast_grcipev!([-A, Matrix{ComplexF64}(I, 5, 5)], 1, 0.0im, 1.0, 3, feastinit().fpm)
            @test !r.converged || any(x -> abs(x - λ[2]) < 1e-9, r.values)
        end
    end

    @testset "Quadratics with strong roots around the contour" begin
        # The moments have N = 3 columns for the enclosed roots and the exterior
        # ones that the filter barely damps. The companion solve settles which
        # of the six roots are enclosed.
        cases = (([-1.5 0.6 1.6; -0.1 0.1 0.1; 0.4 1.0 -0.5], [0.6 -0.5 -0.5; -2.1 1.3 0.6; -0.9 -1.0 1.2], -0.2 + 0.2im),
                 ([1.6 0.3 0.0; 1.4 0.2 -1.2; 1.2 0.8 0.3], [1.1 0.1 -0.5; 0.1 -0.2 1.2; 1.7 0.6 -1.1], 0.4 + 0.0im),
                 ([1.2 -0.2 -0.5; 0.8 2.1 0.2; -0.4 0.6 -0.4], [-0.6 -1.4 0.3; 0.0 -0.2 1.0; -0.4 1.5 -0.3], 0.3 + 0.6im),
                 ([-0.8 -1.8 0.0; -1.5 0.8 -0.6; 1.0 -1.6 1.1], [-0.5 -0.1 0.1; -0.3 -0.8 0.8; 1.0 -0.8 -0.3], 0.2 + 0.0im),
                 ([0.8 0.6 -0.8; 2.0 -0.6 0.4; 0.1 0.9 0.0], [-1.2 0.6 -0.2; -0.4 -0.4 0.1; 0.4 -0.7 -0.7], -0.1 + 0.0im))
        for (K, C, center) in cases
            enclosed = filter(z -> abs(z - center) < 1, eigvals([zeros(3, 3) I; -K -C]))
            coeffs = [K, C, Matrix(1.0I, 3, 3)]
            for r in (feast_srcipev!(coeffs, 2, center, 1.0, 3, feastinit().fpm),
                      feast_grcipev!(complex.(coeffs), 2, center, 1.0, 3, feastinit().fpm))
                @test r.converged && r.M == length(enclosed)
                @test all(z -> minimum(abs, r.values .- z) < 1e-9, enclosed)
                @test maximum(r.res) < 1e-12
            end
        end
        # All six roots are enclosed, twice as many as the moments have columns.
        K, C, center = Matrix(Diagonal([0.2, 0.3, 0.4])), Matrix(Diagonal([-0.9, -1.1, -1.3])), 0.5 + 0.0im
        coeffs = [K, C, Matrix(1.0I, 3, 3)]
        r = feast_srcipev!(coeffs, 2, center, 0.6, 3, feastinit().fpm)
        @test r.converged && sort(real.(r.values)) ≈ [0.4, 0.5, 0.5, 0.5, 0.6, 0.8]
        r = feast_srcipev!(coeffs, 2, center, 0.6, 2, feastinit().fpm)
        @test r.info == Int(Feast_ERROR_M0)
    end

    @testset "Contours that leave the moments undecided" begin
        # The roots are ±1, ±2 and ±3. Around the origin their moments cancel,
        # and beside an empty disc only exterior roots fill the columns.
        coeffs = [Matrix(Diagonal([-1.0, -4.0, -9.0])), zeros(3, 3), Matrix(1.0I, 3, 3)]
        solve(center, radius, M0) = feast_srcipev!(coeffs, 2, complex(center), radius, M0, feastinit().fpm)
        for (radius, M0, roots) in ((1.5, 3, [-1.0, 1.0]), (4.0, 3, [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]))
            r = solve(0.0, radius, M0)
            @test r.converged && sort(real.(r.values)) ≈ roots
        end
        r = solve(0.0, 2.5, 2)
        @test r.info == Int(Feast_ERROR_M0)
        for (center, radius, M0) in ((0.0, 0.5, 1), (0.0, 0.9, 2), (0.0, 0.9, 3), (1.5, 0.45, 2), (1.5, 0.45, 3), (1.5, 0.3, 1))
            r = solve(center, radius, M0)
            @test r.converged && r.M == 0
        end
    end

    @testset "Polynomial roots with dependent eigenvectors" begin
        # A polynomial of degree d has d*N roots but only N independent
        # eigenvectors, so an enclosed root can be missing although the subspace
        # shows no gap. In the first cases two enclosed roots share an eigenvector.
        monic(roots) = foldl((c, r) -> [0; c] .- r .* [c; 0], roots; init=[1.0])
        for shared in ([0.6, -0.9, 1.1], [0.6, -0.9, 1.1, 5.0], [0.7, -0.7, 1.05, -4.0]), M0 in (3, 4)
            d = length(shared)
            c = [[monic(shared)]; [monic([(-1)^k * (3.0 + k + 1.7j) for j in 1:d]) for k in 1:4]]
            coeffs = [Matrix(Diagonal(getindex.(c, i))) for i in 1:(d + 1)]
            for r in (feast_srcipev!(coeffs, d, 0.0im, 1.0, M0, feastinit().fpm),
                      feast_grcipev!(complex.(coeffs), d, 0.0im, 1.0, M0, feastinit().fpm))
                @test r.converged && sort(real.(r.values)) ≈ sort(shared[1:2])
            end
        end
        # Two of the six roots are enclosed, which M0 = 2 columns cannot confirm.
        for (A0, A1, A2, center) in (([-0.1 0.4; -0.5 0.0], [-3.3 6.2; 1.7 -5.7], [-0.3 -0.1; -0.1 0.2], 0.6 + 0.3im),
                                     ([0.0 -0.6; 0.1 0.1], [4.9 6.0; 2.1 1.7], [0.2 -0.7; -0.5 -0.8], -0.6 + 0.3im),
                                     ([0.0 0.1; -0.1 0.0], [2.7 -3.5; 0.0 0.3], [0.1 -1.8; -0.2 1.9], -1.0 + 0.3im))
            r = feast_srcipev!([A0, A1, A2, [1.0 0; 0 1]], 3, center, 1.0, 2, feastinit().fpm)
            @test r.info == Int(Feast_ERROR_M0) && r.M == 2
        end
        # The count behind it: every enclosed root that is left out shows.
        contour = feast_circle(0.0, 1.0; n=16)
        roots = [0.6, -0.9, 0.3, 1.4, -2.0, 5.0]
        coeffs = [ComplexF64[monic(roots[1:3])[i] 0; 0 monic(roots[4:6])[i]] for i in 1:4]
        misses(found) = FeastKit._feast_poly_misses_root(coeffs, ComplexF64.(found), 0.45, contour.Zne, contour.Wne)
        @test !misses(roots) && !misses(roots[1:4]) && !misses(roots[1:3])
        @test all(i -> misses(roots[setdiff(1:6, i)]), 1:3)
        # Two exterior roots of response -1/2 each cancel an enclosed one in the
        # plain count, but not in the counts weighted with powers of z.
        contour = feast_circle(0.0, 1.0; n=8)
        ahead(j) = 3^(1 / 8) * contour.Zne[j]
        roots = [0.3 + 0.0im, ahead(1), ahead(4)]
        @test abs(sum(z -> sum(contour.Wne ./ (contour.Zne .- z)), roots)) < 1e-3
        coeffs = [fill(c, 1, 1) for c in foldl((c, r) -> [0; c] .- r .* [c; 0], roots; init=ComplexF64[1])]
        @test FeastKit._feast_poly_misses_root(coeffs, ComplexF64[], 0.45, contour.Zne, contour.Wne)
    end

    @testset "One column for a generalized problem" begin
        # The unit disc holds at least one eigenvalue. The one Ritz value lies far
        # outside at first, where the filter is so small that its poor residual
        # was put down to rounding and the disc called empty.
        pencils = (([0.6 0.1 -0.3 -0.9; -0.1 0.9 -0.5 -0.4; -0.8 -0.7 0.0 -0.7; -0.7 0.2 0.0 0.8],
                    [-0.5 -0.9 -0.4 -0.2; -0.3 -0.6 0.7 0.3; -0.2 -0.5 -0.7 0.1; -0.9 0.5 0.6 0.3]),
                   ([-0.9 0.5 -0.4 0.8 -0.5; -0.5 -0.3 -0.3 0.6 0.7; 0.4 0.2 -0.3 -0.8 0.8; 0.4 0.1 0.8 -0.6 0.7; -0.4 -0.3 0.7 -0.2 -0.9],
                    [0.2 -0.9 0.3 0.2 0.8; -0.2 -0.8 0.2 0.9 -0.2; 0.5 -0.7 -0.5 0.9 0.1; -0.4 -0.2 -0.2 0.0 0.9; 0.1 0.1 0.0 -0.2 -0.2]),
                   ([0.1 -0.1 0.8 -0.9 0.2; -0.4 0.8 -0.6 -0.3 0.3; 0.1 0.1 -0.6 0.4 -0.7; 0.5 -0.7 -0.5 0.1 -0.5; 0.5 -0.9 -0.4 -0.7 -0.6],
                    [0.4 -0.8 0.1 -0.5 0.4; 0.4 -0.9 0.9 -0.7 0.5; -0.1 -0.1 -0.3 0.1 -0.5; 0.4 -0.4 -0.4 0.4 0.2; -0.5 -0.6 -0.4 0.0 0.6]),
                   ([-0.3 0.7 0.0 0.8 -0.7; -0.3 -0.3 -0.3 0.7 -0.8; 0.0 0.1 -0.4 -0.8 -0.5; -0.8 -0.6 -0.5 -0.5 -0.3; -0.7 -0.2 -0.3 0.7 -0.7],
                    [0.9 0.3 0.5 -0.9 0.0; -0.1 0.0 0.2 0.8 0.4; 0.4 -0.2 0.2 0.2 0.9; -0.6 0.0 -0.5 -0.8 -0.1; 0.5 0.9 -0.9 -0.5 0.9]))
        for (A, B) in pencils, store in (identity, sparse)
            enclosed = count(z -> abs(z) < 1, eigvals(A, B))
            r = feast_general(store(complex(A)), store(complex(B)), 0.0im, 1.0; M0=1)
            @test r.info != 0 || r.M == enclosed
            r = feast_general(store(complex(A)), store(complex(B)), 0.0im, 1.0; M0=size(A, 1))
            @test r.converged && r.M == enclosed
        end
    end

    @testset "A mixture of enclosed eigenvectors outside the region" begin
        # Two of the six roots are enclosed. The filter responds with 1 to both and
        # therefore also to any mixture of their eigenvectors, which looked like a
        # single eigenvector although its Ritz value was outside.
        coeffs = [complex(C) for C in
                  ([5.403 6.467 -32.8373; -3.6025 -2.8151 16.2563; -1.7356 -1.7069 9.0521],
                   [2.0147 -0.0395 -2.3295; -0.2912 -1.1435 5.4783; -0.3133 -0.5566 1.9066],
                   [0.0788 1.821 -5.2953; -0.6994 0.7335 0.5686; -0.0266 -0.9653 1.1905])]
        for solve in (feast_gepev!, feast_grcipev!)
            fpm = feastinit().fpm
            fpm[16] = 1
            @test !solve(coeffs, 2, 0.0im, 1.0, 1, fpm).converged
            fpm = feastinit().fpm
            fpm[16] = 1
            r = solve(coeffs, 2, 0.0im, 1.0, 3, fpm)
            @test r.converged && r.M == 2
        end
    end

    @testset "Evidence that a search missed nothing" begin
        # Random unit vectors have less than the assumed share of a given direction
        # with a probability of 1e-6. For two of them the exact share is known.
        share(p, N) = FeastKit._feast_probe_share(Float64, p, N)
        @test share(2, 100) ≈ sqrt(-2log1p(-1e-6) / 100) rtol = 1e-5
        @test issorted(share.(1:16, 100)) && share(8, 400) ≈ share(8, 100) / 2
        rng = MersenneTwister(1)
        for p in (1, 4, 16)
            q = 10share(p, 100) * (0.05 / 1e-6)^(1 / p)    # the same at 5%
            @test count(_ -> norm(randn(rng, p)) < q, 1:4000) < 0.07 * 4000
        end
        # On an interval each column is judged by itself, and after several sweeps.
        limit(sweeps, probes) = FeastKit._feast_weak_limit(Float64, 100, sweeps, probes)
        @test limit(1, 4) ≈ share(4, 100) / 2 && limit(3, 4) ≈ cbrt(limit(1, 4))
        @test limit(1, 1) < limit(1, 2) < limit(1, 16) == limit(1, 40)

        # A diagonal matrix with the eigenvalues λ, filtered by a circle with 8 nodes.
        # Columns of X that are unit vectors count as eigenvectors with a known value.
        N, contour = 50, feast_circle(0.0, 1.0; n=8)
        value(λ) = FeastKit._feast_filter_value(λ, contour.Zne, contour.Wne, false; offset=0)
        random = FeastKit._feast_seeded_subspace_complex!(Matrix{ComplexF64}(undef, N, 4))
        function follow(λ, X, inside=0; probes=random, ritz=ComplexF64[], res=zeros(inside), keep=trues(inside))
            search = FeastKit._FeastSearch(contour.Zne, contour.Wne, contour.vertices)
            FeastKit._feast_start_search!(search, probes)
            return FeastKit._feast_follow_probes!(search, value.(λ) .* X, X, ritz, res, keep, 1.0),
                   search.needed
        end
        λ = ComplexF64[4cispi(j / 7) for j in 1:N]
        @test follow(λ, random) == (true, 0)
        # An enclosed eigenvalue shows, also with the least part that the probes can have.
        λ[7] = 0.5
        @test !first(follow(λ, random))
        weak = copy(random)
        weak[7, :] .*= 1.01share(4, N) / norm(weak[7, :])
        @test !first(follow(λ, weak; probes=weak))
        # Only its own converged pair accounts for it.
        unit = zeros(ComplexF64, N)
        unit[7] = 1
        others = copy(random)
        others[7, :] .= 0
        @test follow(λ, [unit others], 1; ritz=λ[7:7]) == (true, 1)
        @test !first(follow(λ, [unit others], 1; ritz=λ[7:7], res=[1e-3], keep=[false]))
        # An exterior one next to a node is amplified even more. It accounts for itself,
        # unless its vector is still too inaccurate.
        λ[7] = 1.01contour.Zne[1]
        @test abs(value(λ[7])) > 10
        @test follow(λ, [unit others]; ritz=λ[7:7]) == (true, 0)
        @test !first(follow(λ, [unit + random[:, 1] ./ 20 others]; ritz=λ[7:7]))
    end

    @testset "Evidence from nearly dependent Ritz vectors" begin
        # A threefold eigenvalue with one eigenvector, and a simple one that is missing
        # from the subspace but for a trace. The bound on this trace has to hold.
        n = 10
        f = feastinit().fpm
        c = feast_gcontour(0.0im, 1.0, f)
        tol, near_tol = 1e-12, 1e-6
        inside(λ) = abs(λ) < 1
        for general in (false, true), trace in (1e-12, 1e-9), turn in 0.1:0.1:1
            V = [cos(i * j + turn) + im * sin(i + 2j) for i in 1:n, j in 1:n] / sqrt(n) + 2I
            J = diagm(ComplexF64[fill(0.3cispi(turn), 3); -0.6; [1.5cispi(2j / (n - 4)) for j in 1:n-4]])
            J[1, 2] = J[2, 3] = 1
            B = general ? Matrix(Diagonal(range(0.5, 2; length=n))) .+ 0.1im : Matrix{ComplexF64}(I, n, n)
            A = B * V * J / V
            w = normalize(inv(V)[4, :])   # transpose(w) B⁻¹ A = -0.6 transpose(w)
            Q = Matrix(qr(V[:, 1:3] + trace * V[:, 4:n] * [sin(i * j + 1) for i in 1:n-3, j in 1:3]).Q)
            search = FeastKit._FeastSearch(c.Zne, c.Wne, FeastKit._feast_region_boundary(Float64, 0.0im, 1.0, f))
            F = eigen(Q' * A * Q, Q' * B * Q)
            block = FeastKit._feast_ritz_block(search, Q, A * Q, B * Q, Q' * A * Q, Q' * B * Q,
                                               F.values, F.vectors, inside)
            @test size(block.Z) == (n, 3) && block.Z' * block.Z ≈ I
            @test all(abs.(transpose(block.Z) * w) .<= block.parts)
            @test maximum(block.parts) < 1e4 * trace
            @test issorted(block.errors) && block.errors[3] < 100 * trace

            # Three accurate pairs need three accurate directions.
            λ, res, keep = F.values, fill(1e-15, 3), zeros(Bool, 3)
            mark(errors) = FeastKit._feast_mark_converged!(keep, res, λ, 3, tol, 1.0, search, n, errors)
            @test mark([1e-15, 1e-15, near_tol / 10]) == 3 && all(keep)
            @test mark([1e-15, 1e-15, 1e-3]) == 0 && !any(keep)
            res[2] = 1e-3   # a spurious pair does not count
            @test mark([1e-15, 1e-15, 1e-3]) == 2 && keep == [true, false, true]
        end
        # Independent vectors need no such basis.
        A = Matrix(Diagonal(ComplexF64[0.1, 0.5, 2, 3])); Q = Matrix{ComplexF64}(I, 4, 3)
        search = FeastKit._FeastSearch(c.Zne, c.Wne, FeastKit._feast_region_boundary(Float64, 0.0im, 1.0, f))
        F = eigen(Q' * A * Q, Q' * Q)
        @test isempty(FeastKit._feast_ritz_block(search, Q, A * Q, Q, Q' * A * Q, Q' * Q,
                                                 F.values, F.vectors, inside).Z)
    end

    @testset "Nearly equal eigenvalues with nearly parallel eigenvectors" begin
        # A cluster next to a corner of a box or to a circle. One of its vectors passes the
        # filter less well than the others and converges later.
        function cluster(center, δ, turn, count, outer)
            n = 12
            λ = [[center + 0.8δ * cis(2.1j + turn / 3) for j in 1:count]; -0.4 + 0.2im;
                 [outer * (1 + 0.35j / n) * cis(2.4j + turn) for j in 1:n-count-1]]
            J = diagm(ComplexF64.(λ))
            for i in 1:count-1
                J[i, i + 1] = 3
            end
            for j in count+2:n
                J[mod1(j, count), j] = 0.1
            end
            Q = Matrix(qr([sin(i * j + 1) + im * cos(2i - j^2) for i in 1:n, j in 1:n]).Q)
            return Q * J * Q'
        end
        for points in (3, 5), δ in (0.006, 0.012), gap in (1.2, 2.0, 4.0),
            (corner, turn) in ((-1 + 1im, 1.8), (-1 - 1im, 3.9), (1 - 1im, 6.0)), extra in 2:4

            A = cluster((1 - gap * δ) * corner, δ, turn, 3, 1.5)
            box = feast_rectangle(-1.0, 1.0, -1.0, 1.0; points_per_edge=points)
            result = feast(A, box; M0=4 + extra)
            @test result.info == 0 && result.M == 4
        end
        # A closer cluster may be refused, but not returned in part.
        for δ in (0.006, 0.012, 0.024), turn in (3.2, 3.9), extra in 2:4
            A = cluster((1 - 1.2δ) * cis(turn), δ, turn, 4, 1.15)
            result = feast_general(A, 0.0im, 1.0; M0=5 + extra, quadrature_points=16)
            @test result.info != 0 || result.M == 5
        end
        # Once a group no longer shows in the evidence, all its pairs have to stay.
        c = feast_gcontour(0.0im, 1.0, feastinit().fpm)
        search = FeastKit._FeastSearch(c.Zne, c.Wne, FeastKit._feast_region_boundary(Float64, 0.0im, 1.0, feastinit().fpm))
        search.hidden, search.share = 0.0, 1.0
        accepted(M) = FeastKit._feast_general_converged(zeros(M), fill(0.1 + 0im, M), M, zeros(ComplexF64, 9, M),
                                                        5, 6, 1e-12, 1.0, search)
        search.members = 3
        @test accepted(3) && !accepted(2)
    end

    @testset "Start blocks that hardly contain an eigenvector" begin
        # The only enclosed eigenvalue is where the random columns are smallest.
        function weakly_started(::Type{T}, N, M0, others, enclosed) where T
            X = Matrix{T}(undef, N, M0)
            T <: Real ? FeastKit._feast_seeded_subspace!(X) : FeastKit._feast_seeded_subspace_complex!(X)
            λ = T[others[mod1(j, length(others))] for j in 1:N]
            λ[argmin([norm(view(X, j, :)) for j in 1:N])] = enclosed
            return λ
        end
        # Below it lies a band, so that the Ritz values are outside at first.
        for T in (Float64, ComplexF64), (N, M0) in ((1000, 1), (3400, 1), (3400, 2))
            λ = weakly_started(T, N, M0, [-2.7, 1.4], -0.2)
            r = feast(spdiagm(0 => λ), (-1.0, 1.0); M0)
            @test r.M == 1 && r.info == (M0 == 1 ? Int(Feast_ERROR_M0) : 0)
        end
        # GMRES solutions of the usual first tolerance can lack it altogether.
        N = 1000
        for (T, others, enclosed) in ((Float64, [-2.7, 1.4], -0.2), (ComplexF64, [1.3im, -1.3im], 0.0))
            λ = weakly_started(T, N, 2, others, enclosed)
            hermitian = T <: Real
            region = hermitian ? ((-1.0, 1.0),) : (0.0im, 1.0)
            solve = hermitian ? feast : feast_general
            op = LinearOperator{T}((y, x) -> (y .= λ .* x), (N, N); issymmetric=hermitian, ishermitian=hermitian)
            D = spdiagm(0 => λ)
            for r in (solve(D, region...; M0=2, solver=:gmres), solve(Matrix(D), region...; M0=2, solver=:gmres),
                      solve(op, region...; M0=2))
                @test r.converged && r.M == 1 && abs(r.values[1] - enclosed) < 1e-9
            end
        end
    end

    @testset "Enclosed eigenvectors nearly parallel to others" begin
        # The companion matrix of a cubic with three roots inside. Without a spare
        # column a solve cannot be sure, but must not claim that there are two.
        roots = [[0.98 + 0.05im, 0.98 - 0.05im, 0.99], [1.02 + 0.35im, 1.02 - 0.35im, -2.28],
                 [1.65 - 1.41im, 2.11 + 1.03im, -2.56 + 3.42im], [-1.43 - 2.43im, -3.85 + 1.9im, -1.93 - 1.02im]]
        a = [[-prod(r) for r in roots], [r[1] * r[2] + r[1] * r[3] + r[2] * r[3] for r in roots], [-sum(r) for r in roots]]
        A = [zeros(8, 4) I; -hcat(Diagonal.(a)...)]
        for (M0, info) in ((3, Int(Feast_ERROR_M0)), (5, 0), (8, 0)), B in (nothing, Matrix{ComplexF64}(I, 12, 12))
            r = B === nothing ? feast_general(A, 0.0im, 1.0; M0) : feast_general(A, B, 0.0im, 1.0; M0)
            @test r.info == info && r.M == 3
        end
        # Three of them next to exterior ones, whose eigenvalues crowd around the disc.
        n, k, s = 24, 3, 100693
        u(i, j) = mod(43758.5453 * sin(12.9898i + 78.233j + 37.719s), 1)
        λ = [j <= k ? 0.5 + 0.49u(0, j) : j <= k + 8 ? 1.003 + 0.1u(0, j) : 1.5 + 3u(0, j) for j in 1:n] .* cispi.(2 .* u.(1, 1:n))
        V = [complex(u(i + 1, j) - 0.5, u(i + 51, j) - 0.5) for i in 1:n, j in 1:n]
        V[:, 1:k] = V[:, k+1:2k] + 0.005 * V[:, 1:k]
        A = V * Diagonal(λ) / V
        for M0 in (6, 9), storage in (Matrix, sparse)
            r = feast_general(storage(A), 0.0im, 1.0; M0)
            @test r.info != 0 || r.M == k
        end
        r = feast_general(A, 0.0im, 1.0; M0=14)
        @test r.converged && r.M == k
    end

    @testset "Eigenvalues near the corners of a box" begin
        # The filter is weakest there. On long edges a few samples do not show it.
        for (a, b, points) in ((5.0, 0.1, 5), (20.0, 0.2, 3), (5.0, 0.1, 32), (1.0, 1.0, 8), (0.1, 2.0, 3))
            c = feast_rectangle(-a, a, -b, b; points_per_edge=points)
            response(z) = abs(FeastKit._feast_filter_value(z, c.Zne, c.Wne, false; offset=0))
            edges = [complex.(a .* (1 .- range(0, 1; length=20_001) .^ 3), b);
                     complex.(a, b .* (1 .- range(0, 1; length=20_001) .^ 3))]
            lowest = minimum(filter(isfinite, response.(edges)))    # not finite at a node
            @test 0.97lowest < FeastKit._feast_filter_floor(c.vertices, c.Zne, c.Wne) <= lowest
        end
        # Two eigenvalues are enclosed, one of them in a corner.
        cases = ((5.0, 0.1, ComplexF64[4.97 + 0.08im, 2.01, -4.32 + 0.11im, -1.61 - 0.13im], [3 2; 4 0; 2 -4; -4 3]),
                 (5.0, 0.1, ComplexF64[4.97 + 0.09im, -1.91 + 0.06im, -1.58 - 0.61im, -2.19 + 0.49im], [-4 3; -1 0; 3 1; 0 3]),
                 (5.0, 0.2, ComplexF64[4.96 + 0.18im, 1.63 - 0.09im, 3.48 + 0.37im, -2.33 - 0.44im], [-1 1; 4 -2; -1 1; -1 1]),
                 (20.0, 0.2, ComplexF64[19.96 + 0.18im, -6.41 - 0.12im, 7.56 - 0.85im, -1.16 + 0.61im], [-2 0 4; 4 -2 -1; 0 -3 -2; -3 4 2]))
        for (a, b, λ, C) in cases, storage in (Matrix, sparse)
            A = storage(matrix_around_start_block(λ, C; orthogonal=false))
            r = feast(A, feast_rectangle(-a, a, -b, b; points_per_edge=3); M0=size(C, 2))
            @test r.info != 0 || r.M == 2
            r = feast(A, feast_rectangle(-a, a, -b, b; points_per_edge=3); M0=4)
            @test r.converged && r.M == 2
        end
        # The same for quadratics.
        S = [1.0 0.5; -0.3 1.0]
        for (a, b, points, r1, r2) in ((20.0, 0.1, 5, [19.98 + 0.09im, 2.97], [18.59 + 0.13im, 12.43 - 0.89im]),
                                       (5.0, 0.1, 3, [1.39 + 0.56im, -4.9 + 0.28im], [4.98 + 0.09im, -2.1 + 0.09im]),
                                       (20.0, 0.2, 5, [19.98 + 0.18im, 2.38 + 0.02im], [-16.15 + 0.72im, 18.8 - 0.31im]))
            coeffs = [ComplexF64.(S * Diagonal(c) * S') for c in ([prod(r1), prod(r2)], [-sum(r1), -sum(r2)], [1, 1])]
            f = feastinit().fpm
            r = FeastKit.with_custom_contour(f, feast_rectangle(-a, a, -b, b; points_per_edge=points)) do
                feast_gepev!(coeffs, 2, 0.0im, a, 1, f)
            end
            @test r.info != 0 || r.M == 2
        end
    end

    @testset "Few spare columns far from the origin" begin
        # Rounding errors of the shifted solves are much larger there.
        n = 20
        u(k, j) = mod(43758.5453 * sin(12.9898k + 78.233j + 37.719), 1)
        for s in (6, 15, 16, 21, 29), center in (1e12, 1e13)
            k = 1 + s % 3
            λ = [j <= k ? 0.9u(s, j) : 1.05 + 2u(s, j) for j in 1:n] .* cispi.(2 .* u.(s + 1000, 1:n))
            V = Matrix(qr([sin(i * j + j^2 / 7 + s) for i in 1:n, j in 1:n]).Q)
            V += [sin(i * j + 1.0 + s) for i in 1:n, j in 1:n] ./ (2sqrt(n))
            r = feast_general(V * Diagonal(λ .+ center) / V, complex(center), 1.0; M0=k + 1)
            @test r.converged && r.M == k
            @test all(x -> minimum(abs, r.values .- center .- x) < 1e-14 * center, λ[1:k])
        end
    end
end
