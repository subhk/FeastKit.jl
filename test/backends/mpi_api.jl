using Logging

# Called with MPI initialized by the backend test driver.
function test_mpi_api(comm)
    test_mpi_safety(comm)
@testset "MPI public API" begin
    @testset "Interval convergence across MPI ranks" begin
        for storage in (Matrix, sparse)
            outliers = storage(Diagonal(Float32[-1.25, -1.25, 1.25, 1.25, 10000]))
            empty = feast(outliers, (-1f0, 1f0); M0=2, backend=:mpi, comm)
            @test empty.converged && isempty(empty.values)
            for T in (Float32, ComplexF32)
                f = feastinit().fpm
                f[16], f[2] = 2, 4
                A = storage(Diagonal(T[0.99, 1e6, 1e6]))
                full = feast(A, (-1f0, 1f0); M0=3, fpm=f, backend=:mpi, comm)
                @test full.converged && full.values ≈ Float32[0.99]

                uncached = feastinit().fpm
                uncached[10] = 0
                edge = storage(Diagonal(T[0.5, 1, 1.001, 5000]))
                r = feast(edge, (-1f0, 1f0); M0=4, fpm=uncached, backend=:mpi, comm)
                @test r.converged && r.M == 2 && r.values ≈ Float32[0.5, 1]

                clustered = storage(Diagonal(T[0.999; fill(1.001, 49)]))
                r = feast(clustered, (-1f0, 1f0); M0=3, maxiter=200, backend=:mpi, comm)
                @test r.converged && r.M == 1 && only(r.values) ≈ 0.999f0
            end
            for T in (Float64, ComplexF64)
                A = storage(Diagonal(T[1e-9, 2.3, 2.3, 2.3]))
                B = storage(Diagonal(T[1e-9, 1, 1, 1]))
                found = feast(A, B, (0.0, 2.0); M0=2, backend=:mpi, comm)
                @test found.converged && found.values ≈ [1.0]

                fpm = feastinit().fpm
                fpm[2], fpm[18] = 2, 1
                two_inside = storage(Diagonal(T[0.0, 0.75, 1.001, 1.0011, 1.0012]))
                partial = feast(two_inside, (-1.0, 1.0); M0=3, backend=:mpi, comm, fpm)
                @test partial.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
                      (partial.converged && partial.M == 2 && partial.values ≈ [0.0, 0.75])

                fpm[18] = 30
                spare = storage(Diagonal(T[0., 1.001, 4., 4., 4.]))
                r = feast(spare, (-1., 1.); M0=3, backend=:mpi, comm, fpm)
                @test r.converged && r.M == 1 && abs(only(r.values)) < 1e-12
            end
        end
    end

    @testset "Exterior amplification across MPI ranks" begin
        c = feast_circle(0.0, 1.0; n=16)
        z = c.Zne
        A = diagm([0, 0.99z[1], 1.01z[3], 1.01z[6]])
        narrow = feast(A, c; M0=3, backend=:mpi, comm)
        @test narrow.info == Int(Feast_ERROR_NO_CONVERGENCE) ||
              (narrow.converged && narrow.M == 2 && sort(narrow.values; by=abs) ≈ [0, 0.99z[1]])
        full = feast(A, c; M0=4, backend=:mpi, comm)
        @test full.converged && sort(full.values; by=abs) ≈ [0, 0.99z[1]]
        outside = feast(diagm(1.001 .* z[1:3]), c; M0=3, backend=:mpi, comm)
        @test outside.converged && isempty(outside.values)
    end

    @testset "Named high-level MPI options" begin
        options = (; subspace_size=3, tol=1e-10, maxiter=30,
                     quadrature_points=16, backend=:mpi, comm=comm,
                     solver=:gmres, solver_opts=(rtol=1e-13, maxiter=100, restart=8))
        A = Matrix(Diagonal([1.0, 2.0, 3.0, 4.0]))
        @test_throws ArgumentError feast(A, (0.5, 2.5); options...)
        for storage in (Matrix, sparse)
            H = storage(ComplexF64.(A))
            B = storage(Matrix{ComplexF64}(I, 4, 4))
            for r in (feast(H, (0.5, 2.5); options...),
                      feast(H, B, (0.5, 2.5); options...),
                      feast_general(storage(A), 1.5+0im, 0.8; options...),
                      feast_general(H, B, 1.5+0im, 0.8; options...))
                @test r.converged
                @test sort(real.(r.values)) ≈ [1.0, 2.0] atol=1e-9
            end
            contour = feast_rectangle(0.5, 2.5, -1, 1)
            for r in (feast(H, contour; options..., quadrature_points=128),
                      feast(H, B, contour; options..., quadrature_points=128))
                @test r.converged
                @test sort(real.(r.values)) ≈ [1.0, 2.0] atol=1e-9
            end
        end
    end
    @testset "Root-only contour with automatic subspace sizing" begin
        A = Matrix(Diagonal(ComplexF64.(1:30)))
        params = feastinit().fpm
        solve() = feast_general(A, 1.0+0im, 0.1; fpm=params, backend=:mpi, comm,
                                subspace_size=:auto)
        c = feast_circle(10.0, 8.5; n=32)
        r = MPI.Comm_rank(comm) == 0 ? FeastKit.with_custom_contour(solve, params, c) : solve()
        @test r.converged
        @test sort(real.(r.values)) ≈ 2:18

        # A singular shift during the root's count estimate must fail on every
        # rank before they enter the solve with incompatible state.
        c.Zne[1] = 2
        @test_throws ArgumentError if MPI.Comm_rank(comm) == 0
            FeastKit.with_custom_contour(solve, params, c)
        else
            solve()
        end
    end
    @testset "Rectangle geometry broadcast from a nonzero root" begin
        root = MPI.Comm_size(comm)-1
        A = Matrix(Diagonal(ComplexF64[0, 0.99+0.99im, 2]))
        f = feastinit().fpm; f[16] = 1
        c = feast_rectangle(-1f0, 1f0, -1f0, 1f0)
        solve = () -> mpi_feast_general(A, 0.0+0im, 3.0; M0=3, fpm=f, comm=comm, root=root)
        r = MPI.Comm_rank(comm) == root ? FeastKit.with_custom_contour(solve, f, c) : solve()
        @test r.info == 0
        @test r.M == 2
        @test r.lambda ≈ [0, 0.99+0.99im] atol=1e-9
    end
    @testset "MPI scaled partial pencil $kind" for kind in (:real, :hermitian, :general)
        n = 20
        A0 = Matrix(SymTridiagonal(fill(2.0,n), fill(-1.0,n-1)))
        expected = filter(x -> 0.5 <= x <= 1.5, eigvals(Symmetric(A0)))
        CT = kind == :real ? Float64 : ComplexF64
        A = sparse(CT.(1e-12*A0)); B = spdiagm(0 => fill(CT(1e-12), n))
        r = kind == :general ? mpi_feast_general(A,B,1.0+0im,0.5; M0=6,comm=comm) :
                               mpi_feast(A,B,(0.5,1.5); M0=6,comm=comm)
        @test r.info == 0
        @test r.M == length(expected)
        @test sort(real.(r.lambda)) ≈ expected atol=1e-9
        @test maximum(norm(A0*r.q[:,j]-r.lambda[j]*r.q[:,j]) for j in 1:r.M) < 2e-12
    end
    @testset "Tiny general custom contour $T $storage" for T in (Float32,Float64), storage in (Matrix,sparse)
        scale = T == Float32 ? T(1e-8) : T(1e-16)
        center, radius = Complex{T}(T(1.5)*scale), T(0.75)*scale
        A = storage(Matrix(Diagonal(Complex{T}.(scale .* T[1,2,2.4]))))
        f = feastinit().fpm
        c = feast_gcontour(center,radius,f)
        root = MPI.Comm_size(comm)-1
        solve = () -> mpi_feast_general(A,center,radius;M0=3,fpm=f,comm=comm,root=root)
        r = with_logger(NullLogger()) do
            MPI.Comm_rank(comm) == root ? FeastKit.with_custom_contour(solve,f,c) : solve()
        end
        @test r.info == 0
        @test r.M == 2
        @test r.M == 2 && isapprox(sort(real.(r.lambda ./ scale)),T[1,2];rtol=1e-5)
    end
    @testset "Partial Hermitian projector $storage $solver" for storage in (Matrix,sparse), solver in (:direct,:gmres)
        n = 20
        U = Matrix{ComplexF64}(I,n,n)
        U[[1,n],[1,n]] = [1 im; im 1] / sqrt(2)
        mass = collect(range(1.,2.;length=n))
        A = storage(Matrix(Hermitian(U*Diagonal((1:n).*mass)*U')))
        B = storage(Matrix(Hermitian(U*Diagonal(mass)*U')))
        f = feastinit().fpm; f[4] = 6
        # Only root registers the public half contour.
        root = MPI.Comm_size(comm)-1
        c = feast_contour(0.5,3.5,f)
        solve = () -> mpi_feast(A,B,(0.5,3.5);M0=4,fpm=f,comm=comm,root=root,
                                solver=solver,solver_tol=1e-13)
        r = MPI.Comm_rank(comm) == root ? FeastKit.with_custom_contour(solve,f,c) : solve()
        @test r.info == 0
        @test r.M == 3
        @test r.lambda ≈ [1.,2.,3.] atol=1e-9
        @test all(j -> norm(A*r.q[:,j]-r.lambda[j]*B*r.q[:,j]) < 1e-10, 1:r.M)
        @test all(j -> norm(r.q[:,j]) ≈ 1, 1:r.M)
    end
    @testset "Custom contour" begin
        A = Matrix(Diagonal(ComplexF64[1,2,5]))
        c = feast_gcontour(1.0+0im,0.25,feastinit().fpm)
        f = feastinit().fpm
        r = FeastKit.with_custom_contour(f,c) do
            feast_general(A,5.0+0im,0.4;M0=2,fpm=f,backend=:mpi,comm=comm)
        end
        @test r.info == 0
        @test r.M == 1
        @test r.lambda ≈ [1.0+0im] atol=1e-8
    end
    @testset "Defective eigenvalue $storage $solver" for storage in (Matrix, sparse), solver in (:direct, :gmres)
        # Only the root replaces its nearly dependent Ritz vectors by an orthonormal basis.
        n = 12
        U = Matrix(qr([cos(i * j) + im * sin(i + 2j) for i in 1:n, j in 1:n]).Q)
        for k in (2, 3, 4), M0 in (k + 1, 2k + 2)
            J = diagm(ComplexF64[fill(0.3 + 0.1im, k); [2 + 0.25im * j for j in 1:n-k]])
            for i in 1:k-1; J[i, i+1] = 1; end
            r = feast_general(storage(U * J * U'), 0.3 + 0.1im, 0.5; M0, backend=:mpi, comm=comm, solver)
            @test r.info == 0 && r.M == k
            @test all(x -> abs(x - (0.3 + 0.1im)) < 0.01, r.lambda)
            @test r.q ≈ MPI.bcast(r.q, 0, comm)
        end
    end
    @testset "Translated custom contour $storage" for storage in (Matrix, sparse)
        center = 1e13
        nodes = center .+ [cispi(2 * (j + 0.5) / 32) for j in 0:31]
        contour = feast_customcontour(nodes, feastinit().fpm)
        A = storage(Diagonal(complex.(center .+ [0.25, 1.125, 1.25, -1.25])))
        r = feast(A, contour; M0=3, backend=:mpi, comm)
        @test r.converged
        @test r.lambda .- center ≈ [0.25] atol=5eps(center)
    end
    @testset "Root-only custom contour $storage $solver" for storage in (Matrix,sparse), solver in (:direct,:gmres)
        root = MPI.Comm_size(comm)-1
        A = storage(Matrix(Diagonal(ComplexF64[1,2,5])))
        c = feast_gcontour(1.0+0im,0.25,feastinit().fpm)
        f = feastinit().fpm
        run_solver = ()->mpi_feast_general(A,5.0+0im,0.4;M0=2,fpm=f,comm=comm,root=root,solver=solver)
        r = if MPI.Comm_rank(comm) == root
            FeastKit.with_custom_contour(run_solver,f,c)
        else
            run_solver()
        end
        @test r.info == 0
        @test r.M == 1
        @test r.lambda ≈ [1.0+0im] atol=1e-8
        @test FeastKit.feast_get_custom_contour(Float64,f) === nothing
    end
    @testset "Hybrid filtered subspace, threads=$threaded" for threaded in (false,true)
        A = Matrix(Diagonal(collect(1.0:6))); B = Matrix{Float64}(I,6,6)
        r = feast_hybrid(A,B,(0.5,2.5);M0=3,comm=comm,use_threads_per_rank=threaded)
        @test r.info == 0
        @test r.M == 2
        @test r.lambda ≈ [1.,2.] atol=1e-8
        @test maximum(r.res) < 1e-8
    end
    @testset "Hybrid generalized and saturation threads=$threaded" for threaded in (false,true)
        for m in (1,3)
            A = 2Matrix{Float64}(I,3,3); B = copy(A)
            r = feast_hybrid(A,B,(0.5,1.5);M0=m,fpm=feastinit(),comm=comm,use_threads_per_rank=threaded)
            @test r.info == (m == 1 ? Int(Feast_ERROR_M0) : 0)
            @test r.M == m
            @test maximum(r.res) < 1e-8
        end
    end
    @testset "Collective singular factorization" begin
        f = feastinit().fpm; f[16]=1
        c = feast_gcontour(0.0+0im,1.0,f)
        A = Matrix(Diagonal(ComplexF64[c.Zne[1],3,4]))
        r = try
            mpi_feast_general(A,0.0+0im,1.0;M0=2,fpm=f,comm=comm)
        catch
            nothing
        end
        @test r isa FeastGeneralResult
        if r isa FeastGeneralResult
            @test r.info == Int(Feast_ERROR_LAPACK)
            @test r.M == 0
        end
    end
    @testset "Collective singular symmetric shift $T $storage" for T in (Float64,ComplexF64), storage in (Matrix,sparse)
        # Only the rank owning the first node sees the singular shifted system.
        c = feast_contour(0.5,1.5,feastinit().fpm)
        c.Zne[1] = 1.0+0im
        f = feastinit().fpm
        A = storage(Matrix(Diagonal(T[1,3,4])))
        r = FeastKit.with_custom_contour(f,c) do
            mpi_feast(A,(0.5,1.5);M0=2,fpm=f,comm=comm)
        end
        @test r.info == Int(Feast_ERROR_LAPACK)
        @test r.M == 0
    end
    @testset "Sparse standard MPI keeps scalar type $T" for T in (Float32,Float64)
        A = sparse(Matrix(Diagonal(T[1,2,3])))
        r = mpi_feast(A,(T(0.5),T(2.5));M0=3,comm=comm)
        @test r.info == 0
        @test r.M == 2
        @test r.lambda ≈ T[1,2] atol=1e-4
    end
    @testset "Sparse MPI broadcasts residual on the final empty sweep" begin
        # Fix the trial vector's components in the eigenbasis regardless of
        # the Julia version's random stream. After one sweep its Ritz value is
        # inside the interval; after two it moves below -1. The filter keeps
        # that direction too strongly for two sweeps to prove the interval empty.
        seed = Matrix{Float64}(undef, 2, 1)
        FeastKit._feast_seeded_subspace!(seed)
        x, y = seed
        U = [x -y; y x] * [1 5; -5 1] / sqrt(26)
        A = sparse(Symmetric(U * Diagonal([-1.05, 1.3]) * U'))
        f = feastinit().fpm
        f[2] = 4
        f[4] = 1
        r = mpi_feast(A, (-1.0, 1.0); M0=1, fpm=f, comm=comm)
        @test r.info == Int(Feast_ERROR_NO_CONVERGENCE)
        @test r.M == 0
        @test r.loop == 1
        @test r.epsout == 0.0
    end
    @testset "Zolotarev with its default node count" begin
        # Building the contour filled in the default node count on root alone;
        # the other ranks then read the unset count, threw, and left root
        # waiting in a collective. (A regression hangs this run.)
        A = Matrix(SymTridiagonal(fill(2.0,40), fill(-1.0,39)))
        B = Matrix{Float64}(I,40,40)
        expected = filter(x -> 0 < x < 0.2, eigvals(Symmetric(A)))
        for solve in (f -> mpi_feast(A,(0.0,0.2);M0=8,fpm=f,comm=comm),
                      f -> mpi_feast(sparse(A),(0.0,0.2);M0=8,fpm=f,comm=comm),
                      f -> feast(A,(0.0,0.2);M0=8,fpm=f,backend=:mpi,comm=comm),
                      f -> feast_hybrid(A,B,(0.0,0.2);M0=8,fpm=f,comm=comm))
            f = feastinit().fpm; f[16] = 2
            r = solve(f)
            @test r.info == 0
            @test sort(r.lambda) ≈ expected atol=1e-10
        end
    end
    @testset "Invalid problems throw on every rank" begin
        A = Matrix(SymTridiagonal(fill(2.0, 6), fill(-1.0, 5)))
        B = Matrix{Float64}(I, 6, 6)
        lopsided = copy(A)
        lopsided[1, 4] = 0.7
        for T in (Float64, ComplexF64), storage in (Matrix, sparse)
            solve(a, b) = mpi_feast(storage(T.(a)), storage(T.(b)), (0.1, 1.9); M0=4, comm=comm)
            @test_throws ArgumentError solve(lopsided, B)
            @test_throws ArgumentError solve(A, lopsided)
            @test_throws ArgumentError solve(A, B[1:5, 1:5])
            @test_throws ArgumentError solve(A[:, 1:5], B[:, 1:5])
        end
    end
    @testset "Eigenvalues next to an endpoint or a node" begin
        n = 200
        path = spdiagm(-1 => fill(-1.0, n-1), 0 => [1.0; fill(2.0, n-2); 1.0], 1 => fill(-1.0, n-1))
        # One enclosed eigenvalue, just inside the lower endpoint.
        λ = [-0.999999, 101.0, -2.0, 1.01, 2.0]
        C = [-1.7 1.0 -0.1 0.0; 0.5 0.2 -0.6 1.0; 0.5 0.0 -0.3 -0.7; -0.3 1.4 -0.2 0.3; 1.3 0.1 0.1 0.8]
        fpm = feastinit().fpm
        fpm[16], fpm[2] = 2, 4
        for T in (Float64, ComplexF64), storage in (Matrix, sparse)
            r = mpi_feast(storage(T.(path)), (0.0, 2 - 2cospi(7.5 / n)); M0=16, comm=comm)
            @test r.converged && r.M == 8 && 0 <= first(r.values) < 1e-13

            A = Matrix(Hermitian(FeastTestFixtures.matrix_around_start_block(T.(λ), C)))
            r = mpi_feast(storage(A), (-1.0, 1.0); M0=4, fpm=copy(fpm), comm=comm)
            @test r.info == Int(Feast_ERROR_NO_CONVERGENCE) || (r.converged && r.M == 1)
        end

        node = feast_gcontour(0.0im, 1.0, feastdefault!(feastinit().fpm)).Zne[2]
        V = I + 0.4 .* [sin(i * j + 1.0) for i in 1:40, j in 1:40] ./ sqrt(40)
        outside = [(2 + mod(0.618j, 1)) * cispi(2 * mod(0.414j, 1)) for j in 1:36]
        for δ in (1e-3, 1e-9), storage in (Matrix, sparse)
            inside = ComplexF64[(1 - δ) * node, 0.3, -0.4im, 0.5 + 0.2im]
            A = storage(V * Diagonal([inside; outside]) / V)
            r = mpi_feast_general(A, 0.0im, 1.0; M0=8, comm=comm)
            @test r.converged && r.M == 4
            @test all(x -> minimum(abs, r.values .- x) < 1e-9, inside)
        end
    end
    @testset "Only the root prints a solve summary" begin
        A = Matrix(Diagonal([1.0, 2.0, 3.0, 4.0]))
        for solve in (f -> mpi_feast(A, (0.5, 2.5); M0=4, fpm=f, comm=comm),
                      f -> mpi_feast(sparse(complex(A)), (0.5, 2.5); M0=4, fpm=f, comm=comm),
                      f -> mpi_feast_general(complex(A), 1.5 + 0im, 1.0; M0=4, fpm=f, comm=comm))
            fpm = feastinit().fpm
            fpm[1] = 1
            text = mktemp() do path, io
                r = redirect_stdout(() -> solve(fpm), io)
                @test r.converged && r.M == 2
                flush(io)
                read(path, String)
            end
            @test count("FeastKit solve summary", text) == (MPI.Comm_rank(comm) == 0)
        end
    end
end
end
