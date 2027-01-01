# Called with MPI initialized. Keep rank-local fault injection in a separate
# process (mpi_faults.jl), so these numerical tests use ordinary methods.
function test_mpi_safety(comm)
    ext = Base.get_extension(FeastKit,:FeastKitMPIExt)
    root = MPI.Comm_size(comm) - 1
    owned = MPI.Comm_rank(comm) == root
    @testset "Root broadcasts exact contour geometry, $T" for T in (Float32, Float64)
        params = feastinit().fpm
        # Cover both sides of the cutoff for sending nodes in the header.
        for original in (feast_ellipse(Complex{T}(1, 2), T(2), T(0.5); n=9, rotation=T(0.3)),
                         feast_circle(Complex{T}(1, 2), T(2); n=16),
                         feast_circle(Complex{T}(1, 2), T(2); n=17),
                         feast_rectangle(T(-1), T(3), T(-2), T(2); points_per_edge=4))
            owned && FeastKit.feast_set_custom_contour!(params, original)
            try
                transfer = () -> ext._mpi_contour(T, params, Complex{T}(1, 2), T(2), root, comm; general=true)
                contour, custom = transfer()
                @test custom
                @test contour.Zne == original.Zne && contour.Wne == original.Wne
                @test contour.vertices == original.vertices
                @test contour.ellipse == original.ellipse
                # Only the receivers need new array storage. A serialized
                # copy of the sampled boundary would exceed this allowance.
                payload = sizeof(original.Zne) + sizeof(original.Wne) + sizeof(original.vertices)
                @test (@allocated transfer()) < (owned ? 0 : payload) + 8192
            finally
                owned && FeastKit.feast_clear_custom_contour!(params)
            end
        end
        owned && (params[16] = -99)
        @test_throws ArgumentError ext._mpi_contour(T, params, T(0), T(1), root, comm)
        ordinary, custom = ext._mpi_contour(T, feastinit().fpm, T(0), T(1), root, comm)
        @test !custom && ordinary.ellipse === nothing && ordinary.vertices === nothing
    end
    @testset "Structured Float32 pencils, store=$store" for store in (0, 1)
        n = 16
        d = Float32.(1:n)
        B = spdiagm(ones(Float32, n))
        f = feastinit().fpm
        f[10] = store
        iv = (0.5f0, 3.5f0)
        for A in (Diagonal(d), SymTridiagonal(d, zeros(Float32, n-1)), Symmetric(spdiagm(d)))
            results = (mpi_feast(A, B, iv; M0=6, fpm=f, comm, root),
                       FeastKit.mpi_feast_sygv!(A, B, iv..., 6, copy(f); comm, root),
                       feast_hybrid(A, B, iv; M0=6, fpm=f, comm, use_threads_per_rank=false),
                       feast_hybrid(A, B, iv; M0=6, fpm=f, comm, use_threads_per_rank=true))
            for result in results
                @test result.converged && result.values ≈ Float32[1, 2, 3]
                @test result.values == MPI.bcast(result.values, root, comm)
            end
        end
    end
    @testset "Half-precision MPI sums, $storage" for storage in (Matrix, sparse)
        # MPI_SUM cannot reduce the derived datatypes MPI.jl uses for
        # Float16 and ComplexF16. Exercise both Reduce and Allreduce.
        n = 8
        A = storage(Diagonal(Float16.(1:n)))
        C = complex.(A)
        iv = (Float16(0.5), Float16(3.5))
        for result in (mpi_feast(A, iv; M0=n, comm, root),
                       mpi_feast(C, iv; M0=n, comm, root),
                       mpi_feast_general(C, ComplexF16(2), Float16(1.5); M0=n, comm, root))
            @test result.converged && result.values ≈ Float16[1, 2, 3]
        end
    end
    @testset "MPI shift and solve storage" begin
        n, m = 192, 6
        A = diagm(collect(1.0:n))
        B = Matrix{Float64}(I, n, n)
        nodes = ComplexF64[0.5 + k*im for k in 1:4]
        factorize = () -> ext._mpi_factorize_contour(A, B, nodes, comm)
        factors = factorize()
        @test length(factors) == length(nodes)
        @test (@allocated factorize()) < (length(nodes) + 1) * n^2 * sizeof(ComplexF64)
        @test A == Diagonal(1:n) && B == I
        rhs = ones(ComplexF64, n, m)
        dest, scratch = similar(rhs), similar(rhs)
        sparse_factors = ext._mpi_factorize_contour(sparse(A), nothing, nodes, comm)
        weights = fill(1.0 + 0im, length(nodes))
        project = () -> ext._mpi_local_projection!(dest, sparse_factors, rhs, weights, scratch)
        @test project()
        @test (@allocated project()) < sizeof(rhs)
        @test dest ≈ sum(F -> F \ rhs, factors)
        @test all(isone, rhs)
    end
    @testset "Standard MPI GMRES keeps the identity implicit, general=$general" for general in (false, true)
        n = 160
        A = diagm(ComplexF64[0.5, 1, 1.5, fill(4.0, n-3)...])
        B = Matrix{ComplexF64}(I, n, n)
        solve = general ? feast_general : feast
        region = general ? (1.0 + 0im, 1.0) : ((0., 2.),)
        run = args -> solve(args..., region...; M0=8, backend=:mpi, comm, solver=:gmres)
        for args in ((A,), (A, B))
            result = run(args)
            @test result.converged && sort(real.(result.values)) ≈ [0.5, 1., 1.5]
        end
        supplied = @allocated run((A, B))
        @test (@allocated run((A,))) < supplied + sizeof(B) ÷ 2
    end
    @testset "MPI inner tolerance policy" begin
        f = feastinit().fpm; f[3] = 12
        @test ext._mpi_solver_tolerance(f,Float64,0.0) ≈ 1e-14
        @test eps(Float32) <= ext._mpi_solver_tolerance(f,Float32,0.0) < FeastKit.feast_tolerance(f,Float32)
        @test ext._mpi_solver_tolerance(f,Float32,1e-4) == Float32(1e-4)
        @test ext._mpi_solver_tolerance(f,Float64,1e-9) == 1e-9
        f[3] = 16
        @test ext._mpi_solver_tolerance(f,Float64,0.0) >= eps(Float64)
    end
    @testset "MPI default iterative tolerance $T $storage general=$general" for T in (Float32,Float64), storage in (Matrix,sparse), general in (false,true)
        n = 20
        U = Matrix{Complex{T}}(I,n,n)
        U[[1,n],[1,n]] = Complex{T}[1 im; im 1]/sqrt(T(2))
        A = storage(Matrix(Hermitian(U*Diagonal(T.(1:n))*U')))
        B = storage(Matrix{Complex{T}}(I,n,n))
        root = MPI.Comm_size(comm)-1
        r = general ? mpi_feast_general(A,B,Complex{T}(2),T(1.5);M0=5,comm=comm,root=root,solver=:gmres) :
            mpi_feast(A,B,(T(0.5),T(3.5));M0=5,comm=comm,root=root,solver=:gmres)
        @test r.info == 0
        @test r.M == 3
        @test sort(real.(r.lambda)) ≈ T[1,2,3] atol=1e-4
    end
    @testset "MPI API and cache policy" begin
        @testset "Parameter wrapper $storage generalized=$generalized" for storage in (Matrix,sparse), generalized in (false,true)
            A = storage(Matrix(Diagonal([1.,2.,3.])))
            B = storage(Matrix{Float64}(I,3,3))
            r = generalized ? mpi_feast(A,B,(0.5,2.5);M0=3,fpm=feastinit(),comm=comm) :
                mpi_feast(A,(0.5,2.5);M0=3,fpm=feastinit(),comm=comm)
            @test r.info == 0
            @test r.lambda ≈ [1.,2.]
        end
        @testset "Uncached factors do not retain LU" begin
            A = Matrix(Diagonal([1.,2.,3.])); B = Matrix{Float64}(I,3,3)
            factors = ext._mpi_factorize_contour(A,B,ComplexF64[1+im,2+im],comm;store=false)
            @test factors !== nothing
            @test !(factors isa Vector)
            @test factors[1] !== factors[1]
        end
        @testset "Uncached $storage $kind" for storage in (Matrix,sparse), kind in (:real,:hermitian,:general)
            T = kind == :real ? Float64 : ComplexF64
            A = storage(Matrix(Diagonal(T.(1:20)))); B = storage(Matrix{T}(I,20,20))
            f = feastinit().fpm; f[10]=0
            r = kind == :general ? mpi_feast_general(A,B,2.0+0im,1.5;M0=5,fpm=f,comm=comm) :
                mpi_feast(A,B,(0.5,3.5);M0=5,fpm=f,comm=comm)
            @test r.info == 0
            @test r.M == 3
            @test sort(real.(r.lambda)) ≈ [1.,2.,3.] atol=1e-8
        end
    end
end
