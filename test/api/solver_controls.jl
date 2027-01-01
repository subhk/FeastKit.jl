using Test, FeastKit, LinearAlgebra, SparseArrays, Distributed, Krylov

@testset "Warm starts and automatic sizing" begin
    N = 24
    base = Matrix(Diagonal(collect(1.0:N)))
    seed = Matrix{Float64}(I, N, N)[:, 2:4]
    # The recursive solve promotes integer matrices to Float64 before checking
    # mixed precision eligibility. Sizing must allow that promotion to happen.
    promoted = feast(Matrix(Diagonal([1, 3, 5, 7])), (2, 6);
                     subspace_size=:auto, mixed_precision=true)
    @test promoted.converged
    @test promoted.values ≈ [3, 5]
    for T in (Float64, ComplexF64), storage in (Matrix, sparse), general in (false, true)
        A, B = storage(T.(base)), storage(Matrix{T}(I, N, N))
        original_seed = T.(seed)
        for generalized in (false, true)
            args = generalized ? (A, B) : (A,)
            solve = general ? (opts -> feast_general(args..., 3.0+0im, 1.6; opts...)) :
                              (opts -> feast(args..., (1.4, 4.6); opts...))
            @testset "$T $storage general=$general generalized=$generalized" begin
                fpm = feastinit().fpm
                before = copy(fpm)
                for solver in (:direct, :gmres)
                    result = solve((; initial_subspace=original_seed, subspace_size=6,
                                    tol=1e-10, solver, fpm))
                    @test result.converged
                    @test sort(real.(result.values)) ≈ [2,3,4] atol=1e-9
                    @test original_seed == T.(seed)
                    @test fpm == before
                end
                automatic = solve((; subspace_size=:auto, tol=1e-10))
                @test automatic.converged
                @test sort(real.(automatic.values)) ≈ [2,3,4] atol=1e-9
                @test_throws ArgumentError solve((; subspace_size=:auto, M0=6))
                @test_throws ArgumentError solve((; subspace_size=6, max_subspace_size=8))
                @test_throws DimensionMismatch solve((; initial_subspace=ones(2,2)))
                @test_throws ArgumentError solve((; initial_subspace=zeros(N,2)))
                @test_throws ArgumentError solve((; initial_subspace=fill(NaN,N,2)))
            end
        end
    end
    # A supplied exact but incomplete eigenspace must not certify completeness.
    partial = feast(base, (1.4,4.6); initial_subspace=seed[:,1:1], subspace_size=6)
    @test partial.converged && partial.M == 3
    # Explicit memory cap is respected; saturation remains visible to callers.
    saturated = feast(base, (0.5,20.5); subspace_size=:auto, max_subspace_size=4)
    @test saturated.info == Int(Feast_ERROR_M0)
    @test saturated.M <= 4

    for general in (false,true)
        T = general ? ComplexF64 : Float64
        A = T.(base)
        op = LinearOperator{T}((y,x)->mul!(y,A,x),size(A); issymmetric=true)
        solve = general ? (opts -> feast_general(op, 3.0+0im, 1.6; opts...)) :
                          (opts -> feast(op, (1.4,4.6); opts...))
        for size_option in (6,:auto)
            result = solve((; initial_subspace=T.(seed), subspace_size=size_option,
                            tol=1e-10, solver_opts=(restart=N,)))
            @test result.converged
            @test sort(real.(result.values)) ≈ [2,3,4] atol=1e-9
        end
        # Matrix-free automatic sizing starts small and must grow on saturation.
        large = general ? feast_general(op, 10.5+0im, 10.0; subspace_size=:auto,
                                         solver_opts=(restart=N,), tol=1e-10) :
                          feast(op, (0.5,20.5); subspace_size=:auto,
                                solver_opts=(restart=N,), tol=1e-10)
        @test large.converged && large.M == 20
    end
    rectangle = feast_rectangle(1.4,4.6,-0.5,0.5; points_per_edge=24)
    result = feast(base, rectangle; subspace_size=:auto, initial_subspace=seed)
    @test result.converged && result.M == 3
end

@testset "Adaptive tolerances and persistent Krylov buffers" begin
    # The shifted solves are warm-started, so the default inner tolerance stays
    # at 1e-3 however far the outer residual has fallen; an explicit one is kept.
    inner_tol = FeastKit._feast_inner_tol
    @test inner_tol(false,1e-10,8,1000) == 1e-10
    @test inner_tol(true,1e-10,0,1000) == 1e-3
    @test inner_tol(true,1e-2,0,1000) == 1e-2
    # Random probes have only a small part of an enclosed eigenvector, the less
    # the fewer there are and the larger the problem is.
    @test inner_tol(true,1e-12,16,100) == 1e-3
    @test 1e-3 > inner_tol(true,1e-12,8,1000) > inner_tol(true,1e-12,4,1000) > inner_tol(true,1e-12,2,1000) > 1e-6
    @test inner_tol(true,1e-12,8,10^6) < 0.1 * inner_tol(true,1e-12,8,10^3)
    @test inner_tol(true,1e-4,2,10^6) == 1e-4
    n = 120
    A = Matrix(Diagonal(collect(1.0:n)))
    rhs = ones(ComplexF64,n,2)
    dest = similar(rhs)
    work = FeastKit._feast_krylov_workspace(n,Float64,n)
    solve(work) = FeastKit._feast_shifted_solve!(dest,rhs,A,nothing,2.0+1im,2,1e-10,2n,n;workspace=work)
    @test solve(work)
    @test solve(nothing)
    # Repeated nodes retain the O(N*restart) basis. Compare allocations instead
    # of relying on an absolute threshold tied to a particular Julia release.
    reusable = @allocated solve(work)
    fresh = @allocated solve(nothing)
    @test reusable < fresh / 2
    @test norm((2.0+1im)*dest-A*dest-rhs)/norm(rhs) < 1e-8
    band = reshape(collect(1.0:24),1,:)
    for T in (Float64,ComplexF64)
        r = feast_banded(T.(band),0,(1.4,4.6);subspace_size=6,solver=:gmres,tol=1e-10)
        @test r.converged && r.M == 3
    end
end

@testset "Solve summaries follow fpm[1]" begin
    n = 24
    A = Matrix(SymTridiagonal(collect(1.0:n), fill(0.1, n - 1)))
    B = Matrix(1.0I, n, n)
    op = LinearOperator{Float64}((y, x) -> mul!(y, A, x), (n, n); issymmetric=true)
    band = [[0.0; fill(0.1, n - 1)]'; (1.0:n)']
    coeffs = [Matrix(Diagonal(1.0:6)), zeros(6, 6), Matrix(1.0I, 6, 6)]
    solves = (p -> feast(A, (2.5, 5.5); M0=8, fpm=p),
              p -> feast(sparse(complex(A)), (2.5, 5.5); M0=8, fpm=p),
              p -> feast(A, (2.5, 5.5); M0=8, fpm=p, solver=:gmres),
              p -> feast_parallel(A, B, (2.5, 5.5); M0=8, fpm=p),
              p -> feast_general(A, 4.0 + 0im, 1.6; M0=8, fpm=p),
              p -> feast(A, feast_circle(4.0, 1.6); M0=8, fpm=p),
              p -> feast_banded(band, 1, (2.5, 5.5); M0=8, fpm=p),
              p -> feast(op, (2.5, 5.5); M0=8, fpm=p),
              p -> feast_polynomial(coeffs, 1.5im, 0.3; M0=4, fpm=p),
              p -> feast_srcipev!(coeffs, 2, 1.5im, 0.3, 4, p))
    function run(solve, level)
        fpm = feastinit().fpm
        fpm[1] = level
        mktemp() do path, io
            result = redirect_stdout(() -> solve(fpm), io)
            flush(io)
            return result, read(path, String)
        end
    end
    mktempdir() do dir
        cd(dir) do
            for (k, solve) in enumerate(solves)
                result, text = run(solve, 1)
                found = "eigenvalues found:  $(result.M)\n"
                @test result.converged
                @test count("FeastKit solve summary", text) == 1 && occursin(found, text)
                @test last(run(solve, 0)) == ""
                # -3 appends the summary to feast3.log instead of printing it.
                @test last(run(solve, -3)) == ""
                log = read("feast3.log", String)
                @test count("FeastKit solve summary", log) == k
                @test occursin(found, last(split(log, "FeastKit solve summary")))
            end
            # A log that cannot be written must not cost the finished solve.
            mkdir("feast4.log")
            result, _ = @test_logs (:warn, r"Could not write") match_mode=:any run(first(solves), -4)
            @test result.converged
        end
    end
end

# Using this mass matrix in a shifted system stands for an event during the
# factorization, such as a Ctrl-C.
struct EventfulMass{T} <: AbstractMatrix{T}
    event::Function
end
Base.size(::EventfulMass) = (4, 4)
Base.getindex(::EventfulMass{T}, i::Int, j::Int) where T = T(i == j)
FeastKit._feast_shifted_complex(::Matrix, B::EventfulMass, ::Complex) = B.event()

@testset "Ctrl-C leaves the solver" begin
    A = Matrix(Diagonal([1.0, 2.0, 3.0, 4.0]))
    solves = (event -> FeastKit._feast_symmetric_real(A, EventfulMass{Float64}(event),
                                                      0.5, 2.5, 3, feastinit().fpm),
              event -> FeastKit._feast_hermitian_complex(complex(A), EventfulMass{ComplexF64}(event),
                                                         0.5, 2.5, 3, feastinit().fpm))
    for solve in solves
        @test_throws InterruptException solve(() -> throw(InterruptException()))
        @test_throws TaskFailedException solve(() -> wait(Threads.@spawn throw(InterruptException())))
        # Any other failure is still reported through the info code.
        for event in (() -> error("no factorization"), () -> wait(Threads.@spawn error("no factorization")))
            @test solve(event).info == Int(Feast_ERROR_LAPACK)
        end
    end
    remote(err) = RemoteException(1, CapturedException(err, []))
    for wrap in (identity, remote, err -> CompositeException([ErrorException("other"), err]),
                 err -> CompositeException([remote(err)]))
        @test FeastKit._feast_is_interrupt(wrap(InterruptException()))
        @test !FeastKit._feast_is_interrupt(wrap(ErrorException("failure")))
    end
end

@testset "Solves leave the caller's parameters alone" begin
    A = Matrix(SymTridiagonal(fill(2.0, 40), fill(-1.0, 39)))
    low = filter(<(0.2), eigvals(A))
    op = LinearOperator{Float64}((y, x) -> mul!(y, A, x), (40, 40); issymmetric=true)
    band = [[0.0; fill(-1.0, 39)]'; fill(2.0, 40)']
    coeffs = [A, zeros(40, 40), Matrix(1.0I, 40, 40)]
    for solve in (p -> feast(A, (0.0, 0.2); M0=10, fpm=p),
                  p -> feast(sparse(A), (0.0, 0.2); M0=10, fpm=p),
                  p -> feast_general(A, 0.1 + 0im, 0.1; M0=10, fpm=p),
                  p -> feast_parallel(A, coeffs[3], (0.0, 0.2); M0=10, fpm=p),
                  p -> feast_banded(band, 1, (0.0, 0.2); M0=10, fpm=p),
                  p -> feast(op, (0.0, 0.2); M0=10, fpm=p),
                  p -> feast_polynomial(coeffs, 0.3im, 0.2; M0=10, fpm=p))
        params = feastinit()
        solve(params)
        solve(params.fpm)
        @test all(==(-111), params.fpm)
    end
    # The drivers fill in defaults, but keep the state of their loop private.
    drivers = (p -> feast_syev!(copy(A), 0.0, 0.2, 10, p),
               p -> feast_geev!(complex(A), 0.1 + 0im, 0.1, 10, p),
               p -> feast_srcipev!(coeffs, 2, 0.3im, 0.2, 10, p))
    for solve in drivers
        fpm = feastinit().fpm
        solve(fpm)
        @test fpm == feastdefault!(feastinit().fpm)
    end
    # Concurrent solves can therefore share one vector.
    for solve in drivers[1:2]
        fpm = feastinit().fpm
        tasks = [Threads.@spawn(solve(fpm)) for _ in 1:12]
        @test all(r -> r.converged && sort(real.(r.lambda)) ≈ low, fetch.(tasks))
    end
end
