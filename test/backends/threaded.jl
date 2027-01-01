include(joinpath(@__DIR__, "..", "support", "setup.jl"))

if get(ENV, "FEAST_RUN_PARALLEL_TESTS", "false") == "true"
    @testset "Parallel support" begin
        # Test parallel state creation
        state = ParallelFeastState{Float64}(8, 10, true, true)
        @test state.use_parallel == true
        @test state.use_threads == true
        @test state.total_points == 8
        @test length(state.moment_contributions) == 8

        # Test contour point distribution
        ne = 16
        nw = 4
        chunks = distribute_contour_points(ne, nw)
        @test length(chunks) == nw
        @test sum(length(chunk) for chunk in chunks) == ne

        # Test backend determination (basic test only)
        backend = determine_parallel_backend(:auto, nothing)
        @test backend in [:serial, :threads, :distributed, :mpi]

        # Test parallel capabilities check
        caps = feast_parallel_capabilities()
        @test isa(caps, Dict)
        @test haskey(caps, :threads)
        @test haskey(caps, :distributed)
        @test haskey(caps, :mpi)

        if get(ENV, "FEASTKIT_TEST_PARALLEL", "false") == "true"
            @info "Parallel execution tests enabled"
            n = 10
            A = diagm(0 => 2*ones(n), 1 => -ones(n-1), -1 => -ones(n-1))
            B = Matrix{Float64}(I, n, n)

            if Threads.nthreads() > 1
                reference = eigvals(Symmetric(A))
                inside = filter(lambda -> 0.5 <= lambda <= 2.5, reference)
                result = feast(A, B, (0.5, 2.5), M0=5, parallel=:threads)
                @test isa(result, FeastResult)
                @test result.M == length(inside)
                @test isapprox(sort(result.lambda[1:result.M]), sort(inside); atol=1e-7)
            end
        else
            @info "Parallel execution tests disabled (set FEASTKIT_TEST_PARALLEL=true to enable)"
        end
    end
else
    @info "Skipping parallel support tests (set FEAST_RUN_PARALLEL_TESTS=true to enable)"
end

if get(ENV, "FEAST_RUN_PARALLEL_TESTS", "false") == "true"
    @testset "Threaded vs Serial comparison" begin
        if get(ENV, "FEASTKIT_TEST_PARALLEL", "false") == "true"
            @info "Threaded vs Serial comparison enabled"
            if Threads.nthreads() > 1
                n = 20
                A = diagm(0 => 2*ones(n), 1 => -ones(n-1), -1 => -ones(n-1))

                fpm = zeros(Int, 64)
                feastinit!(fpm)
                fpm[1] = 0
                fpm[2] = 4

                # The threaded backend must match serial, and both must
                # match a dense reference. `M >= 0` asserted nothing.
                reference = eigvals(Symmetric(A))
                inside = filter(lambda -> 0.5 <= lambda <= 1.5, reference)
                result_serial = feast(A, (0.5, 1.5), M0=6, fpm=copy(fpm), parallel=:serial)
                result_parallel = feast(A, (0.5, 1.5), M0=6, fpm=copy(fpm), parallel=:threads)
                @test result_serial.M == length(inside)
                @test result_parallel.M == result_serial.M
                @test isapprox(sort(result_serial.lambda[1:result_serial.M]),
                               sort(inside); atol=1e-7)
                @test isapprox(sort(result_parallel.lambda[1:result_parallel.M]),
                               sort(result_serial.lambda[1:result_serial.M]); atol=1e-7)
            else
                @info "Skipping (only 1 thread available)"
            end
        else
            @info "Threaded vs Serial comparison disabled (set FEASTKIT_TEST_PARALLEL=true to enable)"
        end
    end
else
    @info "Skipping threaded vs serial comparison (set FEAST_RUN_PARALLEL_TESTS=true to enable)"
end

@testset "Parallel factorization storage" begin
    n, m = 40, 6
    for storage in (Matrix, sparse), store in (false, true)
        A = storage(diagm(collect(1.0:n)))
        B = storage(Matrix{Float64}(I, n, n))
        fpm = feastinit().fpm
        fpm[10] = Int(store)
        state = ParallelFeastState{Float64}(8, m)
        work = Matrix{Float64}(I, n, m)
        pfeast_srci!(state, n, work, zeros(ComplexF64, n, m), zeros(m, m), zeros(m, m),
                     fpm, 2.5, 5.5, m, zeros(m), zeros(n, m), zeros(m))
        @test state.store_factors == store
        if Threads.nthreads() > 1 || nprocs() == 1
            pfeast_compute_all_contour_points!(state, A, B, work, m)
            # Identical answers alone would not catch an ignored cache flag.
            @test (state.factors[1] === state.factors[1]) == store
            FeastKit._pfeast_release_factors!(state)
            @test isnothing(state.factors)
        end
        solve = storage === Matrix ? pfeast_sygv! : pfeast_scsrgv!
        r = solve(A, B, 2.5, 5.5, m, copy(fpm))
        @test r.converged && r.loop > 0 && r.values ≈ [3, 4, 5]
        r = feast_parallel(A, B, (2.5, 5.5); M0=m, fpm=copy(fpm))
        @test r.converged && r.loop > 0 && r.values ≈ [3, 4, 5]
    end
end

@testset "Parallel RCI reuses solutions and reduced moments, $T" for T in (Float32, Float64)
    if Threads.nthreads() > 1 || nprocs() == 1
        n, m, ne = 256, 6, 8
        A = spdiagm(T.(2:2:2n))
        B = spdiagm(fill(T(2), n))
        fpm = feastinit().fpm
        fpm[2] = ne
        state = ParallelFeastState{T}(ne, m)
        work = Matrix{T}(I, n, m)
        pfeast_srci!(state, n, work, zeros(Complex{T}, n, m), zeros(T, m, m),
                     zeros(T, m, m), fpm, T(0.5), T(3.5), m, zeros(T, m),
                     zeros(T, n, m), zeros(T, m))
        update = () -> pfeast_compute_all_contour_points!(state, A, B, work, m)
        update()
        moments = copy(state.moment_contributions)
        solutions = copy(state.contour_solutions)
        work .*= T(2)
        original = copy(work)
        # One trial block and the real and complex RHS, plus a promoted
        # RHS and solve workspace per chunk for single-precision UMFPACK.
        extra = T === Float32 ? 2 * min(ne, Threads.nthreads()) : 0
        @test (@allocated update()) < (3 + extra) * n * m * sizeof(ComplexF64) + 32768
        @test work == original
        for e in 1:ne
            @test state.moment_contributions[e] === moments[e]
            @test state.contour_solutions[e] === solutions[e]
            z, w = state.contour_points[e], state.contour_weights[e]
            Y = solutions[e]
            @test (z * B - A) * Y ≈ B * work rtol=sqrt(eps(T))
            expected = transpose(work) * Y
            @test moments[e][1] ≈ (2 * w) .* expected
            @test moments[e][2] ≈ (2 * w * z) .* expected
        end
    end
end

@testset "Threaded solves preserve inputs without copying the pencil" begin
    if Threads.nthreads() > 1
        n = 192
        A = diagm(collect(1.0:n))
        B = Matrix{Float64}(I, n, n)
        interval = (0.5, 3.5)
        low = () -> pfeast_sygv!(A, B, interval..., 6, feastinit().fpm)
        standard = () -> feast(A, interval; M0=6, backend=:threads)
        generalized = () -> feast(A, B, interval; M0=6, backend=:threads)
        for solve in (low, standard, generalized)
            result = solve()
            @test result.converged && result.values ≈ [1, 2, 3]
        end
        budget = (@allocated low()) + sizeof(A) ÷ 2
        @test (@allocated standard()) < budget
        @test (@allocated generalized()) < budget
        @test A == Diagonal(1:n) && B == I
    end
end

@testset "Sparse projection uses one solve buffer per chunk, $T" for T in (Float32, Float64)
    n, m, ne = 256, 8, 24
    A = spdiagm(T.(1:n))
    nodes = Complex{T}[0.5 + k*im for k in 1:ne]
    weights = fill(Complex{T}(1 / ne), ne)
    factors = FeastKit._pfeast_factorize_contour_sparse(A, nothing, nodes, false)
    rhs = ones(Complex{T}, n, m)
    dest = similar(rhs)
    expected = [sum(2 * real(w / (z-i)) for (w, z) in zip(weights, nodes)) for i in 1:n]
    for threaded in (false, true)
        project = () -> begin
            fill!(dest, 0)
            FeastKit._pfeast_accumulate_qproj_sparse!(dest, factors, rhs, weights, threaded)
        end
        project()
        chunks = threaded ? min(Threads.nthreads(), ne) : 1
        # Allow one promoted RHS, a solve block and an accumulator per
        # chunk, plus task scheduling. No per-shift RHS copies.
        budget = (2 * chunks + 2) * n * m * sizeof(ComplexF64) + 65536
        @test (@allocated project()) < budget
        @test all(col -> col ≈ expected, eachcol(dest))
        @test all(isone, rhs)
    end
end

@testset "Parallel backend selection" begin
    # Test parallel backend determination logic

    # Test explicit backend selection
    @test_throws ArgumentError determine_parallel_backend(:invalid, nothing)

    # Test auto selection logic
    backend = determine_parallel_backend(:auto, nothing)
    @test backend in [:serial, :threads, :distributed, :mpi]

    # Test with different thread/worker configurations
    if Threads.nthreads() > 1
        backend_threads = determine_parallel_backend(:threads, nothing)
        @test backend_threads == :threads
    else
        backend_threads = determine_parallel_backend(:threads, nothing)
        @test backend_threads == :serial
    end

    if Distributed.nworkers() > 1
        backend_dist = determine_parallel_backend(:distributed, nothing)
        @test backend_dist == :distributed
    else
        backend_dist = determine_parallel_backend(:distributed, nothing)
        @test backend_dist == :serial
    end
end

@testset "Parallel interval drivers check symmetry" begin
    A = Matrix(Diagonal([1.0, 2.0, 3.0, 4.0]))
    A[1, 3] = 0.5
    B = Matrix(1.0I, 4, 4)
    for solve in ((a, b) -> pfeast_sygv!(a, b, 0.5, 2.5, 4, feastinit().fpm),
                  (a, b) -> pfeast_scsrgv!(sparse(a), sparse(b), 0.5, 2.5, 4, feastinit().fpm),
                  (a, b) -> feast_parallel(a, b, (0.5, 2.5); M0=4))
        @test_throws ArgumentError solve(copy(A), copy(B))
        @test_throws ArgumentError solve(copy(B), copy(A))
    end
end
