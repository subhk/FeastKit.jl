# Run in an environment containing FeastKit and Krylov, e.g. --project=docs.
# Timings exclude compilation. Compare rows only at the same residual/count.
using FeastKit, Krylov, LinearAlgebra, SparseArrays, Statistics, Printf, Random

BLAS.set_num_threads(1)
function measure_case(name, solve, A, B, expected; samples=3)
    solve() # compilation/warmup
    times, bytes = Float64[], Int[]
    result = nothing
    for _ in 1:samples
        GC.gc()
        measured = @timed solve()
        result = measured.value
        push!(times, measured.time)
        push!(bytes, measured.bytes)
    end
    @assert result.converged "$name did not converge"
    @assert result.M == length(expected) "$name missed eigenvalues"
    @assert isapprox(sort(result.values; by=real), expected; atol=1e-8, rtol=0)
    actual = maximum((norm(A * result.vectors[:,j] - result.values[j] * (B * result.vectors[:,j])) /
                      norm(B * result.vectors[:,j]) / max(abs(result.values[j]), 1)
                      for j in 1:result.M); init=0.0)
    @assert actual < 1e-9 "$name residual too large"
    @printf("%s\t%.6f\t%d\t%d\t%d\t%.3e\n", name, median(times), Int(median(bytes)),
            result.M, result.loop, actual)
    return result
end

println("# Julia ", VERSION, "; Julia threads=", Threads.nthreads(), "; BLAS threads=", BLAS.get_num_threads())
println("case\tmedian_seconds\tallocated_bytes\teigenvalues\trefinements\tactual_residual")
for (name, n, storage, complex_problem, general) in
    (("dense_symmetric_gmres", 160, Matrix, false, false),
     ("sparse_symmetric_gmres", 400, sparse, false, false),
     ("dense_hermitian_gmres", 160, Matrix, true, false),
     ("sparse_general_gmres", 160, sparse, true, true),
     ("dense_symmetric_direct", 300, Matrix, false, false))
    # Similarity transforms preserve a known spectrum while exercising
    # nontrivial Hermitian and nonsymmetric eigenvectors.
    L = SymTridiagonal(fill(2.0,n), fill(-1.0,n-1))
    phase = complex_problem ? cis.(range(0, 2; length=n)) : ones(n)
    general && (phase .*= exp.(range(0, 1; length=n)))
    a = Diagonal(phase) * Matrix(L) / Diagonal(phase)
    !general && complex_problem && (a = Matrix(Hermitian(a)))
    A = storage(a)
    B = storage(Matrix{eltype(A)}(I,n,n))
    interval = (0.9, 1.1)
    expected = filter(x -> interval[1] <= x <= interval[2], eigvals(L))
    opts = (; subspace_size=length(expected)+6, tol=1e-10, maxiter=30,
            quadrature_points=8, solver=endswith(name,"direct") ? :direct : :gmres,
            solver_opts=endswith(name,"direct") ? (;) : (restart=n, maxiter=2n))
    solve = general ? () -> feast_general(A, 1.0+0im, 0.1; opts...) :
                      () -> feast(A, interval; opts...)
    measure_case(name, solve, A, B, expected)
end

# Opt-in controls have costs as well as benefits. Exclude these rows when
# running this same script against a checkout without the new keywords.
if get(ENV,"FEAST_BENCH_CONTROLS","true") == "true"
    n = 600
    A = Matrix(SymTridiagonal(fill(2.0,n),fill(-1.0,n-1)))
    interval = (0.9,1.1)
    expected = filter(x -> interval[1] <= x <= interval[2], eigvals(Symmetric(A)))
    opts = (; subspace_size=length(expected)+8, tol=1e-10, maxiter=30)
    cold = measure_case("controls_dense_direct",()->feast(A,interval;opts...),A,I,expected)
    measure_case("controls_dense_mixed",()->feast(A,interval;opts...,mixed_precision=true),A,I,expected)
    next_A = A + 1e-4I
    next_expected = expected .+ 1e-4
    measure_case("controls_related_cold",()->feast(next_A,interval;opts...),next_A,I,next_expected)
    measure_case("controls_related_warm",()->feast(next_A,interval;opts...,initial_subspace=cold.vectors),next_A,I,next_expected)
    measure_case("controls_auto",()->feast(A,interval;subspace_size=:auto,tol=1e-10,maxiter=30),A,I,expected)
end

# Serial direct sweeps on complex generalized pencils. The dense pencils use a
# unitary change of basis, so both the matrices and their eigenvectors are dense.
let
    n = 384
    λ = collect(range(1.0, 3.0; length=n))
    mass = range(0.8, 1.2; length=n)
    rng = MersenneTwister(3817)
    U = Matrix(qr(randn(rng, ComplexF64, n, n)).Q)
    B = Matrix(Hermitian(U * Diagonal(mass) * U'))
    A = Matrix(Hermitian(U * Diagonal(λ .* mass) * U'))
    center, radius = 2.0, 0.035
    interval = (center - radius, center + radius)
    expected = filter(x -> interval[1] < x < interval[2], λ)
    opts = (; subspace_size=32, tol=1e-10, quadrature_points=8, backend=:serial)
    measure_case("dense_generalized_hermitian",
                 () -> feast(A, B, interval; opts...), A, B, expected; samples=7)

    # With a nonunitary similarity transform, B^-1*A has the same spectrum.
    D = Diagonal(exp.(range(0.0, 0.6; length=n)))
    G = B * (D * (U * Diagonal(λ) * U') / D)
    measure_case("dense_generalized_general",
                 () -> feast_general(G, B, complex(center), radius; opts...),
                 G, B, expected; samples=7)
end

let
    n = 750
    λ = collect(range(1.0, 3.0; length=n))
    B = spdiagm(-1 => fill(0.1+0.02im, n-1), 0 => fill(2.0+0im, n),
                 1 => fill(0.2-0.03im, n-1))
    A = B * Diagonal(λ)
    center, radius = 2.0, 0.012
    expected = filter(x -> abs(x-center) < radius, λ)
    opts = (; subspace_size=48, tol=1e-10, quadrature_points=16, backend=:serial)
    measure_case("sparse_generalized_general",
                 () -> feast_general(A, B, complex(center), radius; opts...),
                 A, B, expected; samples=7)
end

let
    λ = [0.5, 0.98, 1.01, 1.025, 1.04, 1.07, 1.12, 1.3, 2.0, 3.0]
    A = Matrix(Diagonal(complex.(λ)))
    contour = feast_circle(0.0, 1.0; n=32)
    solve = () -> feast(A, contour; subspace_size=3, maxiter=40,
                        tol=1e-11, backend=:serial)
    measure_case("custom_circle_boundary_cluster", solve, A, I, λ[1:2]; samples=7)
end
