# Quick allocation sanity check for the optimized hot paths.
# Run: julia --project=. -t 4 benchmark/alloc_check.jl
using FeastKit, LinearAlgebra, SparseArrays

function dense_problem(N)
    A = SymTridiagonal(2.0 * ones(N), -1.0 * ones(N - 1))
    return Matrix(A), Matrix{Float64}(I, N, N)
end

function sparse_problem(N)
    A = spdiagm(-1 => -ones(N - 1), 0 => 2.0 * ones(N), 1 => -ones(N - 1))
    B = sparse(1.0I, N, N)
    return A, B
end

function run_case(label, f, A, B, expected)
    f()  # warm up / compile
    GC.gc()
    stats = @timed f()
    result = stats.value
    @assert result.converged "$label did not converge"
    @assert result.M == length(expected) && isapprox(result.values, expected; atol=1e-9, rtol=0)
    worst = maximum(norm(A*x - λ*(B*x)) / (norm(B*x) * max(1, abs(λ)))
                    for (x, λ) in zip(eachcol(result.vectors), result.values))
    @assert worst < 1e-9 "$label residual too large"
    println(rpad(label, 34), " time=", round(stats.time; digits=3),
            "s  alloc=", round(stats.bytes / 1024^2; digits=1), " MiB",
            "  M=", result.M, "  residual=", round(worst; sigdigits=3))
    return stats.bytes
end

function main()
    N, M0 = 600, 12
    # Ten eigenvalues of the tridiagonal Laplacian, with the upper bound
    # halfway to the next eigenvalue.
    λ(k) = 2 - 2cospi(k / (N + 1))
    expected = λ.(1:10)
    interval = (0.0, (λ(10) + λ(11)) / 2)
    println("Julia threads = ", Threads.nthreads(), ", BLAS threads = ", BLAS.get_num_threads())

    for (storage, problem, solve) in (("dense", dense_problem, pfeast_sygv!),
                                     ("sparse", sparse_problem, pfeast_scsrgv!))
        A, B = problem(N)
        run_case("$solve ($storage threaded)",
                 () -> solve(A, B, interval..., M0, feastinit().fpm), A, B, expected)
        run_case("feast ($storage serial)",
                 () -> feast(A, B, interval; M0), A, B, expected)
    end
end

main()
