include(joinpath(@__DIR__, "..", "support", "setup.jl"))

@testset "Rational matrices and rational interval endpoints" begin
    for storage in (Matrix, sparse)
        A = storage(Diagonal([1//1, 2//1, 3//1]))
        B = storage(Diagonal(fill(2//1, 3)))
        for interval in ((1//2, 5//2), (0.5, 2.5))
            for result in (feast(A, interval; M0=3), feast(2A, B, interval; M0=3))
                @test result.converged && result.values ≈ [1.0, 2.0]
            end
        end
    end
end

@testset "High-level feast dispatch" begin
    n = 3
    # Real symmetric generalized problem
    @info "Dispatch: real symmetric generalized"
    A_sym = Symmetric(diagm(0 => 2.0 .* ones(n), 1 => -1.0 .* ones(n-1), -1 => -1.0 .* ones(n-1)))
    B_real = Matrix{Float64}(I, n, n)
    fpm = zeros(Int, 64)
    feastinit!(fpm)
    fpm[1] = 0
    result_real = feast(A_sym, B_real, (0.5, 3.5), M0=n, fpm=copy(fpm), parallel=:serial)
    @test result_real.info == 0
    @test result_real.M == n
    @test isapprox(sort(result_real.lambda), sort(eigvals(Matrix(A_sym))); atol=1e-10)

    # Ensure non-symmetric input errors out
    A_nonsym = [1.0 2.0 0.0; 0.0 3.0 1.0; 0.5 0.0 4.0]
    @test_throws ArgumentError feast(A_nonsym, B_real, (0.5, 3.5), M0=n, fpm=copy(fpm), parallel=:serial)

    # Dense complex Hermitian standard problem
    @info "Dispatch: dense Hermitian standard"
    A_herm = Hermitian([2.5 + 0im 0.2 + 0.1im 0.0;
                        0.2 - 0.1im 3.5 + 0im 0.3 - 0.2im;
                        0.0 0.3 + 0.2im 4.0 + 0im])
    result_complex = feast(A_herm, (2.0, 5.0), M0=n, fpm=copy(fpm), parallel=:serial)
    @test result_complex.info == 0
    @test result_complex.M == n
    hermitian_eigs = sort(eigvals(Matrix(A_herm)))
    @test isapprox(sort(result_complex.lambda), hermitian_eigs; atol=1e-9)

    # Complex non-Hermitian input should throw
    A_nonherm = [1.0 + 0im 2.0 + 1.0im; 3.0 - 1.0im 4.0 + 0im]
    B_complex = Matrix{ComplexF64}(I, 2, 2)
    @test_throws ArgumentError feast(A_nonherm, B_complex, (0.0, 5.0), M0=2, fpm=copy(fpm), parallel=:serial)

    # Sparse complex Hermitian standard problem
    @info "Dispatch: sparse Hermitian standard"
    v = ComplexF64[0.1 + 0.2im, -0.05 + 0.1im]
    diag_vals = ComplexF64[2.0, 3.0, 4.0]
    A_sparse = spdiagm(-1 => conj.(v), 0 => diag_vals, 1 => v)
    result_sparse = feast(A_sparse, (1.5, 4.5), M0=size(A_sparse, 1), fpm=copy(fpm), parallel=:serial)
    sparse_eigs = sort(real.(eigvals(Matrix(A_sparse))))
    @test result_sparse.info == 0
    @test result_sparse.M == size(A_sparse, 1)
    @test isapprox(sort(result_sparse.lambda), sparse_eigs; atol=1e-9)
end

@testset "Mass matrices given as a multiple of I" begin
    A = Matrix(SymTridiagonal(fill(2.0, 40), fill(-1.0, 39)))
    low = filter(<(0.2), eigvals(A))
    for storage in (Matrix, sparse)
        for M in (storage(A), storage(complex(A)))
            @test feast(M, I, (0, 0.2); M0=10).lambda ≈ low
            @test feast(M, 2I, (0, 0.1); M0=10).lambda ≈ low ./ 2
            @test sort(real.(feast_general(M, 2.0I, 0.05, 0.05; M0=10).lambda)) ≈ low ./ 2
        end
        @test feast(storage(A), I, feast_circle(0.1, 0.1; n=16); M0=10).M == length(low)
    end
end

@testset "Operators and polynomials take mixed number types" begin
    A = Matrix(SymTridiagonal(fill(2.0, 40), fill(-1.0, 39)))
    low = filter(<(0.2), eigvals(A))
    op = LinearOperator{Float64}((y, x) -> mul!(y, A, x), (40, 40); issymmetric=true)
    identity_op = LinearOperator{Float64}((y, x) -> copyto!(y, x), (40, 40); issymmetric=true)
    @test feast(op, (0, 1//5); M0=10).lambda ≈ low
    @test feast(op, identity_op, (0, 0.2); M0=10).lambda ≈ low

    K, C, M = [2.0 0; 0 5], [0.1 0; 0 0.1], [1.0 0; 0 1]
    expected = feast_polynomial(complex.([K, C, M]), 0.0 + 1.5im, 1.0; M0=2)
    @test expected.converged && expected.M == 2
    for (coeffs, center, radius) in (([K, C, M], 1.5im, 1),
                                     ([sparse(K), complex(C), M], 1.5im, 1.0),
                                     ([[2 0; 0 5], C, [1 0; 0 1]], 3im // 2, 1.0f0))
        result = feast_polynomial(coeffs, center, radius; M0=2)
        @test result.converged && result.lambda ≈ expected.lambda
    end
    @test_throws ArgumentError feast_polynomial(Matrix{Float64}[], 0.0, 1.0)
    @test_throws ArgumentError feast_polynomial(Matrix{ComplexF64}[], 0.0im, 1.0)
    @test_throws ArgumentError feast_polynomial([ones(1, 1)], 0im, 1)
    @test_throws ArgumentError feast_polynomial([zeros(0, 0), zeros(0, 0)], 0im, 1)
    for T in (Int, Complex{Int})
        coeffs = [fill(T(k), 1, 1) for k in (-1, 0, 1)]
        r = feast_polynomial(coeffs, 0im, 2)
        @test r.converged && sort(real.(r.values)) ≈ [-1, 1]
        @test eltype(r.values) == ComplexF64
    end
end
