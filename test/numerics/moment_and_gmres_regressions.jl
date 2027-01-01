@testset "Exterior polynomial Ritz pairs do not establish an empty contour" begin
    center = 0.0 + 0.0im
    radius = 1.0
    fpm = feastinit().fpm
    fpm[8] = 4
    b = 1.02 * first(feast_gcontour(center, radius, fpm).Zne)
    # The nearby exterior root dominates the quadrature even though zero is
    # inside. The settled exterior Ritz pairs do not reveal that missed root.
    coeffs = [Matrix(Diagonal(ComplexF64[0, 6])),
              Matrix(Diagonal(ComplexF64[-b, -5])),
              Matrix{ComplexF64}(I, 2, 2)]

    result = feast_grcipev!(coeffs, 2, center, radius, 2, copy(fpm))
    if result.converged
        @test result.lambda ≈ ComplexF64[0] atol=1e-10
    else
        @test result.info == Int(FeastKit.Feast_ERROR_NO_CONVERGENCE)
    end

    empty_result = feast_grcipev!(coeffs, 2, 100.0 + 0.0im, radius, 2, feastinit().fpm)
    @test empty_result.converged
    @test isempty(empty_result.lambda)
end

@testset "Rescaling a polynomial equation preserves the enclosed root" begin
    # P(z) = (z - 3) diag(s(z - 0.25), z - 1.5, z - 1.5). The first
    # inverse row shrinks like 1/s, while the other rows only have leakage.
    for s in (1.0, 1e4), nodes in (16, 32)
        coeffs = [diagm([0.75s, 4.5, 4.5]), diagm([-3.25s, -4.5, -4.5]),
                  diagm([s, 1, 1])]
        f = feastinit().fpm
        f[8] = nodes
        for r in (feast_srcipev!(coeffs, 2, 0.0im, 1.0, 2, copy(f)),
                  feast_grcipev!(complex.(coeffs), 2, 0.0im, 1.0, 2, copy(f)))
            @test r.converged && r.M == 1 && only(r.values) ≈ 0.25
            @test length(r.res) == 1 && only(r.res) < 1e-12
        end
    end
end

@testset "Moment residuals resolve small equations" begin
    # diag(s*(z-0.2)*(z-1.1), (z-1.2)*(z-2)). An unscaled global
    # residual accepts the first contour estimate, about 0.22 in Float32.
    for (T, s) in ((Float32, 1f-8), (Float64, 1e-18))
        coeffs = [diagm(T[0.22s, 2.4]), diagm(T[-1.3s, -3.2]), diagm(T[s, 1])]
        for r in (feast_srcipev!(coeffs, 2, zero(Complex{T}), one(T), 2, feastinit().fpm),
                  feast_grcipev!(complex.(coeffs), 2, zero(Complex{T}), one(T), 2, feastinit().fpm))
            @test r.converged && r.M == 1
            @test only(r.values) ≈ T(0.2) atol=sqrt(eps(T))
        end
    end
end

@testset "Companion solves preserve roots of small equations" begin
    for (T, s) in ((Float32, 1f-8), (Float64, 1e-18))
        # diag(s*(z-1)*(z-2), (z-3)*(z-4)). Dropping the quadratic term
        # of the first equation would give the spurious root 2/3.
        coeffs = [diagm(Complex{T}[2s, 12]), diagm(Complex{T}[-3s, -7]),
                  diagm(Complex{T}[s, 1])]
        original = deepcopy(coeffs)
        sparse_coeffs = sparse.(coeffs)
        center, radius = Complex{T}(0), T(2.1)
        for r in (feast_polynomial(coeffs, center, radius),
                  feast_gcsrpev!(sparse_coeffs, 2, center, radius, 2, feastinit().fpm))
            @test r.converged && r.M == 2
            @test sort(real.(r.values)) ≈ T[1, 2]
            @test r.epsout == maximum(r.res)
            @test all(λ -> abs((λ - 1) * (λ - 2)) < 50eps(T), r.values)
        end
        @test coeffs == original && sparse_coeffs == original
        # A small reported companion residual cannot certify a root of P.
        wrong = FeastGeneralResult{T}(Complex{T}[2/3], reshape(Complex{T}[1, 0], 2, 1),
                                      1, T[0], Int(Feast_SUCCESS), zero(T), 1)
        balanced = FeastKit._feast_equilibrate_polynomial(coeffs)
        checked = FeastKit._feast_check_companion!(wrong, balanced, feastinit().fpm)
        @test checked.info == Int(Feast_ERROR_NO_CONVERGENCE)
        @test checked.epsout > T(0.01)
    end
end

@testset "GMRES warm starts preserve uniform pencil scaling" begin
    n = 8
    interval = (0.5, 2.5)
    expected = [1.0, 2.0]
    # These powers keep the pencil finite while its squared norm would
    # underflow or overflow, causing the old warm start to be skipped.
    for scale in (1e-170, 1e155)
        A = Matrix(Diagonal(scale .* collect(1.0:n)))
        B = scale * Matrix{Float64}(I, n, n)
        multiply_A! = (y, x) -> mul!(y, A, x)
        multiply_B! = (y, x) -> mul!(y, B, x)
        A_op = LinearOperator{Float64}(multiply_A!, (n, n); issymmetric=true)
        B_op = LinearOperator{Float64}(multiply_B!, (n, n); issymmetric=true)

        for result in (feast(A, B, interval; M0=4, solver=:gmres),
                       feast(sparse(A), sparse(B), interval; M0=4, solver=:gmres),
                       feast(A_op, B_op, interval; M0=4),
                       feast_matvec(multiply_A!, multiply_B!, n, interval; M0=4))
            @test result.converged
            @test result.lambda ≈ expected atol=1e-10
        end
    end
end

@testset "Polynomial moments with partially cancelling residues" begin
    # (λ-.7)(λ-1.3) has zero total residue, while the λ-1.2 block survives.
    coeffs = [Matrix(Diagonal(v)) for v in
              ([0.91, -1.2, -20., -21.], [-2., 1., 1., 1.], [1., 0., 0., 0.])]
    f = feastinit().fpm
    f[8] = 64
    f[16] = 1
    result = feast_srcipev!(coeffs, 2, 1.0 + 0im, 0.6, 4, copy(f))
    @test result.converged
    @test sort(real.(result.values)) ≈ [0.7, 1.2, 1.3]
    @test maximum(result.res) < 1e-12

    # The surviving 1.2 root dominates the projected moments when the
    # first equation is scaled up. The other two roots are unchanged.
    scaled = [Diagonal([1e8, 1., 1., 1.]) * C for C in coeffs]
    for r in (feast_srcipev!(scaled, 2, 1.0 + 0im, 0.6, 4, copy(f)),
              feast_grcipev!(complex.(scaled), 2, 1.0 + 0im, 0.6, 4, copy(f)))
        @test r.converged && r.M == 3
        @test sort(real.(r.values)) ≈ [0.7, 1.2, 1.3]
        @test maximum(r.res) < 1e-12
    end

    # An orthogonal change of variables spreads the suppressed inverse
    # column across every row. Test both directions of equation scaling.
    Q = [1 1 1 1; 1 -1 1 -1; 1 1 -1 -1; 1 -1 -1 1] ./ 2
    for s in (1e-10, 1e10)
        mixed = [Diagonal([s, 1., 1., 1.]) * C * Q for C in coeffs]
        r = feast_srcipev!(mixed, 2, 1.0 + 0im, 0.6, 4, copy(f))
        @test r.converged && r.M == 3
        @test sort(real.(r.values)) ≈ [0.7, 1.2, 1.3]
    end

    # The custom nodes control both the moment sweep and the companion retry.
    c = feast_circle(1., 0.6)
    result = feast_srcipevx!(coeffs, 2, 10.0 + 0im, 0.8, 4, copy(f), c.Zne, c.Wne)
    @test result.converged
    @test sort(real.(result.values)) ≈ [0.7, 1.2, 1.3]

    f[8] = 8
    saturated = feast_srcipev!(coeffs, 2, 1.0 + 0im, 0.6, 3, copy(f))
    @test saturated.info in (Int(FeastKit.Feast_ERROR_M0), Int(FeastKit.Feast_ERROR_NO_CONVERGENCE))

    # With fewer nodes, exterior leakage fills S0's null space. Its reduced
    # pencil has a spurious exterior Ritz value for the two enclosed poles.
    coeffs = [Matrix(Diagonal(v)) for v in
              ([0.71*1.32, -1.2, -2., -3., -4.], [-2.03, 1., 1., 1., 1.], [1., 0., 0., 0., 0.])]
    f[8] = 16
    for width in (4, 5)
        result = feast_srcipev!(coeffs, 2, 1.0 + 0im, 0.6, width, copy(f))
        @test result.converged
        @test sort(real.(result.values)) ≈ [0.71, 1.2, 1.32]
    end
end

@testset "Polynomial RCI uses the supplied boundary and detects lost roots" begin
    function raw_solve(coeffs, contour, center, radius)
        n = size(first(coeffs), 1)
        w = zeros(ComplexF64, n, n)
        wc, q, aq, bq = (similar(w) for _ in 1:4)
        lambda, res = zeros(ComplexF64, n), zeros(n)
        job, z, err, loop, mode, info = Ref(-1), Ref(0.0im), Ref(0.0), Ref(0), Ref(0), Ref(0)
        state = FeastPolyRCIState{Float64}()
        params = feastinit().fpm
        polynomial(λ) = evalpoly(λ, Tuple(coeffs))
        for _ in 1:4000
            feast_grcipevx!(job, length(coeffs)-1, n, z, w, wc, aq, bq, params, err,
                            loop, center, radius, n, lambda, q, mode, res, info,
                            contour.Zne, contour.Wne; state)
            job[] == Int(FeastKit.Feast_RCI_DONE) && return info[], lambda[1:mode[]]
            if job[] == Int(FeastKit.Feast_RCI_SOLVE)
                wc .= polynomial(z[]) \ w
            elseif job[] == Int(FeastKit.Feast_RCI_MULT_A)
                for j in 1:mode[]
                    mul!(view(wc, :, j), polynomial(lambda[j]), view(q, :, j))
                end
            end
        end
        error("Polynomial RCI did not finish")
    end
    rectangle = feast_rectangle(1., 2., -0.2, 0.2)
    poly = [Diagonal(ComplexF64[-1.5, -1.5-0.4im, -6]), Diagonal(ones(ComplexF64, 3))]
    status, values = raw_solve(poly, rectangle, 1.5 + 0im, 0.6)
    @test status == 0
    @test values ≈ [1.5]
    poly = Diagonal.(([0.91, -1.2, -20., -21.], [-2., 1., 1., 1.], [1., 0., 0., 0.]))
    status, _ = raw_solve(poly, feast_circle(1.0, 0.6), 1.0 + 0im, 0.6)
    @test status == Int(FeastKit.Feast_ERROR_NO_CONVERGENCE)
    scaled = [Diagonal([1e8, 1., 1., 1.]) * C for C in poly]
    status, _ = raw_solve(scaled, feast_circle(1.0, 0.6; n=64), 1.0 + 0im, 0.6)
    @test status == Int(FeastKit.Feast_ERROR_NO_CONVERGENCE)
end

@testset "Companion balance across the exponent range" begin
    for (T, large) in ((Float32, 1f25), (Float64, 1e180))
        for root in (large, inv(large))
            coeffs = [fill(Complex{T}(v), 1, 1) for v in (-root, zero(T), inv(root))]
            center, radius = complex(root), root / T(10)
            operators = [LinearOperator{Complex{T}}((y, x) -> mul!(y, c, x), (1, 1)) for c in coeffs]
            for r in (feast_polynomial(coeffs, center, radius; M0=1),
                      feast_gcsrpev!(sparse.(coeffs), 2, center, radius, 1, feastinit().fpm),
                      feast_polynomial(operators, center, radius; M0=2))
                @test r.converged
                @test only(r.values) / root ≈ 1 rtol=50eps(T)
            end
        end
    end
end
