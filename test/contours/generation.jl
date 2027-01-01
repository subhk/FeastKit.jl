include(joinpath(@__DIR__, "..", "support", "setup.jl"))

@testset "Contour generation" begin
    fpm = zeros(Int, 64)
    feastinit!(fpm)
    feastdefault!(fpm)  # Apply defaults before using contour functions

    # Test elliptical contour for real interval (symmetric/Hermitian)
    # Uses fpm[2] for half-contour (default: 8 points)
    Emin, Emax = 0.0, 10.0
    contour = feast_contour(Emin, Emax, fpm)
    @test length(contour.Zne) == fpm[2]
    @test length(contour.Wne) == fpm[2]

    # Test elliptical contour for complex region (non-Hermitian/general)
    # Uses fpm[8] for full-contour (default: 16 points) - matches Fortran FEAST
    Emid = 5.0 + 2.0im
    r = 3.0
    contour_g = feast_gcontour(Emid, r, fpm)
    @test length(contour_g.Zne) == fpm[8]  # Full contour uses fpm[8]
    @test length(contour_g.Wne) == fpm[8]
end

@testset "Mixed-precision rational filters keep the documented argument order" begin
    c = feast_circle(0.0, 1.0; n=4)
    for λ in (ComplexF32[0, 2], ComplexF32[0, 0.2, 2, 3])
        expected = feast_grationalx(c.Zne, c.Wne, ComplexF64.(λ))
        @test feast_grationalx(c.Zne, c.Wne, λ) ≈ expected
        @test feast_grationalx(c.Zne, ComplexF32.(c.Wne), λ) ≈ expected rtol=1e-6
        @test first(expected) ≈ 1
    end
    @test_throws ArgumentError feast_grationalx(c.Zne, c.Wne[1:3], ComplexF32[0, 1, 2])
end

@testset "Fourier weights for low-precision contour samples" begin
    for (T, n, limit) in ((Float16, 128, 0.03), (Float32, 2048, 0.0005))
        c = feast_circle(zero(T), one(T); n)
        w = feast_customcontour(c.Zne, feastinit().fpm).Wne
        @test eltype(w) == Complex{T}
        @test all(isfinite, w)
        @test maximum(abs.((w .- c.Wne) ./ c.Wne)) < limit
    end
end
