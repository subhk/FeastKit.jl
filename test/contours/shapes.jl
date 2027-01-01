using Test, FeastKit, LinearAlgebra

@testset "Analytic membership between quadrature nodes" begin
    circle = feast_circle(0.0, 1.0)
    inside = 1.0 - 1e-7
    A = Matrix(Diagonal(ComplexF64[0, inside, 2]))
    result = feast(A, circle; M0=3)
    @test result.converged && result.values ≈ [0, inside]

    center, angle = 2.0 + 0.5im, 0.37
    shape = feast_ellipse(center, 2.0, 0.5; rotation=angle, n=12)
    for axis in (2.0, 0.5im)
        point = center + inside * axis * cis(angle)
        @test FeastKit._feast_inside_custom_contour(point, shape)
        @test !FeastKit._feast_inside_custom_contour(center + (1.0 + 1e-7) * axis * cis(angle), shape)
    end

    fpm = feastinit().fpm
    FeastKit.with_custom_contour(fpm, circle) do
        converted = FeastKit.feast_get_custom_contour(Float32, fpm)
        @test FeastKit._feast_inside_custom_contour(complex(prevfloat(1.0f0)), converted)
        FeastKit._feast_with_scaled_contour(fpm, Float64, 4.0) do scaled
            contour = FeastKit.feast_get_custom_contour(Float64, scaled)
            @test FeastKit._feast_inside_custom_contour(complex(inside / 4), contour)
            @test !FeastKit._feast_inside_custom_contour(complex((1.0 + 1e-7) / 4), contour)
        end
        coeffs = [-A, Matrix{ComplexF64}(I, 3, 3)]
        poly = feast_grcipev!(coeffs, 1, 0.0 + 0im, 1.0, 3, fpm)
        @test poly.converged && sort(real.(poly.values)) ≈ [0, inside]
    end
end

@testset "Temporary contours preserve other registrations" begin
    fpm = feastinit().fpm
    outer = feast_circle(2.0, 0.5; n=16)
    inner = feast_circle(4.0, 0.5; n=16)
    A = Diagonal(ComplexF64[0, 2, 4])
    nregistered = length(FeastKit.FEAST_CUSTOM_CONTOURS)
    FeastKit.with_custom_contour(fpm, outer) do
        params = copy(fpm)
        original = fpm[29]
        FeastKit.with_custom_contour(params, inner) do
            for (p, value) in ((fpm, 2), (params, 4))
                result = feast_general(A, 0.0 + 0im, 0.5; fpm=copy(p))
                @test result.converged
                @test result.values ≈ [value]
            end
        end
        @test params[29] == original
        invalid = FeastKit.FeastContour{Float64}(ComplexF64[], ComplexF64[])
        @test_throws ArgumentError FeastKit.with_custom_contour(() -> nothing, params, invalid)
        @test params[29] == original
        @test FeastKit.feast_get_custom_contour(params).Zne == outer.Zne
    end
    @test length(FeastKit.FEAST_CUSTOM_CONTOURS) == nregistered
end

@testset "Float16 shape membership" begin
    A = Matrix(Diagonal(ComplexF16[0, 2, 3]))
    for c in (feast_circle(ComplexF16(0), Float16(1)),
              feast_ellipse(ComplexF16(0), Float16(1), Float16(0.5)))
        @test FeastKit._feast_inside_custom_contour(ComplexF16(0), c)
        @test !FeastKit._feast_inside_custom_contour(ComplexF16(1.01), c)
        r = feast(A, c; subspace_size=3)
        @test r.converged
        @test length(r.values) == 1
        @test only(r.values) ≈ 0 atol=eps(Float16)
    end
end

@testset "Standard contour shapes" begin
    for name in (:feast_circle, :feast_ellipse, :feast_rectangle)
        @test isdefined(FeastKit, name)
    end
    if all(name -> isdefined(FeastKit, name), (:feast_circle, :feast_ellipse, :feast_rectangle))
        contours = (feast_circle(0, 1; n=64),
                    feast_ellipse(0, 2, 1; n=64, rotation=0.2),
                    feast_rectangle(-1, 1, -1, 1; points_per_edge=32))
        for c in contours
            @test sum(c.Wne ./ c.Zne) ≈ 1 atol=1e-3
            @test sum(c.Wne ./ (c.Zne .- 5)) ≈ 0 atol=1e-3
            # The third value is inside the nominal radius but outside each shape.
            A = Matrix(Diagonal(ComplexF64[-0.3+0.2im, 0.4-0.1im, 2.5]))
            for B in (nothing, Matrix{ComplexF64}(I, 3, 3))
                fpm = feastinit().fpm
                fpm[16] = 1
                r = FeastKit.with_custom_contour(fpm, c) do
                    B === nothing ? feast_general(A, 0im, 3.0; M0=3, fpm=fpm, backend=:serial) :
                        feast_general(A, B, 0im, 3.0; M0=3, fpm=fpm, backend=:serial)
                end
                @test r.info == 0
                @test r.M == 2
                @test sort(r.lambda; by=real) ≈ [-0.3+0.2im, 0.4-0.1im] atol=1e-8
            end
        end
        @test length(contours[1].Zne) == 64
        @test length(contours[3].Zne) == 128
        @test eltype(feast_circle(0f0, 1f0).Zne) == ComplexF32
        @test eltype(feast_rectangle(-1f0, 1f0, -1f0, 1f0).Zne) == ComplexF32
        @test_throws ArgumentError feast_circle(0, -1)
        @test_throws ArgumentError feast_circle(Inf, 1)
        @test_throws ArgumentError feast_circle(0, 1; n=2)
        @test_throws ArgumentError feast_ellipse(0, 1, 0)
        @test_throws ArgumentError feast_ellipse(0, 1, 1; rotation=NaN)
        @test_throws ArgumentError feast_rectangle(1, -1, -1, 1)
        @test_throws ArgumentError feast_rectangle(-1, 1, 0, Inf)
        @test_throws ArgumentError feast_rectangle(-1, 1, -1, 1; points_per_edge=0)
        @testset "Published shape example" begin
            source = read(joinpath(@__DIR__, "..", "..", "docs", "src", "custom_contours.md"), String)
            block = match(r"(?ms)^```@example standard_shapes\r?\n(.*?)^```", source)
            @test block !== nothing
            sandbox = Module(gensym(:ShapeDocs))
            Base.include_string(sandbox, block.captures[1])
            @test all(r -> r.info == 0 && r.M == 2, getfield(sandbox, :results))
        end
    end
end

@testset "Elliptic regions with an unset rotation" begin
    fpm = feastinit().fpm
    inside(z) = feast_inside_gcontour(z, 0.0im, 1.0; fpm=fpm)
    @test inside(0.99im) && !inside(1.01im)
    fpm[18] = 50    # half as high as it is wide
    @test inside(0.9 + 0.0im) && !inside(0.9im)
    fpm[19] = 90
    @test !inside(0.9 + 0.0im) && inside(0.9im)
end
