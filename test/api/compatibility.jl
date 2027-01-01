using Test, FeastKit, LinearAlgebra, SparseArrays

compatibility_fpm() = (f = zeros(Int, 64); feastinit!(f); f)

@testset "Parallel RCI and banded compatibility" begin
    @testset "Parallel RCI preserves caller seed" begin
        f = compatibility_fpm(); feastdefault!(f)
        s = ParallelFeastState{Float64}(f[2], 3)
        w = Matrix{Float64}(I, 3, 3)
        pfeast_srci!(s, 3, w, zeros(ComplexF64,3,3), zeros(3,3),
                    zeros(3,3), f, 0.5, 3.5, 3, zeros(3), zeros(3,3), zeros(3))
        @test w == Matrix{Float64}(I,3,3)
        A = Matrix(Diagonal([1.,2.,3.]))
        pfeast_compute_all_contour_points!(s, A, Matrix{Float64}(I,3,3), w, 3)
        @test all(c -> norm(c[1]) > 0, s.moment_contributions)
    end
    @testset "Parallel wrapper parameters $kind" for kind in (:default, :vector, :wrapper)
        A = Matrix(Diagonal([1.,2.,3.]))
        f = feastinit(); feastdefault!(f.fpm)
        kwargs = kind == :default ? (;) : (fpm=kind == :vector ? f.fpm : f,)
        r = feast_parallel(A, Matrix{Float64}(I,3,3), (0.5,3.5); M0=3, kwargs...)
        @test r.info == 0
        @test r.M == 3
        @test r.lambda ≈ [1.,2.,3.] atol=1e-8
    end
    @testset "Banded custom contour budget" begin
        cf = compatibility_fpm(); cf[8]=256; cf[16]=1
        c = feast_gcontour(1.5+0im,0.75,cf)
        f = compatibility_fpm(); f[8]=8; f[4]=1; f[16]=1
        A = full_to_general_banded(Matrix(Diagonal(ComplexF64[1,2,3])),0)
        r = feast_gbevx!(A,0,1.5+0im,0.75,3,f,c.Zne,c.Wne)
        @test r.info == 0
        @test r.M == 2
        @test sort(real.(r.lambda)) ≈ [1.,2.] atol=1e-8
    end
end

@testset "Parameter wrappers and contour budgets" begin
    @testset "Parallel saturation agrees with serial" begin
        for storage in (Matrix, sparse), m in (1, 3)
            A = storage(Matrix{Float64}(I,3,3))
            solver = storage === Matrix ? FeastKit.pfeast_sygv! : FeastKit.pfeast_scsrgv!
            r = solver(A, copy(A), 0.5, 1.5, m, compatibility_fpm())
            reference = feast(A, (0.5,1.5); M0=m)
            @test r.info == reference.info
            @test r.M == m
            @test r.lambda ≈ ones(m)
        end
    end

    @testset "Matrix-free accepts parameter wrappers" begin
        for T in (Float64, ComplexF64)
            A = Matrix(Diagonal(T[1,2,3])); B = Matrix{T}(I,3,3)
            ao = LinearOperator{T}((y,x)->mul!(y,A,x),(3,3); issymmetric=true)
            bo = LinearOperator{T}((y,x)->copyto!(y,x),(3,3); issymmetric=true)
            solve = (Y,z,X)->copyto!(Y,(z*B-A)\X)
            params = feastinit()
            results = map((params,params.fpm)) do f
                T === Float64 ? feast(ao,bo,(0.5,2.5); M0=3,solver=solve,fpm=f) :
                    feast_general(ao,bo,1.5+0im,0.75; M0=3,solver=solve,fpm=f)
            end
            @test all(r -> r.info == 0 && r.M == 2, results)
            @test results[1].lambda ≈ results[2].lambda
        end
    end

    @testset "Dense general job budget follows the actual contour" begin
        A = Matrix(Diagonal(ComplexF64[1,2,3]))
        for custom in (false,true)
            f = compatibility_fpm(); f[2]=1; f[8]=32; f[4]=1; f[16]=1
            if custom
                # More nodes than either of the normal-contour settings.
                cf = compatibility_fpm(); cf[8]=128; cf[16]=1
                c = feast_gcontour(1.5+0im,0.75,cf)
                FeastKit.feast_set_custom_contour!(f,c)
                f[2]=1
            end
            try
                r=feast_general(A,1.5+0im,0.75; M0=3,fpm=f)
                @test r.info == 0
                @test r.M == 2
                @test sort(real.(r.lambda)) ≈ [1.,2.] atol=1e-8
            finally
                custom && FeastKit.feast_clear_custom_contour!(f)
            end
        end
    end
end

@testset "Storage precision and API compatibility" begin
    @testset "Single precision sparse solves" begin
        for CT in (Float32, ComplexF32), generalized in (false, true), cache in (0, 1)
            A = spdiagm(0 => CT[1, 2, 3])
            B = spdiagm(0 => ones(CT, 3))
            f = compatibility_fpm(); f[10] = cache
            r = generalized ? feast(A, B, (0.5f0, 2.5f0); M0=3, fpm=f) :
                              feast(A, (0.5f0, 2.5f0); M0=3, fpm=f)
            @test r.info == 0
            @test r.M == 2
            @test eltype(r.lambda) == Float32
            @test eltype(r.q) == CT
            @test r.lambda ≈ Float32[1, 2] atol=1f-4
            # Float32 convergence has a sqrt(eps) floor. The solver scales
            # residuals by max(|λ|, σ), where σ ≤ ‖A‖₂ is estimated from
            # random probes, so the accepted ‖Ax - λx‖ varies with the
            # probes. The normwise backward error below is bounded by the
            # solver residual for any such σ, so it holds on every run.
            tol = FeastKit.feast_tolerance(f, Float32)
            @test all(<=(tol), r.res)
            normA = opnorm(Matrix(A)); normB = opnorm(Matrix(B))
            backward_error = maximum(
                norm(A*r.q[:,j] - r.lambda[j]*(B*r.q[:,j])) /
                ((normA + abs(r.lambda[j])*normB) * norm(r.q[:,j])) for j in 1:r.M)
            @test backward_error <= 1.01f0 * tol
        end
        for solver in (FeastKit.feast_gcsrgv!, FeastKit._feast_sparse_complex_symmetric)
            A = spdiagm(0 => ComplexF32[1,2,3]); B = spdiagm(0 => ones(ComplexF32,3))
            f=compatibility_fpm(); f[3]=5
            r=solver(A,B,ComplexF32(1.5),0.75f0,3,f)
            @test r.info == 0
            @test r.M == 2
            @test sort(real.(r.lambda)) ≈ Float32[1,2] atol=1f-4
        end
    end

    @testset "Empty intervals do not expose the projection rank" begin
        for CT in (Float64, ComplexF64), storage in (Matrix, sparse)
            A = storage(Diagonal(CT[1, 2, 3]))
            r = feast(A, (1.25, 1.75); M0=3)
            @test r.M == 0
            @test isempty(r.lambda)
            @test isempty(r.res)
            @test size(r.q, 2) == 0
        end
        r = feast_general(Matrix(Diagonal(ComplexF64[1,2,3])), 5.0+0im, 0.5; M0=3)
        @test r.M == 0
        @test isempty(r.lambda)
    end

    @testset "Expert RCI preserves explicit state" begin
        for kind in (:real, :hermitian, :general)
            n = 3; m = 3; f = compatibility_fpm()
            general = kind == :general; complex_q = kind != :real
            c = general ? feast_gcontour(1.5+0im, 0.75, f) : feast_contour(0.5, 2.5, f)
            fn = kind == :real ? FeastKit.feast_srcix! :
                 kind == :hermitian ? FeastKit.feast_hrcix! : FeastKit.feast_grcix!
            state = kind == :real ? FeastKit.FeastSRCIState{Float64}() :
                    kind == :hermitian ? FeastKit.FeastHRCIState{Float64}() : FeastKit.FeastGRCIState{Float64}()
            w = zeros(n,m); wc = zeros(ComplexF64,n,m)
            aq = complex_q ? zeros(ComplexF64,m,m) : zeros(m,m); sq = copy(aq)
            q = complex_q ? zeros(ComplexF64,n,m) : zeros(n,m)
            lam = general ? zeros(ComplexF64,m) : zeros(m); res = zeros(m)
            job=Ref(-1); z=Ref(0.0+0im); ep=Ref(0.0); lp=Ref(0); mode=Ref(0); info=Ref(0)
            A = Diagonal([1.,2.,3.])
            for step in 1:1000
                fn(job,n,z,w,wc,aq,sq,f,ep,lp,general ? 1.5+0im : 0.5,
                   general ? 0.75 : 2.5,m,lam,q,mode,res,info,c.Zne,c.Wne; state=state)
                job[] == 0 && break
                if job[] == 11
                    wc .= (z[]*I-A) \ (complex_q ? wc : w)
                elseif job[] in (30,40)
                    dest = complex_q ? wc : w
                    dest[:,1:mode[]] .= job[] == 30 ? A*q[:,1:mode[]] : q[:,1:mode[]]
                end
            end
            @test job[] == 0
            @test info[] == 0
            @test mode[] == 2
            @test sort(real.(lam[1:mode[]])) ≈ [1.,2.] atol=1e-8
            @test f[29] == 0
        end
    end

    @testset "Polynomial probe saturation is not certified" begin
        for m in (1,3)
            n=3; f=compatibility_fpm(); f[5]=1
            c=feast_gcontour(2.0+0im,2.0,f)
            w=Matrix{ComplexF64}(I,n,m); wc=copy(w)
            aq=zeros(ComplexF64,m,m); bq=copy(aq); q=copy(w)
            lam=zeros(ComplexF64,m); res=zeros(m)
            job=Ref(-1); z=Ref(0.0+0im); ep=Ref(0.0); lp=Ref(0); mode=Ref(0); info=Ref(0)
            state=FeastKit.FeastPolyRCIState{Float64}(); A=Diagonal(ComplexF64[1,2,3])
            for step in 1:1000
                FeastKit.feast_grcipevx!(job,1,n,z,w,wc,aq,bq,f,ep,lp,2.0+0im,2.0,m,
                    lam,q,mode,res,info,c.Zne,c.Wne; state=state)
                job[] == 0 && break
                if job[] == 11
                    wc .= (z[]*I-A) \ w
                elseif job[] == 30
                    for j in 1:mode[]
                        wc[:,j] .= (lam[j]*I-A)*q[:,j]
                    end
                end
            end
            @test info[] == (m == 1 ? Int(FeastKit.Feast_ERROR_M0) : 0)
            @test mode[] == m
            @test maximum(res) < 1e-8
        end
    end

    @testset "Structured count estimator inputs" begin
        A = Diagonal([1.,2.,3.]); f=compatibility_fpm(); f[2]=32
        reference=feast_estimate_count(Matrix(A),(0.5,2.5); fpm=f)
        for wrapped in (A, Symmetric(Matrix(A)), Hermitian(sparse(A)), view(Matrix(A),:,:))
            @test feast_estimate_count(wrapped,(0.5,2.5); fpm=f) ≈ reference atol=1e-10
        end
        @test feast_estimate_count(Diagonal([1,2,3]),(0,4); fpm=f) ≈ 3 atol=1e-6
        @test feast_estimate_count(A,(0.5,2.5); B=Diagonal(ones(3)),fpm=f) ≈ reference atol=1e-10
        @test feast_estimate_count(sparse(A),(0.5,2.5); B=Diagonal(ones(Float32,3)),fpm=f) ≈ reference atol=1e-10
    end

    @testset "Count estimates respect contour coverage and probe precision" begin
        diagonal = [fill(0.4779216, 10); fill(1.1351609, 90)]
        zolotarev = feastinit().fpm
        zolotarev[2] = 4
        zolotarev[16] = 2
        # Every Rademacher probe gives the same trace for a diagonal filter.
        # Count roots with a decaying projector even if the solve uses a
        # Zolotarev rule whose response stays nonzero at infinity.
        before = copy(zolotarev)
        for p in (1, 4)
            @test feast_estimate_count(Diagonal(diagonal), (-1.0, 1.0); nprobe=p, fpm=zolotarev) ≈ 10 atol=0.01
        end
        @test zolotarev == before
        distant = spdiagm([0.0; fill(1.0e4, 999)])
        for nodes in (4, 5, 8)
            params = copy(zolotarev)
            params[2] = nodes
            @test feast_estimate_count(distant, (-1.0, 1.0); fpm=params) ≈ 1 atol=1e-8
            @test params[2] == nodes && params[16] == 2
        end
        for T in (Float32, Float64)
            r = feast(T.(distant), (-one(T), one(T)); fpm=copy(zolotarev),
                      subspace_size=:auto, maxiter=40)
            @test r.converged && r.M == 1 && abs(only(r.values)) < sqrt(eps(T))
        end
        A = Diagonal([0.0, 2.0, 4.0])
        half = feast_contour(-1.0, 1.0, feastinit().fpm)
        full = FeastKit._feast_complete_hermitian_contour(half)
        for contour in (half, full, feast_circle(0.0, 1.0))
            params = copy(zolotarev)  # supplied weights carry no built-in constant
            estimate = FeastKit.with_custom_contour(params, contour) do
                feast_estimate_count(A, (-1.0, 1.0); fpm=params)
            end
            @test estimate ≈ 1 atol=1e-3
        end
        D = Diagonal(ones(Float16, 1024))
        @test feast_estimate_count(D, (Float16(0), Float16(2)); nprobe=8) ≈ 1024 rtol=1e-2
        @test feast_estimate_count(D, ComplexF16(1), Float16(1); nprobe=8) ≈ 1024 rtol=1e-2
    end
end
