# Feast dense matrix routines
# Translated from dzfeast_dense.f90 and dzfeast_pev_dense.f90

struct DenseShiftOperator{F,T<:Real}
    mulfun::F
    N::Int
end

Base.size(op::DenseShiftOperator) = (op.N, op.N)
Base.eltype(::DenseShiftOperator{F,T}) where {F,T} = Complex{T}

function LinearAlgebra.mul!(y::AbstractVector{Complex{T}},
                            op::DenseShiftOperator{F,T},
                            x::AbstractVector{Complex{T}}) where {F,T<:Real}
    op.mulfun(y, x)
    return y
end

# With an `adaptive` tolerance, which is stricter for random probes, a solution that meets
# the usual one is acceptable (see `_feast_inner_tol`).
function _feast_krylov_workspace(N::Int, ::Type{T}, restart::Int, adaptive::Bool=false) where T<:Real
    FEAST_KRYLOV_AVAILABLE[] || throw(ArgumentError("Iterative solves require Krylov.jl; run `using Krylov` first"))
    return (; gmres=_feast_gmres_workspace(N, Complex{T}; memory=max(restart, 2)),
              rhs_scale=Ref(one(T)), residual=zeros(Complex{T}, N),
              rhs_column=Vector{Complex{T}}(undef, N),
              refined_solution=Vector{Complex{T}}(undef, N),
              guess=Vector{Complex{T}}(undef, N),
              shifted_guess=Vector{Complex{T}}(undef, N),
              tmpA=Vector{Complex{T}}(undef, N), tmpB=Vector{Complex{T}}(undef, N),
              limit=adaptive ? T(10 * _FEAST_INNER_TOL) : zero(T))
end

# Compute (Kx)ᴴ b / ‖Kx‖² without squaring the scale of the pencil.
function _feast_warm_start_multiple(shifted_trial::AbstractVector, rhs::AbstractVector)
    shifted_norm = norm(shifted_trial)
    numerator = zero(eltype(shifted_trial))
    isfinite(shifted_norm) && shifted_norm > 0 || return numerator
    @inbounds for i in eachindex(shifted_trial, rhs)
        numerator += conj(shifted_trial[i] / shifted_norm) * rhs[i]
    end
    return numerator / shifted_norm
end

# Trial vectors X that only span the wanted eigenvectors together (`_FeastRitzBlock`) have
# to be combined for a warm start: return the C for which K X C is closest to `rhs`.
function _feast_joint_start(shifted_trial::AbstractMatrix, rhs::AbstractMatrix)
    C = qr(shifted_trial, ColumnNorm()) \ rhs
    return all(isfinite, C) ? C : zero(C)
end

"""
    solve_dense_shifted!(dest, rhs, apply_shift!, solver, tol, maxiter, restart)

Solve `(zB - A) * X = rhs` one right-hand side at a time with an iterative
Krylov method. `apply_shift!` is a closure over the current shift `z`; keeping
it concrete lets Julia specialize the matrix-vector product used by GMRES.
Each nonzero RHS and its operator are scaled together by the RHS norm. The
explicit residual check is relative to that norm (without a unit-size floor),
and zero RHS columns return zero without invoking Krylov. Sparse and banded
drivers share this helper without converting their operators to dense matrices.
If the explicit residual exceeds the requested accuracy, one additional GMRES
correction (at most `maxiter` iterations) is attempted before the breakdown check.
"""
function solve_dense_shifted!(dest::AbstractMatrix{Complex{T}},
                              rhs::AbstractMatrix{Complex{T}},
                              apply_shift!::F,
                              solver::Symbol, tol::T,
                              maxiter::Int, restart::Int;
                              workspace=nothing, trial=nothing,
                              coupled::Int=0) where {T<:Real,F}
    solver == :direct && error("Direct solve should be handled before calling solve_dense_shifted!")

    if !FEAST_KRYLOV_AVAILABLE[]
        error("Krylov.jl required for iterative dense FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension.")
    end

    N = size(rhs, 1)
    buffers = workspace === nothing ? _feast_krylov_workspace(N, T, restart) : workspace
    length(buffers.residual) == N || throw(DimensionMismatch("Krylov workspace size must match the shifted system"))
    rhs_scale = buffers.rhs_scale
    scaled_shift! = (y, x) -> begin
        apply_shift!(y, x)
        y ./= rhs_scale[]
        y
    end
    op = DenseShiftOperator{typeof(scaled_shift!), T}(scaled_shift!, N)

    residual = buffers.residual
    # Each driver owns this state for its whole solve, including all shifts
    # and refinement sweeps. No workspace is shared between concurrent solves.
    gmres_workspace = buffers.gmres
    rhs_column = buffers.rhs_column
    refined_solution = buffers.refined_solution
    guess, shifted_guess = buffers.guess, buffers.shifted_guess
    # The first `coupled` trial vectors are combined. `dest` may share memory with them.
    joint = Matrix{Complex{T}}(undef, N, trial === nothing ? 0 : coupled)
    if !isempty(joint)
        X = view(trial, :, 1:coupled)
        for j in 1:coupled
            apply_shift!(shifted_guess, copyto!(guess, view(X, :, j)))
            copyto!(view(joint, :, j), shifted_guess)
        end
        joint = X * _feast_joint_start(joint, view(rhs, :, 1:coupled))
    end
    @views for j in 1:size(rhs, 2)
        b = view(rhs, :, j)
        b_norm = norm(b)
        isfinite(b_norm) || return false
        if iszero(b_norm)
            fill!(view(dest, :, j), zero(Complex{T}))
            continue
        end
        # Warm start from the best multiple α x of the trial vector x the
        # right-hand side was formed from (b = B x). Once x is close to an
        # eigenvector with eigenvalue λ, K x ≈ (z - λ) b, so the initial
        # residual b - α K x is of the size of the eigen-residual A x - λ B x.
        # GMRES's relative tolerance then applies to a residual that shrinks
        # as the outer FEAST iteration converges, so a fixed inner tolerance
        # no longer puts a floor under the outer one. The least-squares α
        # never makes the initial residual larger than b (α = 0 is the cold
        # start).
        warm = false
        target_norm = b_norm
        if trial !== nothing
            copyto!(guess, j <= size(joint, 2) ? view(joint, :, j) : view(trial, :, j))
            apply_shift!(shifted_guess, guess)
            α = _feast_warm_start_multiple(shifted_guess, b)
            if isfinite(α) && !iszero(α)
                @. residual = b - α * shifted_guess
                r0_norm = norm(residual)
                if isfinite(r0_norm) && r0_norm < b_norm
                    guess .*= α
                    warm = true
                    target_norm = r0_norm
                end
            end
        end
        if warm && iszero(target_norm)
            # The trial vector is an exact eigenvector: its multiple solves the
            # system, and there is no correction to normalize.
            copyto!(view(dest, :, j), guess)
            continue
        end
        # Scale K and the target together: (K/||r||)x = r/||r|| has the same
        # solution, without the absolute stopping/breakdown thresholds on tiny
        # pencils.
        rhs_scale[] = target_norm
        if warm
            @. rhs_column = residual / target_norm
        else
            @. rhs_column = b / b_norm
        end
        solved = _feast_gmres!(gmres_workspace, op, rhs_column;
                                restart=true, rtol=tol, atol=zero(T), itmax=maxiter)
        x_sol = _feast_gmres_solution(gmres_workspace)
        if warm
            @. refined_solution = guess + x_sol
            x_sol = refined_solution
        end
        apply_shift!(residual, x_sol)
        @. residual = (residual - b) / b_norm
        res_norm = norm(residual)
        # Krylov's absolute Arnoldi-breakdown threshold can stop a nearly
        # invariant RHS above a tight requested tolerance. Correct the actual
        # residual once, scaling the correction system by its own RHS norm.
        # Keep the original solution because the reusable workspace is reset.
        if isfinite(res_norm) && res_norm > max(T(10)*tol, T(10)*eps(T))
            copyto!(refined_solution, x_sol)
            rhs_scale[] = b_norm * res_norm
            @. rhs_column = -residual / res_norm
            solved = _feast_gmres!(gmres_workspace, op, rhs_column;
                                    restart=true, rtol=tol, atol=zero(T), itmax=maxiter)
            refined_solution .+= _feast_gmres_solution(gmres_workspace)
            x_sol = refined_solution
            apply_shift!(residual, x_sol)
            @. residual = (residual - b) / b_norm
            res_norm = norm(residual)
        end
        # Krylov stops on its own recurrence residual; the explicitly
        # recomputed one is larger, and on a shifted system whose contour point
        # sits near an eigenvalue the gap is orders of magnitude, not ulps. This
        # check exists to catch breakdown, not to re-impose `tol`: below
        # sqrt(eps) an explicit residual cannot be verified reliably anyway, and
        # FEAST's outer loop tolerates inexact solves by construction.
        residual_limit = max(T(10) * tol, sqrt(eps(T)), buffers.limit)
        if !isfinite(res_norm) || res_norm > residual_limit
            @warn "GMRES failed to converge" residual=res_norm rhs_norm=b_norm limit=residual_limit
            return false
        elseif !solved
            # Restarted GMRES often stagnates just short of a tight rtol on a
            # contour point sitting near the spectrum. The explicitly recomputed
            # residual is the ground truth, and FEAST's outer refinement absorbs
            # an inexact inner solve -- that is what makes IFEAST work.
            @debug "GMRES stopped early but the explicit residual is acceptable" residual=res_norm limit=residual_limit
        end
        dest[:, j] .= x_sol
    end

    return true
end

function feast_sygv!(A::Matrix{T}, B::Matrix{T},
                     Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return _feast_symmetric_real(A, B, Emin, Emax, M0, fpm;
                                 solver=solver, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter,
                                 solver_restart=solver_restart, initial_subspace=initial_subspace)
end

@inline function _complex_to_real_result(result::FeastResult{T, Complex{T}}) where T<:Real
    M = result.M
    N = size(result.q, 1)
    q_real = Array{T}(undef, N, M)
    for j in 1:M
        _feast_real_column!(view(q_real, :, j), view(result.q, :, j))
    end
    lambda_real = Vector{T}(undef, M)
    res_real = Vector{T}(undef, M)
    @inbounds for i in 1:M
        lambda_real[i] = result.lambda[i]
        res_real[i] = result.res[i]
    end
    return FeastResult{T, T}(lambda_real, q_real, M, res_real,
                             result.info, result.epsout, result.loop)
end


function feast_heev!(A::Matrix{Complex{T}},
                     Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return _feast_hermitian_complex(A, nothing, Emin, Emax, M0, fpm;
                                          solver=solver, solver_tol=solver_tol,
                                          solver_maxiter=solver_maxiter,
                                          solver_restart=solver_restart, initial_subspace=initial_subspace)
end

# Cached factors own their shifted matrix. With caching disabled, each shift
# can overwrite the same matrix after the preceding solve has finished.
function _feast_dense_shifted_lu(A, B, z, scratch)
    shifted = scratch === nothing ? similar(A) : scratch
    if B === nothing
        _feast_dense_shifted_identity_minus!(shifted, z, A)
    else
        @. shifted = z * B - A
    end
    return lu!(shifted)
end

function feast_gegv!(A::Matrix{Complex{T}}, B::Union{Matrix{Complex{T}},Nothing},
                     Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    fpm = _feast_initial_parameters(fpm, initial_subspace)
    # Feast for dense complex general eigenvalue problem
    # Solves: A*q = lambda*B*q where A and B are general matrices
    
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    B === nothing || size(B) == (N, N) || throw(ArgumentError("B must be same size as A"))
    B_is_identity = B === nothing

    # Apply defaults FIRST before using any fpm values
    feastdefault!(fpm)

    # Check inputs
    check_feast_grci_input(N, M0, Emid, r, fpm)
    
    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver '$solver'. Use :direct, :gmres, or :iterative."))
    mixed_workspace = _feast_mixed_workspace(A, B, M0, fpm, solver_choice)
    use_direct = solver_choice == :direct
    use_iterative = !use_direct
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    krylov_workspace = solver_choice === :gmres ? _feast_krylov_workspace(N, T, solver_restart, solver_tol == 0) : nothing

    use_iterative && !FEAST_KRYLOV_AVAILABLE[] &&
        throw(ArgumentError("Krylov.jl is required for iterative dense FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))

    tmpAx = use_iterative ? zeros(Complex{T}, N) : nothing
    tmpBx = use_iterative ? zeros(Complex{T}, N) : nothing
    current_shift = Ref(zero(Complex{T}))

    # Initialize workspace
    workspace = FeastWorkspaceComplex{T}(N, M0)
    _feast_initial_subspace!(workspace.workc, initial_subspace)
    
    # Initialize variables for RCI
    ijob = Ref(-1)
    Ze = Ref(zero(Complex{T}))
    epsout = Ref(zero(T))
    loop = Ref(0)
    mode = Ref(0)
    info = Ref(0)
    
    # Results will be complex eigenvalues
    lambda_complex = Vector{Complex{T}}(undef, M0)
    q_complex = Matrix{Complex{T}}(undef, N, M0)
    
    # LU factorization workspace
    LU_factorization = Ref{LinearAlgebra.LU{Complex{T}, Matrix{Complex{T}}, Vector{Int}}}()
    rhs_buffer = B_is_identity || mixed_workspace !== nothing ? nothing : similar(workspace.workc)
    # Cache factorizations by contour point (fpm[50]) instead of hashing the
    # complex shift in a Dict. Sized lazily from fpm[51] once the kernel has
    # built the contour; the concrete element type keeps lookups inferrable.
    factor_cache = Vector{Union{Nothing, LinearAlgebra.LU{Complex{T}, Matrix{Complex{T}}, Vector{Int}}}}()
    store_factors = fpm[10] == 1
    factor_scratch = use_direct && !store_factors && mixed_workspace === nothing ? similar(A) : nothing

    # Shifted matrix-vector product for the iterative solver. Defined once here
    # (not rebuilt inside the SOLVE branch each iteration) so the closure and the
    # buffers it captures are created a single time.
    function shifted_mul!(y::Vector{Complex{T}}, x::Vector{Complex{T}})
        if B_is_identity
            @. tmpBx = current_shift[] * x
        else
            mul!(tmpBx, B, x)
            @. tmpBx = current_shift[] * tmpBx
        end
        mul!(tmpAx, A, x)
        @. y = tmpBx - tmpAx
        return y
    end

    # Persistent RCI state (must be reused across calls in the loop)
    grci_state = FeastGRCIState{T}()

    # Allow initialization first, then size the guard from the kernel's actual
    # contour, including custom nodes. fpm[2] controls the real half-contour
    # and is unrelated to this general solver's workload.
    max_rci_iterations = 1
    rci_iteration_count = 0

    @views while true
        rci_iteration_count += 1
        if rci_iteration_count > max_rci_iterations
            info[] = Int(Feast_ERROR_NO_CONVERGENCE)
            @warn "FEAST RCI loop exceeded maximum iterations ($max_rci_iterations). " *
                  "This may indicate a bug in the algorithm or numerical issues. " *
                  "Current ijob=$(ijob[]), loop=$(loop[])"
            break
        end

        # Call Feast RCI kernel for general problems
        feast_grci!(ijob, N, Ze, workspace.work, workspace.workc,
                   workspace.zAq, workspace.zSq, fpm, epsout, loop,
                   Emid, r, M0, lambda_complex, q_complex,
                   mode, workspace.res, info; state=grci_state)

        if rci_iteration_count == 1
            max_rci_iterations = _feast_rci_job_budget(length(grci_state.Zne), fpm[4])
        end

        if ijob[] == Int(Feast_RCI_FACTORIZE)
            if mixed_workspace !== nothing
                try
                    _feast_mixed_factorize!(mixed_workspace, Ze[], fpm[50], fpm[51])
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Mixed factorization failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                continue
            end
            # Factorize Ze*B - A
            z = Ze[]
            if use_direct
                try
                    if isempty(factor_cache)
                        resize!(factor_cache, store_factors ? fpm[51] : 1)
                        fill!(factor_cache, nothing)
                    end
                    e = store_factors ? fpm[50] : 1
                    cached = (1 <= e <= length(factor_cache)) ? factor_cache[e] : nothing
                    if cached === nothing
                        cached = _feast_dense_shifted_lu(A, B, z, factor_scratch)
                        if 1 <= e <= length(factor_cache)
                            factor_cache[e] = cached
                        end
                    end
                    LU_factorization[] = cached
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Dense FEAST step failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
            else
                current_shift[] = z
            end

        elseif ijob[] == Int(Feast_RCI_SOLVE)
            if mixed_workspace !== nothing
                try
                    _feast_mixed_solve!(workspace.workc, mixed_workspace, Ze[], grci_state.Q0, fpm[50], fpm[51])
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Mixed solve failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                continue
            end
            # Q0 and B*Q0 are constant for all contour nodes in this sweep.
            active = grci_state.active
            trial = view(grci_state.Q0, :, 1:active)
            rhs = B_is_identity ? trial : view(rhs_buffer, :, 1:active)
            workc_block = view(workspace.workc, :, 1:active)
            if !B_is_identity && fpm[50] == 1
                mul!(rhs, B, trial)
            end

            if use_direct
                try
                    # The kernel already copied Q0 to workc for a standard solve.
                    B_is_identity || copyto!(workc_block, rhs)
                    ldiv!(LU_factorization[], workc_block)
                    store_factors || (factor_cache[1] = nothing)
                catch e
                    _feast_is_interrupt(e) && rethrow()
                    @debug "Dense FEAST step failed" exception=e
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
            else
                success = solve_dense_shifted!(workc_block, rhs,
                                               shifted_mul!, solver_choice,
                                               _feast_inner_tol(solver_tol == 0, tol_value, _feast_new_probes(grci_state), N),
                                               solver_maxiter, solver_restart; workspace=krylov_workspace,
                                               trial=trial, coupled=length(grci_state.search.parts))
                if !success
                    # Fall back to direct solve if iterative solver failed
                    try
                        LU_factorization[] = _feast_dense_shifted_lu(A, B, current_shift[], nothing)
                        copyto!(workc_block, rhs)
                        ldiv!(LU_factorization[], workc_block)
                    catch e
                        _feast_is_interrupt(e) && rethrow()
                        @debug "Dense FEAST step failed" exception=e
                        info[] = Int(Feast_ERROR_LAPACK)
                        break
                    end
                end
                # If iterative solve succeeded, solution is already in workspace.workc
            end

        elseif ijob[] == Int(Feast_RCI_MULT_B)
            # Compute B * q (for forming reduced matrix zBq = Q^H * B * Q)
            M = mode[]
            if B_is_identity
                copyto!(view(workspace.workc, :, 1:M), view(q_complex, :, 1:M))
            else
                mul!(view(workspace.workc, :, 1:M), B, view(q_complex, :, 1:M))
            end

        elseif ijob[] == Int(Feast_RCI_MULT_A)
            # Compute A * q (for forming zAq or computing residuals)
            M = mode[]
            mul!(view(workspace.workc, :, 1:M), A, view(q_complex, :, 1:M))

        elseif ijob[] == Int(Feast_RCI_DONE)
            break
        else
            # Unexpected ijob value - error out to prevent infinite loop
            error("Unexpected FEAST RCI job code: ijob=$(ijob[]). Expected one of: " *
                  "FACTORIZE($(Int(Feast_RCI_FACTORIZE))), SOLVE($(Int(Feast_RCI_SOLVE))), " *
                  "MULT_B($(Int(Feast_RCI_MULT_B))), MULT_A($(Int(Feast_RCI_MULT_A))), " *
                  "DONE($(Int(Feast_RCI_DONE)))")
        end
    end
    
    # Extract results
    M = mode[]
    lambda = lambda_complex[1:M]
    q = q_complex[:, 1:M]
    res = workspace.res[1:M]
    
    result = FeastGeneralResult{T}(lambda, q, M, res, info[], epsout[], loop[])
    return _feast_report(result, fpm, N, M0, Emid, r)
end

# Polynomial helpers

function _check_polynomial_coeffs(coeffs::Vector{<:AbstractMatrix{Complex{T}}}, d::Int) where T<:Real
    d >= 1 || throw(ArgumentError("A polynomial eigenproblem needs degree at least one"))
    length(coeffs) == d + 1 ||
        throw(ArgumentError("Need d+1 coefficient matrices, got $(length(coeffs)) for degree $d"))
    N = size(coeffs[1], 1)
    N > 0 || throw(ArgumentError("Coefficient matrices must be nonempty"))
    size(coeffs[1], 2) == N ||
        throw(ArgumentError("Coefficient matrices must be square"))
    for (idx, mat) in enumerate(coeffs)
        size(mat) == (N, N) ||
            throw(ArgumentError("Coefficient matrix $idx must be size ($N, $N)"))
    end
    return N
end

# A common coefficient norm can hide a whole equation in the companion
# pencil. Left scaling all coefficients by the same diagonal matrix preserves
# roots and right eigenvectors. Keep uniform problems on the original storage.
function _feast_equilibrate_polynomial(coeffs::Vector{<:AbstractMatrix{Complex{T}}}) where T
    n = size(first(coeffs), 1)
    sizes = zeros(T, n)
    for C in coeffs
        sizes .= max.(sizes, vec(maximum(abs, C; dims=2)))
    end
    shifts = _feast_poly_row_exponents(sizes)
    shifts === nothing && return coeffs
    # Raise small rows towards the largest one so that a tiny leading
    # coefficient survives until variable balancing. Leave norm headroom.
    target = min(exponent(maximum(sizes)), exponent(floatmax(T)) - ceil(Int, log2(n)) - 1)
    shifts .= target .- shifts
    return [_feast_scale_poly_rows(C, shifts) for C in coeffs]
end

_feast_scale_poly_rows(C::Matrix, shifts) = _feast_scale_complex.(C, shifts)

# Compute the polynomial backward error in the equilibrated equations.
# For |λ| > 1, divide both numerator and denominator by |λ|^d and use
# reverse Horner evaluation so powers of λ cannot overflow.
function _feast_check_companion!(result::FeastGeneralResult{T}, coeffs, fpm) where T
    result.M == 0 && return result
    norms = [norm(C) for C in coeffs]
    residual = Vector{Complex{T}}(undef, size(result.q, 1))
    for j in 1:result.M
        λ = result.lambda[j]
        x = view(result.q, :, j)
        xnorm = norm(x)
        if !(isfinite(λ) && isfinite(xnorm) && xnorm > 0)
            result.res[j] = T(Inf)
            continue
        end
        x ./= xnorm
        reverse = abs(λ) > 1
        z = reverse ? inv(λ) : λ
        fill!(residual, zero(Complex{T}))
        scale = zero(T)
        for k in (reverse ? (1:length(coeffs)) : (length(coeffs):-1:1))
            mul!(residual, coeffs[k], x, one(T), z)
            scale = scale * abs(z) + norms[k]
        end
        err = norm(residual)
        result.res[j] = iszero(scale) && iszero(err) ? zero(T) :
                        (isfinite(scale) && scale > 0 ? err / scale : T(Inf))
    end
    worst = maximum(result.res)
    status = result.info
    if status == Int(Feast_SUCCESS) && !(worst <= feast_tolerance(fpm, T))
        status = Int(Feast_ERROR_NO_CONVERGENCE)
    end
    return FeastGeneralResult{T}(result.lambda, result.q, result.M, result.res,
                                 status, worst, result.loop)
end

function _evaluate_polynomial_matrix!(dest::AbstractMatrix{Complex{T}},
                                      coeffs::Vector{Matrix{Complex{T}}}, z::Complex{T}) where T<:Real
    dest .= coeffs[end]
    for k in length(coeffs)-1:-1:1
        @. dest = z * dest
        dest .+= coeffs[k]
    end
    return dest
end

function _apply_polynomial!(dest::AbstractVector{Complex{T}},
                            coeffs::Vector{<:AbstractMatrix{Complex{T}}}, λ::Complex{T},
                            vec::AbstractVector{Complex{T}},
                            scratch::AbstractVector{Complex{T}}) where T<:Real
    fill!(dest, zero(Complex{T}))
    λpow = one(Complex{T})
    for mat in coeffs
        mul!(scratch, mat, vec)
        @. dest += λpow * scratch
        λpow *= λ
    end
    return dest
end

function _feast_polynomial_rci!(coeffs::Vector{Matrix{Complex{T}}}, d::Int,
                                Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    fpm = _feast_initial_parameters(fpm, nothing)
    fpm[42] == 1 && throw(ArgumentError("mixed_precision is supported only for linear dense eigenproblems"))
    N = _check_polynomial_coeffs(coeffs, d)
    check_feast_grci_input(N, M0, Emid, r, fpm)

    # The moment kernel estimates the coefficient norms and tests residuals
    # in the equations it receives. Give both the same scaling as the
    # companion solve so a large row cannot mask a poorly resolved root.
    coeffs = _feast_equilibrate_polynomial(coeffs)
    Zne, Wne, boundary = _feast_poly_contour(Emid, r, fpm)

    work = zeros(Complex{T}, N, M0)
    workc = similar(work)
    Aq = zeros(Complex{T}, M0, M0)
    Bq = similar(Aq)
    lambda = zeros(Complex{T}, M0)
    q = similar(work)
    res = zeros(T, M0)

    ijob = Ref(-1)
    Ze = Ref(zero(Complex{T}))
    epsout = Ref(zero(T))
    loop = Ref(0)
    mode = Ref(0)
    info = Ref(0)

    factorization = nothing
    poly_matrix = similar(coeffs[1])
    scratch_vec = zeros(Complex{T}, N)
    rci_state = FeastPolyRCIState{T}()

    while true
        _feast_poly_grci!(ijob, d, N, Ze, work, workc, Aq, Bq, fpm, epsout, loop,
                          Emid, r, M0, lambda, q, mode, res, info, Zne, Wne;
                          boundary=boundary, state=rci_state)

        if ijob[] == Int(Feast_RCI_FACTORIZE)
            _evaluate_polynomial_matrix!(poly_matrix, coeffs, Ze[])
            try
                factorization = lu!(poly_matrix)
            catch e
                _feast_is_interrupt(e) && rethrow()
                @debug "Dense FEAST step failed" exception=e
                info[] = Int(Feast_ERROR_LAPACK)
                break
            end
        elseif ijob[] == Int(Feast_RCI_SOLVE)
            if factorization === nothing
                info[] = Int(Feast_ERROR_INTERNAL)
                break
            end
            try
                copyto!(workc, work)
                ldiv!(factorization, workc)
            catch e
                _feast_is_interrupt(e) && rethrow()
                @debug "Dense FEAST step failed" exception=e
                info[] = Int(Feast_ERROR_LAPACK)
                break
            end
        elseif ijob[] == Int(Feast_RCI_MULT_A)
            M = mode[]
            for j in 1:M
                vec = view(q, :, j)
                dest = view(workc, :, j)
                _apply_polynomial!(dest, coeffs, lambda[j], vec, scratch_vec)
            end
        elseif ijob[] == Int(Feast_RCI_DONE)
            break
        else
            error("Unexpected FEAST polynomial RCI job code: ijob=$(ijob[])")
        end
    end

    tolerance = feast_tolerance(fpm, T)
    # Enclosed Ritz values took up all M0 columns, but some never settled. They may
    # be mixtures of exterior roots.
    stuck = info[] == Int(Feast_ERROR_M0) && !(epsout[] <= tolerance)
    lost = info[] == Int(Feast_ERROR_NO_CONVERGENCE)
    function misses_root(found)
        edge = boundary isa AbstractVector ? boundary : _feast_region_boundary(T, Emid, r, fpm)
        return _feast_poly_misses_root(coeffs, found, _feast_filter_floor(edge, Zne, Wne),
                                       Zne, Wne)
    end
    # A subspace of C^N cannot show that it lacks one of the d*N roots, whose
    # eigenvectors may depend on those it holds, and a few probes can overlook the
    # only root. Compare with the number of roots.
    if info[] == Int(Feast_SUCCESS) && (d > 1 || mode[] == 0)
        settled = findall(<=(sqrt(tolerance)), view(res, 1:rci_state.ncols))
        lost = misses_root(view(lambda, settled))
    end
    if stuck || lost
        # The assembled coefficients allow a companion solve when the moments do
        # not settle the answer: a direction cancelled, an enclosed root is missing
        # or may have been displaced by exterior ones, or the pairs did not
        # converge. The companion spectrum has d roots for every one of P's
        # dimensions, so its search space needs d columns for every column asked
        # for, as in feast_pep!. M0 still limits the result, and the returned
        # vectors are assessed against the original polynomial.
        # Equilibrate before choosing the companion's variable scale.
        # Otherwise a single tiny leading row can distort that scale.
        shifts = _feast_poly_row_exponents(rci_state.probe_values)
        balanced = shifts === nothing ? coeffs : [_feast_scale_complex.(C, -shifts) for C in coeffs]
        result = _feast_companion_pep!(balanced, d, Emid, r, M0 * d, fpm)
        residual = view(workc, :, 1)
        function backward_error(λ, x)
            _apply_polynomial!(residual, coeffs, λ, x, scratch_vec)
            scale = _feast_poly_backward_scale(rci_state.coeff_norms, λ)
            return scale > 0 && isfinite(scale) ? norm(residual) / scale : T(Inf)
        end
        polished = false
        for j in 1:result.M
            x = view(result.q, :, j)
            normalize!(x)
            λ = result.lambda[j]
            result.res[j] = backward_error(λ, x)
            result.res[j] <= tolerance && continue
            # The pair solves the companion pencil to the tolerance, but can
            # miss it on P itself by a small factor.
            λ, y = _feast_poly_newton_step(balanced, λ, x)
            err = backward_error(λ, y)
            if err < result.res[j]
                result.lambda[j], result.res[j] = λ, err
                copyto!(x, y)
                polished = true
            end
        end
        worst = maximum(result.res; init=zero(T))
        status = result.info
        verified = count(x -> x <= tolerance, view(res, 1:mode[]))
        if status == Int(Feast_SUCCESS)
            # Every verified root must be there, and one more if a direction had
            # cancelled in the moments. That one can also belong to exterior roots,
            # which a search of the whole space or the number of roots shows.
            hidden = rci_state.unresolved && result.M == verified && M0 < N
            if result.M < verified || !(worst <= tolerance) ||
               (hidden && misses_root(result.lambda)) ||
               (polished && _feast_has_duplicate_pair(result.lambda, result.q, result.M))
                status = Int(Feast_ERROR_NO_CONVERGENCE)
            elseif result.M >= M0 && result.M < d * N
                status = Int(Feast_ERROR_M0)
            end
        end
        # More columns are the remedy as long as there can be more.
        stuck && M0 < N && status == Int(Feast_ERROR_NO_CONVERGENCE) && (status = Int(Feast_ERROR_M0))
        verdict = FeastGeneralResult{T}(result.lambda, result.q, result.M, result.res,
                                        status, worst, loop[] + result.loop)
        return _feast_report(verdict, fpm, N, M0, Emid, r)
    end

    # A polynomial eigenvalue problem searched over a complex contour has
    # complex eigenvalues -- a damped quadratic P(λ) = K + λC + λ²M puts the
    # oscillation frequency entirely in the imaginary part. Returning a
    # FeastResult, whose eigenvalues are real, silently dropped it.
    M = mode[]
    result = FeastGeneralResult{T}(lambda[1:M], q[:, 1:M], M, res[1:M],
                                   info[], epsout[], loop[])
    return _feast_report(result, fpm, N, M0, Emid, r)
end

# Is an enclosed root missing from `found`? The contour rule applied to
# tr(P(z)⁻¹P'(z)) = Σ 1/(z - λ) adds up the filter's values at all roots of P. An
# enclosed root that was not found leaves a gap of at least `floor`, the filter's
# weakest response inside, while exterior ones contribute little. Roots on both
# sides of the contour can cancel in that sum, but hardly also in the sums
# weighted with powers of z.
function _feast_poly_misses_root(coeffs::Vector{Matrix{Complex{T}}}, found, floor::T,
                                 Zne, Wne) where T<:Real
    slopes = [k .* coeffs[k + 1] for k in 1:(length(coeffs) - 1)]
    P, dP = similar(coeffs[1]), similar(coeffs[1])
    center = sum(Zne) / length(Zne)
    extent = maximum(z -> abs(z - center), Zne)
    gaps = zeros(Complex{T}, clamp(length(Zne) ÷ 3, 1, 6))
    for (z, w) in zip(Zne, Wne)
        _evaluate_polynomial_matrix!(P, coeffs, z)
        _evaluate_polynomial_matrix!(dP, slopes, z)
        term = w * (tr(ldiv!(lu!(P), dP)) - sum(λ -> inv(z - λ), found; init=zero(z)))
        for k in eachindex(gaps)
            gaps[k] += term
            term *= (z - center) / extent
        end
    end
    return !(maximum(abs, gaps) < 2 * floor / 3)
end

# Newton's method on P(λ)x = 0 with x normalized: the direction u solves
# P(λ)u = P'(λ)x, and λ moves by -1/(xᴴu). Returns the pair unchanged when P(λ)
# is exactly singular.
function _feast_poly_newton_step(coeffs::Vector{Matrix{Complex{T}}}, λ::Complex{T}, x) where T<:Real
    u = zeros(Complex{T}, length(x))
    power = one(Complex{T})
    for k in 2:length(coeffs)
        mul!(u, coeffs[k], x, (k - 1) * power, true)
        power *= λ
    end
    F = lu!(_evaluate_polynomial_matrix!(similar(coeffs[1]), coeffs, λ); check=false)
    issuccess(F) || return λ, copy(x)
    ldiv!(F, u)
    overlap = dot(x, u)
    size = norm(u)
    isfinite(size) && !iszero(overlap) || return λ, copy(x)
    return λ - inv(overlap), u ./ size
end

# Newton's method can carry two pairs to the same root. Different roots of a
# polynomial may share an eigenvector, so both parts must agree.
function _feast_has_duplicate_pair(lambda, q::AbstractMatrix, M::Integer)
    δ = sqrt(eps(real(eltype(q))))
    return any(1:M) do j
        any(1:(j - 1)) do i
            abs(lambda[i] - lambda[j]) <= δ * max(abs(lambda[i]), abs(lambda[j])) &&
                abs(dot(view(q, :, i), view(q, :, j))) >= 1 - δ
        end
    end
end

# Polynomial eigenvalue problem support
function feast_pep!(A::Vector{Matrix{Complex{T}}}, d::Int,
                    Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    N = _check_polynomial_coeffs(A, d)
    balanced = _feast_equilibrate_polynomial(A)
    result = _feast_companion_pep!(balanced, d, Emid, r, M0 * d, fpm)
    return _feast_report(_feast_check_companion!(result, balanced, fpm), fpm, N, M0, Emid, r)
end

function _feast_companion_pep!(A::Vector{Matrix{Complex{T}}}, d::Int,
                               Emid::Complex{T}, r::T, width::Int, fpm::Vector{Int}) where T<:Real
    # Feast for polynomial eigenvalue problems
    # Solves: P(lambda)*q = 0 where P(lambda) = A[1] + lambda*A[2] + ... + lambda^d*A[d+1]
    
    N = size(A[1], 1)
    
    # Balance first (see _feast_polynomial_balance): the companion pencil is
    # built for μ = λ/γ with coefficients δγ^(k-1) A[k], so neither the size
    # of the coefficients nor the units of λ affect the solve.
    γ, exponents = _feast_polynomial_balance([T(norm(Ak)) for Ak in A])

    # Linearize the polynomial eigenvalue problem
    # Convert to generalized eigenvalue problem of size d*N
    DN = d * N
    
    # Companion matrix form
    A_lin = zeros(Complex{T}, DN, DN)
    B_lin = zeros(Complex{T}, DN, DN)
    
    # Fill companion matrices using first companion linearization
    # For P(λ) = A[1] + λ*A[2] + ... + λ^d*A[d+1] where A[k] corresponds to λ^{k-1}
    #
    # A_lin has identity blocks on super-diagonal (blocks (i-1, i) for i=1:d-1)
    # and -A[1], -A[2], ..., -A[d] (i.e., -A_0 to -A_{d-1}) in the last block row
    #
    # B_lin has identity blocks on diagonal (blocks (i, i) for i=0:d-2)
    # and A[d+1] (i.e., A_d) in the last diagonal block

    # Super-diagonal identity blocks in A_lin
    for i in 1:d-1
        A_lin[(i-1)*N+1:i*N, i*N+1:(i+1)*N] .= I(N)
    end

    # Last row blocks: -A[1] through -A[d] (coefficients of λ^0 through λ^{d-1})
    for j in 1:d
        A_lin[(d-1)*N+1:d*N, (j-1)*N+1:j*N] .= .-_feast_scale_complex.(A[j], exponents[j])
    end

    # Diagonal identity blocks in B_lin (first d-1 blocks)
    for i in 1:d-1
        B_lin[(i-1)*N+1:i*N, (i-1)*N+1:i*N] .= I(N)
    end

    # Last diagonal block: A[d+1] (coefficient of λ^d)
    B_lin[(d-1)*N+1:d*N, (d-1)*N+1:d*N] .= _feast_scale_complex.(A[d+1], exponents[d+1])

    # Solve the linearized problem for μ = λ/γ over the correspondingly scaled
    # search region.
    result = _feast_with_scaled_contour(fpm, T, γ) do inner
        feast_gegv!(A_lin, B_lin, Emid / γ, r / γ, width, inner)
    end

    # Extract original eigenvectors (first N components)
    M = result.M
    lambda = γ .* result.lambda[1:M]
    q_orig = result.q[1:N, 1:M]

    return FeastGeneralResult{T}(lambda, q_orig, M, result.res[1:M],
                                 result.info, result.epsout, result.loop)
end

# Standard eigenvalue problem variants (B = I)

function feast_syev!(A::Matrix{T},
                     Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    # Feast for dense real symmetric standard eigenvalue problem
    # Solves: A*q = lambda*q where A is symmetric
    # This is equivalent to feast_sygv! with B = I

    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))

    return _feast_symmetric_real(A, nothing, Emin, Emax, M0, fpm;
                                 solver=solver, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter,
                                 solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_hegv!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                     Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return _feast_hermitian_complex(A, B, Emin, Emax, M0, fpm;
                                          solver=solver, solver_tol=solver_tol,
                                          solver_maxiter=solver_maxiter,
                                          solver_restart=solver_restart, initial_subspace=initial_subspace)
end


function feast_geev!(A::Matrix{Complex{T}},
                     Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                     solver::Symbol = :direct,
                     solver_tol::Real = 0.0,
                     solver_maxiter::Int = 500,
                     solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    # Feast for dense complex general standard eigenvalue problem
    # Solves: A*q = lambda*q where A is a general matrix
    # This is equivalent to feast_gegv! with B = I

    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))

    return feast_gegv!(A, nothing, Emid, r, M0, fpm;
                       solver=solver, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_gegv!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_gegv!(A, B, Emid, r, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_geev!(A::Matrix{Complex{T}},
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_geev!(A, Emid, r, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function difeast_sygv!(A::Matrix{T}, B::Matrix{T},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_sygv!(A, B, Emin, Emax, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function difeast_syev!(A::Matrix{T},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_syev!(A, Emin, Emax, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_heev!(A::Matrix{Complex{T}},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_heev!(A, Emin, Emax, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_hegv!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_hegv!(A, B, Emin, Emax, M0, fpm;
                       solver=:gmres, solver_tol=solver_tol,
                       solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

# Custom contour (x-suffix) variants
function feast_sygvx!(A::Matrix{T}, B::Matrix{T},
                      Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_sygv!(A, B, Emin, Emax, M0, fpm)
    end
end

function feast_syevx!(A::Matrix{T},
                      Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_syev!(A, Emin, Emax, M0, fpm)
    end
end

function feast_hegvx!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                      Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_hegv!(A, B, Emin, Emax, M0, fpm)
    end
end

function feast_heevx!(A::Matrix{Complex{T}},
                      Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_heev!(A, Emin, Emax, M0, fpm)
    end
end

function feast_gegvx!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                      Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_gegv!(A, B, Emid, r, M0, fpm)
    end
end

function feast_geevx!(A::Matrix{Complex{T}},
                      Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_geev!(A, Emid, r, M0, fpm)
    end
end

# Polynomial eigenvalue wrappers
function feast_gepev!(A::Vector{Matrix{Complex{T}}}, d::Int,
                      Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    return feast_pep!(A, d, Emid, r, M0, fpm)
end

function feast_gepevx!(A::Vector{Matrix{Complex{T}}}, d::Int,
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                       Zne::AbstractVector{Complex{TZ}},
                       Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_gepev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_hepev!(A::Vector{Matrix{Complex{T}}}, d::Int,
                      Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    return feast_gepev!(A, d, Emid, r, M0, fpm)
end

function feast_hepevx!(A::Vector{Matrix{Complex{T}}}, d::Int,
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                       Zne::AbstractVector{Complex{TZ}},
                       Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_hepev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_sypev!(A::Vector{Matrix{T}}, d::Int,
                      Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    coeffs = [Complex{T}.(A[i]) for i in eachindex(A)]
    return feast_gepev!(coeffs, d, Emid, r, M0, fpm)
end

function feast_sypevx!(A::Vector{Matrix{T}}, d::Int,
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                       Zne::AbstractVector{Complex{TZ}},
                       Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_sypev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_srcipev!(A::Vector{Matrix{T}}, d::Int,
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    coeffs = [Complex{T}.(mat) for mat in A]
    return _feast_polynomial_rci!(coeffs, d, Emid, r, M0, fpm)
end

function feast_srcipevx!(A::Vector{Matrix{T}}, d::Int,
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_srcipev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_grcipev!(A::Vector{Matrix{Complex{T}}}, d::Int,
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    return _feast_polynomial_rci!(A, d, Emid, r, M0, fpm)
end

function feast_grcipevx!(A::Vector{Matrix{Complex{T}}}, d::Int,
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_grcipev!(A, d, Emid, r, M0, fpm)
    end
end

"""
    _feast_dense_complex_symmetric(A, B, Emid, r, M0, fpm; solver=:direct)

Dense complex-symmetric FEAST implementation. The shifted systems are solved
with dense LU or GMRES, and the reduced Ritz pencil is formed with the
transpose bilinear form `Qᵀ A Q`, not the conjugate-adjoint form used by
Hermitian/general dense paths.
"""
@views function _feast_dense_complex_symmetric(A::Matrix{Complex{T}},
                                               B::Union{Matrix{Complex{T}},Nothing},
                                               Emid::Complex{T}, r::T,
                                               M0::Int, fpm::Vector{Int};
                                               solver::Symbol = :direct,
                                               solver_tol::Real = 0.0,
                                               solver_maxiter::Int = 500,
                                               solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    if initial_subspace !== nothing || fpm[42] == 1
        return feast_gegv!(A, B, Emid, r, M0, fpm; solver=solver,
            solver_tol=solver_tol, solver_maxiter=solver_maxiter,
            solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    B === nothing || size(B) == (N, N) || throw(ArgumentError("B must be same size as A"))
    check_complex_symmetric(A)
    B !== nothing && check_complex_symmetric(B)

    feastdefault!(fpm)
    check_feast_grci_input(N, M0, Emid, r, fpm)

    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver '$solver'. Use :direct, :gmres, or :iterative."))
    solver_is_direct = solver_choice == :direct
    solver_is_iterative = !solver_is_direct
    solver_is_iterative && !FEAST_KRYLOV_AVAILABLE[] &&
        throw(ArgumentError("Krylov.jl is required for iterative dense FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    krylov_workspace = solver_choice === :gmres ? _feast_krylov_workspace(N, T, solver_restart, solver_tol == 0) : nothing

    B_is_identity = B === nothing

    Q_basis = zeros(Complex{T}, N, M0)
    _feast_seeded_subspace_complex!(Q_basis)
    shifted_solutions = similar(Q_basis)
    rhs_buffer = B_is_identity ? nothing : similar(Q_basis)
    Q_proj = zeros(Complex{T}, N, M0)
    AQ = Matrix{Complex{T}}(undef, N, M0)
    BQ = Matrix{Complex{T}}(undef, N, M0)
    Ared = Matrix{Complex{T}}(undef, M0, M0)
    Bred = Matrix{Complex{T}}(undef, M0, M0)
    lambda_vec = Vector{Complex{T}}(undef, M0)
    lambda_tmp = similar(lambda_vec)
    perm = Vector{Int}(undef, M0)
    solutions_tmp = similar(shifted_solutions)
    # Nearly dependent Ritz vectors inside are swept through an orthonormal basis of
    # their span (`_feast_sweep_block!`). Then this holds the Ritz vectors.
    ritz_vectors = similar(Q_basis)
    swept_block = false
    res_vec = zeros(T, M0)
    residual_vec = Vector{Complex{T}}(undef, N)
    Bq_vec = Vector{Complex{T}}(undef, N)
    current_shift = Ref(zero(Complex{T}))
    tmpAx = Vector{Complex{T}}(undef, N)
    tmpBx = Vector{Complex{T}}(undef, N)

    function shifted_mul!(y::Vector{Complex{T}}, x::Vector{Complex{T}})
        if B_is_identity
            @. tmpBx = current_shift[] * x
        else
            mul!(tmpBx, B, x)
            @. tmpBx = current_shift[] * tmpBx
        end
        mul!(tmpAx, A, x)
        @. y = tmpBx - tmpAx
        return y
    end

    contour = feast_get_custom_contour(T, fpm)
    contour === nothing && (contour = feast_gcontour(Emid, r, fpm))
    Zne = contour.Zne
    Wne = contour.Wne
    res_scale = _feast_residual_floor(
        _feast_spectral_scale!(AQ, BQ, A, B, Q_basis),
        _feast_residual_scale(Zne))
    search = _FeastSearch(Zne, Wne, _feast_region_boundary(T, Emid, r, fpm))
    _feast_start_search!(search, Q_basis)
    keep = Vector{Bool}(undef, M0)
    empty_region = false
    # fpm[10] = 1 (default) keeps one factorization per contour point alive for
    # the whole solve; fpm[10] = 0 keeps a single slot and refactorizes, trading
    # time for the fpm[2] * N^2 complex words the full cache would otherwise hold.
    store_factors = fpm[10] == 1
    factor_scratch = solver_is_direct && !store_factors ? similar(A) : nothing
    factor_cache = Vector{Union{Nothing, LinearAlgebra.LU{Complex{T}, Matrix{Complex{T}}, Vector{Int}}}}(undef,
                       store_factors ? length(Zne) : 1)
    fill!(factor_cache, nothing)

    maxloop = fpm[4]
    eps_tol = feast_tolerance(fpm, T)
    epsout_val = T(Inf)
    loop_count = 0
    info_code = Int(Feast_SUCCESS)
    M_found = 0
    active_dim = M0
    known = 0   # leading trial vectors that have a Ritz value

    for loop_idx in 0:maxloop
        loop_count = loop_idx
        fill!(Q_proj, zero(Complex{T}))

        basis_block = view(Q_basis, :, 1:active_dim)
        rhs_block = B_is_identity ? basis_block : view(rhs_buffer, :, 1:active_dim)
        B_is_identity || mul!(rhs_block, B, basis_block)
        shifted_block = view(shifted_solutions, :, 1:active_dim)
        qproj_block = view(Q_proj, :, 1:active_dim)

        solve_failed = false
        for e in eachindex(Zne)
            z = Zne[e]
            weight = Wne[e]

            if solver_is_direct
                try
                    slot = store_factors ? e : 1
                    factor = factor_cache[slot]
                    if factor === nothing
                        factor = _feast_dense_shifted_lu(A, B, z, factor_scratch)
                        factor_cache[slot] = factor
                    end
                    copyto!(shifted_block, rhs_block)
                    ldiv!(factor, shifted_block)
                    store_factors || (factor_cache[1] = nothing)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    info_code = Int(Feast_ERROR_LAPACK)
                    @warn "Dense complex-symmetric direct solve failed for shift $z" exception=err
                    solve_failed = true
                    break
                end
            else
                current_shift[] = z
                success = solve_dense_shifted!(shifted_block, rhs_block,
                                               shifted_mul!, solver_choice,
                                               _feast_inner_tol(solver_tol == 0, tol_value, active_dim - known, N), solver_maxiter,
                                               solver_restart; workspace=krylov_workspace,
                                               trial=basis_block, coupled=length(search.parts))
                if !success
                    info_code = Int(Feast_ERROR_NO_CONVERGENCE)
                    solve_failed = true
                    break
                end
            end

            @. qproj_block += weight * shifted_block
        end
        solve_failed && break

        # The search can end with the pairs that had converged before this sweep;
        # any other pair is a spurious mixture of eigenvectors from outside.
        _feast_mark_converged!(keep, res_vec, lambda_vec, M_found, eps_tol, res_scale, search, N)
        complete = _feast_follow_probes!(search, qproj_block, basis_block, view(lambda_vec, 1:known),
                                         view(res_vec, 1:M_found), keep, res_scale)
        ritz_basis = swept_block ? ritz_vectors : Q_basis
        swept_block = false
        if complete
            # The solves overwrote the Ritz vectors in shifted_solutions.
            copyto!(view(shifted_solutions, :, 1:M_found), view(ritz_basis, :, 1:M_found))
            M_found = _feast_compact_pairs!(lambda_vec, shifted_solutions, res_vec,
                                            keep, M_found)
            epsout_val = M_found > 0 ? maximum(view(res_vec, 1:M_found)) : zero(T)
            info_code = _feast_exit_info(true, M_found, M0, N)
            empty_region = M_found == 0
            break
        end

        try
            rank = _feast_projection_basis!(solutions_tmp, Q_proj, active_dim;
                                            response=search.floor)
            if rank == 0
                info_code = Int(Feast_ERROR_NO_CONVERGENCE)
                break
            end

            q_rank = view(solutions_tmp, :, 1:rank)
            aq_work = view(AQ, :, 1:rank)
            bq_work = view(BQ, :, 1:rank)
            Ared_rank = view(Ared, 1:rank, 1:rank)
            Bred_rank = view(Bred, 1:rank, 1:rank)

            mul!(aq_work, A, q_rank)
            if B_is_identity
                copyto!(bq_work, q_rank)
            else
                mul!(bq_work, B, q_rank)
            end
            mul!(Ared_rank, transpose(q_rank), aq_work)
            mul!(Bred_rank, transpose(q_rank), bq_work)

            F = eigen(Ared_rank, Bred_rank)
            lambda_red = F.values
            v_red = F.vectors
            block = _feast_ritz_block(search, q_rank, aq_work, bq_work, Ared_rank, Bred_rank,
                                      lambda_red, v_red,
                                      λ -> _feast_inside_general_region(λ, Emid, r, fpm))

            for idx in 1:rank
                mul!(view(shifted_solutions, :, idx), q_rank, view(v_red, :, idx))
                lambda_vec[idx] = lambda_red[idx]
            end

            M = _feast_reorder_by_gcontour!(lambda_vec, shifted_solutions, perm,
                                            lambda_tmp, solutions_tmp,
                                            Emid, r, fpm, rank)
            for idx in 1:rank
                vec = view(shifted_solutions, :, idx)
                nrm = norm(vec)
                if nrm > zero(T)
                    vec ./= nrm
                else
                    fill!(vec, zero(Complex{T}))
                    vec[mod1(idx, N)] = one(Complex{T})
                end
            end

            if M == 0
                # No Ritz value inside the contour. It encloses nothing only if the
                # search says so; until then, filter again.
                M_found = 0
                epsout_val = zero(T)
                empty_region = rank == N || _feast_probes_explained(
                    search, view(shifted_solutions, :, 1:0), lambda_vec, res_vec, res_scale)
                (empty_region || loop_idx == maxloop) && break
                _, known, active_dim = _feast_next_trial!(search, Q_basis, shifted_solutions,
                                                          lambda_vec, res_vec, 0, rank)
                continue
            end

            max_res = zero(T)
            for j in 1:M
                q_col = view(shifted_solutions, :, j)
                mul!(residual_vec, A, q_col)
                if B_is_identity
                    @. residual_vec = residual_vec - lambda_vec[j] * q_col
                else
                    mul!(Bq_vec, B, q_col)
                    @. residual_vec = residual_vec - lambda_vec[j] * Bq_vec
                end
                res_val = _feast_scaled_residual(residual_vec, B_is_identity ? q_col : Bq_vec, lambda_vec[j], res_scale)
                res_vec[j] = res_val
                max_res = max(max_res, res_val)
            end

            epsout_val = max_res
            M_found = M
            converged = _feast_general_converged(res_vec, lambda_vec, M, shifted_solutions, rank,
                                                 M0, eps_tol, res_scale, search, block)
            if converged || loop_idx == maxloop
                info_code = _feast_exit_info(converged, M, M0, N)
                break
            end

            M_found, known, active_dim = _feast_next_trial!(search, Q_basis, shifted_solutions,
                                                            lambda_vec, res_vec, M, rank)
            swept_block = _feast_sweep_block!(search, Q_basis, ritz_vectors, block, M_found, active_dim)
        catch err
            _feast_is_interrupt(err) && rethrow()
            info_code = Int(Feast_ERROR_LAPACK)
            @warn "Reduced eigenvalue problem failed during dense complex-symmetric FEAST" exception=err
            break
        end
    end

    if M_found == 0 && info_code == Int(Feast_SUCCESS) && !empty_region
        info_code = Int(Feast_ERROR_NO_CONVERGENCE)
    end
    M_found > 1 && feast_sort_general!(lambda_vec, shifted_solutions, res_vec, M_found)

    lambda = lambda_vec[1:M_found]
    q = shifted_solutions[:, 1:M_found]
    res = res_vec[1:M_found]

    result = FeastGeneralResult{T}(lambda, q, M_found, res,
                                   info_code, epsout_val, loop_count)
    return _feast_report(result, fpm, N, M0, Emid, r)
end

function feast_geev_complex_sym!(A::Matrix{Complex{T}},
                                 Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                                 solver::Symbol = :direct,
                                 solver_tol::Real = 0.0,
                                 solver_maxiter::Int = 500,
                                 solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return _feast_dense_complex_symmetric(A, nothing, Emid, r, M0, fpm;
                                          solver=solver,
                                          solver_tol=solver_tol,
                                          solver_maxiter=solver_maxiter,
                                          solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_gegv_complex_sym!(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                                 Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                                 solver::Symbol = :direct,
                                 solver_tol::Real = 0.0,
                                 solver_maxiter::Int = 500,
                                 solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return _feast_dense_complex_symmetric(A, B, Emid, r, M0, fpm;
                                          solver=solver,
                                          solver_tol=solver_tol,
                                          solver_maxiter=solver_maxiter,
                                          solver_restart=solver_restart, initial_subspace=initial_subspace)
end
