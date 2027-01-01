# Shared FEAST drivers over the RCI kernels.
#
# `_feast_symmetric_real` runs `feast_srci!` and `_feast_hermitian_complex` runs
# `feast_hrci!`. Between them they cover dense and sparse, standard and
# generalized, direct and iterative -- storage only shows up in the shifted
# matrix, the factorization cache and the mat-vecs, which dispatch on the
# argument types.
#
# This replaced four near-identical contour loops (one per storage x symmetry
# combination). They had already drifted: only two of them rank-compressed the
# filtered subspace, and only some reported non-convergence.
#
# Real problems stay real. The earlier real paths promoted A and B to `Complex`
# up front, which doubled storage and matmul cost and let the imaginary part of
# the filtered subspace -- pure quadrature noise for a real pencil -- survive
# rank compression, producing spurious Ritz pairs.

# Each sweep requests a factorization and solve per node, then up to four
# multiplies for projection and residuals. Include the initial sweep, scale
# probes and termination. Read the actual node count after RCI initialization
# so custom contours and the expanded Hermitian contour are covered too.
_feast_rci_job_budget(ne, maxloop) = (2 * ne + 4) * (maxloop + 1) + 8

# Build (z*B - A), or (z*I - A) when B is nothing, in complex arithmetic from
# real storage without materializing complex copies of A and B.
function _feast_shifted_complex(A::Matrix{T}, ::Nothing, z::Complex{T}) where T<:Real
    dest = Matrix{Complex{T}}(undef, size(A))
    @inbounds @simd for i in eachindex(dest, A)
        dest[i] = -A[i]
    end
    @inbounds for i in axes(A, 1)
        dest[i, i] += z
    end
    return dest
end

function _feast_shifted_complex(A::Matrix{T}, B::Matrix{T}, z::Complex{T}) where T<:Real
    dest = Matrix{Complex{T}}(undef, size(A))
    @inbounds @simd for i in eachindex(dest, A, B)
        dest[i] = z * B[i] - A[i]
    end
    return dest
end

_feast_shifted_complex(A::SparseMatrixCSC{<:Union{T,Complex{T}},Int}, ::Nothing,
                       z::Complex{T}) where T<:Real =
    _feast_sparse_shifted_identity_minus(A, z)

_feast_shifted_complex(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                       z::Complex{T}) where T<:Real = z * B - A

# Same two builders for storage that is already complex.
function _feast_shifted_complex(A::Matrix{Complex{T}}, ::Nothing,
                                z::Complex{T}) where T<:Real
    dest = Matrix{Complex{T}}(undef, size(A))
    return _feast_dense_shifted_identity_minus!(dest, z, A)
end

function _feast_shifted_complex(A::Matrix{Complex{T}}, B::Matrix{Complex{T}},
                                z::Complex{T}) where T<:Real
    dest = Matrix{Complex{T}}(undef, size(A))
    @inbounds @simd for i in eachindex(dest, A, B)
        dest[i] = z * B[i] - A[i]
    end
    return dest
end

_feast_shifted_complex(A::SparseMatrixCSC{Complex{T},Int},
                       B::SparseMatrixCSC{Complex{T},Int},
                       z::Complex{T}) where T<:Real = z * B - A

# Concretely typed factorization caches keep the shifted solve inferrable.
_feast_factor_cache(::Matrix{T}, n::Int) where T<:Real =
    Vector{Union{Nothing, LinearAlgebra.LU{Complex{T}, Matrix{Complex{T}}, Vector{Int}}}}(nothing, n)

_feast_factor_cache(::Matrix{Complex{T}}, n::Int) where T<:Real =
    Vector{Union{Nothing, LinearAlgebra.LU{Complex{T}, Matrix{Complex{T}}, Vector{Int}}}}(nothing, n)

_feast_factor_cache(::SparseMatrixCSC{T,Int}, n::Int) where T<:Real =
    Vector{Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{ComplexF64, Int}}}(nothing, n)

_feast_factor_cache(::SparseMatrixCSC{Complex{T},Int}, n::Int) where T<:Real =
    Vector{Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{ComplexF64, Int}}}(nothing, n)

# Shifted matrix-vector product used by the iterative (GMRES) solver path.
# `A` and `B` may be real or already complex; the Krylov vectors are complex
# either way because the contour shift is.
function _feast_shifted_solve!(dest::Matrix{Complex{T}},
                               rhs::Matrix{Complex{T}},
                               A::Matrix, B::Union{Matrix,Nothing},
                               z::Complex{T}, ncols::Int, tol::T,
                               maxiter::Int, restart::Int; workspace=nothing,
                               trial=nothing, coupled::Int=0) where T<:Real
    N = size(A, 1)
    buffers = workspace === nothing ? _feast_krylov_workspace(N, T, restart) : workspace
    tmpA, tmpB = buffers.tmpA, buffers.tmpB
    function apply_shift!(y::Vector{Complex{T}}, x::Vector{Complex{T}})
        if B === nothing
            @. tmpB = z * x
        else
            mul!(tmpB, B, x)
            @. tmpB = z * tmpB
        end
        mul!(tmpA, A, x)
        @. y = tmpB - tmpA
        return y
    end
    return solve_dense_shifted!(view(dest, :, 1:ncols), view(rhs, :, 1:ncols),
                                apply_shift!, :gmres, tol, maxiter, restart; workspace=buffers,
                                trial=trial === nothing ? nothing : view(trial, :, 1:ncols),
                                coupled=coupled)
end

function _feast_shifted_solve!(dest::Matrix{Complex{T}},
                               rhs::Matrix{Complex{T}},
                               A::SparseMatrixCSC,
                               B::Union{SparseMatrixCSC,Nothing},
                               z::Complex{T}, ncols::Int, tol::T,
                               maxiter::Int, restart::Int; workspace=nothing,
                               trial=nothing, coupled::Int=0) where T<:Real
    trial_block = trial === nothing ? nothing : view(trial, :, 1:ncols)
    if B === nothing
        return solve_shifted_iterative_identity!(view(dest, :, 1:ncols),
                                                 view(rhs, :, 1:ncols),
                                                 A, z, tol, maxiter, restart; workspace=workspace,
                                                 trial=trial_block, coupled=coupled)
    end
    return solve_shifted_iterative!(view(dest, :, 1:ncols), view(rhs, :, 1:ncols),
                                    A, B, z, tol, maxiter, restart; workspace=workspace,
                                    trial=trial_block, coupled=coupled)
end


# Inner tolerance for the iterative (IFEAST) shifted solves.
#
# FEAST tolerates inexact solves: the contour filter is applied to a trial
# subspace that the outer loop refines anyway. Every iterative path warm-starts
# its shifted solves from the trial vectors (`solve_dense_shifted!` with
# `trial=`, `_feast_warm_start_rhs!` for matrix-free operators), so the
# relative tolerance applies to a residual that shrinks with the
# eigen-residuals: a fixed 1e-3 puts no floor under the outer accuracy.
#
# This used to start at 1e-3 and tighten with the outer residual. Without the
# warm start that only moved the floor -- the default 1e-12 target was never
# reached -- and with it the tightening counts the shrinkage twice, asking
# GMRES for reductions near machine precision relative to an already tiny
# right-hand side. An explicitly supplied `solver_tol` is honoured exactly.
#
# A sweep over random probes, which are `probes` of the N-vectors on the right, needs more
# care. GMRES can stop before it has noticed an enclosed eigenvector of which they have
# less than the tolerance. Its solutions are then polynomials in A as far as that one is
# concerned, the contour sum of which vanishes, and the eigenvector is lost. So resolve
# the least part of it that the probes can be expected to have. If GMRES does not get
# that far, the usual tolerance has to do (see `_feast_krylov_workspace`).
const _FEAST_INNER_TOL = 1e-3

function _feast_inner_tol(adaptive::Bool, final_tol::T, probes::Integer, N::Integer) where T<:Real
    adaptive || return final_tol
    tol = T(_FEAST_INNER_TOL)
    if probes > 0
        tol = min(tol, _feast_probe_share(T, min(probes, _FEAST_PROBES), N) / 20)
    end
    return max(final_tol, tol)
end

# How many trial vectors of the coming sweep are random probes?
_feast_new_probes(state::Union{FeastSRCIState,FeastHRCIState}) =
    state.sweeps == 0 ? state.active - state.M : 0
_feast_new_probes(state::FeastGRCIState) = state.active - state.known

# Factorize a shifted system: for a solver's cache slot, or for one contour
# point of an eigenvalue-count estimate. Every call factorizes afresh. An
# earlier version reused the previous factorization's symbolic analysis with
# `lu!`; the solvers never reached that branch (their single fpm[10] = 0 slot
# is freed after each solve), only the count estimates did, and there it was
# slower than a fresh `lu` (about 40% on a 10⁴-point 2D Laplacian).
_feast_refactorize(::Any, shifted::SparseMatrixCSC, ::Bool) = lu(shifted)

# Dense storage owns the freshly built shifted matrix, so it can be factorized
# in place instead of copied first.
_feast_refactorize(::Any, shifted::Matrix, ::Bool) = lu!(shifted)

"""
    _feast_symmetric_real(A, B, Emin, Emax, M0, fpm; solver=:direct, ...)

Drive `feast_srci!` for a real symmetric (generalized) eigenproblem stored
densely or sparsely. `B === nothing` selects the standard problem `A q = λ q`.

`fpm[10]` selects whether the shifted factorizations are cached across
refinement loops (1, the default) or discarded after each contour point (0).
Caching costs `fpm[2]` factorizations of the shifted matrix at once, which for
large `N` is the dominant memory term.
"""
function _feast_symmetric_real(A::AbstractMatrix{T},
                               B::Union{AbstractMatrix{T},Nothing},
                               Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                               solver::Symbol = :direct,
                               solver_tol::Real = 0.0,
                               solver_maxiter::Int = 500,
                               solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    fpm = _feast_initial_parameters(fpm, initial_subspace)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("Matrix A must be square"))
    B === nothing || size(B) == (N, N) || throw(ArgumentError("Matrix B must match size of A"))
    issymmetric(A) || throw(ArgumentError("Matrix A must be symmetric"))
    B !== nothing && !issymmetric(B) &&
        throw(ArgumentError("Matrix B must be symmetric positive definite"))

    feastdefault!(fpm)
    check_feast_srci_input(N, M0, Emin, Emax, fpm)

    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver '$solver'. Use :direct, :gmres, or :iterative."))
    mixed_workspace = _feast_mixed_workspace(A, B, M0, fpm, solver_choice)
    solver_is_direct = solver_choice == :direct
    solver_is_direct || FEAST_KRYLOV_AVAILABLE[] ||
        throw(ArgumentError("Krylov.jl is required for iterative FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    # Only the default tolerance is adapted; an explicit request is obeyed.
    adaptive_tol = solver_tol == 0.0
    krylov_workspace = !solver_is_direct ? _feast_krylov_workspace(N, T, solver_restart, adaptive_tol) : nothing

    workspace = FeastWorkspaceReal{T}(N, M0)
    _feast_initial_subspace!(workspace.work, initial_subspace)
    rci_state = FeastSRCIState{T}()

    ijob = Ref(-1)
    Ze = Ref(zero(Complex{T}))
    epsout = Ref(zero(T))
    loop = Ref(0)
    mode = Ref(0)
    info = Ref(0)

    # fpm[10] = 0 keeps a single factorization slot; the shifted matrix is then
    # refactorized on every visit to a contour point.
    store_factors = fpm[10] == 1
    factor_cache = _feast_factor_cache(A, 0)
    current_slot = 1
    rhs_real = Matrix{T}(undef, N, M0)
    solve_buffers = _feast_factor_buffers(A, rhs_real, solver_is_direct)
    rhs_complex = solver_is_direct ? Matrix{Complex{T}}(undef, 0, 0) :
                                     Matrix{Complex{T}}(undef, N, M0)

    max_rci_iterations = 1
    rci_iterations = 0
    completed = false

    while true
        rci_iterations += 1
        if rci_iterations > max_rci_iterations
            info[] = Int(Feast_ERROR_INTERNAL)
            @warn "FEAST RCI loop exceeded its job budget" max_rci_iterations
            break
        end

        feast_srci!(ijob, N, Ze, workspace.work, workspace.workc,
                    workspace.Aq, workspace.Sq, fpm, epsout, loop,
                    Emin, Emax, M0, workspace.lambda, workspace.q,
                    mode, workspace.res, info; state=rci_state)
        rci_iterations == 1 && (max_rci_iterations = _feast_rci_job_budget(rci_state.ne, fpm[4]))

        if ijob[] == Int(Feast_RCI_DONE)
            completed = true
            break

        elseif ijob[] == Int(Feast_RCI_FACTORIZE)
            solver_is_direct || continue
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

            if isempty(factor_cache)
                factor_cache = _feast_factor_cache(A, store_factors ? fpm[51] : 1)
            end
            current_slot = store_factors ? fpm[50] : 1
            if !(1 <= current_slot <= length(factor_cache))
                info[] = Int(Feast_ERROR_INTERNAL)
                break
            end

            if factor_cache[current_slot] === nothing || !store_factors
                try
                    factor_cache[current_slot] =
                        _feast_refactorize(factor_cache[current_slot],
                                           _feast_shifted_complex(A, B, Ze[]),
                                           !store_factors)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Shifted factorization failed" shift=Ze[] exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
            end

        elseif ijob[] == Int(Feast_RCI_SOLVE)
            if mixed_workspace !== nothing
                try
                    _feast_mixed_solve!(workspace.workc, mixed_workspace, Ze[], rci_state.Q0, fpm[50], fpm[51])
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Mixed solve failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                continue
            end
            # Right-hand side is B * (current trial subspace), kept real until
            # the complex solve needs it.
            #
            # The kernel re-copies the same trial subspace into `work` before
            # every contour point, so B * work is constant across one sweep and
            # only has to be formed at its first point (fpm[50] == 1). Forming
            # it per point cost ne - 1 redundant N x N by N x M0 products per
            # refinement loop. The solve below reads `rhs_real` but never writes
            # it, so the cached value survives the sweep.
            active = rci_state.active
            rhs_block = view(rhs_real, :, 1:active)
            if fpm[50] == 1
                trial = view(workspace.work, :, 1:active)
                if B === nothing
                    copyto!(rhs_block, trial)
                else
                    mul!(rhs_block, B, trial)
                end
                solver_is_direct || copyto!(view(rhs_complex, :, 1:active), rhs_block)
            end

            if solver_is_direct
                factor = factor_cache[current_slot]
                if factor === nothing
                    info[] = Int(Feast_ERROR_INTERNAL)
                    break
                end
                solution = view(workspace.workc, :, 1:active)
                try
                    _feast_factor_solve!(solution, factor, rhs_block, solve_buffers, fpm[50] == 1)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Shifted solve failed" shift=Ze[] exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                store_factors || (factor_cache[current_slot] = nothing)
            else
                success = _feast_shifted_solve!(workspace.workc, rhs_complex,
                                                A, B, Ze[], active,
                                                _feast_inner_tol(adaptive_tol, tol_value,
                                                                 _feast_new_probes(rci_state), N),
                                                solver_maxiter, solver_restart; workspace=krylov_workspace,
                                                trial=workspace.work)
                if !success
                    info[] = Int(Feast_ERROR_NO_CONVERGENCE)
                    break
                end
            end

        elseif ijob[] == Int(Feast_RCI_MULT_A)
            ncols = mode[]
            mul!(view(workspace.work, :, 1:ncols), A, view(workspace.q, :, 1:ncols))

        elseif ijob[] == Int(Feast_RCI_MULT_B)
            ncols = mode[]
            if B === nothing
                copyto!(view(workspace.work, :, 1:ncols), view(workspace.q, :, 1:ncols))
            else
                mul!(view(workspace.work, :, 1:ncols), B, view(workspace.q, :, 1:ncols))
            end

        else
            error("Unexpected FEAST RCI job code: ijob=$(ijob[])")
        end
    end

    # Leaving the loop without reaching DONE means mode[] still holds whatever
    # the last outstanding request asked for, and lambda/q are mid-iteration.
    # Reporting those as results would hand back garbage under an error code.
    M = completed ? mode[] : 0
    result = FeastResult{T, T}(workspace.lambda[1:M], workspace.q[:, 1:M], M,
                               workspace.res[1:M], info[], epsout[], loop[])
    return _feast_report(result, fpm, N, M0, Emin, Emax)
end

# The completed half contour stores z[1:h] followed by their exact conjugates.
# For a Hermitian pencil, K(conj(z)) = K(z)', so its solve can use the
# adjoint of the first LU. Other orderings and merely approximate conjugates
# retain a separate factor per node.
function _feast_hermitian_factor_count(nodes)
    n = length(nodes)
    half = n ÷ 2
    if iseven(n) && all(i -> nodes[half + i] == conj(nodes[i]), 1:half)
        return half
    end
    return n
end

"""
    _feast_hermitian_complex(A, B, Emin, Emax, M0, fpm; solver=:direct, ...)

Drive `feast_hrci!` for a complex Hermitian (generalized) eigenproblem stored
densely or sparsely. `B === nothing` selects the standard problem `A q = λ q`.

This is the Hermitian twin of [`_feast_symmetric_real`](@ref): identical control
flow, complex trial subspace and Ritz vectors, and the same `fpm[10]`
factorization-cache policy.
"""
function _feast_hermitian_complex(A::AbstractMatrix{Complex{T}},
                                  B::Union{AbstractMatrix{Complex{T}},Nothing},
                                  Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                                  solver::Symbol = :direct,
                                  solver_tol::Real = 0.0,
                                  solver_maxiter::Int = 500,
                                  solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    fpm = _feast_initial_parameters(fpm, initial_subspace)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("Matrix A must be square"))
    B === nothing || size(B) == (N, N) || throw(ArgumentError("Matrix B must match size of A"))
    ishermitian(A) || throw(ArgumentError("Matrix A must be Hermitian"))
    B !== nothing && !ishermitian(B) &&
        throw(ArgumentError("Matrix B must be Hermitian positive definite"))

    feastdefault!(fpm)
    check_feast_srci_input(N, M0, Emin, Emax, fpm)

    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver '$solver'. Use :direct, :gmres, or :iterative."))
    mixed_workspace = _feast_mixed_workspace(A, B, M0, fpm, solver_choice)
    solver_is_direct = solver_choice == :direct
    solver_is_direct || FEAST_KRYLOV_AVAILABLE[] ||
        throw(ArgumentError("Krylov.jl is required for iterative FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    # Only the default tolerance is adapted; an explicit request is obeyed.
    adaptive_tol = solver_tol == 0.0
    krylov_workspace = !solver_is_direct ? _feast_krylov_workspace(N, T, solver_restart, adaptive_tol) : nothing

    workspace = FeastWorkspaceComplex{T}(N, M0)
    _feast_initial_subspace!(workspace.workc, initial_subspace)
    rci_state = FeastHRCIState{T}()

    ijob = Ref(-1)
    Ze = Ref(zero(Complex{T}))
    epsout = Ref(zero(T))
    loop = Ref(0)
    mode = Ref(0)
    info = Ref(0)

    store_factors = fpm[10] == 1
    factor_cache = _feast_factor_cache(A, 0)
    current_slot = 1
    solve_adjoint = false
    # feast_hrci! hands the trial subspace over in workc and expects the solved
    # system back in the same buffer, so the right-hand side needs its own room.
    rhs = Matrix{Complex{T}}(undef, N, M0)
    solve_buffers = _feast_factor_buffers(A, rhs, solver_is_direct)

    max_rci_iterations = 1
    rci_iterations = 0
    completed = false

    while true
        rci_iterations += 1
        if rci_iterations > max_rci_iterations
            info[] = Int(Feast_ERROR_INTERNAL)
            @warn "FEAST RCI loop exceeded its job budget" max_rci_iterations
            break
        end

        feast_hrci!(ijob, N, Ze, workspace.work, workspace.workc,
                    workspace.zAq, workspace.zSq, fpm, epsout, loop,
                    Emin, Emax, M0, workspace.lambda, workspace.q,
                    mode, workspace.res, info; state=rci_state)
        rci_iterations == 1 && (max_rci_iterations = _feast_rci_job_budget(rci_state.ne, fpm[4]))

        if ijob[] == Int(Feast_RCI_DONE)
            completed = true
            break

        elseif ijob[] == Int(Feast_RCI_FACTORIZE)
            solver_is_direct || continue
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

            if isempty(factor_cache)
                nslots = if !store_factors
                    1
                elseif A isa Matrix && T in (Float32, Float64)
                    _feast_hermitian_factor_count(rci_state.Zne)
                else
                    fpm[51]
                end
                factor_cache = _feast_factor_cache(A, nslots)
            end
            current_slot = store_factors ? fpm[50] : 1
            solve_adjoint = current_slot > length(factor_cache)
            solve_adjoint && (current_slot -= length(factor_cache))
            if !(1 <= current_slot <= length(factor_cache))
                info[] = Int(Feast_ERROR_INTERNAL)
                break
            end

            if factor_cache[current_slot] === nothing || !store_factors
                try
                    factor_cache[current_slot] =
                        _feast_refactorize(factor_cache[current_slot],
                                           _feast_shifted_complex(A, B, Ze[]),
                                           !store_factors)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Shifted factorization failed" shift=Ze[] exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
            end

        elseif ijob[] == Int(Feast_RCI_SOLVE)
            if mixed_workspace !== nothing
                try
                    _feast_mixed_solve!(workspace.workc, mixed_workspace, Ze[], rci_state.Q0, fpm[50], fpm[51])
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Mixed solve failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                continue
            end
            # As in _feast_symmetric_real: the kernel restores the trial
            # subspace into workc before each contour point, so B * workc is
            # the same at every point of one sweep. workc is overwritten by the
            # solve, `rhs` is not, so caching it here is safe.
            active = rci_state.active
            rhs_block = view(rhs, :, 1:active)
            solution = view(workspace.workc, :, 1:active)
            if fpm[50] == 1
                if B === nothing
                    copyto!(rhs_block, solution)
                else
                    mul!(rhs_block, B, solution)
                end
            end

            if solver_is_direct
                factor = factor_cache[current_slot]
                if factor === nothing
                    info[] = Int(Feast_ERROR_INTERNAL)
                    break
                end
                try
                    _feast_factor_solve!(solution, solve_adjoint ? adjoint(factor) : factor,
                                         rhs_block, solve_buffers, fpm[50] == 1)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Shifted solve failed" shift=Ze[] exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                store_factors || (factor_cache[current_slot] = nothing)
            else
                success = _feast_shifted_solve!(workspace.workc, rhs, A, B, Ze[],
                                                active,
                                                _feast_inner_tol(adaptive_tol, tol_value,
                                                                 _feast_new_probes(rci_state), N),
                                                solver_maxiter,
                                                solver_restart; workspace=krylov_workspace,
                                                trial=workspace.workc)
                if !success
                    info[] = Int(Feast_ERROR_NO_CONVERGENCE)
                    break
                end
            end

        elseif ijob[] == Int(Feast_RCI_MULT_A)
            ncols = mode[]
            mul!(view(workspace.workc, :, 1:ncols), A, view(workspace.q, :, 1:ncols))

        elseif ijob[] == Int(Feast_RCI_MULT_B)
            ncols = mode[]
            if B === nothing
                copyto!(view(workspace.workc, :, 1:ncols), view(workspace.q, :, 1:ncols))
            else
                mul!(view(workspace.workc, :, 1:ncols), B, view(workspace.q, :, 1:ncols))
            end

        else
            error("Unexpected FEAST RCI job code: ijob=$(ijob[])")
        end
    end

    M = completed ? mode[] : 0
    result = FeastResult{T, Complex{T}}(workspace.lambda[1:M], workspace.q[:, 1:M],
                                        M, workspace.res[1:M], info[], epsout[],
                                        loop[])
    return _feast_report(result, fpm, N, M0, Emin, Emax)
end

# All probes are Rademacher vectors. Accumulate their inner products and the
# weighted trace in at least Float64, independently of the solve precision.
function _feast_count_sweep(A, B, contour, probes, rhs, multiplicity)
    # The direct solve leaves its RHS intact. Only the solution must be
    # complex when the pencil and the probes are real.
    X = similar(rhs, eltype(contour.Zne))
    solve_buffers = _feast_factor_buffers(A, rhs)
    R = promote_type(Float64, real(eltype(X)))
    total = zero(R)
    factor = nothing
    for e in eachindex(contour.Zne, contour.Wne)
        z, weight = contour.Zne[e], contour.Wne[e]
        factor = _feast_refactorize(factor, _feast_shifted_complex(A, B, z), true)
        _feast_factor_solve!(X, factor, rhs, solve_buffers, e == 1)
        trace_probe = zero(Complex{R})
        @inbounds for i in eachindex(probes, X)
            trace_probe += real(probes[i]) * X[i]
        end
        total += real(weight * trace_probe)
    end
    return Float64(multiplicity * total / size(probes, 2))
end

"""
    feast_estimate_count(A, interval; B=nothing, nprobe=16, fpm=nothing)

Estimate how many eigenvalues of `A` (or of the pencil `(A, B)`) lie in
`interval`, without solving the eigenproblem.

FEAST requires a trial subspace wider than the number of eigenvalues in the
search region, but that number is usually what you are trying to find out. Too
small an `M0` saturates the subspace: FEAST burns every refinement loop and
returns `Feast_ERROR_M0` having silently missed eigenvalues. This sizes `M0`
before the fact — take roughly `1.5x` the estimate, which is the usual FEAST
guidance.

The estimate is Hutchinson's trace estimator applied to the spectral projector
`P = (1/2πi) ∮ (zB - A)⁻¹ B dz`, whose trace is exactly the eigenvalue count.
It costs one contour sweep with `nprobe` right-hand sides — comparable to a
single refinement loop, and far cheaper than discovering the problem by
exhausting the loop budget. When the eigensolver uses a built-in Zolotarev
filter, estimation uses a 16-point Gauss–Legendre half-contour. Its response
decays away from the interval, so distant eigenvalues contribute very little.
Custom nodes and weights are used as supplied.

Accuracy improves as the count grows: the relative error scales like
`sqrt(2M/nprobe)/M`, so a handful of probes place a large count within a few
percent while a count of two or three is only good to about ±1. That is the
useful direction, since it is the large counts that cause the failure.

Returns a `Float64`; it is a statistical estimate, not an exact count.
"""
function feast_estimate_count(A::AbstractMatrix, interval::Tuple{Real,Real};
                              B::Union{AbstractMatrix,Nothing} = nothing,
                              nprobe::Int = 16,
                              fpm::Union{Vector{Int},Nothing} = nothing)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    B === nothing || size(B) == (N, N) ||
        throw(ArgumentError("B must match the size of A"))
    nprobe > 0 || throw(ArgumentError("nprobe must be positive, got $nprobe"))

    params = if fpm === nothing
        v = zeros(Int, 64); feastinit!(v); v
    else
        copy(fpm)
    end
    feastdefault!(params)

    # Match the public solver's storage/type normalization, including wrappers
    # backed by sparse matrices and pencils with mixed coefficient types.
    ET = B === nothing ? float(eltype(A)) : float(promote_type(eltype(A), eltype(B)))
    A, B = _materialize_pencil(A, B)
    B === nothing || (B = _materialize_matrix_eltype(B, ET))
    A = _materialize_matrix_eltype(A, ET)
    RT = real(ET)
    Emin, Emax = RT(interval[1]), RT(interval[2])
    Emin < Emax || throw(ArgumentError("interval must satisfy Emin < Emax"))

    contour = feast_get_custom_contour(RT, params)
    multiplicity = 2
    if contour === nothing
        # The Zolotarev filter tends to a nonzero constant. Its trace can
        # grow like N even for an empty interval. Use a decaying projector
        # for counting only, leaving the solve's filter and parameters intact.
        if params[16] == 2
            params[16], params[2], params[18] = 0, 16, 100
        end
        contour = feast_contour(Emin, Emax, params)
    else
        # Interval half-contours occupy one side of the real axis. A supplied
        # closed boundary or a path sampling both halves already carries the
        # full integration weights.
        ymin, ymax = extrema(imag, contour.Zne)
        if contour.vertices !== nothing || ymin < 0 < ymax
            multiplicity = 1
        end
    end

    p = min(nprobe, N)
    # Rademacher probes: E[v vᵀ] = I, so E[vᵀ P v] = trace(P).
    rng = MersenneTwister(hash((N, p, :feast_estimate_count)))
    V = Matrix{RT}(undef, N, p)
    @inbounds for i in eachindex(V)
        V[i] = rand(rng, Bool) ? one(RT) : -one(RT)
    end

    rhs = B === nothing ? V : B * V
    return _feast_count_sweep(A, B, contour, V, rhs, multiplicity)
end

"""
    feast_estimate_count(A, center::Complex, radius::Real; B=nothing, nprobe=16, fpm=nothing)

Estimate the eigenvalue count inside a full complex contour using stochastic
trace probes. A registered custom contour takes precedence over the circle.
This is an estimate, especially for nonnormal pencils and boundary clusters.
The factorization work is additional setup cost when using automatic sizing.
"""
function feast_estimate_count(A::AbstractMatrix, center::Complex, radius::Real;
                              B::Union{AbstractMatrix,Nothing}=nothing,
                              nprobe::Int=16, fpm::Union{Vector{Int},Nothing}=nothing)
    N = size(A, 1)
    size(A) == (N, N) || throw(ArgumentError("A must be square"))
    B === nothing || size(B) == size(A) || throw(DimensionMismatch("B must match A"))
    nprobe > 0 || throw(ArgumentError("nprobe must be positive"))
    params = _ensure_feast_parameters(fpm)
    feastdefault!(params)
    (; A_exec, B_exec, center_exec, radius_exec) = _feast_prepare_general_matrices(A, B, center, radius)
    T = real(eltype(A_exec))
    contour = feast_get_custom_contour(T, params)
    contour === nothing && (contour = feast_gcontour(center_exec, radius_exec, params))
    p = min(nprobe, N)
    rng = MersenneTwister(hash((N, p, :feast_general_count)))
    probes = Complex{T}.(rand(rng, (-one(T), one(T)), N, p))
    rhs = B_exec === nothing ? probes : B_exec * probes
    return _feast_count_sweep(A_exec, B_exec, contour, probes, rhs, 1)
end
