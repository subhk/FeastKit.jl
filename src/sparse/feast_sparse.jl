# Feast sparse matrix routines
# Translated from dzfeast_sparse.f90 and related files

using SparseArrays
using LinearAlgebra
using Random

# UMFPACK requires separate ComplexF64 input and output for a non-allocating
# solve. Reuse the driver's own blocks when possible and promote the RHS
# only at the first shift of a sweep, when B*Q changes.
function _feast_factor_buffers(A, rhs, direct=true)
    direct && A isa SparseMatrixCSC && eltype(rhs) !== ComplexF64 || return nothing
    src = similar(rhs, ComplexF64)
    dest = real(eltype(rhs)) === Float64 ? nothing : similar(src)
    return (; src, dest)
end

function _feast_factor_solve!(dest, factor, rhs, buffers, first_shift)
    buffers === nothing && return ldiv!(dest, factor, rhs)
    cols = axes(rhs, 2)
    src = view(buffers.src, :, cols)
    first_shift && copyto!(src, rhs)
    buffers.dest === nothing && return ldiv!(dest, factor, src)
    wide = view(buffers.dest, :, cols)
    ldiv!(wide, factor, src)
    return copyto!(dest, wide)
end

# Shifted operator for GMRES solves on explicit sparse matrices.
struct SparseShiftedOperator{CT<:Complex,TA<:AbstractMatrix,TB<:AbstractMatrix}
    A::TA
    B::TB
    z::CT
    tmpB::Vector{CT}
    tmpA::Vector{CT}
end

Base.size(op::SparseShiftedOperator) = size(op.A)
Base.eltype(::SparseShiftedOperator{CT}) where {CT} = CT

function LinearAlgebra.mul!(y::AbstractVector{CT}, op::SparseShiftedOperator{CT}, x::AbstractVector{CT}) where CT
    # Compute y = z * B * x - A * x using the operator-owned scratch buffers.
    mul!(op.tmpB, op.B, x)
    @. op.tmpB = op.z * op.tmpB
    mul!(op.tmpA, op.A, x)
    @. y = op.tmpB - op.tmpA
    return y
end

"""
    MatrixFreeShiftedOperator(N, z, A_matvec!, B_matvec!, T)

Matrix-free representation of `(zB - A)` for Krylov solves. The real and
imaginary scratch vectors let real-valued user callbacks operate on complex
vectors without allocating split views on every `mul!` call.
"""
mutable struct MatrixFreeShiftedOperator{T<:Real,CT<:Complex,FA,FB}
    N::Int
    z::CT
    A_matvec!::FA
    B_matvec!::FB
    tmp_real::Vector{T}
    tmp_imag::Vector{T}
    result_real::Vector{T}
    result_imag::Vector{T}
    x_real::Vector{T}
    x_imag::Vector{T}
end

MatrixFreeShiftedOperator(N::Int, z::CT, A_matvec!::FA,
                          B_matvec!::FB, ::Type{T}) where {T<:Real,CT<:Complex,FA,FB} =
    MatrixFreeShiftedOperator{T,CT,FA,FB}(N, z, A_matvec!, B_matvec!,
                                          zeros(T, N), zeros(T, N),
                                          zeros(T, N), zeros(T, N),
                                          zeros(T, N), zeros(T, N))

Base.size(op::MatrixFreeShiftedOperator) = (op.N, op.N)
Base.eltype(::MatrixFreeShiftedOperator{T,CT}) where {T,CT} = CT

function LinearAlgebra.mul!(y::AbstractVector{CT}, op::MatrixFreeShiftedOperator{T,CT}, x::AbstractVector{CT}) where {T<:Real,CT<:Complex}
    # User callbacks are real-valued, so split x into real/imaginary parts,
    # apply A and B to each part, and recombine z * Bx - Ax in complex form.
    @inbounds for i in 1:op.N
        xi = x[i]
        op.x_real[i] = real(xi)
        op.x_imag[i] = imag(xi)
    end

    op.B_matvec!(op.tmp_real, op.x_real)
    op.B_matvec!(op.tmp_imag, op.x_imag)

    z_real = real(op.z)
    z_imag = imag(op.z)

    @inbounds for i in 1:op.N
        br = op.tmp_real[i]
        bi = op.tmp_imag[i]
        op.result_real[i] = z_real * br - z_imag * bi
        op.result_imag[i] = z_real * bi + z_imag * br
    end

    op.A_matvec!(op.tmp_real, op.x_real)
    op.A_matvec!(op.tmp_imag, op.x_imag)

    @inbounds for i in 1:op.N
        op.result_real[i] -= op.tmp_real[i]
        op.result_imag[i] -= op.tmp_imag[i]
        y[i] = Complex{T}(op.result_real[i], op.result_imag[i])
    end

    return y
end

@inline function _check_complex_symmetric(A::SparseMatrixCSC)
    issymmetric(A) || throw(ArgumentError("Matrix must be complex symmetric (equal to its transpose)"))
end

# Assemble z*I - A directly in CSC storage, even with missing diagonal entries.
# Explicit off-diagonal zeros (e.g. from a SymTridiagonal) can increase
# fill-in during factorization. Count only the entries the factor will use.
function _feast_sparse_shifted_identity_minus(A::SparseMatrixCSC{<:Union{T,Complex{T}},Int},
                                              z::Complex{T}) where T<:Real
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    rows, vals = rowvals(A), nonzeros(A)
    count = n
    @inbounds for col in 1:n
        for p in nzrange(A, col)
            count += rows[p] != col && !iszero(vals[p])
        end
    end
    ptr = Vector{Int}(undef, n + 1)
    indices = Vector{Int}(undef, count)
    values = Vector{Complex{T}}(undef, count)
    next = 1
    cancelled = false
    @inbounds for col in 1:n
        ptr[col] = next
        diag = next
        d = z
        for p in nzrange(A, col)
            row = rows[p]
            if row == col
                d -= vals[p]
            elseif !iszero(vals[p])
                # Rows below the diagonal leave one slot for the shift.
                dest = next + (row > col)
                indices[dest] = row
                values[dest] = -vals[p]
                next += 1
                row < col && (diag = next)
            end
        end
        indices[diag] = col
        values[diag] = d
        cancelled |= iszero(d)
        next += 1
    end
    ptr[n+1] = next
    shifted = SparseMatrixCSC(n, n, ptr, indices, values)
    return cancelled ? dropzeros!(shifted) : shifted
end

struct SparseIdentityShiftedOperator{CT<:Complex,TA<:SparseMatrixCSC}
    A::TA
    z::CT
    tmpA::Vector{CT}
end

Base.size(op::SparseIdentityShiftedOperator) = size(op.A)
Base.eltype(::SparseIdentityShiftedOperator{CT}) where {CT} = CT

function LinearAlgebra.mul!(y::AbstractVector{CT},
                            op::SparseIdentityShiftedOperator{CT},
                            x::AbstractVector{CT}) where CT
    mul!(op.tmpA, op.A, x)
    @. y = op.z * x - op.tmpA
    return y
end

@inline function _copyto_complex!(dest::AbstractVector{Complex{T}}, src::AbstractVector{T}) where T<:Real
    @inbounds for i in eachindex(src)
        dest[i] = Complex{T}(src[i])
    end
    return dest
end

"""
    solve_shifted_iterative!(dest, rhs, A, B, z, tol, maxiter, gmres_restart)

Solve the sparse shifted system `(zB - A) * X = rhs` column by column with
GMRES. The operator and residual buffers are reused for all right-hand sides,
while Krylov owns the per-column iterate it returns.
"""
function solve_shifted_iterative!(dest::AbstractMatrix{CT},
                                  rhs::AbstractMatrix{CT},
                                  A::SparseMatrixCSC,
                                  B::SparseMatrixCSC,
                                  z::CT, tol::TR,
                                  maxiter::Int, gmres_restart::Int; workspace=nothing,
                                  trial=nothing, coupled::Int=0) where {CT<:Complex, TR<:Real}
    N = size(A, 1)
    buffers = workspace === nothing ? _feast_krylov_workspace(N, real(CT), gmres_restart) : workspace
    op = SparseShiftedOperator(A, B, z, buffers.tmpA, buffers.tmpB)
    apply_shift! = (y, x) -> mul!(y, op, x)
    # Reuse the normalized block solver without materializing a dense matrix.
    return solve_dense_shifted!(dest, rhs, apply_shift!, :gmres,
                                real(CT)(tol), maxiter, gmres_restart; workspace=buffers,
                                trial=trial, coupled=coupled)
end

function solve_shifted_iterative_identity!(dest::AbstractMatrix{CT},
                                           rhs::AbstractMatrix{CT},
                                           A::SparseMatrixCSC,
                                           z::CT, tol::TR,
                                           maxiter::Int, gmres_restart::Int; workspace=nothing,
                                           trial=nothing, coupled::Int=0) where {CT<:Complex, TR<:Real}
    N = size(A, 1)
    buffers = workspace === nothing ? _feast_krylov_workspace(N, real(CT), gmres_restart) : workspace
    op = SparseIdentityShiftedOperator(A, z, buffers.tmpA)
    apply_shift! = (y, x) -> mul!(y, op, x)
    return solve_dense_shifted!(dest, rhs, apply_shift!, :gmres,
                                real(CT)(tol), maxiter, gmres_restart; workspace=buffers,
                                trial=trial, coupled=coupled)
end

"""
    _feast_sparse_complex_symmetric(A, B, Emid, r, M0, fpm; solver=:direct)

Shared sparse complex-symmetric FEAST implementation. The shifted systems still
use sparse LU or GMRES, while the reduced Ritz pencil is formed with the
transpose bilinear form `Qᵀ A Q` and `Qᵀ B Q` required by complex-symmetric
problems.
"""
@views function _feast_sparse_complex_symmetric(A::SparseMatrixCSC{Complex{T},Int},
                                                B::SparseMatrixCSC{Complex{T},Int},
                                                Emid::Complex{T}, r::T,
                                                M0::Int, fpm::Vector{Int};
                                                solver::Symbol = :direct,
                                                solver_tol::Real = 0.0,
                                                solver_maxiter::Int = 500,
                                                solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    fpm = _feast_initial_parameters(fpm, initial_subspace)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    size(B) == (N, N) || throw(ArgumentError("B must be same size as A"))
    _check_complex_symmetric(A)
    _check_complex_symmetric(B)

    feastdefault!(fpm)
    fpm[42] == 1 && throw(ArgumentError("mixed_precision requires the serial dense solver"))
    check_feast_grci_input(N, M0, Emid, r, fpm)

    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver option '$solver'. Use :direct, :gmres, or :iterative."))
    solver_is_direct = solver_choice == :direct
    solver_is_iterative = !solver_is_direct
    solver_is_iterative && !FEAST_KRYLOV_AVAILABLE[] &&
        throw(ArgumentError("Krylov.jl is required for iterative FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    krylov_workspace = solver_choice === :gmres ? _feast_krylov_workspace(N, T, solver_restart, solver_tol == 0) : nothing

    workspace = FeastWorkspaceComplex{T}(N, M0)
    Q_basis = view(workspace.workc, :, 1:M0)
    # A caller's seed fills the leading columns over independent random ones;
    # reseeding afterwards used to discard it.
    if initial_subspace === nothing
        _feast_seeded_subspace_complex!(Q_basis)
    else
        _feast_initial_subspace!(workspace.workc, initial_subspace)
    end
    seed_checked = initial_subspace === nothing
    # Converged pairs of the seed, kept while the completeness check runs
    # (see `_feast_seed_check_result!`).
    seed = (seed_M=0, seed_lambda=Complex{T}[], seed_q=Matrix{Complex{T}}(undef, 0, 0),
            seed_res=T[])
    shifted_solutions = workspace.q
    lambda_vec = Vector{Complex{T}}(undef, M0)
    res_vec = workspace.res
    rhs_buffer = Matrix{Complex{T}}(undef, N, M0)
    solve_buffers = _feast_factor_buffers(A, rhs_buffer, solver_is_direct)
    Q_proj = zeros(Complex{T}, N, M0)
    AQ = Matrix{Complex{T}}(undef, N, M0)
    BQ = Matrix{Complex{T}}(undef, N, M0)
    Ared = Matrix{Complex{T}}(undef, M0, M0)
    Bred = Matrix{Complex{T}}(undef, M0, M0)
    lambda_tmp = similar(lambda_vec)
    perm = Vector{Int}(undef, M0)
    solutions_tmp = similar(shifted_solutions)
    # Nearly dependent Ritz vectors inside are swept through an orthonormal basis of
    # their span (`_feast_sweep_block!`). Then this holds the Ritz vectors.
    ritz_vectors = similar(Q_basis)
    swept_block = false
    block = _FeastRitzBlock{T}()
    residual_vec = Vector{Complex{T}}(undef, N)
    Bq_vec = Vector{Complex{T}}(undef, N)

    contour = feast_get_custom_contour(T, fpm)
    contour === nothing && (contour = feast_gcontour(Emid, r, fpm))
    Zne = contour.Zne
    Wne = contour.Wne
    res_scale = _feast_residual_floor(_feast_spectral_scale!(AQ, BQ, A, B, Q_basis),
                                      _feast_residual_scale(Zne))
    search = _FeastSearch(Zne, Wne, _feast_region_boundary(T, Emid, r, fpm))
    # A caller's vectors are followed like random ones. Once the pairs found account
    # for all of them, random probes take over.
    seed_checked ? _feast_start_search!(search, Q_basis) :
                   _feast_start_search!(search, Q_basis; count=M0)
    function refill_seed(m)
        # Own the saved pairs, since the next sweep reuses all three arrays.
        saved = (seed_M=m, seed_lambda=copy(lambda_vec[1:m]),
                 seed_q=copy(shifted_solutions[:, 1:m]), seed_res=copy(res_vec[1:m]))
        _feast_seeded_subspace_complex!(Q_basis)
        copyto!(view(Q_basis, :, 1:m), saved.seed_q)
        _feast_start_search!(search, view(Q_basis, :, (m + 1):M0))
        return saved
    end
    keep = Vector{Bool}(undef, M0)
    empty_region = false
    # fpm[10] = 1 (default) caches one factorization per contour point;
    # fpm[10] = 0 keeps a single slot and refactorizes on each visit.
    store_factors = fpm[10] == 1
    factor_cache = Vector{Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{ComplexF64, Int}}}(undef,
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
        basis_block = view(Q_basis, :, 1:active_dim)
        rhs_block = view(rhs_buffer, :, 1:active_dim)
        shifted_block = view(shifted_solutions, :, 1:active_dim)
        qproj_block = view(Q_proj, :, 1:active_dim)
        fill!(qproj_block, zero(Complex{T}))
        mul!(rhs_block, B, basis_block)

        solve_failed = false
        for e in eachindex(Zne)
            z = Zne[e]
            weight = Wne[e]

            if solver_is_direct
                try
                    slot = store_factors ? e : 1
                    solver_factor = factor_cache[slot]
                    if solver_factor === nothing
                        shifted_matrix = z * B - A
                        solver_factor = lu(shifted_matrix)
                        factor_cache[slot] = solver_factor
                    end
                    _feast_factor_solve!(shifted_block, solver_factor, rhs_block, solve_buffers, e == 1)
                    store_factors || (factor_cache[1] = nothing)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    info_code = Int(Feast_ERROR_LAPACK)
                    @warn "Sparse complex-symmetric direct solve failed for shift $z" exception=err
                    solve_failed = true
                    break
                end
            else
                success = solve_shifted_iterative!(shifted_block, rhs_block,
                                                   A, B, z,
                                                   _feast_inner_tol(solver_tol == 0, tol_value, active_dim - known, N),
                                                   solver_maxiter, solver_restart; workspace=krylov_workspace,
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
        # Width alone cannot certify a caller's first block. With room for
        # the whole space, use the identity projection below before exiting.
        if complete && (active_dim < N || loop_idx > 0)
            # The solves overwrote the Ritz vectors in shifted_solutions.
            copyto!(view(shifted_solutions, :, 1:M_found), view(ritz_basis, :, 1:M_found))
            M_found = _feast_compact_pairs!(lambda_vec, shifted_solutions, res_vec,
                                            keep, M_found)
            if !seed_checked && active_dim < N && loop_idx < maxloop
                seed = refill_seed(M_found)
                known, active_dim, seed_checked = M_found, M0, true
                swept_block = _feast_sweep_block!(search, Q_basis, ritz_vectors, block, M_found, active_dim)
                continue
            end
            M_found, converged = _feast_seed_check_result!(
                lambda_vec, shifted_solutions, res_vec, M_found, seed_checked || active_dim == N, seed)
            epsout_val = M_found > 0 ? maximum(view(res_vec, 1:M_found)) : zero(T)
            info_code = _feast_exit_info(converged, M_found, M0, N)
            empty_region = M_found == 0
            break
        end

        try
            # Complex-symmetric problems use the bilinear transpose form.
            # Using adjoint here would turn this path back into the general
            # non-Hermitian projection and lose the structure we validated.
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
            mul!(bq_work, B, q_rank)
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
                if !seed_checked && rank < N && loop_idx < maxloop
                    # A caller's seed can miss the enclosed eigenvectors;
                    # probe with independent vectors before concluding.
                    seed = refill_seed(0)
                    known, active_dim, seed_checked = 0, M0, true
                    continue
                end
                empty_region = rank == N || (seed_checked && _feast_probes_explained(
                    search, view(shifted_solutions, :, 1:0), lambda_vec, res_vec, res_scale))
                if seed.seed_M > 0 && (empty_region || loop_idx == maxloop)
                    # A seed check that lost every pair reports the pairs it checked.
                    M_found = _feast_restore_seed_pairs!(lambda_vec, shifted_solutions,
                                                         res_vec, seed)
                    epsout_val = maximum(view(res_vec, 1:M_found))
                    info_code = _feast_exit_info(false, M_found, M0, N)
                    break
                end
                (empty_region || loop_idx == maxloop) && break
                _, known, active_dim = _feast_next_trial!(search, Q_basis, shifted_solutions,
                                                          lambda_vec, res_vec, 0, rank)
                continue
            end

            max_res = zero(T)
            for j in 1:M
                q_col = view(shifted_solutions, :, j)
                mul!(residual_vec, A, q_col)
                mul!(Bq_vec, B, q_col)
                @. residual_vec = residual_vec - lambda_vec[j] * Bq_vec
                res_val = _feast_scaled_residual(residual_vec, Bq_vec, lambda_vec[j], res_scale)
                res_vec[j] = res_val
                max_res = max(max_res, res_val)
            end

            epsout_val = max_res
            M_found = M
            converged = seed_checked ?
                _feast_general_converged(res_vec, lambda_vec, M, shifted_solutions, rank, M0,
                                         eps_tol, res_scale, search, block) :
                _feast_pairs_converged(res_vec, lambda_vec, M, eps_tol, res_scale, search, N,
                                       block.errors)
            converged, check_subspace, seed_checked = _feast_seed_check(
                seed_checked, seed.seed_M, converged, M, rank, M0, N)
            if check_subspace && loop_idx < maxloop
                # Small residuals certify the pairs found from a caller's seed,
                # not that the seed missed nothing. Keep them and refill the
                # rest of the subspace with independent probes once.
                seed = refill_seed(M)
                known, active_dim, seed_checked = M, M0, true
                swept_block = _feast_sweep_block!(search, Q_basis, ritz_vectors, block, M, active_dim)
                continue
            end
            if converged || loop_idx == maxloop
                M_found, converged = _feast_seed_check_result!(
                    lambda_vec, shifted_solutions, res_vec, M, converged, seed)
                epsout_val = maximum(view(res_vec, 1:M_found))
                info_code = _feast_exit_info(converged, M_found, M0, N)
                break
            end

            M_found, known, active_dim = _feast_next_trial!(search, Q_basis, shifted_solutions,
                                                            lambda_vec, res_vec, M, rank)
            swept_block = _feast_sweep_block!(search, Q_basis, ritz_vectors, block, M_found, active_dim)
        catch err
            _feast_is_interrupt(err) && rethrow()
            info_code = Int(Feast_ERROR_LAPACK)
            @warn "Reduced eigenvalue problem failed during sparse complex-symmetric FEAST" exception=err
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

function feast_scsrgv!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    size(B) == (N, N) || throw(ArgumentError("B must be same size as A"))

    return _feast_symmetric_real(A, B, Emin, Emax, M0, fpm;
                                 solver=solver, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter,
                                 solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_scsrgvx!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                        Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}};
                        solver::Symbol = :direct,
                        solver_tol::Real = 0.0,
                        solver_maxiter::Int = 500,
                        solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_scsrgv!(A, B, Emin, Emax, M0, fpm;
                      solver=solver,
                      solver_tol=solver_tol,
                      solver_maxiter=solver_maxiter,
                      solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_scsrevx!(A::SparseMatrixCSC{T,Int},
                        Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_scsrev!(A, Emin, Emax, M0, fpm)
    end
end

function feast_hcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    ishermitian(A) || throw(ArgumentError("Matrix A must be Hermitian for feast_hcsrev!"))

    return _feast_hermitian_complex(A, nothing, Emin, Emax, M0, fpm;
                                   solver=solver, solver_tol=solver_tol,
                                   solver_maxiter=solver_maxiter,
                                   solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_hcsrevx!(A::SparseMatrixCSC{Complex{T},Int},
                        Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}};
                        solver::Symbol = :direct,
                        solver_tol::Real = 0.0,
                        solver_maxiter::Int = 500,
                        solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_hcsrev!(A, Emin, Emax, M0, fpm;
                      solver=solver, solver_tol=solver_tol,
                      solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_hcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         solver_tol::Real = 0.0,
                         solver_maxiter::Int = 500,
                         solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_hcsrev!(A, Emin, Emax, M0, fpm;
                         solver=:gmres, solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_hcsrevx!(A::SparseMatrixCSC{Complex{T},Int},
                          Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                          Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}};
                          solver_tol::Real = 0.0,
                          solver_maxiter::Int = 500,
                          solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_hcsrev!(A, Emin, Emax, M0, fpm;
                        solver_tol=solver_tol,
                        solver_maxiter=solver_maxiter,
                        solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_hcsrgv!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    size(B) == (N, N) || throw(ArgumentError("B must match the size of A"))
    ishermitian(A) || throw(ArgumentError("A must be Hermitian for feast_hcsrgv!"))
    ishermitian(B) || throw(ArgumentError("B must be Hermitian positive definite for feast_hcsrgv!"))

    return _feast_hermitian_complex(A, B, Emin, Emax, M0, fpm;
                                   solver=solver, solver_tol=solver_tol,
                                   solver_maxiter=solver_maxiter,
                                   solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_hcsrgvx!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                        Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}};
                        solver::Symbol = :direct,
                        solver_tol::Real = 0.0,
                        solver_maxiter::Int = 500,
                        solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_hcsrgv!(A, B, Emin, Emax, M0, fpm;
                      solver=solver, solver_tol=solver_tol,
                      solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_hcsrgv!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         solver_tol::Real = 0.0,
                         solver_maxiter::Int = 500,
                         solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_hcsrgv!(A, B, Emin, Emax, M0, fpm;
                         solver=:gmres, solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_hcsrgvx!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                          Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                          Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}};
                          solver_tol::Real = 0.0,
                          solver_maxiter::Int = 500,
                          solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_hcsrgv!(A, B, Emin, Emax, M0, fpm;
                        solver_tol=solver_tol,
                        solver_maxiter=solver_maxiter,
                        solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_gcsrgv!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    fpm = _feast_initial_parameters(fpm, initial_subspace)
    # Feast for sparse complex general eigenvalue problem
    # Solves: A*q = lambda*B*q where A and B are general sparse matrices
    
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))
    size(B) == (N, N) || throw(ArgumentError("B must be same size as A"))

    # Apply defaults FIRST before using any fpm values
    feastdefault!(fpm)
    fpm[42] == 1 && throw(ArgumentError("mixed_precision requires the serial dense solver"))

    # Check inputs
    check_feast_grci_input(N, M0, Emid, r, fpm)

    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice = solver_choice in (:direct, :gmres) ? solver_choice : :invalid
    solver_choice == :invalid &&
        throw(ArgumentError("Unsupported solver option '$solver'. Use :direct, :gmres, or :iterative."))
    solver_is_direct = solver_choice == :direct
    solver_is_iterative = !solver_is_direct
    solver_is_iterative && !FEAST_KRYLOV_AVAILABLE[] &&
        throw(ArgumentError("Krylov.jl is required for iterative FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    tol_value = solver_tol == 0.0 ? T(10.0^(-fpm[3])) : T(solver_tol)
    krylov_workspace = solver_choice === :gmres ? _feast_krylov_workspace(N, T, solver_restart, solver_tol == 0) : nothing
    rhs_buffer = Matrix{Complex{T}}(undef, N, M0)
    solve_buffers = _feast_factor_buffers(A, rhs_buffer, solver_is_direct)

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
    
    # Sparse linear solver workspace. fpm[10] = 0 keeps a single slot; the cache
    # is indexed by contour point (fpm[50]) rather than keyed by the complex
    # shift, so it cannot grow past the contour and float keys never collide.
    store_factors = fpm[10] == 1
    factor_cache = Vector{Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{ComplexF64, Int}}}()
    current_slot = 1

    # Persistent RCI state (must be reused across calls in the loop)
    grci_state = FeastGRCIState{T}()

    @views while true
        # Call Feast RCI kernel for general problems
        feast_grci!(ijob, N, Ze, workspace.work, workspace.workc,
                   workspace.zAq, workspace.zSq, fpm, epsout, loop,
                   Emid, r, M0, lambda_complex, q_complex,
                   mode, workspace.res, info; state=grci_state)
        
        if ijob[] == Int(Feast_RCI_FACTORIZE)
            # Factorize Ze*B - A for sparse matrices
            z = Ze[]
            if solver_is_direct
                # LU factorization for sparse matrix
                if isempty(factor_cache)
                    resize!(factor_cache, store_factors ? max(fpm[51], 1) : 1)
                    fill!(factor_cache, nothing)
                end
                current_slot = store_factors ? clamp(fpm[50], 1, length(factor_cache)) : 1
                try
                    if factor_cache[current_slot] === nothing
                        factor_cache[current_slot] = lu(z * B - A)
                    end
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Sparse general shifted factorization failed" shift=z exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
            end
            
        elseif ijob[] == Int(Feast_RCI_SOLVE)
            # The kernel restores the same active trial vectors at every node
            # in a sweep. Both shifted solvers preserve the cached B*Q.
            active = grci_state.active
            rhs = view(rhs_buffer, :, 1:active)
            workc_block = view(workspace.workc, :, 1:active)
            if fpm[50] == 1
                mul!(rhs, B, workc_block)
            end
            
            if solver_is_direct
                factor = factor_cache[current_slot]
                if factor === nothing
                    info[] = Int(Feast_ERROR_INTERNAL)
                    break
                end
                try
                    _feast_factor_solve!(workc_block, factor, rhs, solve_buffers, fpm[50] == 1)
                catch err
                    _feast_is_interrupt(err) && rethrow()
                    @debug "Sparse general shifted solve failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    break
                end
                store_factors || (factor_cache[1] = nothing)
            else
                success = solve_shifted_iterative!(workc_block, rhs,
                                                   A, B, Ze[],
                                                   _feast_inner_tol(solver_tol == 0, tol_value, _feast_new_probes(grci_state), N),
                                                   solver_maxiter, solver_restart; workspace=krylov_workspace,
                                                   trial=workc_block,
                                                   coupled=length(grci_state.search.parts))
                if !success
                    info[] = Int(Feast_ERROR_NO_CONVERGENCE)
                    break
                end
            end

        elseif ijob[] == Int(Feast_RCI_MULT_B)
            # Compute B * q (for forming reduced matrix zBq = Q^H * B * Q)
            M = mode[]
            mul!(view(workspace.workc, :, 1:M), B, view(q_complex, :, 1:M))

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

function feast_gcsrgvx!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}};
                        solver::Symbol = :direct,
                        solver_tol::Real = 0.0,
                        solver_maxiter::Int = 500,
                        solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_gcsrgv!(A, B, Emid, r, M0, fpm;
                      solver=solver, solver_tol=solver_tol,
                      solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_gcsrevx!(A::SparseMatrixCSC{Complex{T},Int},
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                        Zne::AbstractVector{Complex{TZ}},
                        Wne::AbstractVector{Complex{TW}};
                        solver::Symbol = :direct,
                        solver_tol::Real = 0.0,
                        solver_maxiter::Int = 500,
                        solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_gcsrev!(A, Emid, r, M0, fpm;
                      solver=solver, solver_tol=solver_tol,
                      solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_scsrgv_complex!(A::SparseMatrixCSC{Complex{T},Int},
                               B::SparseMatrixCSC{Complex{T},Int},
                               Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                               solver::Symbol = :direct,
                               solver_tol::Real = 0.0,
                               solver_maxiter::Int = 500,
                               solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    _check_complex_symmetric(A)
    _check_complex_symmetric(B)
    return _feast_sparse_complex_symmetric(A, B, Emid, r, M0, fpm;
                                           solver=solver, solver_tol=solver_tol,
                                           solver_maxiter=solver_maxiter,
                                           solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_scsrgvx_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                B::SparseMatrixCSC{Complex{T},Int},
                                Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                                Zne::AbstractVector{Complex{TZ}},
                                Wne::AbstractVector{Complex{TW}};
                                solver::Symbol = :direct,
                                solver_tol::Real = 0.0,
                                solver_maxiter::Int = 500,
                                solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_scsrgv_complex!(A, B, Emid, r, M0, fpm;
                              solver=solver, solver_tol=solver_tol,
                              solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function feast_scsrev_complex!(A::SparseMatrixCSC{Complex{T},Int},
                               Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                               solver::Symbol = :direct,
                               solver_tol::Real = 0.0,
                               solver_maxiter::Int = 500,
                               solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    _check_complex_symmetric(A)
    B = spdiagm(0 => fill(Complex{T}(1), size(A, 1)))
    return feast_scsrgv_complex!(A, B, Emid, r, M0, fpm;
                                 solver=solver, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_scsrevx_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                                Zne::AbstractVector{Complex{TZ}},
                                Wne::AbstractVector{Complex{TW}};
                                solver::Symbol = :direct,
                                solver_tol::Real = 0.0,
                                solver_maxiter::Int = 500,
                                solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_scsrev_complex!(A, Emid, r, M0, fpm;
                              solver=solver, solver_tol=solver_tol,
                              solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_scsrgv_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                 B::SparseMatrixCSC{Complex{T},Int},
                                 Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                                 solver_tol::Real = 0.0,
                                 solver_maxiter::Int = 500,
                                 solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_scsrgv_complex!(A, B, Emid, r, M0, fpm;
                                 solver=:gmres, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_scsrgvx_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                  B::SparseMatrixCSC{Complex{T},Int},
                                  Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                                  Zne::AbstractVector{Complex{TZ}},
                                  Wne::AbstractVector{Complex{TW}};
                                  solver_tol::Real = 0.0,
                                  solver_maxiter::Int = 500,
                                  solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_scsrgv_complex!(A, B, Emid, r, M0, fpm;
                                solver_tol=solver_tol,
                                solver_maxiter=solver_maxiter,
                                solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_scsrev_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                 Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                                 solver_tol::Real = 0.0,
                                 solver_maxiter::Int = 500,
                                 solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_scsrev_complex!(A, Emid, r, M0, fpm;
                                 solver=:gmres, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_scsrevx_complex!(A::SparseMatrixCSC{Complex{T},Int},
                                  Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                                  Zne::AbstractVector{Complex{TZ}},
                                  Wne::AbstractVector{Complex{TW}};
                                  solver_tol::Real = 0.0,
                                  solver_maxiter::Int = 500,
                                  solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_scsrev_complex!(A, Emid, r, M0, fpm;
                                solver_tol=solver_tol,
                                solver_maxiter=solver_maxiter,
                                solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_gcsrevx!(A::SparseMatrixCSC{Complex{T},Int},
                          Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                          Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}};
                          solver_tol::Real = 0.0,
                          solver_maxiter::Int = 500,
                          solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_gcsrev!(A, Emid, r, M0, fpm;
                        solver_tol=solver_tol,
                        solver_maxiter=solver_maxiter,
                        solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

function zifeast_gcsrgv!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                         solver_tol::Real = 0.0,
                         solver_maxiter::Int = 500,
                         solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_gcsrgv!(A, B, Emid, r, M0, fpm;
                         solver=:gmres, solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_gcsrgvx!(A::SparseMatrixCSC{Complex{T},Int}, B::SparseMatrixCSC{Complex{T},Int},
                          Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                          Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}};
                          solver_tol::Real = 0.0,
                          solver_maxiter::Int = 500,
                          solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        zifeast_gcsrgv!(A, B, Emid, r, M0, fpm;
                        solver_tol=solver_tol,
                        solver_maxiter=solver_maxiter,
                        solver_restart=solver_restart, initial_subspace=initial_subspace)
    end
end

# Iterative refinement for sparse problems
function feast_scsrgv_iterative!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                                 Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                                 max_iter::Union{Int,Nothing} = nothing) where T<:Real
    # Feast with iterative refinement for better accuracy. `max_iter` limits
    # the refinement loops of this call; without it, fpm[4] does.
    max_iter === nothing || max_iter > 0 ||
        throw(ArgumentError("max_iter must be a positive integer"))
    # Resolve defaults first: the tolerance below reads fpm[3], which is still
    # the -111 sentinel on a freshly initialized array.
    params = _feast_initial_parameters(fpm, nothing)
    max_iter === nothing || (params[4] = max_iter)

    return feast_scsrgv!(A, B, Emin, Emax, M0, params;
                         solver=:gmres,
                         solver_tol=10.0^(-params[3]),
                         solver_maxiter=400,
                         solver_restart=30)
end

function difeast_scsrgv!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         solver_tol::Real = 0.0,
                         solver_maxiter::Int = 500,
                         solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_scsrgv!(A, B, Emin, Emax, M0, fpm;
                         solver=:gmres,
                         solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter,
                         solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function difeast_scsrgvx!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                          Emin::T, Emax::T, M0::Int, fpm::Vector{Int},
                          Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}};
                          solver_tol::Real = 0.0,
                          solver_maxiter::Int = 500,
                          solver_restart::Int = 30, initial_subspace=nothing) where {T<:Real, TZ<:Real, TW<:Real}
    return feast_scsrgvx!(A, B, Emin, Emax, M0, fpm, Zne, Wne;
                          solver=:gmres,
                          solver_tol=solver_tol,
                          solver_maxiter=solver_maxiter,
                          solver_restart=solver_restart, initial_subspace=initial_subspace)
end

# --- Sparse polynomial FEAST ---------------------------------------------
function _feast_scale_poly_rows(C::SparseMatrixCSC, shifts)
    scaled = copy(C)
    vals, rows = nonzeros(scaled), rowvals(scaled)
    for k in eachindex(vals)
        vals[k] = _feast_scale_complex(vals[k], shifts[rows[k]])
    end
    return scaled
end

# Same first-companion linearization as the dense feast_pep!, but the d·N
# pencil is assembled from sparse blocks and handed to the sparse general
# solver — the coefficients are never densified.
function _feast_sparse_pep!(coeffs::Vector{SparseMatrixCSC{Complex{T},Int}}, d::Int,
                            Emid::Complex{T}, r::T, M0::Int,
                            fpm::Vector{Int}) where T<:Real
    N = _check_polynomial_coeffs(coeffs, d)
    CT = Complex{T}
    coeffs = _feast_equilibrate_polynomial(coeffs)

    # Balance first, as the dense feast_pep! does: solve for μ = λ/γ with
    # coefficients δγ^(k-1) A_k (see _feast_polynomial_balance).
    γ, exponents = _feast_polynomial_balance([T(norm(Ak)) for Ak in coeffs])

    # First companion form for P(λ) = A_1 + λA_2 + … + λ^d A_{d+1}:
    #   A_lin = [ 0 I … 0 ; … ; -A_1 … -A_d ],  B_lin = diag(I, …, I, A_{d+1})
    Iblk = sparse(one(CT) * I, N, N)
    bottom = reduce(hcat, [.-_feast_scale_complex.(coeffs[k], exponents[k]) for k in 1:d])
    A_lin = d > 1 ?
        vcat(hcat(spzeros(CT, (d - 1) * N, N), blockdiag(ntuple(_ -> Iblk, d - 1)...)),
             bottom) : bottom
    B_top = _feast_scale_complex.(coeffs[d + 1], exponents[d + 1])
    B_lin = d > 1 ? blockdiag(ntuple(_ -> Iblk, d - 1)..., B_top) : B_top

    result = _feast_with_scaled_contour(fpm, T, γ) do inner
        feast_gcsrgv!(A_lin, B_lin, Emid / γ, r / γ, M0 * d, inner)
    end

    # Eigenvectors of the original problem are the first N components.
    M = result.M
    polynomial = FeastGeneralResult{T}(γ .* result.lambda[1:M], result.q[1:N, 1:M], M,
                                       result.res[1:M], result.info, result.epsout,
                                       result.loop)
    return _feast_report(_feast_check_companion!(polynomial, coeffs, fpm), fpm, N, M0, Emid, r)
end

function feast_scsrpev!(A::Vector{SparseMatrixCSC{T,Int}}, d::Int,
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    length(A) == d + 1 || throw(ArgumentError("Need d+1 coefficient matrices"))
    # Widen values to complex but KEEP the sparse structure.
    coeffs = [SparseMatrixCSC{Complex{T},Int}(Ai) for Ai in A]
    return _feast_sparse_pep!(coeffs, d, Emid, r, M0, fpm)
end

function feast_scsrpevx!(A::Vector{SparseMatrixCSC{T,Int}}, d::Int,
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_scsrpev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_hcsrpev!(A::Vector{SparseMatrixCSC{Complex{T},Int}}, d::Int,
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    length(A) == d + 1 || throw(ArgumentError("Need d+1 coefficient matrices"))
    return _feast_sparse_pep!(A, d, Emid, r, M0, fpm)
end

function feast_hcsrpevx!(A::Vector{SparseMatrixCSC{Complex{T},Int}}, d::Int,
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_hcsrpev!(A, d, Emid, r, M0, fpm)
    end
end

function feast_gcsrpev!(A::Vector{SparseMatrixCSC{Complex{T},Int}}, d::Int,
                        Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int}) where T<:Real
    length(A) == d + 1 || throw(ArgumentError("Need d+1 coefficient matrices"))
    return _feast_sparse_pep!(A, d, Emid, r, M0, fpm)
end

function feast_gcsrpevx!(A::Vector{SparseMatrixCSC{Complex{T},Int}}, d::Int,
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    return with_custom_contour(fpm, Zne, Wne) do
        feast_gcsrpev!(A, d, Emid, r, M0, fpm)
    end
end

"""
    feast_sparse_matvec!(A_matvec!, B_matvec!, N, Emin, Emax, M0, fpm; kwargs...)

Matrix-free sparse-style FEAST using GMRES for shifted solves. The user supplies
real `A_matvec!` and `B_matvec!` callbacks; internally the shifted operator
splits complex vectors into real and imaginary work buffers so the callbacks do
not need to handle complex arithmetic themselves.

The real RCI kernel compresses the filtered subspace and forms the generalized
Rayleigh-Ritz pencil `Q' * A * Q`, `Q' * B * Q`; `A` and `B` need not commute.
The existing `gmres_rtol`, `gmres_atol`, `gmres_restart`, and `gmres_maxiter`
keywords control the inner solver. Inner non-convergence returns
`Feast_ERROR_NO_CONVERGENCE`.
"""
# The shifted solves are warm-started (`warm_start=true` below), so GMRES solves
# only for a correction that shrinks with the eigen-residual: the default
# relative tolerance of 1e-3 (`_feast_inner_tol`) does not cap the outer accuracy the
# way a fixed 1e-6 on the full right-hand side used to (near 1e-7). The stopping test is
# relative (`gmres_atol = 0`) so that it does not depend on the scale of B.
function feast_sparse_matvec!(A_matvec!::Function, B_matvec!::Function,
                             N::Int, Emin::T, Emax::T, M0::Int,
                             fpm::Vector{Int};
                             gmres_rtol::Union{Nothing,Real} = nothing,
                             gmres_atol::Real = zero(T),
                             gmres_restart::Int = 30,
                             gmres_maxiter::Int = 500) where T<:Real
    FEAST_KRYLOV_AVAILABLE[] ||
        throw(ArgumentError("Krylov.jl is required for matrix-free GMRES solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    feastdefault!(fpm)
    fpm[42] == 1 && throw(ArgumentError("mixed_precision requires the serial dense solver"))
    check_feast_srci_input(N, M0, Emin, Emax, fpm)

    # The shared RCI kernel builds Q' A Q and Q' B Q from a compressed basis.
    # Q' (zB-A)^-1 B Q is not symmetric for noncommuting A and B, so the old
    # symmetric contour-moment pencil was not a valid generalized projection.
    A_op = LinearOperator{T}(A_matvec!, (N,N); issymmetric=true)
    B_op = LinearOperator{T}(B_matvec!, (N,N); issymmetric=true)
    shifted = MatrixFreeShiftedOperator(N, zero(Complex{T}), A_matvec!, B_matvec!, T)
    rhs_scale = Ref(one(T))
    function scaled_shift_mul!(y, x)
        mul!(y, shifted, x)
        y ./= rhs_scale[]
        return y
    end
    scaled_shift = LinearOperator{Complex{T}}(scaled_shift_mul!, (N, N))
    rhs = Vector{Complex{T}}(undef, N)
    solve_failed = Ref(false)
    krylov_workspace = _feast_gmres_workspace(N, Complex{T}; memory=gmres_restart)
    inner_tol = Ref(gmres_rtol === nothing ? T(_FEAST_INNER_TOL) : T(gmres_rtol))
    function linear_solver(Y, z, X)
        shifted.z = z
        for j in axes(X, 2)
            copyto!(rhs, view(X, :, j))
            # Scale both sides of the correction equation so Krylov's absolute
            # breakdown tests work for small residuals and small pencils.
            s = norm(rhs)
            if iszero(s)
                fill!(view(Y, :, j), zero(Complex{T}))
                continue
            end
            rhs ./= s
            rhs_scale[] = s
            solve(rtol) = _feast_gmres!(krylov_workspace, scaled_shift, rhs;
                                        rtol, atol=T(gmres_atol) / s, itmax=gmres_maxiter)
            # The tolerance for random probes may be out of reach.
            solved = solve(inner_tol[]) ||
                     (gmres_rtol === nothing && inner_tol[] < _FEAST_INNER_TOL && solve(T(_FEAST_INNER_TOL)))
            if !solved
                solve_failed[] = true
                error("GMRES did not converge for column $j")
            end
            copyto!(view(Y, :, j), _feast_gmres_solution(krylov_workspace))
        end
    end
    # The status can still change below, so the summary waits until then.
    quiet = copy(fpm)
    quiet[1] = 0
    result = feast_matfree_srci!(A_op, B_op, (Emin,Emax), M0;
                                 fpm=quiet, linear_solver=linear_solver,
                                 inner_tolerance=gmres_rtol === nothing ? inner_tol : nothing,
                                 warm_start=true)
    # Keep this entry point's existing non-convergence status for inner failures.
    if solve_failed[]
        result = FeastResult{T,T}(result.lambda, result.q, result.M, result.res,
                                  Int(Feast_ERROR_NO_CONVERGENCE), result.epsout,
                                  result.loop)
    end
    return _feast_report(result, fpm, N, M0, Emin, Emax)
end

# Convenience wrapper for sparse matrices using GMRES
function feast_sparse_matvec!(A::SparseMatrixCSC{T,Int}, B::SparseMatrixCSC{T,Int},
                             Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                             gmres_rtol::Union{Nothing,Real} = nothing,
                             gmres_atol::Real = zero(T),
                             gmres_restart::Int = 30,
                             gmres_maxiter::Int = 500) where T<:Real
    # Wrapper that creates matvec functions from sparse matrices
    N = size(A, 1)
    
    # Define matrix-vector multiplication functions
    function A_matvec!(y::AbstractVector{T}, x::AbstractVector{T})
        mul!(y, A, x)
    end
    
    function B_matvec!(y::AbstractVector{T}, x::AbstractVector{T})
        mul!(y, B, x)
    end
    
    # Call the matrix-free version
    return feast_sparse_matvec!(A_matvec!, B_matvec!, N, Emin, Emax, M0, fpm;
                               gmres_rtol=gmres_rtol, gmres_atol=gmres_atol,
                               gmres_restart=gmres_restart, gmres_maxiter=gmres_maxiter)
end

# Utility functions for sparse matrix operations
function feast_sparse_info(A::SparseMatrixCSC)
    # Print information about sparse matrix
    N = size(A, 1)
    nnz_A = nnz(A)
    density = nnz_A / (N^2) * 100
    
    println("Sparse Matrix Information:")
    println("  Size: $(N) x $(N)")
    println("  Non-zeros: $(nnz_A)")
    # Use Printf for formatted percentage
    println("  Density: ", Printf.@sprintf("%.2f", density), "%")

    return (N, nnz_A, density)
end

# Standard eigenvalue problem variants (B = I)

function feast_scsrev!(A::SparseMatrixCSC{T,Int},
                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    # Feast for sparse real symmetric standard eigenvalue problem
    # Solves: A*q = lambda*q where A is symmetric
    # This is equivalent to feast_scsrgv! with B = I

    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))

    return _feast_symmetric_real(A, nothing, Emin, Emax, M0, fpm;
                                 solver=solver, solver_tol=solver_tol,
                                 solver_maxiter=solver_maxiter,
                                 solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function feast_gcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                       Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                       solver::Symbol = :direct,
                       solver_tol::Real = 0.0,
                       solver_maxiter::Int = 500,
                       solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    # Feast for sparse complex general standard eigenvalue problem
    # Solves: A*q = lambda*q where A is a general matrix
    # This is equivalent to feast_gcsrgv! with B = I

    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("A must be square"))

    # Create sparse identity matrix for B
    B = sparse(Complex{T}(1.0) * I, N, N)

    # Call generalized version with B = I
    return feast_gcsrgv!(A, B, Emid, r, M0, fpm;
                         solver=solver, solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end

function zifeast_gcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                         solver_tol::Real = 0.0,
                         solver_maxiter::Int = 500,
                         solver_restart::Int = 30, initial_subspace=nothing) where T<:Real
    return feast_gcsrev!(A, Emid, r, M0, fpm;
                         solver=:gmres, solver_tol=solver_tol,
                         solver_maxiter=solver_maxiter, solver_restart=solver_restart, initial_subspace=initial_subspace)
end
