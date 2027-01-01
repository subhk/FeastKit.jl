function _mpi_feast_complex_general!(A::AbstractMatrix{Complex{T}},
                                     B::Union{AbstractMatrix{Complex{T}},Nothing},
                                     Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                                     comm::MPI.Comm = MPI.COMM_WORLD,
                                     root::Int = 0,
                                     solver::Symbol = :direct,
                                     solver_tol::Real = 0.0,
                                     solver_maxiter::Int = 500,
                                     solver_restart::Int = 30) where T<:Real
    _mpi_check_communicator(comm, root)
    rank = MPI.Comm_rank(comm)
    N, solver_choice, tol, krylov_workspace = _mpi_complex_setup(
        A, B, (Emid, r), M0, fpm, comm, solver, solver_tol, solver_restart; general=true)
    # Only the root prints the summary that fpm[1] asks for.
    report(result) = rank == root ? _feast_report(result, fpm, N, M0, Emid, r) : result

    contour, custom_contour = _mpi_contour(T,fpm,Emid,r,root,comm; general=true)
    ne = length(contour.Zne)
    Zne_global, Wne_global = contour.Zne, contour.Wne
    keep = Vector{Bool}(undef, M0)

    mpi_state = MPIFeastState{T}(comm, MPI.Comm_rank(comm), MPI.Comm_size(comm),
                                 N, M0, ne, root)
    _mpi_distribute_complex_contour!(mpi_state, Zne_global, Wne_global)

    Q_basis = _mpi_trial_subspace(Complex{T}, N, M0, root, comm)

    # Direct solves cache local factors only when fpm[10] requests storage.
    # Iterative solves have nothing to cache.
    local_factors = solver_choice == :direct ?
        _mpi_factorize_contour(A,B,mpi_state.local_Zne,comm;store=fpm[10]==1) : nothing
    if solver_choice == :direct && local_factors === nothing
        return report(FeastGeneralResult{T}(Complex{T}[],zeros(Complex{T},N,0),0,T[],
            Int(Feast_ERROR_LAPACK),T(Inf),0))
    end
    # Every rank measures on the same broadcast basis; root's value is used.
    AQ = similar(Q_basis)
    BQ = similar(Q_basis)  # RHS during the sweep, B*Qo during Rayleigh-Ritz
    res_scale, B_is_identity = _mpi_residual_floor(A, B, Q_basis,
                                    _feast_residual_scale(Zne_global), root, comm; work=(AQ, BQ))
    res_scale === nothing && return report(FeastGeneralResult{T}(Complex{T}[],zeros(Complex{T},N,0),0,T[],
        solver_choice == :direct ? Int(Feast_ERROR_LAPACK) : Int(Feast_ERROR_NO_CONVERGENCE),
        T(Inf),0))
    # In-place solve buffer. Sparse factors are UMFPACK and always ComplexF64
    # (it promotes Float32 inputs); dense LU keeps Complex{T}.
    Y_loop = solver_choice === :direct && A isa AbstractSparseMatrix ?
        Matrix{Complex{promote_type(T, Float64)}}(undef, N, M0) : similar(Q_basis)

    Q_proj = similar(Q_basis)
    solutions = similar(Q_basis)
    solutions_tmp = similar(Q_basis)
    Ared = Matrix{Complex{T}}(undef, M0, M0)
    Bred = Matrix{Complex{T}}(undef, M0, M0)
    lambda_vec = Vector{Complex{T}}(undef, M0)
    lambda_tmp = similar(lambda_vec)
    perm = Vector{Int}(undef, M0)
    res_vec = zeros(T, M0)
    epsout_val = T(Inf)
    info_code = Int(Feast_SUCCESS)
    M_found = 0
    loop_count = 0

    # Only the root searches for eigenvectors the subspace may have missed.
    search = nothing
    started = _mpi_collective_try(comm) do
        if rank == root
            boundary = _feast_region_boundary(T, Emid, r, fpm)
            search = _FeastSearch(Zne_global, Wne_global, boundary)
            _feast_start_search!(search, Q_basis)
        end
    end
    started || return report(FeastGeneralResult{T}(Complex{T}[], zeros(Complex{T}, N, 0),
                                                    0, T[], Int(Feast_ERROR_LAPACK), T(Inf), 0))
    known = 0     # leading trial vectors that have a Ritz value
    coupled = 0   # leading trial vectors that only span the Ritz vectors inside
    for loop_idx in 0:fpm[4]
        loop_count = loop_idx
        local_success = false
        try
            if solver_choice == :direct
                # Apply each local resolvent to B*Q. General FEAST uses the
                # full contour, so the weight is Wne[e] (no factor 2).
                rhs = B_is_identity ? Q_basis : mul!(BQ, B, Q_basis)
                local_success = _mpi_local_projection!(Q_proj,local_factors,rhs,
                                                       mpi_state.local_Wne,Y_loop; scale=1)
            else
                inner_tol = _feast_inner_tol(solver_tol == 0, tol, M0 - known, N)
                local_success = _mpi_iterative_projection!(
                    Q_proj, Y_loop, BQ, A, B_is_identity ? nothing : B,
                    Q_basis, mpi_state.local_Zne, mpi_state.local_Wne,
                    inner_tol, solver_maxiter, solver_restart, krylov_workspace; coupled)
            end
        catch err
            @debug "MPI local general projection failed" exception=err
            local_success = false
        end
        if _mpi_success_count(local_success, comm) != MPI.Comm_size(comm)
            info_code = solver_choice == :direct ? Int(Feast_ERROR_LAPACK) : Int(Feast_ERROR_NO_CONVERGENCE)
            M_found = 0
            break
        end

        MPI.Allreduce!(Q_proj, +, comm)

        # Q_proj is the filtered image of the previous loop's Ritz vectors
        # (Q_basis); `solutions` still holds those pairs. The search can end with the
        # converged ones among them; any other is a spurious mixture of eigenvectors
        # from outside. The root decides and every rank follows.
        finished = _mpi_on_root(root, comm) do
            _feast_mark_converged!(keep, res_vec, lambda_vec, M_found, feast_tolerance(fpm, T),
                                   res_scale, search, N)
            return _feast_follow_probes!(search, Q_proj, Q_basis, view(lambda_vec, 1:known),
                                         view(res_vec, 1:M_found), keep, res_scale)
        end
        if finished === nothing
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        if something(finished)
            MPI.Bcast!(keep, root, comm)
            M_found = _feast_compact_pairs!(lambda_vec, solutions, res_vec, keep, M_found)
            epsout_val = M_found > 0 ? maximum(view(res_vec, 1:M_found)) : zero(T)
            info_code = _feast_exit_info(true, M_found, M0, N)
            break
        end
        M = 0
        block = _FeastRitzBlock{T}()   # only the root needs it
        success = _mpi_collective_try(comm) do
            # Orthonormalize the filtered subspace before the (non-Hermitian)
            # Rayleigh-Ritz: Ared = Qᴴ A Q, Bred = Qᴴ B Q. Fixes the rank-deficient
            # reduced pencil that made the raw-Q_proj path return garbage.
            Qo = _mpi_complex_basis!(solutions_tmp, AQ, Q_proj)
            mul!(AQ, A, Qo)
            mul!(Ared, adjoint(Qo), AQ)
            if B_is_identity
                # Qo orthonormal ⇒ Qᴴ B Q = I; skip the dense identity matmul.
                fill!(Bred, zero(Complex{T}))
                @inbounds for i in 1:size(Bred, 1)
                    Bred[i, i] = one(Complex{T})
                end
            else
                mul!(BQ, B, Qo)
                mul!(Bred, adjoint(Qo), BQ)
            end
            F = eigen(Ared, Bred)
            lambda_vec .= F.values
            if rank == root
                inside(λ) = custom_contour ? _feast_inside_custom_contour(Complex{T}(λ), contour) :
                                             feast_inside_gcontour(Complex{T}(λ), Emid, r; fpm=fpm)
                block = _feast_ritz_block(search, Qo, AQ, B_is_identity ? Qo : BQ, Ared, Bred,
                                          F.values, F.vectors, inside)
            end
            for idx in 1:M0
                mul!(view(solutions, :, idx), Qo, view(F.vectors, :, idx))
            end
            M = _feast_reorder_by_gcontour!(lambda_vec, solutions, perm,
                                            lambda_tmp, solutions_tmp,
                                            Emid, r, fpm, M0;
                                            contour=custom_contour ? contour : nothing)
            for j in 1:M0
                qj = view(solutions, :, j)
                nrm = norm(qj)
                nrm > 0 && (qj ./= nrm)
            end
        end
        if !success
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        M = MPI.Bcast(M, root, comm)
        if M == 0
            # No Ritz value inside the region. It is empty only if the search says
            # so; the root decides and every rank follows.
            verdict = _mpi_on_root(root, comm) do
                M0 == N || _feast_probes_explained(search, view(solutions, :, 1:0), lambda_vec,
                                                   res_vec, res_scale)
            end
            M_found = 0
            if verdict === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                break
            end
            empty = something(verdict)
            epsout_val = zero(T)
            if empty || loop_idx == fpm[4]
                info_code = empty ? Int(Feast_SUCCESS) : Int(Feast_ERROR_NO_CONVERGENCE)
                break
            end
            MPI.Bcast!(lambda_vec, root, comm)
            MPI.Bcast!(solutions, root, comm)
            trial = _mpi_next_trial!(search, block, Q_basis, solutions, lambda_vec, res_vec, 0,
                                     root, comm)
            if trial === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                break
            end
            _, known, coupled = trial
            continue
        end
        MPI.Bcast!(lambda_vec,root,comm)
        MPI.Bcast!(solutions,root,comm)
        if !mpi_compute_complex_residuals!(A, B_is_identity ? nothing : B,
                                           lambda_vec, solutions, res_vec, M, comm;
                                           scale=res_scale, residual=view(AQ, :, 1), Bq=view(BQ, :, 1))
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        epsout_val = maximum(view(res_vec,1:M))
        M_found = M
        decision = _mpi_on_root(root, comm) do
            done = _feast_general_converged(res_vec, lambda_vec, M, solutions, M0, M0,
                                            feast_tolerance(fpm, T), res_scale, search, block)
            (done, loop_idx == fpm[4])
        end
        if decision === nothing
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        converged, exhausted = something(decision)
        if converged || exhausted
            info_code = _feast_exit_info(converged,M,M0,N)
            break
        end
        trial = _mpi_next_trial!(search, block, Q_basis, solutions, lambda_vec, res_vec, M,
                                 root, comm)
        if trial === nothing
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        M_found, known, coupled = trial
    end

    M_found > 1 && feast_sort_general!(lambda_vec, solutions, res_vec, M_found)
    return report(FeastGeneralResult{T}(lambda_vec[1:M_found],
                                        solutions[:, 1:M_found], M_found,
                                        res_vec[1:M_found], info_code,
                                        epsout_val, loop_count))
end

# Prepare the trial vectors of the next sweep from the Ritz vectors in `solutions`, which
# every rank has. The root decides whether the search starts over with new probes, and
# whether the `block` is swept in place of the Ritz vectors inside.
function _mpi_next_trial!(search, block, Q_basis, solutions, lambda_vec, res_vec, M, root, comm)
    M0 = size(Q_basis, 2)
    trial = _mpi_on_root(root, comm) do
        M, known, _ = _feast_next_trial!(search, Q_basis, solutions, lambda_vec, res_vec, M, M0)
        swept = _feast_sweep_block!(search, Q_basis, solutions, block, M, M0)
        swept || copyto!(solutions, Q_basis)
        return M, known, swept ? M : 0
    end
    trial === nothing && return nothing
    M, known, coupled = something(trial)
    if known < M0
        MPI.Bcast!(solutions, root, comm)
        MPI.Bcast!(lambda_vec, root, comm)
        MPI.Bcast!(res_vec, root, comm)
    end
    MPI.Comm_rank(comm) == root || copyto!(Q_basis, solutions)
    coupled > 0 && MPI.Bcast!(Q_basis, root, comm)
    return M, known, coupled
end

function mpi_feast_gcsrgv!(A::SparseMatrixCSC{Complex{T},Int},
                           B::SparseMatrixCSC{Complex{T},Int},
                           Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                           kwargs...) where T<:Real
    return _mpi_feast_complex_general!(A, B, Emid, r, M0, fpm; kwargs...)
end

function mpi_feast_gcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                           Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                           kwargs...) where T<:Real
    return _mpi_feast_complex_general!(A, nothing, Emid, r, M0, fpm; kwargs...)
end

function mpi_feast_gegv!(A::Matrix{Complex{T}},
                         B::Matrix{Complex{T}},
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                         kwargs...) where T<:Real
    return _mpi_feast_complex_general!(A, B, Emid, r, M0, fpm; kwargs...)
end

function mpi_feast_geev!(A::Matrix{Complex{T}},
                         Emid::Complex{T}, r::T, M0::Int, fpm::Vector{Int};
                         kwargs...) where T<:Real
    return _mpi_feast_complex_general!(A, nothing, Emid, r, M0, fpm; kwargs...)
end
