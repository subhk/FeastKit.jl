function _mpi_feast_complex_hermitian!(A::AbstractMatrix{Complex{T}},
                                       B::Union{AbstractMatrix{Complex{T}},Nothing},
                                       Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                                       comm::MPI.Comm = MPI.COMM_WORLD,
                                       root::Int = 0,
                                       solver::Symbol = :direct,
                                       solver_tol::Real = 0.0,
                                       solver_maxiter::Int = 500,
                                       solver_restart::Int = 30) where T<:Real
    _mpi_check_communicator(comm, root)
    rank = MPI.Comm_rank(comm)
    N, solver_choice, tol, krylov_workspace = _mpi_complex_setup(
        A, B, (Emin, Emax), M0, fpm, comm, solver, solver_tol, solver_restart)
    # Only the root prints the summary that fpm[1] asks for.
    report(result) = rank == root ? _feast_report(result, fpm, N, M0, Emin, Emax) : result

    contour, custom = _mpi_contour(T,fpm,Emin,Emax,root,comm)
    offset = _feast_filter_offset(T, fpm, custom)
    contour = _feast_complete_hermitian_contour(contour)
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
        return report(FeastResult{T,Complex{T}}(T[],zeros(Complex{T},N,0),0,T[],
            Int(Feast_ERROR_LAPACK),T(Inf),0))
    end
    # Every rank measures on the same broadcast basis; root's value is used.
    AQc = similar(Q_basis)
    BQc = similar(Q_basis)  # RHS during the sweep, B*Qo during Rayleigh-Ritz
    rows = T[]
    res_scale, B_is_identity = _mpi_residual_floor(A, B, Q_basis,
                                    _feast_residual_scale(Emin, Emax), root, comm;
                                    work=(AQc, BQc), rows)
    res_scale === nothing && return report(FeastResult{T,Complex{T}}(T[],zeros(Complex{T},N,0),0,T[],
        solver_choice == :direct ? Int(Feast_ERROR_LAPACK) : Int(Feast_ERROR_NO_CONVERGENCE),
        T(Inf),0))
    eps_tol = feast_tolerance(fpm, T)
    # In-place solve buffer. Sparse factors are UMFPACK and always ComplexF64
    # (it promotes Float32 inputs); dense LU keeps Complex{T}.
    Y_loop = solver_choice === :direct && A isa AbstractSparseMatrix ?
        Matrix{Complex{promote_type(T, Float64)}}(undef, N, M0) : similar(Q_basis)

    Aq_herm = Matrix{Complex{T}}(undef, M0, M0)
    Sq_herm = Matrix{Complex{T}}(undef, M0, M0)
    Q_proj = similar(Q_basis)
    solutions = similar(Q_basis)
    solutions_tmp = similar(Q_basis)
    lambda_vec = zeros(T, M0)
    lambda_tmp = similar(lambda_vec)
    perm = Vector{Int}(undef, M0)
    res_vec = zeros(T, M0)
    epsout_val = T(Inf)
    info_code = Int(Feast_SUCCESS)
    M_found = 0
    loop_count = 0

    empty_dist = -one(T)
    for loop_idx in 0:fpm[4]
        loop_count = loop_idx
        # Each rank solves its local contour points; only the partial filtered
        # subspace (complex) is needed. The reduced pencil is rebuilt from an
        # ORTHONORMAL basis below — what the old rank-deficient moment path lacked.
        local_success = false
        try
            if solver_choice == :direct
                rhs = B_is_identity ? Q_basis : mul!(BQc, B, Q_basis)
                local_success = _mpi_local_projection!(Q_proj,local_factors,rhs,
                                                       mpi_state.local_Wne,Y_loop)
            else
                inner_tol = _feast_inner_tol(solver_tol == 0, tol, loop_idx == 0 ? M0 : 0, N)
                local_success = _mpi_iterative_projection!(
                    Q_proj, Y_loop, BQc, A, B_is_identity ? nothing : B,
                    Q_basis, mpi_state.local_Zne, mpi_state.local_Wne,
                    inner_tol, solver_maxiter, solver_restart, krylov_workspace)
            end
        catch err
            @debug "MPI local Hermitian projection failed" exception=err
            local_success = false
        end
        if _mpi_success_count(local_success, comm) != MPI.Comm_size(comm)
            info_code = solver_choice == :direct ? Int(Feast_ERROR_LAPACK) : Int(Feast_ERROR_NO_CONVERGENCE)
            M_found = 0
            break
        end

        MPI.Allreduce!(Q_proj, +, comm)
        offset == zero(T) || (Q_proj .+= offset .* Q_basis)

        # Q_proj is the filtered image of the previous loop's Ritz vectors
        # (Q_basis); the root classifies them by filter response and every
        # rank follows. `solutions` still holds those pairs.
        if loop_idx >= _FEAST_SPURIOUS_MIN_LOOPS
            screened = _mpi_on_root(root, comm) do
                _feast_screen_spurious!(keep, Q_proj, Q_basis, res_vec, M_found,
                                        eps_tol, lambda_vec, Zne_global, Wne_global;
                                        offset=offset, residual_scale=res_scale, interval=(Emin, Emax),
                                        sweeps=loop_idx + 1, probes=M0)
            end
            if screened === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                M_found = 0
                break
            end
            if something(screened) !== nothing
                MPI.Bcast!(keep, root, comm)
                M_found = _feast_compact_pairs!(lambda_vec, solutions, res_vec, keep, M_found)
                epsout_val = M_found > 0 ? maximum(view(res_vec, 1:M_found)) : zero(T)
                info_code = M_found == 0 ? Int(Feast_SUCCESS) :
                            _feast_exit_info(true, M_found, M0, N)
                break
            end
        end

        M = 0
        success = _mpi_collective_try(comm) do
            # Orthonormalize the filtered subspace, then Hermitian Rayleigh-Ritz:
            # Sq = Qᴴ A Q, Aq = Qᴴ B Q. Orthonormality keeps the reduced pencil
            # well-conditioned even when the filtered subspace is rank deficient.
            Qo = _mpi_complex_basis!(solutions_tmp, AQc, Q_proj)
            mul!(AQc, A, Qo)
            mul!(Sq_herm, adjoint(Qo), AQc)
            if B_is_identity
                # Qo orthonormal ⇒ Qᴴ B Q = I; skip the dense identity matmul.
                fill!(Aq_herm, zero(Complex{T}))
                @inbounds for i in 1:size(Aq_herm, 1)
                    Aq_herm[i, i] = one(Complex{T})
                end
            else
                mul!(BQc, B, Qo)
                mul!(Aq_herm, adjoint(Qo), BQc)
            end
            F = try
                eigen(Hermitian(Sq_herm), Hermitian(Aq_herm))
            catch err
                eigen(Sq_herm, Aq_herm)
            end
            lambda_red = real.(F.values)
            v_red = F.vectors
            for idx in 1:M0
                mul!(view(solutions, :, idx), Qo, view(v_red, :, idx))
                lambda_vec[idx] = lambda_red[idx]
            end

            M = _feast_reorder_by_interval!(lambda_vec, solutions, perm,
                                             lambda_tmp, solutions_tmp,
                                             Emin, Emax, M0; scale=res_scale,
                                             pencil=(AQc, Aq_herm, v_red, rows))
            if M == 0
                return
            end
            for j in 1:M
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
            # No Ritz value inside the region. It is empty only once the
            # subspace has settled outside it (see _feast_region_looks_empty);
            # the root decides and every rank follows.
            verdict = _mpi_on_root(root, comm) do
                _feast_region_looks_empty(view(lambda_vec, 1:M0), (Emin + Emax) / 2, (Emax - Emin) / 2,
                                          Zne_global, Wne_global, false, empty_dist;
                                          offset=offset,
                                          filtered_ratio=_feast_max_filter_gain(Q_proj, Q_basis, M0),
                                          complete_subspace=M0 == N, trial=Q_basis, filtered=Q_proj,
                                          scale=res_scale, sweeps=loop_idx + 1, probes=M0)
            end
            M_found = 0
            if verdict === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                break
            end
            empty, empty_dist = something(verdict)
            epsout_val = zero(T)
            if empty || loop_idx == fpm[4]
                info_code = empty ? Int(Feast_SUCCESS) : Int(Feast_ERROR_NO_CONVERGENCE)
                break
            end
            MPI.Bcast!(solutions, root, comm)
            copyto!(Q_basis, solutions)
            continue
        end
        empty_dist = -one(T)
        MPI.Bcast!(lambda_vec,root,comm)
        MPI.Bcast!(solutions,root,comm)
        if !mpi_compute_complex_residuals!(A, B_is_identity ? nothing : B,
                                           lambda_vec, solutions, res_vec, M, comm;
                                           scale=res_scale, interval=(Emin, Emax), lambda_tmp,
                                           residual=view(AQc, :, 1), Bq=view(BQc, :, 1))
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        epsout_val = maximum(view(res_vec,1:M))
        M_found = M
        decision = _mpi_on_root(root, comm) do
            done = _feast_interval_converged(
                res_vec, lambda_vec, M, M0, N, eps_tol, res_scale, (Emin, Emax),
                Zne_global, Wne_global, false, Q_basis, Q_proj; offset, M0, sweeps=loop_idx + 1,
                probes=M0, vectors=solutions, rows)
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
        copyto!(Q_basis,solutions)
    end

    M_found > 1 && feast_sort!(lambda_vec, solutions, res_vec, M_found)
    return report(FeastResult{T, Complex{T}}(lambda_vec[1:M_found],
                                             solutions[:, 1:M_found], M_found,
                                             res_vec[1:M_found], info_code,
                                             epsout_val, loop_count))
end

function mpi_feast_hcsrgv!(A::SparseMatrixCSC{Complex{T},Int},
                           B::SparseMatrixCSC{Complex{T},Int},
                           Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                           kwargs...) where T<:Real
    return _mpi_feast_complex_hermitian!(A, B, Emin, Emax, M0, fpm; kwargs...)
end

function mpi_feast_hcsrev!(A::SparseMatrixCSC{Complex{T},Int},
                           Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                           kwargs...) where T<:Real
    return _mpi_feast_complex_hermitian!(A, nothing, Emin, Emax, M0, fpm; kwargs...)
end

function mpi_feast_hegv!(A::Matrix{Complex{T}},
                         B::Matrix{Complex{T}},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         kwargs...) where T<:Real
    return _mpi_feast_complex_hermitian!(A, B, Emin, Emax, M0, fpm; kwargs...)
end

function mpi_feast_heev!(A::Matrix{Complex{T}},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         kwargs...) where T<:Real
    return _mpi_feast_complex_hermitian!(A, nothing, Emin, Emax, M0, fpm; kwargs...)
end
