# MPI sparse FeastKit
function mpi_feast_scsrgv!(A::SparseMatrixCSC{T,Int}, B::Union{SparseMatrixCSC{T,Int},Nothing},
                          Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                          comm::MPI.Comm = MPI.COMM_WORLD,
                          root::Int = 0) where T<:Real
    return _mpi_real_solve(A, B, Emin, Emax, M0, fpm, comm, root; initialize=false)
end

# Reduce the filtered block to the root for the sparse Rayleigh-Ritz step.
function _mpi_feast_sparse!(A::SparseMatrixCSC{T,Int}, B, Emin, Emax, M0, fpm, comm, root) where T
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    N = size(A, 1)
    # Only the root prints the summary that fpm[1] asks for.
    report(result) = rank == root ? _feast_report(result, fpm, N, M0, Emin, Emax) : result

    contour, custom = _mpi_contour(T,fpm,Emin,Emax,root,comm)
    offset = _feast_filter_offset(T, fpm, custom)
    ne = length(contour.Zne)
    Zne_global, Wne_global = contour.Zne, contour.Wne

    mpi_state = MPIFeastState{T}(comm, MPI.Comm_rank(comm), MPI.Comm_size(comm),
                                 N, M0, ne, root)
    _mpi_distribute_complex_contour!(mpi_state, Zne_global, Wne_global)

    eps_tolerance = feast_tolerance(fpm, T)
    max_loops = fpm[4]
    keep = Vector{Bool}(undef, M0)

    # Real trial basis, filtered subspace and reduced pencil, as in
    # mpi_feast_sygv!; only the shifted solves are complex.
    Q = _mpi_trial_subspace(T, N, M0, root, comm)
    active_dim = M0

    # Cache local shifts only when requested; otherwise factor them on demand.
    local_factors = _mpi_factorize_contour(A,B,mpi_state.local_Zne,comm;store=fpm[10]==1)
    local_factors === nothing && return report(FeastResult{T,T}(T[],zeros(T,N,0),0,T[],
        Int(Feast_ERROR_LAPACK),T(Inf),0))
    # Only the root needs the row norms for its endpoint tests.
    Q_filtered = similar(Q)
    BQm = similar(Q)
    rows = rank == root ? T[] : nothing
    res_scale, B_is_identity = _mpi_residual_floor(A, B, Q,
                                    _feast_residual_scale(Emin, Emax), root, comm;
                                    work=(Q_filtered, BQm), rows, share_rows=false)
    res_scale === nothing && return report(FeastResult{T,T}(T[],zeros(T,N,0),0,T[],
        Int(Feast_ERROR_LAPACK),T(Inf),0))

    Q_proj_local = Matrix{Complex{T}}(undef, N, M0)   # this rank's resolvent sum
    # UMFPACK factors are always ComplexF64 (it promotes Float32 inputs), so the
    # in-place solve buffer must match that eltype, not Complex{T}.
    Y_loop = Matrix{Complex{promote_type(T, Float64)}}(undef, N, M0)
    rhs = similar(Y_loop)
    lambda = zeros(T, M0)
    q = zeros(T, N, M0)
    res = zeros(T, M0)
    if rank == root
        q_basis = similar(Q)
        AQ = similar(Q)
        Sq = Matrix{T}(undef, M0, M0)   # Qᵀ A Q
        Aq = Matrix{T}(undef, M0, M0)   # Qᵀ B Q
        lambda_tmp = similar(lambda)
        perm = Vector{Int}(undef, M0)
        q_tmp = similar(q)
        residual_Aq = Vector{T}(undef, N)
        residual_Bq = Vector{T}(undef, N)
        residual = Vector{T}(undef, N)
    end

    epsout = T(Inf)
    info_code = Int(Feast_SUCCESS)
    loop_done = 0
    M_found = 0
    flags = Vector{Int}(undef, 4)   # [rank_r, M, status, info]; status: 0=continue 1=converged 2=stop
    epsbuf = Vector{T}(undef, 1)

    empty_dist = -one(T)   # root only
    # Loops are counted from 0 and fpm[4] refinements follow the first sweep,
    # as in the serial drivers.
    for loop in 0:max_loops
        loop_done = loop
        mpi_state.loop = loop

        # Distributed contour solves: each rank applies only its local resolvents.
        qblk = view(Q, :, 1:active_dim)
        bq = view(BQm, :, 1:active_dim)
        rhs_blk = view(rhs, :, 1:active_dim)
        qpl = view(Q_proj_local, :, 1:active_dim)
        qf = view(Q_filtered, :, 1:active_dim)
        Yv = view(Y_loop, :, 1:active_dim)
        success = try
            # B*Q in real arithmetic, widened once for the complex solves.
            copyto!(rhs_blk, B_is_identity ? qblk : mul!(bq, B, qblk))
            _mpi_local_projection!(qpl,local_factors,rhs_blk,mpi_state.local_Wne,Yv; scale=2)
        catch err
            @debug "MPI local projection preparation failed" exception=err
            false
        end
        if _mpi_success_count(success,comm) != nprocs
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end

        # Sum the partial filtered subspaces to ROOT ONLY. The reduced
        # Rayleigh-Ritz (QR compress + dense N×M0 work) then runs once on root
        # instead of being replicated on every rank (which contended for memory
        # bandwidth and capped scaling). Results are broadcast back. The
        # filtered subspace is the real part of the sum, so the ranks send real
        # parts, half the data. The reduce is in place: root's qf becomes the
        # global sum, no fresh buffer.
        @. qf = real(qpl)
        MPI.Reduce!(qf, +, root, comm)
        offset == zero(T) || (qf .+= offset .* qblk)

        rank_r = active_dim
        M = 0
        status = 0
        if rank == root
            try
                # qf is the filtered image of the previous loop's Ritz vectors:
                # classify them by filter response before a new Rayleigh-Ritz.
                kept = loop >= _FEAST_SPURIOUS_MIN_LOOPS ?
                    _feast_screen_spurious!(keep, qf, qblk, res,
                                            M_found, eps_tolerance, lambda, Zne_global,
                                            Wne_global; half=true, offset=offset,
                                            residual_scale=res_scale, interval=(Emin, Emax),
                                            sweeps=loop + 1, probes=M0) : nothing
                if kept !== nothing
                    M = _feast_compact_pairs!(lambda, q, res, keep, M_found)
                    epsout = M > 0 ? maximum(view(res, 1:M)) : zero(T)
                    status = 1
                else
                    rank_r = _feast_projection_basis!(q_basis, Q_filtered, active_dim; scratch=AQ)
                    if rank_r == 0
                        status = 2
                        info_code = Int(Feast_ERROR_NO_CONVERGENCE)
                    else
                        q_rank = view(q_basis, :, 1:rank_r)
                        AQ_r = view(AQ, :, 1:rank_r)
                        BQ_r = view(BQm, :, 1:rank_r)
                        Sq_r = view(Sq, 1:rank_r, 1:rank_r)
                        Aq_r = view(Aq, 1:rank_r, 1:rank_r)
                        mul!(AQ_r, A, q_rank)
                        mul!(Sq_r, transpose(q_rank), AQ_r)
                        _feast_symmetric_part!(Sq_r)
                        if B_is_identity
                            fill!(Aq_r, zero(T))
                            @inbounds for i in 1:rank_r
                                Aq_r[i, i] = one(T)
                            end
                        else
                            mul!(BQ_r, B, q_rank)
                            mul!(Aq_r, transpose(q_rank), BQ_r)
                            _feast_symmetric_part!(Aq_r)
                        end
                        local lambda_red, v_red
                        try
                            Fr = eigen(Symmetric(Sq_r), Symmetric(Aq_r))
                            lambda_red = Fr.values
                            v_red = Fr.vectors
                        catch err
                            (err isa PosDefException || err isa LinearAlgebra.LAPACKException ||
                             err isa SingularException) || rethrow(err)
                            Fr = eigen(Sq_r, Aq_r)
                            lambda_red = real.(Fr.values)
                            v_red = real.(Fr.vectors)
                        end
                        # Ritz vectors on the orthonormal basis.
                        mul!(view(q, :, 1:rank_r), q_rank, v_red)
                        copyto!(view(lambda, 1:rank_r), lambda_red)
                        M = _feast_reorder_by_interval!(lambda, q, perm, lambda_tmp, q_tmp,
                                                        Emin, Emax, rank_r; scale=res_scale,
                                                        pencil=(AQ_r, Aq_r, v_red, rows))
                        if M == 0
                            # No Ritz value in the interval. It is empty only
                            # once the subspace has settled outside it (see
                            # _feast_region_looks_empty); otherwise filter again.
                            empty, empty_dist = _feast_region_looks_empty(
                                view(lambda, 1:rank_r), (Emin + Emax) / 2,
                                (Emax - Emin) / 2, Zne_global, Wne_global, true,
                                empty_dist; offset=offset,
                                filtered_ratio=_feast_max_filter_gain(qf, qblk, active_dim),
                                complete_subspace=rank_r == N, trial=qblk, filtered=qf,
                                scale=res_scale, sweeps=loop + 1, probes=M0,
                                room=rank_r < M0)
                            epsout = zero(T)
                            if empty
                                status = 1
                            elseif loop == max_loops
                                status = 2
                                info_code = Int(Feast_ERROR_NO_CONVERGENCE)
                            else
                                status = 0
                            end
                        else
                            empty_dist = -one(T)
                            for j in 1:M
                                nrm = norm(view(q, :, j))
                                nrm > 0 && (view(q, :, j) ./= nrm)
                            end
                            feast_residual!(A, B_is_identity ? nothing : B, lambda, q, res, M,
                                            residual_Aq, residual_Bq, residual; scale=res_scale, interval=(Emin, Emax))
                            epsout = maximum(view(res, 1:M))
                            converged = _feast_interval_converged(
                                res, lambda, M, rank_r, N, eps_tolerance, res_scale,
                                (Emin, Emax), Zne_global, Wne_global, true, qblk, qf; offset, M0,
                                sweeps=loop + 1, probes=M0, vectors=q, rows)
                            status = converged ? 1 : 0
                        end
                    end
                end
            catch err
                status = 2
                info_code = Int(Feast_ERROR_LAPACK)
            end
            flags[1] = rank_r; flags[2] = M; flags[3] = status; flags[4] = info_code
        end

        # Broadcast the control word and residual before any rank can stop.
        MPI.Bcast!(flags, root, comm)
        rank_r = flags[1]; M = flags[2]; status = flags[3]; info_code = flags[4]
        epsbuf[1] = epsout
        MPI.Bcast!(epsbuf, root, comm)
        epsout = epsbuf[1]
        mpi_state.epsout = epsout
        if status == 2
            M_found = 0
            break
        end
        MPI.Bcast!(lambda, root, comm)
        MPI.Bcast!(q, root, comm)
        MPI.Bcast!(res, root, comm)
        M_found = M

        if status == 1
            mpi_state.converged = true
            mpi_state.info = _feast_exit_info(true, M, M0, N)
            feast_sort!(lambda, q, res, M)
            return report(FeastResult{T, T}(lambda[1:M], q[:, 1:M], M, res[1:M],
                                            mpi_state.info, epsout, loop))
        end

        active_dim = rank_r
        copyto!(view(Q, :, 1:active_dim), view(q, :, 1:active_dim))
    end

    if info_code == Int(Feast_SUCCESS)
        info_code = _feast_exit_info(false, M_found, M0, N)
    end
    mpi_state.info = info_code
    M = M_found
    M > 1 && feast_sort!(lambda, q, res, M)
    return report(FeastResult{T, T}(lambda[1:M], q[:, 1:M], M, res[1:M],
                                    info_code, epsout, loop_done))
end
