# Main MPI FeastKit interface
function mpi_feast_sygv!(A::AbstractMatrix{T}, B::Union{AbstractMatrix{T},Nothing},
                         Emin::T, Emax::T, M0::Int, fpm::Vector{Int};
                         comm::MPI.Comm = MPI.COMM_WORLD,
                         root::Int = 0,
                         use_threads::Bool = false) where T<:Real
    return _mpi_real_solve(A, B, Emin, Emax, M0, fpm, comm, root; initialize=true, use_threads)
end

function _mpi_real_solve(A, B, Emin, Emax, M0, fpm, comm, root;
                         initialize, use_threads=false)
    _mpi_check_communicator(comm, root; initialize)
    a, b = _mpi_setup(comm) do
        # Structured A can produce UMFPACK factors even for an uncached
        # solve. Normalize before choosing the solve buffer precision.
        pencil = FeastKit._feast_sparse_like(A) ? FeastKit._materialize_pencil(A, B) : (A, B)
        _mpi_check_inputs(pencil..., Emin, Emax, M0, fpm)
        pencil
    end
    if a isa SparseMatrixCSC && !use_threads
        return _mpi_feast_sparse!(a, b, Emin, Emax, M0, fpm, comm, root)
    end
    return _mpi_feast_real!(a, b, Emin, Emax, M0, fpm, comm, root, use_threads)
end

function _mpi_feast_real!(A::AbstractMatrix{T}, B, Emin, Emax, M0, fpm, comm, root, use_threads) where T
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    N = Base.size(A, 1)

    # Only the root prints the summary that fpm[1] asks for.
    report(result) = rank == root ? _feast_report(result, fpm, N, M0, Emin, Emax) : result

    # Generate integration contour (on root, then broadcast)
    contour, custom = _mpi_contour(T,fpm,Emin,Emax,root,comm)
    offset = _feast_filter_offset(T, fpm, custom)
    ne = length(contour.Zne)
    Zne_global, Wne_global = contour.Zne, contour.Wne

    # Create MPI state
    mpi_state = MPIFeastState{T}(comm, MPI.Comm_rank(comm), MPI.Comm_size(comm),
                                 N, M0, ne, root)

    # Distribute contour points
    for (i, global_idx) in enumerate(mpi_state.local_points)
        mpi_state.local_Zne[i] = Zne_global[global_idx]
        mpi_state.local_Wne[i] = Wne_global[global_idx]
    end

    eps_tolerance = feast_tolerance(fpm, T)
    max_loops = fpm[4]
    keep = Vector{Bool}(undef, M0)

    # Half-contour symmetry requires a real trial basis. Its full projector is
    # the real part of the doubled upper-half contribution. The basis, the
    # filtered subspace and the reduced pencil stay real, as in the serial
    # kernel; only the shifted solves are complex.
    Q = _mpi_trial_subspace(T, N, M0, root, comm)
    active_dim = M0

    # Each rank caches its local shifts, or factors them lazily when storage
    # is disabled. Contour work remains distributed in both modes.
    local_factors = _mpi_factorize_contour(A,B,mpi_state.local_Zne,comm;store=fpm[10]==1)
    local_factors === nothing && return report(FeastResult{T,T}(T[],zeros(T,N,0),0,T[],
        Int(Feast_ERROR_LAPACK),T(Inf),0))
    # Every rank measures on the same broadcast basis; root's value is used.
    AQ = similar(Q)
    BQm = similar(Q)
    rows = T[]
    res_scale, B_is_identity = _mpi_residual_floor(A, B, Q,
                                    _feast_residual_scale(Emin, Emax), root, comm;
                                    work=(AQ, BQm), rows)
    res_scale === nothing && return report(FeastResult{T,T}(T[],zeros(T,N,0),0,T[],
        Int(Feast_ERROR_LAPACK),T(Inf),0))

    # Scratch reused across loops. The reduced Rayleigh-Ritz problem mirrors the
    # serial kernel (pivoted-QR rank compression + symmetric-definite RR),
    # which the old moment-based MPI path lacked — that is why it returned wrong
    # eigenpairs for M0 larger than the number of eigenvalues in the interval.
    Q_proj_local = Matrix{Complex{T}}(undef, N, M0)   # this rank's resolvent sum
    Q_filtered = Matrix{T}(undef, N, M0)              # its real part, summed over ranks
    Y_loop = A isa AbstractSparseMatrix ?
        Matrix{Complex{promote_type(T,Float64)}}(undef,N,M0) : Matrix{Complex{T}}(undef,N,M0)
    rhs = similar(Y_loop)  # widen B*Q directly into the factor's precision
    q_basis = Matrix{T}(undef, N, M0)
    Sq = Matrix{T}(undef, M0, M0)   # Qᵀ A Q
    Aq = Matrix{T}(undef, M0, M0)   # Qᵀ B Q
    lambda = zeros(T, M0)
    q = zeros(T, N, M0)
    res = zeros(T, M0)
    lambda_tmp = similar(lambda)
    perm = Vector{Int}(undef, M0)
    q_tmp = similar(q)
    residual_Aq = Vector{T}(undef, N)
    residual_Bq = Vector{T}(undef, N)
    residual = Vector{T}(undef, N)

    epsout = T(Inf)
    info_code = Int(Feast_SUCCESS)
    loop_done = 0
    M_found = 0
    converged = false

    empty_dist = -one(T)
    # Loops are counted from 0 and fpm[4] refinements follow the first sweep,
    # as in the serial drivers.
    for loop in 0:max_loops
        loop_done = loop
        mpi_state.loop = loop

        # Each rank applies its local contour resolvents to the trial subspace,
        # then the partial filtered subspaces are summed across ranks. For dense
        # systems the per-loop solves are heavy and distribute well, so the
        # reduced Rayleigh-Ritz is left replicated on every rank (an Allreduce,
        # not root-only) — that scales better here than idling ranks on root.
        qblk = view(Q, :, 1:active_dim)
        bq = view(BQm, :, 1:active_dim)
        rhs_blk = view(rhs, :, 1:active_dim)
        qpl = view(Q_proj_local, :, 1:active_dim)
        qf = view(Q_filtered, :, 1:active_dim)
        Yv = view(Y_loop, :, 1:active_dim)
        success = try
            # B*Q in real arithmetic, widened once for the complex solves.
            copyto!(rhs_blk, B_is_identity ? qblk : mul!(bq, B, qblk))
            _mpi_local_projection!(qpl,local_factors,rhs_blk,mpi_state.local_Wne,Yv;
                                   scale=2,use_threads=use_threads)
        catch err
            @debug "MPI local projection preparation failed" exception=err
            false
        end
        if _mpi_success_count(success,comm) != nprocs
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        # The filtered subspace is the real part of the summed contributions,
        # so the ranks sum real parts: half the data of the complex sum. The
        # in-place Allreduce leaves the global sum on every rank.
        @. qf = real(qpl)
        # Let MPI.jl choose the addition operator. Native MPI_SUM has no
        # definition for the derived Float16 and ComplexF16 datatypes.
        MPI.Allreduce!(qf, +, comm)
        offset == zero(T) || (qf .+= offset .* qblk)

        # qf is the filtered image of the previous loop's Ritz vectors; the
        # root classifies them by filter response and every rank follows.
        if loop >= _FEAST_SPURIOUS_MIN_LOOPS
            screened = _mpi_on_root(root, comm) do
                _feast_screen_spurious!(keep, qf, qblk, res,
                                        M_found, eps_tolerance, lambda, Zne_global,
                                        Wne_global; half=true, offset=offset,
                                        residual_scale=res_scale, interval=(Emin, Emax),
                                        sweeps=loop + 1, probes=M0)
            end
            if screened === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                M_found = 0
                break
            end
            if something(screened) !== nothing
                MPI.Bcast!(keep, root, comm)
                M_found = _feast_compact_pairs!(lambda, q, res, keep, M_found)
                epsout = M_found > 0 ? maximum(view(res, 1:M_found)) : zero(T)
                converged = true
                break
            end
        end

        rank_r = 0
        M = 0
        success = _mpi_collective_try(comm) do
            rank_r = _feast_projection_basis!(q_basis, Q_filtered, active_dim; scratch=AQ)
            if rank_r == 0
                return
            end

            q_rank = view(q_basis, :, 1:rank_r)
            AQ_r = view(AQ, :, 1:rank_r)
            BQ_r = view(BQm, :, 1:rank_r)
            Sq_r = view(Sq, 1:rank_r, 1:rank_r)
            Aq_r = view(Aq, 1:rank_r, 1:rank_r)

            mul!(AQ_r, A, q_rank)
            mul!(Sq_r, transpose(q_rank), AQ_r)
            _feast_symmetric_part!(Sq_r)
            if B_is_identity
                # Orthonormal basis ⇒ Qᵀ B Q = I; skip the dense identity matmul.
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
                return
            end

            for j in 1:M
                nrm = norm(view(q, :, j))
                nrm > 0 && (view(q, :, j) ./= nrm)
            end

            feast_residual!(A, B_is_identity ? nothing : B, lambda, q, res, M,
                            residual_Aq, residual_Bq, residual; scale=res_scale, interval=(Emin, Emax))
            epsout = maximum(view(res, 1:M))
        end
        if !success
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        # Every rank uses the root's Ritz basis and termination decision.
        decision = _mpi_on_root(root, comm) do
            done = M > 0 && _feast_interval_converged(
                res, lambda, M, rank_r, N, eps_tolerance, res_scale, (Emin, Emax),
                Zne_global, Wne_global, true, qblk, qf; offset, M0, sweeps=loop + 1, probes=M0,
                vectors=q, rows)
            (rank_r, M, epsout, done)
        end
        if decision === nothing
            info_code = Int(Feast_ERROR_LAPACK)
            M_found = 0
            break
        end
        rank_r, M, epsout, converged = something(decision)
        if M == 0
            M_found = 0
            epsout = zero(T)
            rank_r == 0 && break
            # No Ritz value in the interval. It is empty only once the subspace
            # has settled outside it (see _feast_region_looks_empty); the root
            # decides and every rank follows.
            verdict = _mpi_on_root(root, comm) do
                _feast_region_looks_empty(view(lambda, 1:rank_r), (Emin + Emax) / 2,
                                          (Emax - Emin) / 2, Zne_global, Wne_global,
                                          true, empty_dist; offset=offset,
                                          filtered_ratio=_feast_max_filter_gain(qf, qblk, active_dim),
                                          complete_subspace=rank_r == N, trial=qblk, filtered=qf,
                                          scale=res_scale, sweeps=loop + 1, probes=M0,
                                          room=rank_r < M0)
            end
            if verdict === nothing
                info_code = Int(Feast_ERROR_LAPACK)
                break
            end
            empty, empty_dist = something(verdict)
            if empty || loop == max_loops
                converged = empty
                break
            end
            MPI.Bcast!(q, root, comm)
            active_dim = rank_r
            copyto!(view(Q, :, 1:active_dim), view(q, :, 1:active_dim))
            continue
        end
        empty_dist = -one(T)
        MPI.Bcast!(lambda,root,comm)
        MPI.Bcast!(q,root,comm)
        MPI.Bcast!(res,root,comm)
        M_found = M
        if converged
            info_code = _feast_exit_info(true,M,M0,N)
            break
        end
        active_dim = rank_r
        copyto!(view(Q,:,1:active_dim),view(q,:,1:active_dim))
    end

    if info_code == Int(Feast_SUCCESS)
        info_code = _feast_exit_info(converged, M_found, M0, N)
    end
    mpi_state.info = info_code
    mpi_state.converged = converged
    mpi_state.epsout = epsout
    M = M_found
    M > 1 && feast_sort!(lambda, q, res, M)
    return report(FeastResult{T, T}(lambda[1:M], q[:, 1:M], M, res[1:M],
                                    info_code, epsout, loop_done))
end
