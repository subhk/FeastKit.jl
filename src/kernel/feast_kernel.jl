# FEAST reverse-communication kernels.
#
# These functions implement the solver-neutral state machines. Callers provide
# storage-specific work for each ijob request: factorize a shifted system, solve
# it, multiply by A/B, and then re-enter the kernel with the same state object.

# FEAST's contract is that the trial subspace is wider than the number of
# eigenvalues in the search region. When every column of the converged subspace
# turns out to be an in-region Ritz pair, the region held at least M0 of them
# and there is no way to tell whether more were missed -- so the answer cannot
# be certified, however small its residual. Report that as `Feast_ERROR_M0`
# ("subspace too small") rather than as success or plain non-convergence, which
# is what Fortran FEAST does and what lets a caller retry with a larger M0.
@inline function _feast_exit_info(converged::Bool, M::Int, M0::Int, N::Int)
    # M0 == N is the exception: the trial subspace already spans the whole
    # space, so a full count is complete by construction and cannot be hiding
    # anything, however many eigenvalues the region holds.
    M >= M0 && M0 < N && return Int(Feast_ERROR_M0)
    return converged ? Int(Feast_SUCCESS) : Int(Feast_ERROR_NO_CONVERGENCE)
end

# The default starting block is already the deterministic probe block.
# With a supplied initial subspace the scale must still use random probes.
function _feast_scale_probes!(q, initial, fpm)
    if fpm[5] != 1 && size(q) == size(initial)
        return copyto!(q, initial)
    end
    return eltype(q) <: Real ? _feast_seeded_subspace!(q) : _feast_seeded_subspace_complex!(q)
end

# Retain the accurate pairs and replace the rest of a caller's subspace
# with independent probes. With no pairs left this is a fresh cold start.
function _feast_refill_seed!(state, lambda, q, res, M)
    M > 0 && _feast_save_seed_pairs!(state, lambda, q, res, M)
    if eltype(q) <: Real
        _feast_seeded_subspace!(state.Q0)
    else
        _feast_seeded_subspace_complex!(state.Q0)
    end
    copyto!(view(state.Q0, :, 1:M), view(q, :, 1:M))
    state.active = size(state.Q0, 2)
    if state isa FeastGRCIState
        state.known = M
        _feast_start_search!(state.search, view(state.Q0, :, (M + 1):state.active))
        state.checked_subspace = true
    else
        state.sweeps = 0
        state.checked_subspace = M == 0
        state.empty_dist = -one(eltype(res))
    end
end

# Screening can remove some or all of a seed's apparent eigenvalues before
# the ordinary residual phase gets a chance to verify the search space.
function _feast_probe_screened!(state, lambda, q, res, M, fpm, loop, Ze, ijob)
    (state.checked_subspace || state.seed_M > 0 || state.rank == size(q, 1) ||
     loop[] >= fpm[4]) && return false
    _feast_refill_seed!(state, lambda, q, res, M)
    if state isa FeastGRCIState
        state.swept_block = _feast_sweep_block!(state.search, state.Q0, state.Xr, state.block,
                                                M, state.active)
        fill!(q, zero(eltype(q)))  # accumulator for the next contour sweep
    else
        state.M = M
    end
    fpm[52] = M
    loop[] += 1
    Ze[] = state.Zne[1]
    ijob[] = Int(Feast_RCI_FACTORIZE)
    return true
end

# Real symmetric / Hermitian FEAST reverse-communication kernel.
#
# One refinement loop issues, in order:
#   FACTORIZE/SOLVE  ne times  -- apply the contour resolvent to the trial subspace
#   MULT_A, MULT_B             -- build the reduced pencil on the compressed basis
#   MULT_A, MULT_B             -- evaluate residuals of the Ritz pairs
# `state` carries the contour, the trial subspace, and which of the two
# MULT_A/MULT_B pairs is outstanding, so it must be the same object for every
# call in one loop.
@views function feast_srci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                            work::Matrix{T}, workc::Matrix{Complex{T}},
                            Aq::Matrix{T}, Sq::Matrix{T}, fpm::Vector{Int},
                            epsout::Ref{T}, loop::Ref{Int},
                            Emin::T, Emax::T, M0::Int,
                            lambda::Vector{T}, q::Matrix{T}, mode::Ref{Int},
                            res::Vector{T}, info::Ref{Int};
                            state::FeastSRCIState{T} = FeastSRCIState{T}()) where T<:Real

    # mode is an output: publish a count only when issuing a multiply or
    # returning Ritz pairs. Early exits must not leak the previous job's rank.
    mode[] = 0

    if ijob[] == -1  # Initialization
        feastdefault!(fpm)

        info[] = Int(Feast_SUCCESS)

        if N <= 0
            info[] = Int(Feast_ERROR_N)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if M0 <= 0 || M0 > N
            info[] = Int(Feast_ERROR_M0)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if Emin >= Emax
            info[] = Int(Feast_ERROR_EMIN_EMAX)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        contour = feast_get_custom_contour(T, fpm)
        state.offset = _feast_filter_offset(T, fpm, contour !== nothing)
        if contour === nothing
            contour = feast_contour(Emin, Emax, fpm)
        end

        # Cache the contour and per-call work arrays in explicit state. Older
        # implementations relied on global dictionaries keyed by objectid, which
        # made nested and threaded RCI calls fragile.
        state.Zne = copy(contour.Zne)
        state.Wne = copy(contour.Wne)
        state.ne = length(contour.Zne)
        state.e = 1
        state.phase = FEAST_PHASE_IDLE
        state.rank = 0
        state.M = 0
        state.active = M0
        state.checked_subspace = fpm[5] != 1
        state.res_scale = _feast_residual_scale(Emin, Emax)
        state.keep = Vector{Bool}(undef, M0)
        state.empty_dist = -one(T)
        state.sweeps = 0
        state.seed_M = 0
        state.initialized = true

        # Store state in fpm array
        fpm[50] = 1
        fpm[51] = length(contour.Zne)
        fpm[52] = 0
        fpm[53] = 1

        loop[] = 0

        # The RCI contract expects callers to pass reusable buffers; reset all
        # observable outputs on init so repeated solves start from a clean slate.
        fill!(Aq, zero(T))
        fill!(Sq, zero(T))
        fill!(lambda, zero(T))
        fill!(q, zero(T))
        fill!(res, zero(T))
        fill!(workc, zero(Complex{T}))

        if fpm[5] == 1
            # User-provided initial subspace: normalize columns
            fallback_rng = MersenneTwister(hash((N, M0, :fallback)))
            for j in 1:M0
                if norm(work[:, j]) > 0
                    work[:, j] ./= norm(work[:, j])
                else
                    for i in 1:N
                        work[i, j] = randn(fallback_rng, T)
                    end
                    work[:, j] ./= norm(work[:, j])
                end
            end
        else
            # Deterministic seeded random subspace for reproducibility
            _feast_seeded_subspace!(view(work, :, 1:M0))
        end

        state.Q0 = copy(work[:, 1:M0])
        state.Q_proj = zeros(Complex{T}, N, M0)
        state.Qb = Matrix{T}(undef, N, M0)
        state.AQ = Matrix{T}(undef, N, M0)
        state.perm = Vector{Int}(undef, M0)
        state.q_tmp = Matrix{T}(undef, N, M0)
        state.lambda_tmp = Vector{T}(undef, M0)
        state.residual = Vector{T}(undef, N)

        # Measure the spectral scale of the pencil before the first sweep:
        # MULT_A then MULT_B on random probes in q.
        _feast_scale_probes!(q, state.Q0, fpm)
        state.phase = FEAST_PHASE_SCALE_A
        mode[] = M0
        ijob[] = Int(Feast_RCI_MULT_A)
        return
    end

    if ijob[] == Int(Feast_RCI_DONE)
        state.initialized = false
        state.phase = FEAST_PHASE_IDLE
        return
    end

    # Every job other than init continues a loop that init started. A fresh
    # state object here means the caller forgot to thread the same `state`
    # through the loop, which used to fail silently with M = 0.
    if !state.initialized
        throw(ArgumentError(
            "feast_srci! called with ijob=$(ijob[]) on an uninitialized state. " *
            "Pass the same `state=FeastSRCIState{T}()` object to every call in " *
            "one RCI loop, and start the loop with ijob[] = -1."))
    end

    if ijob[] == Int(Feast_RCI_FACTORIZE)
        # After the caller factorizes Ze*B - A, feed the current trial subspace
        # into work and request the shifted solve.
        ijob[] = Int(Feast_RCI_SOLVE)
        active = state.active
        copyto!(view(work, :, 1:active), view(state.Q0, :, 1:active))
        # Columns past the active block are stale from an earlier loop; zero
        # them so a caller that solves all M0 right-hand sides cannot trip over
        # leftover Inf/NaN.
        active < M0 && fill!(view(work, :, (active + 1):M0), zero(T))
        return
    end

    if ijob[] == Int(Feast_RCI_SOLVE)
        Zne = state.Zne
        Wne = state.Wne
        e = state.e
        ne = state.ne
        active = state.active

        Q_proj = state.Q_proj

        # Reset the accumulator at the start of each contour sweep. Every point
        # adds a weighted resolvent contribution to the spectral projector.
        if e == 1
            fill!(Q_proj, zero(Complex{T}))
        end

        weight = 2 * Wne[e]  # Account for conjugate half-contour
        Q_proj[:, 1:active] .+= weight .* workc[:, 1:active]

        fpm[50] = e + 1  # Store incremented counter in fpm
        state.e = e + 1

        if e < ne
            Ze[] = Zne[e+1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        fpm[50] = 1  # Reset for next refinement loop
        state.e = 1
        state.sweeps == 0 && (state.probes = _feast_new_probes(state))
        state.sweeps += 1

        # The omitted conjugate half of the contour contributes the conjugate of
        # what was accumulated, so the full projector is the real part.
        Q_proj_real = view(state.q_tmp, :, 1:active)
        offset = state.offset
        @inbounds for j in 1:active, i in 1:N
            Q_proj_real[i, j] = real(Q_proj[i, j]) + offset * state.Q0[i, j]
        end
        state.max_filter_gain = state.M == 0 ? _feast_max_filter_gain(Q_proj_real, state.Q0, active) : T(Inf)

        # The sweep has just filtered the previous loop's Ritz vectors (the
        # leading state.M columns of Q0 are its in-region pairs), so their
        # filter response now separates genuine pairs from spurious ones.
        if loop[] >= _FEAST_SPURIOUS_MIN_LOOPS
            kept = _feast_screen_spurious!(state.keep, Q_proj_real, state.Q0, res,
                                           state.M, feast_tolerance(fpm, T),
                                           lambda, Zne, Wne; half=true, offset=state.offset,
                                           residual_scale=state.res_scale, interval=(Emin, Emax),
                                           active, sweeps=state.sweeps, probes=state.probes)
            if kept !== nothing
                # q, lambda and res still hold the previous loop's pairs.
                M = _feast_compact_pairs!(lambda, q, res, state.keep, state.M)
                _feast_probe_screened!(state, lambda, q, res, M, fpm, loop, Ze, ijob) && return
                verified = state.checked_subspace || state.rank == N
                M, converged = _feast_seed_check_result!(lambda, q, res, M, verified, state)
                feast_sort!(lambda, q, res, M)
                epsout[] = M > 0 ? maximum(view(res, 1:M)) : zero(T)
                fpm[52] = M
                mode[] = M
                info[] = _feast_exit_info(converged, M, M0, N)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end
        end

        # Rank-compress before Rayleigh-Ritz. Without this an M0 larger than the
        # number of eigenvalues in the interval yields a rank-deficient pencil
        # and spurious Ritz pairs.
        rank = _feast_projection_basis!(state.Qb, state.q_tmp, active; scratch=state.AQ)
        if rank == 0
            info[] = Int(Feast_ERROR_NO_CONVERGENCE)
            ijob[] = Int(Feast_RCI_DONE)
            fpm[53] = 0
            state.initialized = false
            return
        end
        state.rank = rank

        # Hand the orthonormal basis to the caller for A*Qb, then B*Qb.
        copyto!(view(q, :, 1:rank), view(state.Qb, :, 1:rank))
        state.phase = FEAST_PHASE_PROJECT_A
        mode[] = rank
        ijob[] = Int(Feast_RCI_MULT_A)
        return
    end

    if ijob[] == Int(Feast_RCI_MULT_A)
        rank = state.rank

        if state.phase == FEAST_PHASE_SCALE_A
            # work holds A*R for the probes R in q; keep ||A R|| until B*R.
            state.res_scale = norm(view(work, :, 1:M0))
            _feast_probe_row_norms!(state.row_norms, view(work, :, 1:M0))
            state.phase = FEAST_PHASE_SCALE_B
            mode[] = M0
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        if state.phase == FEAST_PHASE_PROJECT_A
            # work holds A*Qb: form the reduced stiffness block Qb' A Qb.
            Aq_block = view(Aq, 1:rank, 1:rank)
            mul!(Aq_block, transpose(view(state.Qb, :, 1:rank)),
                 view(work, :, 1:rank))
            _feast_symmetric_part!(Aq_block)
            copyto!(view(state.AQ, :, 1:rank), view(work, :, 1:rank))

            copyto!(view(q, :, 1:rank), view(state.Qb, :, 1:rank))
            state.phase = FEAST_PHASE_PROJECT_B
            mode[] = rank
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        if state.phase == FEAST_PHASE_RESIDUAL_A
            # work holds A*q for the current Ritz vectors; stash it while the
            # caller computes B*q.
            M = state.M
            copyto!(view(state.AQ, :, 1:M), view(work, :, 1:M))
            state.phase = FEAST_PHASE_RESIDUAL_B
            mode[] = M
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        throw(ArgumentError("feast_srci!: MULT_A received in unexpected phase $(state.phase)"))
    end

    if ijob[] == Int(Feast_RCI_MULT_B)
        if state.phase == FEAST_PHASE_SCALE_B
            # work holds B*R: the residual floor is ||A R|| / ||B R||, or the
            # interval magnitude when the probes give no usable scale.
            bnorm = norm(view(work, :, 1:M0))
            σ = bnorm > zero(T) ? state.res_scale / bnorm : zero(T)
            state.res_scale = _feast_residual_floor(isfinite(σ) ? σ : zero(T),
                                                    _feast_residual_scale(Emin, Emax))
            fill!(q, zero(T))
            state.phase = FEAST_PHASE_IDLE
            Ze[] = state.Zne[1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        if state.phase == FEAST_PHASE_PROJECT_B
            rank = state.rank
            Aq_block = view(Aq, 1:rank, 1:rank)
            Sq_block = view(Sq, 1:rank, 1:rank)

            # work holds B*Qb: form the reduced mass block Qb' B Qb.
            mul!(Sq_block, transpose(view(state.Qb, :, 1:rank)),
                 view(work, :, 1:rank))
            _feast_symmetric_part!(Sq_block)

            local lambda_red, v_red
            try
                # Symmetric-definite reduced pencil Aq*v = lambda*Sq*v.
                F = eigen(Symmetric(Aq_block), Symmetric(Sq_block))
                lambda_red = F.values
                v_red = F.vectors
            catch err
                _feast_is_interrupt(err) && rethrow()
                if err isa PosDefException || err isa LinearAlgebra.LAPACKException ||
                   err isa SingularException
                    @debug "Symmetric-definite reduced pencil failed; using the general solver" exception=err
                    try
                        F = eigen(Aq_block, Sq_block)
                        lambda_red = real.(F.values)
                        v_red = real.(F.vectors)
                    catch err2
                        _feast_is_interrupt(err2) && rethrow()
                        @debug "Reduced eigenproblem failed" exception=err2
                        info[] = Int(Feast_ERROR_LAPACK)
                        ijob[] = Int(Feast_RCI_DONE)
                        fpm[53] = 0
                        state.initialized = false
                        return
                    end
                else
                    @debug "Reduced eigenproblem failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    ijob[] = Int(Feast_RCI_DONE)
                    fpm[53] = 0
                    state.initialized = false
                    return
                end
            end

            # Keep x = Qb*v until the endpoint quotient has been evaluated.
            mul!(view(q, :, 1:rank), view(state.Qb, :, 1:rank), v_red)
            copyto!(view(lambda, 1:rank), view(lambda_red, 1:rank))

            M = _feast_reorder_by_interval!(lambda, q, state.perm,
                                            state.lambda_tmp, state.q_tmp,
                                            Emin, Emax, rank; scale=state.res_scale,
                                            pencil=(state.AQ, Sq_block, v_red, state.row_norms))
            for j in 1:rank
                nrm = norm(view(q, :, j))
                nrm > 0 && (view(q, :, j) ./= nrm)
            end
            fpm[52] = M
            state.M = M

            if M == 0
                if !state.checked_subspace && state.seed_M == 0 && loop[] < fpm[4]
                    # A user seed can miss the region's eigenvectors entirely.
                    # Probe once with independent vectors before concluding
                    # that the region is empty.
                    _feast_seeded_subspace!(state.Q0)
                    state.sweeps = 0
                    state.active = M0
                    state.checked_subspace = true
                    loop[] += 1
                    fill!(Aq, zero(T))
                    fill!(Sq, zero(T))
                    state.phase = FEAST_PHASE_IDLE
                    state.e = 1
                    fpm[50] = 1
                    Ze[] = state.Zne[1]
                    ijob[] = Int(Feast_RCI_FACTORIZE)
                    return
                end
                # No Ritz value of the filtered subspace lies in the interval.
                # That is a complete answer once the subspace has settled on
                # out-of-interval eigenvectors; until then, keep filtering.
                empty, state.empty_dist = _feast_region_looks_empty(
                    view(lambda, 1:rank), (Emin + Emax) / 2, (Emax - Emin) / 2,
                    state.Zne, state.Wne, true, state.empty_dist; offset=state.offset,
                    filtered_ratio=state.max_filter_gain, complete_subspace=rank == N,
                    trial=state.Q0, filtered=state.Q_proj, scale=state.res_scale,
                    sweeps=state.sweeps, probes=state.probes, room=rank < M0)
                if !empty && loop[] < fpm[4]
                    loop[] += 1
                    fill!(Aq, zero(T))
                    fill!(Sq, zero(T))
                    state.active = rank
                    copyto!(view(state.Q0, :, 1:rank), view(q, :, 1:rank))
                    state.phase = FEAST_PHASE_IDLE
                    state.e = 1
                    fpm[50] = 1
                    Ze[] = state.Zne[1]
                    ijob[] = Int(Feast_RCI_FACTORIZE)
                    return
                end
                if state.seed_M > 0
                    # A seed check that lost every pair reports the pairs it checked.
                    M = _feast_restore_seed_pairs!(lambda, q, res, state)
                    feast_sort!(lambda, q, res, M)
                    epsout[] = maximum(view(res, 1:M))
                    mode[] = M
                    fpm[52] = M
                    info[] = _feast_exit_info(false, M, M0, N)
                else
                    epsout[] = zero(T)
                    verified = state.checked_subspace || rank == N
                    info[] = _feast_exit_info(empty && verified, M, M0, N)
                end
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.phase = FEAST_PHASE_IDLE
                state.initialized = false
                return
            end
            state.empty_dist = -one(T)

            state.phase = FEAST_PHASE_RESIDUAL_A
            mode[] = M
            ijob[] = Int(Feast_RCI_MULT_A)
            return
        end

        if state.phase == FEAST_PHASE_RESIDUAL_B
            # state.AQ holds A*q and work holds B*q for the same Ritz vectors,
            # so the residual is the true generalized one.
            M = state.M
            residual = state.residual
            AQ = state.AQ
            for j in 1:M
                lambda[j] = _feast_interval_quotient(lambda[j], view(q, :, j), view(AQ, :, j),
                                                      view(work, :, j), (Emin, Emax),
                                                      state.res_scale)
                @inbounds for i in 1:N
                    residual[i] = AQ[i, j] - lambda[j] * work[i, j]
                end
                res[j] = _feast_scaled_residual(residual, view(work, :, j), lambda[j],
                                                state.res_scale)
            end
            epsout[] = maximum(res[1:M])
            state.phase = FEAST_PHASE_IDLE

            maxloop = fpm[4]
            converged = _feast_interval_converged(res, lambda, M, state.rank, N, feast_tolerance(fpm, T),
                                                  state.res_scale, (Emin, Emax), state.Zne, state.Wne, true,
                                                  state.Q0, state.Q_proj; offset=state.offset,
                                                  vectors=q, rows=state.row_norms,
                                                  M0, sweeps=state.sweeps, probes=state.probes)
            converged, check_subspace = _feast_seed_check!(state, converged, M, M0, N)

            if converged || loop[] >= maxloop
                M, converged = _feast_seed_check_result!(lambda, q, res, M, converged, state)
                epsout[] = maximum(view(res, 1:M))
                fpm[52] = M
                feast_sort!(lambda, q, res, M)
                mode[] = M
                # Running out of refinement loops is not success: report it so
                # callers can distinguish a converged answer from a truncated one.
                info[] = _feast_exit_info(converged, M, M0, N)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0  # Clear initialization flag
                state.initialized = false
                return
            end

            loop[] += 1
            fill!(Aq, zero(T))
            fill!(Sq, zero(T))

            if check_subspace
                _feast_refill_seed!(state, lambda, q, res, M)
            else
                # Restart from the Ritz vectors spanning the compressed subspace.
                state.active = state.rank
                copyto!(view(state.Q0, :, 1:state.rank), view(q, :, 1:state.rank))
            end

            state.e = 1
            fpm[50] = 1  # Reset integration point counter
            Ze[] = state.Zne[1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        throw(ArgumentError("feast_srci!: MULT_B received in unexpected phase $(state.phase)"))
    end

    state.initialized = false
    error("FEAST RCI kernel: Invalid job code ijob=$(ijob[]). " *
          "Expected: -1 (init), $(Int(Feast_RCI_FACTORIZE)) (factorize), " *
          "$(Int(Feast_RCI_SOLVE)) (solve), $(Int(Feast_RCI_MULT_A)) (mult_a), " *
          "$(Int(Feast_RCI_MULT_B)) (mult_b), or $(Int(Feast_RCI_DONE)) (done)")
end


function feast_srcix!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      Aq::Matrix{T}, Sq::Matrix{T}, fpm::Vector{Int},
                      epsout::Ref{T}, loop::Ref{Int}, Emin::T, Emax::T, M0::Int,
                      lambda::Vector{T}, q::Matrix{T}, mode::Ref{Int},
                      res::Vector{T}, info::Ref{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}};
                      state::FeastSRCIState{T} = FeastSRCIState{T}()) where {T<:Real, TZ<:Real, TW<:Real}
    with_custom_contour(fpm, Zne, Wne) do
        feast_srci!(ijob, N, Ze, work, workc, Aq, Sq, fpm, epsout, loop,
                    Emin, Emax, M0, lambda, q, mode, res, info; state=state)
    end
end

function feast_hrcix!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      zAq::Matrix{Complex{T}}, zSq::Matrix{Complex{T}}, fpm::Vector{Int},
                      epsout::Ref{T}, loop::Ref{Int}, Emin::T, Emax::T, M0::Int,
                      lambda::Vector{T}, q::Matrix{Complex{T}}, mode::Ref{Int},
                      res::Vector{T}, info::Ref{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}};
                      state::FeastHRCIState{T} = FeastHRCIState{T}()) where {T<:Real, TZ<:Real, TW<:Real}
    with_custom_contour(fpm, Zne, Wne) do
        feast_hrci!(ijob, N, Ze, work, workc, zAq, zSq, fpm, epsout, loop,
                    Emin, Emax, M0, lambda, q, mode, res, info; state=state)
    end
end

function feast_grcix!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      Aq::Matrix{Complex{T}}, Sq::Matrix{Complex{T}}, fpm::Vector{Int},
                      epsout::Ref{T}, loop::Ref{Int}, Emid::Complex{T}, r::T, M0::Int,
                      lambda::Vector{Complex{T}}, q::Matrix{Complex{T}}, mode::Ref{Int},
                      res::Vector{T}, info::Ref{Int},
                      Zne::AbstractVector{Complex{TZ}},
                      Wne::AbstractVector{Complex{TW}};
                      state::FeastGRCIState{T} = FeastGRCIState{T}()) where {T<:Real, TZ<:Real, TW<:Real}
    with_custom_contour(fpm, Zne, Wne) do
        feast_grci!(ijob, N, Ze, work, workc, Aq, Sq, fpm, epsout, loop,
                    Emid, r, M0, lambda, q, mode, res, info; state=state)
    end
end

"""
    ifeast_srci!(...)

Iterative-FEAST-compatible RCI entry point for real symmetric problems. The RCI
kernel is solver-neutral: it issues the same factorize, solve, multiply, and
done jobs as `feast_srci!`, while the caller decides whether each shifted solve
uses a direct or iterative method.
"""
function ifeast_srci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      Aq::Matrix{T}, Sq::Matrix{T}, fpm::Vector{Int},
                      epsout::Ref{T}, loop::Ref{Int},
                      Emin::T, Emax::T, M0::Int,
                      lambda::Vector{T}, q::Matrix{T}, mode::Ref{Int},
                      res::Vector{T}, info::Ref{Int};
                      state::FeastSRCIState{T} = FeastSRCIState{T}()) where T<:Real
    return feast_srci!(ijob, N, Ze, work, workc, Aq, Sq, fpm, epsout, loop,
                       Emin, Emax, M0, lambda, q, mode, res, info; state=state)
end

"""
    ifeast_hrci!(...)

Iterative-FEAST-compatible RCI entry point for complex Hermitian problems. The
caller owns the shifted linear solve requested by the RCI job code, so this
wrapper preserves the existing `feast_hrci!` state machine and exposes the
iterative FEAST API name.
"""
function ifeast_hrci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      zAq::Matrix{Complex{T}}, zSq::Matrix{Complex{T}},
                      fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                      Emin::T, Emax::T, M0::Int,
                      lambda::Vector{T}, q::Matrix{Complex{T}},
                      mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                      state::FeastHRCIState{T} = FeastHRCIState{T}()) where T<:Real
    return feast_hrci!(ijob, N, Ze, work, workc, zAq, zSq, fpm, epsout, loop,
                       Emin, Emax, M0, lambda, q, mode, res, info; state=state)
end

"""
    ifeast_grci!(...)

Iterative-FEAST-compatible RCI entry point for general non-Hermitian problems.
It is a solver-neutral wrapper around `feast_grci!`; callers provide the
direct, GMRES, or other shifted-system solve whenever `ijob` requests it.
"""
function ifeast_grci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                      work::Matrix{T}, workc::Matrix{Complex{T}},
                      Aq::Matrix{Complex{T}}, Sq::Matrix{Complex{T}},
                      fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                      Emid::Complex{T}, r::T, M0::Int,
                      lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                      mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                      state::FeastGRCIState{T} = FeastGRCIState{T}()) where T<:Real
    return feast_grci!(ijob, N, Ze, work, workc, Aq, Sq, fpm, epsout, loop,
                       Emid, r, M0, lambda, q, mode, res, info; state=state)
end

# Complex Hermitian FEAST reverse-communication kernel. Same protocol as
# `feast_srci!`: the contour sweep is followed by MULT_A/MULT_B to build the
# reduced pencil and a second MULT_A/MULT_B to evaluate residuals. Results of
# the multiply requests go into `workc`, which is complex.
@views function feast_hrci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                            work::Matrix{T}, workc::Matrix{Complex{T}},
                            zAq::Matrix{Complex{T}}, zSq::Matrix{Complex{T}},
                            fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                            Emin::T, Emax::T, M0::Int,
                            lambda::Vector{T}, q::Matrix{Complex{T}},
                            mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                            state::FeastHRCIState{T} = FeastHRCIState{T}()) where T<:Real

    mode[] = 0

    if ijob[] == -1
        feastdefault!(fpm)

        info[] = Int(Feast_SUCCESS)
        if N <= 0
            info[] = Int(Feast_ERROR_N)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end
        if M0 <= 0 || M0 > N
            info[] = Int(Feast_ERROR_M0)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end
        if Emin >= Emax
            info[] = Int(Feast_ERROR_EMIN_EMAX)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        contour = feast_get_custom_contour(T, fpm)
        state.offset = _feast_filter_offset(T, fpm, contour !== nothing)
        if contour === nothing
            contour = feast_contour(Emin, Emax, fpm)
        end

        contour = _feast_complete_hermitian_contour(contour)
        state.Zne = copy(contour.Zne)
        state.Wne = copy(contour.Wne)
        state.ne = length(contour.Zne)
        state.eps = feast_tolerance(fpm, T)
        state.maxloop = fpm[4]
        state.e = 1
        state.M = 0
        state.rank = 0
        state.active = M0
        state.phase = FEAST_PHASE_IDLE
        state.res_scale = _feast_residual_scale(Emin, Emax)
        state.keep = Vector{Bool}(undef, M0)
        state.empty_dist = -one(T)
        state.sweeps = 0
        state.seed_M = 0
        state.initialized = true

        fpm[50] = 1
        fpm[51] = length(contour.Zne)
        fpm[52] = 0
        fpm[53] = 1

        loop[] = 0

        fill!(zAq, zero(Complex{T}))
        fill!(zSq, zero(Complex{T}))
        fill!(lambda, zero(T))
        fill!(q, zero(Complex{T}))
        fill!(res, zero(T))
        fill!(work, zero(T))

        if fpm[5] == 1
            # User-provided initial subspace: normalize columns
            fallback_rng = MersenneTwister(hash((N, M0, :fallback_hrci)))
            for j in 1:M0
                if norm(workc[:, j]) > 0
                    workc[:, j] ./= norm(workc[:, j])
                else
                    for i in 1:N
                        workc[i, j] = Complex{T}(randn(fallback_rng, T), zero(T))
                    end
                    workc[:, j] ./= norm(workc[:, j])
                end
            end
        else
            # Deterministic seeded random subspace for reproducibility
            _feast_seeded_subspace_complex!(view(workc, :, 1:M0))
        end

        # Save initial subspace for the contour sweep
        state.checked_subspace = fpm[5] != 1
        state.Q0 = copy(workc[:, 1:M0])
        state.Q_proj = zeros(Complex{T}, N, M0)
        state.Qb = Matrix{Complex{T}}(undef, N, M0)
        state.AQ = Matrix{Complex{T}}(undef, N, M0)
        state.perm = Vector{Int}(undef, M0)
        state.q_tmp = Matrix{Complex{T}}(undef, N, M0)
        state.lambda_tmp = Vector{T}(undef, M0)
        state.residual = Vector{Complex{T}}(undef, N)

        # Measure the spectral scale of the pencil before the first sweep:
        # MULT_A then MULT_B on random probes in q.
        _feast_scale_probes!(q, state.Q0, fpm)
        state.phase = FEAST_PHASE_SCALE_A
        mode[] = M0
        ijob[] = Int(Feast_RCI_MULT_A)
        return
    end

    if ijob[] == Int(Feast_RCI_DONE)
        state.initialized = false
        state.phase = FEAST_PHASE_IDLE
        return
    end

    if !state.initialized
        throw(ArgumentError(
            "feast_hrci! called with ijob=$(ijob[]) on an uninitialized state. " *
            "Pass the same `state=FeastHRCIState{T}()` object to every call in " *
            "one RCI loop, and start the loop with ijob[] = -1."))
    end

    if ijob[] == Int(Feast_RCI_FACTORIZE)
        ijob[] = Int(Feast_RCI_SOLVE)
        active = state.active
        copyto!(view(workc, :, 1:active), view(state.Q0, :, 1:active))
        active < M0 && fill!(view(workc, :, (active + 1):M0), zero(Complex{T}))
        return
    end

    if ijob[] == Int(Feast_RCI_SOLVE)
        e = state.e
        ne = state.ne
        Zne = state.Zne
        Wne = state.Wne
        active = state.active

        Q_proj = state.Q_proj
        if e == 1
            fill!(Q_proj, zero(Complex{T}))
        end

        weight = Wne[e]  # Both conjugate halves are explicit in state.Zne.
        Q_proj[:, 1:active] .+= weight .* workc[:, 1:active]

        fpm[50] = e + 1
        state.e = e + 1

        if e < ne
            Ze[] = Zne[e+1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        fpm[50] = 1
        state.e = 1
        state.sweeps == 0 && (state.probes = _feast_new_probes(state))
        state.sweeps += 1
        state.offset == zero(T) ||
            (view(Q_proj, :, 1:active) .+= state.offset .* view(state.Q0, :, 1:active))

        # Both contour halves are explicit, so Q_proj is the filtered image of
        # Q0 and its column norms give the previous pairs' filter response.
        if loop[] >= _FEAST_SPURIOUS_MIN_LOOPS
            kept = _feast_screen_spurious!(state.keep, Q_proj, state.Q0, res,
                                           state.M, state.eps, lambda, Zne, Wne;
                                           offset=state.offset, residual_scale=state.res_scale,
                                           interval=(Emin, Emax), active, sweeps=state.sweeps, probes=state.probes)
            if kept !== nothing
                M = _feast_compact_pairs!(lambda, q, res, state.keep, state.M)
                _feast_probe_screened!(state, lambda, q, res, M, fpm, loop, Ze, ijob) && return
                verified = state.checked_subspace || state.rank == N
                M, converged = _feast_seed_check_result!(lambda, q, res, M, verified, state)
                feast_sort!(lambda, q, res, M)
                epsout[] = M > 0 ? maximum(view(res, 1:M)) : zero(T)
                fpm[52] = M
                mode[] = M
                info[] = _feast_exit_info(converged, M, M0, N)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end
        end

        # Hermitian eigenvectors are genuinely complex, so unlike the real
        # kernel the filtered subspace stays complex here.
        rank = _feast_projection_basis!(state.Qb, state.Q_proj, active; scratch=state.AQ)
        if rank == 0
            info[] = Int(Feast_ERROR_NO_CONVERGENCE)
            ijob[] = Int(Feast_RCI_DONE)
            fpm[53] = 0
            state.initialized = false
            return
        end
        state.rank = rank

        copyto!(view(q, :, 1:rank), view(state.Qb, :, 1:rank))
        state.phase = FEAST_PHASE_PROJECT_A
        mode[] = rank
        ijob[] = Int(Feast_RCI_MULT_A)
        return
    end

    if ijob[] == Int(Feast_RCI_MULT_A)
        rank = state.rank

        if state.phase == FEAST_PHASE_SCALE_A
            # workc holds A*R for the probes R in q; keep ||A R|| until B*R.
            state.res_scale = norm(view(workc, :, 1:M0))
            _feast_probe_row_norms!(state.row_norms, view(workc, :, 1:M0))
            state.phase = FEAST_PHASE_SCALE_B
            mode[] = M0
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        if state.phase == FEAST_PHASE_PROJECT_A
            zAq_block = view(zAq, 1:rank, 1:rank)
            mul!(zAq_block, adjoint(view(state.Qb, :, 1:rank)),
                 view(workc, :, 1:rank))
            _feast_hermitian_part!(zAq_block)
            copyto!(view(state.AQ, :, 1:rank), view(workc, :, 1:rank))

            copyto!(view(q, :, 1:rank), view(state.Qb, :, 1:rank))
            state.phase = FEAST_PHASE_PROJECT_B
            mode[] = rank
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        if state.phase == FEAST_PHASE_RESIDUAL_A
            M = state.M
            copyto!(view(state.AQ, :, 1:M), view(workc, :, 1:M))
            state.phase = FEAST_PHASE_RESIDUAL_B
            mode[] = M
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end

        throw(ArgumentError("feast_hrci!: MULT_A received in unexpected phase $(state.phase)"))
    end

    if ijob[] == Int(Feast_RCI_MULT_B)
        if state.phase == FEAST_PHASE_SCALE_B
            bnorm = norm(view(workc, :, 1:M0))
            σ = bnorm > zero(T) ? state.res_scale / bnorm : zero(T)
            state.res_scale = _feast_residual_floor(isfinite(σ) ? σ : zero(T),
                                                    _feast_residual_scale(Emin, Emax))
            fill!(q, zero(Complex{T}))
            state.phase = FEAST_PHASE_IDLE
            Ze[] = state.Zne[1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        if state.phase == FEAST_PHASE_PROJECT_B
            rank = state.rank
            zAq_block = view(zAq, 1:rank, 1:rank)
            zSq_block = view(zSq, 1:rank, 1:rank)

            mul!(zSq_block, adjoint(view(state.Qb, :, 1:rank)),
                 view(workc, :, 1:rank))
            _feast_hermitian_part!(zSq_block)

            local lambda_red, v_red
            try
                F = eigen(Hermitian(zAq_block), Hermitian(zSq_block))
                lambda_red = F.values
                v_red = F.vectors
            catch err
                _feast_is_interrupt(err) && rethrow()
                if err isa PosDefException || err isa LinearAlgebra.LAPACKException ||
                   err isa SingularException
                    @debug "Hermitian-definite reduced pencil failed; using the general solver" exception=err
                    try
                        F = eigen(zAq_block, zSq_block)
                        lambda_red = real.(F.values)
                        v_red = F.vectors
                    catch err2
                        _feast_is_interrupt(err2) && rethrow()
                        @debug "Reduced eigenproblem failed" exception=err2
                        info[] = Int(Feast_ERROR_LAPACK)
                        ijob[] = Int(Feast_RCI_DONE)
                        fpm[53] = 0
                        state.initialized = false
                        return
                    end
                else
                    @debug "Reduced eigenproblem failed" exception=err
                    info[] = Int(Feast_ERROR_LAPACK)
                    ijob[] = Int(Feast_RCI_DONE)
                    fpm[53] = 0
                    state.initialized = false
                    return
                end
            end

            mul!(view(q, :, 1:rank), view(state.Qb, :, 1:rank), v_red)
            copyto!(view(lambda, 1:rank), view(lambda_red, 1:rank))

            M = _feast_reorder_by_interval!(lambda, q, state.perm,
                                            state.lambda_tmp, state.q_tmp,
                                            Emin, Emax, rank; scale=state.res_scale,
                                            pencil=(state.AQ, zSq_block, v_red, state.row_norms))
            for j in 1:rank
                nrm = norm(view(q, :, j))
                nrm > 0 && (view(q, :, j) ./= nrm)
            end
            fpm[52] = M
            state.M = M

            if M == 0
                if !state.checked_subspace && state.seed_M == 0 && loop[] < state.maxloop
                    # Verify a user seed with independent probes before
                    # concluding that the interval is empty.
                    _feast_seeded_subspace_complex!(state.Q0)
                    state.sweeps = 0
                    state.active = M0
                    state.checked_subspace = true
                    loop[] += 1
                    fill!(zAq, zero(Complex{T}))
                    fill!(zSq, zero(Complex{T}))
                    state.phase = FEAST_PHASE_IDLE
                    state.e = 1
                    fpm[50] = 1
                    Ze[] = state.Zne[1]
                    ijob[] = Int(Feast_RCI_FACTORIZE)
                    return
                end
                # No Ritz value in the interval: as in the real kernel, accept
                # that only once the subspace has settled outside it.
                empty, state.empty_dist = _feast_region_looks_empty(
                    view(lambda, 1:rank), (Emin + Emax) / 2, (Emax - Emin) / 2,
                    state.Zne, state.Wne, false, state.empty_dist; offset=state.offset,
                    filtered_ratio=_feast_max_filter_gain(state.Q_proj, state.Q0, state.active),
                    complete_subspace=rank == N, trial=state.Q0, filtered=state.Q_proj,
                    scale=state.res_scale, sweeps=state.sweeps, probes=state.probes,
                    room=rank < M0)
                if !empty && loop[] < state.maxloop
                    loop[] += 1
                    fill!(zAq, zero(Complex{T}))
                    fill!(zSq, zero(Complex{T}))
                    state.active = rank
                    copyto!(view(state.Q0, :, 1:rank), view(q, :, 1:rank))
                    state.phase = FEAST_PHASE_IDLE
                    state.e = 1
                    fpm[50] = 1
                    Ze[] = state.Zne[1]
                    ijob[] = Int(Feast_RCI_FACTORIZE)
                    return
                end
                if state.seed_M > 0
                    # A seed check that lost every pair reports the pairs it checked.
                    M = _feast_restore_seed_pairs!(lambda, q, res, state)
                    feast_sort!(lambda, q, res, M)
                    epsout[] = maximum(view(res, 1:M))
                    mode[] = M
                    fpm[52] = M
                    info[] = _feast_exit_info(false, M, M0, N)
                else
                    epsout[] = zero(T)
                    verified = state.checked_subspace || rank == N
                    info[] = _feast_exit_info(empty && verified, M, M0, N)
                end
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.phase = FEAST_PHASE_IDLE
                state.initialized = false
                return
            end
            state.empty_dist = -one(T)

            state.phase = FEAST_PHASE_RESIDUAL_A
            mode[] = M
            ijob[] = Int(Feast_RCI_MULT_A)
            return
        end

        if state.phase == FEAST_PHASE_RESIDUAL_B
            M = state.M
            residual = state.residual
            AQ = state.AQ
            for j in 1:M
                lambda[j] = _feast_interval_quotient(lambda[j], view(q, :, j), view(AQ, :, j),
                                                      view(workc, :, j), (Emin, Emax),
                                                      state.res_scale)
                @inbounds for i in 1:N
                    residual[i] = AQ[i, j] - lambda[j] * workc[i, j]
                end
                res[j] = _feast_scaled_residual(residual, view(workc, :, j), lambda[j],
                                                state.res_scale)
            end
            epsout[] = maximum(res[1:M])
            state.phase = FEAST_PHASE_IDLE

            converged = _feast_interval_converged(res, lambda, M, state.rank, N, state.eps,
                                                  state.res_scale, (Emin, Emax), state.Zne, state.Wne, false,
                                                  state.Q0, state.Q_proj; offset=state.offset,
                                                  vectors=q, rows=state.row_norms,
                                                  M0, sweeps=state.sweeps, probes=state.probes)
            converged, check_subspace = _feast_seed_check!(state, converged, M, M0, N)

            if converged || loop[] >= state.maxloop
                M, converged = _feast_seed_check_result!(lambda, q, res, M, converged, state)
                epsout[] = maximum(view(res, 1:M))
                fpm[52] = M
                feast_sort!(lambda, q, res, M)
                mode[] = M
                info[] = _feast_exit_info(converged, M, M0, N)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end

            loop[] += 1
            fill!(zAq, zero(Complex{T}))
            fill!(zSq, zero(Complex{T}))

            if check_subspace
                _feast_refill_seed!(state, lambda, q, res, M)
            else
                state.active = state.rank
                copyto!(view(state.Q0, :, 1:state.rank), view(q, :, 1:state.rank))
            end

            state.e = 1
            fpm[50] = 1
            Ze[] = state.Zne[1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        throw(ArgumentError("feast_hrci!: MULT_B received in unexpected phase $(state.phase)"))
    end

    state.initialized = false
    error("FEAST RCI kernel (Hermitian): Invalid job code ijob=$(ijob[]). " *
          "Expected: -1 (init), $(Int(Feast_RCI_FACTORIZE)) (factorize), " *
          "$(Int(Feast_RCI_SOLVE)) (solve), $(Int(Feast_RCI_MULT_A)) (mult_a), " *
          "$(Int(Feast_RCI_MULT_B)) (mult_b), or $(Int(Feast_RCI_DONE)) (done)")
end

# If the Ritz vectors inside, which are in the first M columns of `q`, are nearly dependent
# (a defective eigenvalue; see `_feast_ritz_dependence_tol`), request the products with A and
# B for an orthonormal basis of their span, and keep them in Xr. `state.Qb` holds the
# compressed basis from which they were built.
function _feast_request_ritz_block!(state::FeastGRCIState{T}, q, A, B, λ, V, inside) where T<:Real
    state.block = _FeastRitzBlock{T}()
    basis = _feast_dependent_ritz_basis(A, B, λ, V, inside)
    basis === nothing && return
    W, S = basis
    M = size(W, 2)
    size(state.Xr, 2) < size(state.Q0, 2) && (state.Xr = similar(state.Q0))
    state.block = _FeastRitzBlock{T}(view(state.Qb, :, axes(W, 1)) * W, S)
    copyto!(view(state.Xr, :, 1:M), view(q, :, 1:M))
    copyto!(view(q, :, 1:M), state.block.Z)
    return
end

# With these products in AQ and BQ, judge the block, and replace them by the products with the
# Ritz vectors, which return to `q`.
function _feast_receive_ritz_block!(state::FeastGRCIState, q, AQ, BQ)
    (; Z, S) = state.block
    M = size(Z, 2)
    M == 0 && return
    X = view(state.Xr, :, 1:M)
    AZ, BZ = AQ[:, 1:M], BQ[:, 1:M]
    mix = Z' * X
    mul!(view(AQ, :, 1:M), AZ, mix)
    mul!(view(BQ, :, 1:M), BZ, mix)
    copyto!(view(q, :, 1:M), X)
    state.block = _feast_judge_block(state.search, Z, S, AZ, BZ)
    return
end

@views function feast_grci!(ijob::Ref{Int}, N::Int, Ze::Ref{Complex{T}},
                            work::Matrix{T}, workc::Matrix{Complex{T}},
                            Aq::Matrix{Complex{T}}, Sq::Matrix{Complex{T}},
                            fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                            Emid::Complex{T}, r::T, M0::Int,
                            lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                            mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                            state::FeastGRCIState{T} = FeastGRCIState{T}()) where T<:Real

    mode[] = 0

    # Feast RCI for general (non-Hermitian) eigenvalue problems
    # Uses circular contour in complex plane

    # Use fpm slots 50-64 for internal state storage
    # fpm[50] = current integration point e
    # fpm[51] = total integration points ne
    # fpm[52] = stored M value
    # fpm[53] = initialization flag (1 = initialized, 0 = not initialized)

    if ijob[] == -1  # Initialization
        feastdefault!(fpm)

        info[] = Int(Feast_SUCCESS)

        if N <= 0
            info[] = Int(Feast_ERROR_N)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if M0 <= 0 || M0 > N
            info[] = Int(Feast_ERROR_M0)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if r <= 0
            info[] = Int(Feast_ERROR_EMID_R)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        contour = feast_get_custom_contour(T, fpm)
        if contour === nothing
            contour = feast_gcontour(Emid, r, fpm)
        end

        # Cache contour in state to avoid regeneration on every SOLVE call
        state.Zne = copy(contour.Zne)
        state.Wne = copy(contour.Wne)

        # Store state in fpm array
        fpm[50] = 1
        fpm[51] = length(contour.Zne)
        fpm[52] = 0
        fpm[53] = 1

        loop[] = 0

        # Initialize workspace arrays
        fill!(Aq, zero(Complex{T}))
        fill!(Sq, zero(Complex{T}))

        fill!(lambda, zero(Complex{T}))

        fill!(q, zero(Complex{T}))
        fill!(res, zero(T))

        # Initialize workc with initial subspace
        if fpm[5] == 1
            # User-provided initial subspace: normalize columns
            fallback_rng = MersenneTwister(hash((N, M0, :fallback_grci)))
            for j in 1:M0
                if norm(workc[:, j]) > 0
                    workc[:, j] ./= norm(workc[:, j])
                else
                    for i in 1:N
                        workc[i, j] = Complex{T}(randn(fallback_rng, T), randn(fallback_rng, T))
                    end
                    workc[:, j] ./= norm(workc[:, j])
                end
            end
        else
            # Deterministic seeded random subspace for reproducibility
            _feast_seeded_subspace_complex!(view(workc, :, 1:M0))
        end

        # work is used for real intermediate results
        fill!(work, zero(T))
        state.checked_subspace = fpm[5] != 1
        state.Q0 = copy(workc[:, 1:M0])
        state.perm = Vector{Int}(undef, M0)
        state.workc_tmp = Matrix{Complex{T}}(undef, N, M0)
        state.Qb = Matrix{Complex{T}}(undef, N, M0)
        state.AQ = Matrix{Complex{T}}(undef, N, M0)
        state.rank = 0  # no projection has established a rank yet
        state.active = M0
        state.residual = Vector{Complex{T}}(undef, N)
        state.phase = FEAST_PHASE_IDLE
        state.res_scale = _feast_residual_scale(state.Zne)
        state.keep = Vector{Bool}(undef, M0)
        state.seed_M = 0
        state.saturated = false
        state.known = 0
        state.search = _FeastSearch(state.Zne, state.Wne, _feast_region_boundary(T, Emid, r, fpm))
        # A caller's vectors are followed like random ones. Once the pairs found
        # account for all of them, random probes take over.
        fpm[5] == 1 ? _feast_start_search!(state.search, state.Q0; count=M0) :
                      _feast_start_search!(state.search, state.Q0)
        state.block = _FeastRitzBlock{T}()
        state.swept_block = false
        state.initialized = true

        # Measure the spectral scale of the pencil before the first sweep:
        # MULT_A then MULT_B on random probes in q.
        _feast_scale_probes!(q, state.Q0, fpm)
        state.phase = FEAST_PHASE_SCALE_A
        mode[] = M0
        ijob[] = Int(Feast_RCI_MULT_A)
        return
    end

    if ijob[] == Int(Feast_RCI_DONE)
        state.initialized = false
        state.phase = FEAST_PHASE_IDLE
        return
    end

    if !state.initialized
        throw(ArgumentError(
            "feast_grci! called with ijob=$(ijob[]) on an uninitialized state. " *
            "Pass the same `state=FeastGRCIState{T}()` object to every call in " *
            "one RCI loop, and start the loop with ijob[] = -1."))
    end

    # Main Feast iteration loop for general (non-Hermitian) eigenvalue problems
    if ijob[] == Int(Feast_RCI_FACTORIZE)
        # User should factorize (Ze*B - A) for general matrices
        ijob[] = Int(Feast_RCI_SOLVE)
        active = state.active
        copyto!(view(workc, :, 1:active), view(state.Q0, :, 1:active))
        active < M0 && fill!(view(workc, :, (active + 1):M0), zero(Complex{T}))
        return
    end

    if ijob[] == Int(Feast_RCI_SOLVE)
        # User has solved linear systems (Ze*B - A)*workc = rhs
        e = fpm[50]  # Get current integration point from fpm
        ne = fpm[51]  # Get total integration points from fpm

        # Use cached contour from state (set during init and refinement loop reset)
        Zne = state.Zne
        Wne = state.Wne
        active = state.active

        # Accumulate subspace vectors Q
        for j in 1:active
            for i in 1:N
                q[i, j] += Wne[e] * workc[i, j]
            end
        end

        # Move to next integration point
        fpm[50] = e + 1

        if e < ne
            Ze[] = Zne[e+1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        else
            # All integration points processed
            fpm[50] = 1  # Reset for next refinement loop

            # q now holds the filtered image of Q0: the previous loop's Ritz
            # vectors, of which the leading fpm[52] are the in-region pairs, unless
            # these were swept as a block.
            Y, X = view(q, :, 1:active), view(state.Q0, :, 1:active)
            Mprev = fpm[52]
            state.saturated = all(j -> norm(view(Y, :, j)) >= state.search.floor * norm(view(X, :, j)),
                                  1:active)
            # The search can end with the pairs that had converged before this
            # sweep. Any other pair is spurious then: a mixture of eigenvectors
            # from outside, which no further sweep separates if the filter damps
            # them equally.
            _feast_mark_converged!(state.keep, res, lambda, Mprev, feast_tolerance(fpm, T),
                                   state.res_scale, state.search, N)
            complete = _feast_follow_probes!(state.search, Y, X, view(lambda, 1:state.known),
                                              view(res, 1:Mprev), state.keep, state.res_scale)
            # A full-width seed can have almost parallel columns. Only the
            # full-space projection below certifies its first sweep.
            if complete && (active < N || state.rank == N)
                # q was the accumulator. Bring the Ritz vectors back.
                copyto!(view(q, :, 1:Mprev), view(state.swept_block ? state.Xr : state.Q0, :, 1:Mprev))
                M = _feast_compact_pairs!(lambda, q, res, state.keep, Mprev)
                _feast_probe_screened!(state, lambda, q, res, M, fpm, loop, Ze, ijob) && return
                verified = state.checked_subspace || state.rank == N
                M, converged = _feast_seed_check_result!(lambda, q, res, M, verified, state)
                feast_sort_general!(lambda, q, res, M)
                epsout[] = M > 0 ? maximum(view(res, 1:M)) : zero(T)
                fpm[52] = M
                mode[] = M
                info[] = _feast_exit_info(converged, M, M0, N)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end

            # Rank-compress the filtered subspace. Without this an M0 larger
            # than the number of eigenvalues inside the contour leaves the
            # reduced pencil rank deficient, which produces spurious Ritz pairs
            # and stalls refinement -- the symmetric and Hermitian kernels have
            # always compressed here.
            rank = _feast_projection_basis!(state.Qb, q, state.active;
                                             response=state.search.floor, scratch=state.AQ)
            state.swept_block = false
            if rank == 0
                info[] = Int(Feast_ERROR_NO_CONVERGENCE)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end
            state.rank = rank
            copyto!(view(q, :, 1:rank), view(state.Qb, :, 1:rank))
            rank < state.active && fill!(view(q, :, (rank + 1):state.active), zero(Complex{T}))

            # Ask user to compute work = B*Q
            fill!(work, zero(T))
            ijob[] = Int(Feast_RCI_MULT_B)
            mode[] = rank
            return
        end
    end

    if ijob[] == Int(Feast_RCI_MULT_B) && state.phase == FEAST_PHASE_SCALE_B
        bnorm = norm(view(workc, :, 1:M0))
        σ = bnorm > zero(T) ? state.res_scale / bnorm : zero(T)
        state.res_scale = _feast_residual_floor(isfinite(σ) ? σ : zero(T),
                                                _feast_residual_scale(state.Zne))
        # q accumulates the next contour sweep, so it must start from zero.
        fill!(q, zero(Complex{T}))
        state.phase = FEAST_PHASE_IDLE
        fpm[50] = 1
        Ze[] = state.Zne[1]
        ijob[] = Int(Feast_RCI_FACTORIZE)
        return
    end

    if ijob[] == Int(Feast_RCI_MULT_B) && state.phase == FEAST_PHASE_IDLE
        # User has computed workc = B*Q
        # Form zBq = Q^H * (B*Q) = Q^H * workc
        rank = state.rank
        mul!(view(Sq, 1:rank, 1:rank),
             adjoint(view(q, :, 1:rank)),
             view(workc, :, 1:rank))

        # Now ask user to compute work = A*Q
        fill!(workc, zero(Complex{T}))
        ijob[] = Int(Feast_RCI_MULT_A)
        mode[] = rank
        state.phase = FEAST_PHASE_PROJECT_A  # Next MULT_A is for forming zAq
        return
    end

    if ijob[] == Int(Feast_RCI_MULT_A)
        if state.phase == FEAST_PHASE_SCALE_A
            # workc holds A*R for the probes R in q; keep ||A R|| until B*R.
            state.res_scale = norm(view(workc, :, 1:M0))
            state.phase = FEAST_PHASE_SCALE_B
            mode[] = M0
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        end
        if state.phase == FEAST_PHASE_PROJECT_A
            # Computing zAq = Q^H * A * Q
            rank = state.rank
            mul!(view(Aq, 1:rank, 1:rank),
                 adjoint(view(q, :, 1:rank)),
                 view(workc, :, 1:rank))

            # Now solve reduced eigenvalue problem: zAq*v = lambda*zBq*v
            try
                F = eigen(view(Aq, 1:rank, 1:rank), view(Sq, 1:rank, 1:rank))
                lambda_red = F.values
                v_red = F.vectors

                # Partition eigenvalues by contour membership in a single pass:
                # in-contour pairs to the front of perm, outside pairs to the
                # back. One ellipse membership test per eigenvalue (was two).
                M = 0
                perm = state.perm
                tail = rank
                for i in 1:rank
                    if _feast_inside_general_region(lambda_red[i], Emid, r, fpm)
                        M += 1
                        perm[M] = i
                        lambda[M] = lambda_red[i]
                    else
                        perm[tail] = i
                        tail -= 1
                    end
                end

                fpm[52] = M

                if M == 0
                    # No Ritz value inside the contour. It encloses nothing only if
                    # the search says so; until then, filter again.
                    probe = !state.checked_subspace && rank < N
                    empty = rank == N || (!probe && _feast_probes_explained(
                        state.search, view(q, :, 1:0), lambda, res, state.res_scale))
                    if !empty && loop[] < fpm[4]
                        loop[] += 1
                        if probe
                            # Verify a user seed with independent probes first.
                            _feast_refill_seed!(state, lambda, q, res, 0)
                        else
                            copyto!(view(lambda, 1:rank), lambda_red)
                            mul!(view(q, :, 1:rank), view(state.Qb, :, 1:rank), v_red)
                            foreach(normalize!, eachcol(view(q, :, 1:rank)))
                            _, state.known, state.active = _feast_next_trial!(
                                state.search, state.Q0, q, lambda, res, 0, rank)
                        end
                        fill!(Aq, zero(Complex{T}))
                        fill!(Sq, zero(Complex{T}))
                        fill!(q, zero(Complex{T}))
                        copyto!(view(workc, :, 1:state.active), view(state.Q0, :, 1:state.active))
                        state.phase = FEAST_PHASE_IDLE
                        fpm[50] = 1
                        Ze[] = state.Zne[1]
                        ijob[] = Int(Feast_RCI_FACTORIZE)
                        return
                    end
                    if state.seed_M > 0
                        # A seed check that lost every pair reports the pairs it checked.
                        M = _feast_restore_seed_pairs!(lambda, q, res, state)
                        feast_sort_general!(lambda, q, res, M)
                        epsout[] = maximum(view(res, 1:M))
                        mode[] = M
                        fpm[52] = M
                        info[] = _feast_exit_info(false, M, M0, N)
                    else
                        epsout[] = zero(T)
                        # A filter that keeps every direction of the subspace says that
                        # the contour encloses more eigenvalues than it has columns. The
                        # Ritz values are outside only because so few are not invariant.
                        info[] = empty ? Int(Feast_SUCCESS) :
                                 state.saturated && M0 < N ? Int(Feast_ERROR_M0) :
                                 Int(Feast_ERROR_NO_CONVERGENCE)
                    end
                    ijob[] = Int(Feast_RCI_DONE)
                    fpm[53] = 0
                    state.phase = FEAST_PHASE_IDLE
                    state.initialized = false
                    return
                end

                # Project the rank compressed basis onto the Ritz vectors:
                # workc = q * v_red via BLAS (replaces an O(N·rank²) scalar loop).
                mul!(view(workc, :, 1:rank), view(q, :, 1:rank), v_red)

                copyto!(view(state.workc_tmp, :, 1:rank), view(workc, :, 1:rank))
                for new_idx in 1:rank
                    old_idx = perm[new_idx]
                    lambda[new_idx] = lambda_red[old_idx]
                    copyto!(view(workc, :, new_idx),
                            view(state.workc_tmp, :, old_idx))
                end

                # Normalize eigenvectors
                for idx in 1:rank
                    q_norm_sq = zero(T)
                    @inbounds for k in 1:N
                        q_norm_sq += abs2(workc[k, idx])
                    end
                    q_norm = sqrt(q_norm_sq)
                    if q_norm > zero(T)
                        inv_norm = inv(q_norm)
                        @inbounds for k in 1:N
                            workc[k, idx] *= inv_norm
                        end
                    end
                end

                # Copy the Ritz vectors back to q for the next iteration
                copyto!(view(q, :, 1:rank), view(workc, :, 1:rank))
                _feast_request_ritz_block!(state, q, Aq[1:rank, 1:rank], Sq[1:rank, 1:rank],
                                           lambda_red, v_red,
                                           λ -> _feast_inside_general_region(λ, Emid, r, fpm))

                # Now compute residuals: need A*q_new, then B*q_new
                fill!(workc, zero(Complex{T}))
                ijob[] = Int(Feast_RCI_MULT_A)
                mode[] = M
                state.phase = FEAST_PHASE_RESIDUAL_A
                return

            catch err
                _feast_is_interrupt(err) && rethrow()
                @debug "Reduced eigenproblem failed in feast_grci!" exception=err
                info[] = Int(Feast_ERROR_LAPACK)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end
        elseif state.phase == FEAST_PHASE_RESIDUAL_A
            # workc holds A*q; stash it while the caller computes B*q so the
            # residual can be the generalized one rather than ||Aq - lambda q||.
            M = fpm[52]
            copyto!(view(state.AQ, :, 1:M), view(workc, :, 1:M))
            fill!(workc, zero(Complex{T}))
            state.phase = FEAST_PHASE_RESIDUAL_B
            mode[] = M
            ijob[] = Int(Feast_RCI_MULT_B)
            return
        else
            throw(ArgumentError("feast_grci!: MULT_A received in unexpected phase $(state.phase)"))
        end
    end

    if ijob[] == Int(Feast_RCI_MULT_B) && state.phase == FEAST_PHASE_RESIDUAL_B
        # state.AQ holds A*q and workc holds B*q for the same Ritz vectors.
        M = fpm[52]
        state.phase = FEAST_PHASE_IDLE
        _feast_receive_ritz_block!(state, q, state.AQ, workc)

        residual = state.residual
        AQ = state.AQ
        for j in 1:M
            @inbounds for i in 1:N
                residual[i] = AQ[i, j] - lambda[j] * workc[i, j]
            end
            res[j] = _feast_scaled_residual(residual, view(workc, :, j), lambda[j],
                                            state.res_scale)
        end

        max_res = zero(T)
        @inbounds for j in 1:M
            max_res = max(max_res, res[j])
        end
        epsout[] = max_res

        maxloop = fpm[4]
        tol = feast_tolerance(fpm, T)
        converged = state.checked_subspace ?
            _feast_general_converged(res, lambda, M, q, state.rank, M0, tol, state.res_scale,
                                     state.search, state.block) :
            _feast_pairs_converged(res, lambda, M, tol, state.res_scale, state.search, N,
                                   state.block.errors)
        converged, check_subspace = _feast_seed_check!(state, converged, M, M0, N)

        if converged || loop[] >= maxloop
            M, converged = _feast_seed_check_result!(lambda, q, res, M, converged, state)
            epsout[] = maximum(view(res, 1:M))
            fpm[52] = M
            feast_sort_general!(lambda, q, res, M)
            mode[] = M
            info[] = _feast_exit_info(converged, M, M0, N)
            ijob[] = Int(Feast_RCI_DONE)
            fpm[53] = 0
            state.initialized = false
            return
        end

        # Start new refinement loop from the compressed Ritz basis.
        loop[] += 1

        if check_subspace
            _feast_refill_seed!(state, lambda, q, res, M)
        else
            M, state.known, state.active = _feast_next_trial!(state.search, state.Q0, q, lambda,
                                                              res, M, state.rank)
            fpm[52] = M
        end
        state.swept_block = _feast_sweep_block!(state.search, state.Q0, state.Xr, state.block,
                                                M, state.active)

        fill!(Aq, zero(Complex{T}))
        fill!(Sq, zero(Complex{T}))
        fill!(q, zero(Complex{T}))

        copyto!(view(workc, :, 1:state.active), view(state.Q0, :, 1:state.active))

        # Re-cache contour for next refinement loop
        contour = feast_get_custom_contour(T, fpm)
        if contour === nothing
            contour = feast_gcontour(Emid, r, fpm)
        end
        state.Zne = copy(contour.Zne)
        state.Wne = copy(contour.Wne)
        fpm[50] = 1

        Ze[] = contour.Zne[1]
        ijob[] = Int(Feast_RCI_FACTORIZE)
        return
    end

    # Safety check: if we reach here, ijob has an invalid value
    if ijob[] != -1 && ijob[] != Int(Feast_RCI_FACTORIZE) &&
       ijob[] != Int(Feast_RCI_SOLVE) && ijob[] != Int(Feast_RCI_MULT_A) &&
       ijob[] != Int(Feast_RCI_MULT_B) && ijob[] != Int(Feast_RCI_DONE)
        state.initialized = false
        error("FEAST RCI kernel (General): Invalid job code ijob=$(ijob[]). " *
              "Expected: -1 (init), $(Int(Feast_RCI_FACTORIZE)) (factorize), " *
              "$(Int(Feast_RCI_SOLVE)) (solve), $(Int(Feast_RCI_MULT_B)) (mult_b), " *
              "$(Int(Feast_RCI_MULT_A)) (mult_a), or $(Int(Feast_RCI_DONE)) (done)")
    end
end

############################
# Polynomial RCI interfaces
############################

@inline function _feast_poly_contour_vector(::Type{T},
                                           nodes::Vector{Complex{T}}) where T<:Real
    return nodes
end

function _feast_poly_contour_vector(::Type{T},
                                    nodes::AbstractVector{<:Complex}) where T<:Real
    return Complex{T}.(nodes)
end

function _ensure_poly_rci_state!(state::FeastPolyRCIState{T}, N::Int,
                                 M0::Int) where T<:Real
    if size(state.S0) != (N, M0)
        state.S0 = zeros(Complex{T}, N, M0)
        state.S1 = zeros(Complex{T}, N, M0)
        state.basis = Matrix{Complex{T}}(undef, N, M0)
    end
    if length(state.residual) != N
        state.residual = Vector{Complex{T}}(undef, N)
    end
    length(state.ritz) == M0 || (state.ritz = Vector{Complex{T}}(undef, M0))
    state.rank = 0
    state.refine = false
    state.ncols = 0
    state.inside = 0
    state.unresolved = false
    state.room = false
    state.crowded = false
    state.noise = zero(T)
    state.initialized = true
    return state
end

# Request P(z_m) r at the next evaluation points z_m = s·exp(2πi m/(d+1)). A
# request carries at most M0 columns, so a narrow subspace takes several rounds.
function _feast_poly_request_probes!(state::FeastPolyRCIState{T}, dmax::Int, M0::Int,
                                     lambda::AbstractVector{Complex{T}},
                                     q::AbstractMatrix{Complex{T}},
                                     mode::Ref{Int}, ijob::Ref{Int}) where T<:Real
    first = state.probe_next
    count = min(M0, dmax + 2 - first)
    s = state.probe_scale
    @inbounds for j in 1:count
        m = first + j - 2
        lambda[j] = s * cis(T(2π) * m / (dmax + 1))
        copyto!(view(q, :, j), state.probe)
    end
    state.probe_count = count
    mode[] = count
    ijob[] = Int(Feast_RCI_MULT_A)
    return nothing
end

# ‖A_i r‖ for i = 0:d from the samples P(z_m) r on the circle |z| = s: their
# discrete Fourier transform is s^i A_i r, exactly.
function _feast_poly_coefficient_norms(values::AbstractMatrix{Complex{T}}, s::T,
                                       dmax::Int) where T<:Real
    N = size(values, 1)
    norms = Vector{T}(undef, dmax + 1)
    buf = Vector{Complex{T}}(undef, N)
    for i in 0:dmax
        fill!(buf, zero(Complex{T}))
        for m in 0:dmax
            w = cis(-T(2π) * i * m / (dmax + 1))
            @inbounds for row in 1:N
                buf[row] += w * values[row, m + 1]
            end
        end
        norms[i + 1] = norm(buf) / ((dmax + 1) * s^i)
    end
    return norms
end

# The coefficient probes also estimate the size of each equation over the
# search scale. Use a power-of-two diagonal D when the spread exceeds a
# quarter of the available precision. D⁻¹ P has the same roots and right
# eigenvectors, even when the small inverse columns mix across many rows.
_feast_poly_row_exponents(samples::AbstractMatrix{<:Complex}) =
    _feast_poly_row_exponents(vec(maximum(abs, samples; dims=2)))

function _feast_poly_row_exponents(sizes::AbstractVector{T}) where T<:Real
    largest = maximum(sizes)
    isfinite(largest) && minimum(sizes) < sqrt(sqrt(eps(T))) * largest || return nothing
    return map(s -> iszero(s) ? 0 : exponent(s), sizes)
end

# Tisseur's backward-error normalization Σ_i |λ|^i ‖A_i‖; zero when the
# coefficient sizes are unknown.
function _feast_poly_backward_scale(norms::AbstractVector{T}, λ) where T<:Real
    a = abs(λ)
    acc = zero(T)
    p = one(T)
    for c in norms
        acc += p * c
        p *= a
    end
    return acc
end

# Did every moment of the first sweep cancel to quadrature error?
function _feast_poly_moments_cancel!(state::FeastPolyRCIState{T}) where T<:Real
    isempty(state.moment_mass) && return false
    tol = T(1e-2)
    for i in eachindex(state.moment_mass)
        mass = state.moment_mass[i]
        mass > zero(T) || continue
        norm(view(state.moments, i, :)) <= tol * mass || return false
    end
    # A large row of P(z) can make the corresponding row of the inverse
    # invisible in a global projection. Compare each available moment row
    # with its own terms before declaring the contour empty. A disagreement
    # calls for the companion retry when coefficients are available.
    for i in axes(state.row_mass, 2)
        S = i == 1 ? state.S0 : state.S1
        for row in axes(S, 1)
            if sum(abs, view(S, row, :)) > tol * state.row_mass[row, i]
                state.unresolved = true
                return false
            end
        end
    end
    return true
end

# Did the first sweep's moment S0 cancel to rounding, relative to its terms?
function _feast_poly_first_moment_lost(state::FeastPolyRCIState{T}) where T<:Real
    isempty(state.moment_mass) && return false
    mass = state.moment_mass[1]
    mass > zero(T) || return false
    return norm(view(state.moments, 1, :)) <= sqrt(eps(T)) * mass
end

"""
    _feast_beyn_reduce!(state, rank_tol)

Beyn's reduction of the contour moments held in `state`. Truncates
`S0 = U Σ Wᴴ` at `rank_tol` (relative to the leading singular value) and returns
`(k, B)` where `k` is the detected rank and `B = Uₖᴴ S1 Wₖ Σₖ⁻¹` is the `k x k`
matrix whose eigenvalues are the eigenvalues of `P` inside the contour. The
leading `k` columns of `state.basis` hold `Uₖ`, so an eigenvector `s` of `B`
lifts to the eigenvector `Uₖ s` of `P`.

Returns `(0, nothing)` when the moments are numerically zero, which is what a
contour enclosing a root together with its negative produces: the two residues
cancel and there is nothing to recover.
"""
function _feast_beyn_reduce!(state::FeastPolyRCIState{T}, rank_tol::T) where T<:Real
    S0 = state.S0
    S1 = state.S1
    F = svd(S0)
    sigma = F.S
    isempty(sigma) && return 0, nothing

    scale = sigma[1]
    scale > zero(T) || return 0, nothing
    state.refine && (state.noise = max(state.noise, eps(T) * scale))
    threshold = _feast_rank_threshold(rank_tol, maximum(size(S0)), scale)
    cand = 0
    @inbounds for value in sigma
        value > threshold || break
        cand += 1
    end
    cand == 0 && return 0, nothing

    k = cand

    Uk = view(F.U, :, 1:k)
    Wk = view(F.V, :, 1:k)
    copyto!(view(state.basis, :, 1:k), Uk)
    state.rank = k

    if !state.refine && k < size(S0, 2) && size(state.moments, 1) > 1
        # For independent enclosed eigenvectors, all moment rows lie in the
        # row space of S0. Opposite residues can cancel in S0 while leaving
        # a finite higher moment in its null space. The resulting pencil
        # cannot certify completeness even if every surviving residual is zero.
        higher = view(state.moments, 2:size(state.moments, 1), :)
        missing = higher - (higher * Wk) * Wk'
        state.unresolved = any(axes(missing, 1)) do j
            norm(view(missing, j, :)) > sqrt(eps(T)) * state.moment_mass[j + 1]
        end
    end

    # B = Ukᴴ S1 Wk Σk⁻¹
    B = (Uk' * S1) * Wk
    @inbounds for j in 1:k
        inv_sigma = inv(sigma[j])
        for i in 1:k
            B[i, j] *= inv_sigma
        end
    end
    return k, B
end

# Finite quadrature can fill the null space of S0 and turn a cancelled pair
# into a spurious exterior Ritz value. Check that the enclosed candidates and
# any residual-verified exterior pairs explain the moments. This catches
# missing directions even when S0 has full column rank. The threshold is the
# same fraction of the quadrature terms used to recognize cancelled moments.
function _feast_poly_missing_direction(state::FeastPolyRCIState{T}, q, res, tol) where T
    m, k = state.inside, state.ncols
    usable = [j for j in 1:k if j <= m || res[j] <= sqrt(tol)]
    F = qr(q[:, usable], ColumnNorm())
    diagonal = abs.(diag(F.R))
    rank = count(>(sqrt(eps(T)) * maximum(diagonal)), diagonal)
    rank == size(q, 1) && return false
    probe = (F.Q' * state.probe)[1:rank]
    image = F.Q' * state.S1
    missing = view(state.moments, 2, :) - vec(probe' * view(image, 1:rank, :))
    threshold = T(1e-2)
    norm(missing) > threshold * state.moment_mass[2] && return true

    # A row rescaling can hide an entire direction in the projected norm.
    # Remove the represented column space and compare the unexplained part
    # of each original row with the size of that row's quadrature terms.
    for i in (2, 1)
        i == 1 && mul!(image, F.Q', state.S0)
        fill!(view(image, 1:rank, :), zero(eltype(image)))
        lmul!(F.Q, image)
        for row in axes(image, 1)
            sum(abs, view(image, row, :)) > threshold * state.row_mass[row, i] && return true
        end
    end
    return false
end

# Is it certain that the converged pairs are all the enclosed ones? That takes two
# findings. Every pair must have settled on an eigenvector or be weak, or it may
# still hide an enclosed one. And
# M0 directions that the filter keeps as strongly as `floor`, its weakest response
# inside the region, say nothing about any others: exterior eigenvalues next to a
# contour node can fill them all. There was room if the first sweep left some
# unused, if a column is so weak that any enclosed eigenvector has outgrown it by
# now, or if all pairs have settled and one is weaker than any enclosed one.
# (Refinement sends the unit vector of each pair to a column of S0 whose size is
# the filter's response.)
function _feast_poly_complete(state::FeastPolyRCIState{T}, lambda, res, tol, floor, sweeps,
                              Zne, Wne) where T<:Real
    M, k, N = state.inside, state.ncols, size(state.S0, 1)
    response(j) = abs(_feast_filter_value(lambda[j], Zne, Wne, false; offset=0))
    # Rounding errors of a pair on a contour node (response NaN) hide the others:
    # random probes have only about 1/√N of any other eigenvector.
    noise = max(state.noise, eps(T) * maximum(response, 1:k))
    probes = size(state.S0, 2)
    noise <= min(T(1e-3), _feast_weak_limit(T, N, 1, probes)) * floor || return false
    limit = floor * _feast_weak_limit(T, N, sweeps, probes)
    weak(j) = state.refine && isfinite(state.ritz[j]) && norm(view(state.S0, :, j)) < limit
    all(j -> res[j] <= sqrt(tol) || weak(j), 1:k) || return false
    return state.room || any(weak, 1:k) || any(j -> response(j) < floor, (M + 1):k)
end

_feast_poly_settled(state, res, tol) = all(<=(sqrt(tol)), view(res, 1:state.ncols))

# Keep the analytic ellipse for built-in quadrature and the exact boundary of
# a registered shape; explicit-node RCI calls instead use their supplied polygon.
function _feast_poly_contour(Emid::Complex{T}, r::T, fpm) where T
    contour = feast_get_custom_contour(T, fpm)
    if contour === nothing
        contour = feast_gcontour(Emid, r, fpm)
        return contour.Zne, contour.Wne, nothing
    end
    return contour.Zne, contour.Wne, _feast_membership_boundary(contour)
end

function feast_grcipevx!(ijob::Ref{Int}, dmax::Int, N::Int, Ze::Ref{Complex{T}},
                         work::Matrix{Complex{T}}, workc::Matrix{Complex{T}},
                         Aq::Matrix{Complex{T}}, Bq::Matrix{Complex{T}},
                         fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                         Emid::Complex{T}, r::T, M0::Int,
                         lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                         mode::Ref{Int}, res::Vector{T}, info::Ref{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}};
                         state::FeastPolyRCIState{T}=FeastPolyRCIState{T}()) where {T<:Real, TZ<:Real, TW<:Real}
    contour_nodes = _feast_poly_contour_vector(T, Zne)
    contour_weights = _feast_poly_contour_vector(T, Wne)
    _feast_poly_grci!(ijob, dmax, N, Ze, work, workc, Aq, Bq, fpm, epsout, loop,
                      Emid, r, M0, lambda, q, mode, res, info,
                      contour_nodes, contour_weights; boundary=contour_nodes, state=state)
end

function feast_grcipev!(ijob::Ref{Int}, dmax::Int, N::Int, Ze::Ref{Complex{T}},
                        work::Matrix{Complex{T}}, workc::Matrix{Complex{T}},
                        Aq::Matrix{Complex{T}}, Bq::Matrix{Complex{T}},
                        fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                        Emid::Complex{T}, r::T, M0::Int,
                        lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                        mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                        state::FeastPolyRCIState{T}=FeastPolyRCIState{T}()) where T<:Real
    nodes, weights, boundary = _feast_poly_contour(Emid, r, fpm)
    _feast_poly_grci!(ijob, dmax, N, Ze, work, workc, Aq, Bq, fpm, epsout, loop,
                      Emid, r, M0, lambda, q, mode, res, info,
                      nodes, weights; boundary=boundary, state=state)
end

function feast_srcipevx!(ijob::Ref{Int}, dmax::Int, N::Int, Ze::Ref{Complex{T}},
                         work::Matrix{Complex{T}}, workc::Matrix{Complex{T}},
                         Aq::Matrix{Complex{T}}, Bq::Matrix{Complex{T}},
                         fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                         Emid::Complex{T}, r::Real, M0::Int,
                         lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                         mode::Ref{Int}, res::Vector{T}, info::Ref{Int},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}};
                         state::FeastPolyRCIState{T}=FeastPolyRCIState{T}()) where {T<:Real, TZ<:Real, TW<:Real}
    contour_nodes = _feast_poly_contour_vector(T, Zne)
    contour_weights = _feast_poly_contour_vector(T, Wne)
    _feast_poly_grci!(ijob, dmax, N, Ze, work, workc, Aq, Bq, fpm, epsout, loop,
                      Emid, T(r), M0, lambda, q, mode, res, info,
                      contour_nodes, contour_weights; boundary=contour_nodes, state=state)
end

function feast_srcipev!(ijob::Ref{Int}, dmax::Int, N::Int, Ze::Ref{Complex{T}},
                        work::Matrix{Complex{T}}, workc::Matrix{Complex{T}},
                        Aq::Matrix{Complex{T}}, Bq::Matrix{Complex{T}},
                        fpm::Vector{Int}, epsout::Ref{T}, loop::Ref{Int},
                        Emid::Complex{T}, r::Real, M0::Int,
                        lambda::Vector{Complex{T}}, q::Matrix{Complex{T}},
                        mode::Ref{Int}, res::Vector{T}, info::Ref{Int};
                        state::FeastPolyRCIState{T}=FeastPolyRCIState{T}()) where T<:Real
    feast_grcipev!(ijob, dmax, N, Ze, work, workc, Aq, Bq, fpm, epsout, loop,
                   Emid, T(r), M0, lambda, q, mode, res, info; state=state)
end

@views function _feast_poly_grci!(ijob::Ref{Int}, dmax::Int, N::Int,
                                  Ze::Ref{Complex{T}},
                                  work::Matrix{Complex{T}},
                                  workc::Matrix{Complex{T}},
                                  Aq::Matrix{Complex{T}},
                                  Bq::Matrix{Complex{T}},
                                  fpm::Vector{Int}, epsout::Ref{T},
                                  loop::Ref{Int}, Emid::Complex{T}, r::T,
                                  M0::Int, lambda::Vector{Complex{T}},
                                  q::Matrix{Complex{T}}, mode::Ref{Int},
                                  res::Vector{T}, info::Ref{Int},
                                  Zne::Vector{Complex{T}},
                                  Wne::Vector{Complex{T}}; boundary=nothing,
                                  state::FeastPolyRCIState{T}=FeastPolyRCIState{T}()) where T<:Real

    # Use fpm slots 50-64 for internal state storage
    # fpm[50] = current integration point e
    # fpm[51] = total integration points ne
    # fpm[52] = stored M value
    # fpm[53] = initialization flag (1 = initialized, 0 = not initialized)

    if ijob[] == -1
        feastdefault!(fpm)

        info[] = Int(Feast_SUCCESS)

        if boundary !== nothing
            validate_contour(Zne, Wne)
            boundary isa AbstractVector && length(boundary) < 3 &&
                throw(ArgumentError("A custom polynomial contour needs at least three boundary points"))
        end

        if dmax < 1
            info[] = Int(Feast_ERROR_INTERNAL)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if N <= 0
            info[] = Int(Feast_ERROR_N)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if M0 <= 0
            info[] = Int(Feast_ERROR_M0)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        if r <= zero(T)
            info[] = Int(Feast_ERROR_EMID_R)
            mode[] = 0
            ijob[] = Int(Feast_RCI_DONE)
            return
        end

        # Store state in fpm array
        fpm[50] = 1
        fpm[51] = length(Zne)
        fpm[52] = 0
        fpm[53] = 1

        _ensure_poly_rci_state!(state, N, M0)

        fill!(Aq, zero(Complex{T}))
        fill!(Bq, zero(Complex{T}))
        fill!(lambda, zero(Complex{T}))
        fill!(q, zero(Complex{T}))
        fill!(res, zero(T))

        if fpm[5] == 1
            # User-provided initial subspace: normalize columns, replace zero columns
            fallback_rng = MersenneTwister(hash((N, M0, :fallback_poly)))
            for j in 1:M0
                normval = norm(work[:, j])
                if normval > 0
                    work[:, j] ./= normval
                else
                    for i in 1:N
                        work[i, j] = Complex{T}(randn(fallback_rng, T), randn(fallback_rng, T))
                    end
                    work[:, j] ./= norm(work[:, j])
                end
            end
        else
            # Deterministic seeded random subspace for reproducibility
            _feast_seeded_subspace_complex!(view(work, :, 1:M0))
        end

        loop[] = 0

        # Before the first sweep, measure how large each coefficient is: P(z)
        # at d+1 points of the circle through the farthest contour node,
        # applied to one random unit probe (see FeastPolyRCIState).
        probe_rng = MersenneTwister(hash((N, dmax, :poly_probe)))
        probe = Vector{Complex{T}}(undef, N)
        @inbounds for i in 1:N
            probe[i] = Complex{T}(randn(probe_rng, T), randn(probe_rng, T))
        end
        probe ./= norm(probe)
        state.probe = probe
        state.probe_values = zeros(Complex{T}, N, dmax + 1)
        s = _feast_residual_scale(Zne)
        state.probe_scale = s > zero(T) && isfinite(s) ? T(s) : one(T)
        state.coeff_norms = T[]
        state.probe_next = 1
        _feast_poly_request_probes!(state, dmax, M0, lambda, q, mode, ijob)
        return
    end

    if ijob[] == Int(Feast_RCI_FACTORIZE)
        ijob[] = Int(Feast_RCI_SOLVE)
        return
    end

    if ijob[] == Int(Feast_RCI_SOLVE)
        e = fpm[50]  # Get current integration point from fpm
        ne = fpm[51]  # Get total integration points from fpm

        if !state.initialized
            _ensure_poly_rci_state!(state, N, M0)
        end

        # Beyn's moments S0 = Σ w_e Y_e and S1 = Σ w_e μ_e Y_e, in the scaled
        # variable μ = (z - Emid)/r. workc holds Y_e = P(z_e)⁻¹ work.
        S0 = state.S0
        S1 = state.S1
        weight = Wne[e]
        μe = (Zne[e] - Emid) / r
        if state.refine
            # Refinement: work holds the residuals r_j = P(λ_j) x_j of the
            # previous Ritz pairs, and S0, S1 were seeded with ρ(λ_j) x_j and
            # τ(λ_j) x_j at the start of the sweep. Subtracting
            # w_e/(z_e - λ_j) P(z_e)⁻¹ r_j turns column j into the contour
            # integral of P(z)⁻¹ (P(z) - P(λ_j))/(z - λ_j) x_j: the plain
            # resolvent moments of x_j up to a term that shrinks with r_j.
            @inbounds for col in 1:state.ncols
                λ = state.ritz[col]
                isfinite(λ) || continue
                c0 = weight / (Zne[e] - λ)
                c1 = c0 * μe
                for row in 1:N
                    val = workc[row, col]
                    S0[row, col] -= c0 * val
                    S1[row, col] -= c1 * val
                end
            end
        else
            if e == 1
                fill!(S0, zero(Complex{T}))
                fill!(S1, zero(Complex{T}))
                size(state.moments) == (dmax, M0) ||
                    (state.moments = Matrix{Complex{T}}(undef, dmax, M0))
                length(state.moment_mass) == dmax ||
                    (state.moment_mass = Vector{T}(undef, dmax))
                size(state.row_mass) == (N, min(2, dmax)) ||
                    (state.row_mass = Matrix{T}(undef, N, min(2, dmax)))
                length(state.projected) == M0 ||
                    (state.projected = Vector{Complex{T}}(undef, M0))
                fill!(state.moments, zero(Complex{T}))
                fill!(state.moment_mass, zero(T))
                fill!(state.row_mass, zero(T))
            end
            zweight = weight * μe
            @inbounds for col in 1:M0
                for row in 1:N
                    val = workc[row, col]
                    term = weight * val
                    zterm = zweight * val
                    S0[row, col] += term
                    S1[row, col] += zterm
                    state.row_mass[row, 1] += abs(term)
                    dmax > 1 && (state.row_mass[row, 2] += abs(zterm))
                end
            end
            # Projected moments of every order up to d-1 (see the state).
            projected = state.projected
            @inbounds for col in 1:M0
                projected[col] = dot(state.probe, view(workc, :, col))
            end
            pnorm = norm(projected)
            c = weight
            for i in 1:dmax
                @inbounds for col in 1:M0
                    state.moments[i, col] += c * projected[col]
                end
                state.moment_mass[i] += abs(c) * pnorm
                c *= μe
            end
        end

        fpm[50] = e + 1  # Store incremented counter in fpm
        if e < ne
            Ze[] = Zne[e + 1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        fpm[50] = 1  # Reset for next refinement loop
        try
            # Truncate S0 at its numerical rank before forming the reduced
            # matrix. The projected M0 x M0 form this replaced was singular
            # whenever M0 exceeded the number of eigenvalues inside the
            # contour, which put the residual on a floor that extra contour
            # points made worse rather than better.
            k, B_red = _feast_beyn_reduce!(state, eps(T))
            if k == 0
                # S0 vanishes exactly. That means an empty contour only if the
                # higher moments vanish too; otherwise its roots cancel in S0
                # (a root together with its negative, say) and this method has
                # nothing to work with.
                epsout[] = zero(T)
                empty = !state.refine && _feast_poly_moments_cancel!(state)
                info[] = empty ? Int(Feast_SUCCESS) :
                         Int(Feast_ERROR_NO_CONVERGENCE)
                mode[] = 0
                ijob[] = Int(Feast_RCI_DONE)
                fpm[52] = 0
                fpm[53] = 0
                state.initialized = false
                return
            end

            # Keep the reduced matrix (in the scaled variable μ) visible to
            # callers that inspect the RCI workspace.
            copyto!(view(Aq, 1:k, 1:k), B_red)

            F = eigen(B_red)
            μ_red = F.values
            v_red = F.vectors
            λ_red = Emid .+ r .* μ_red

            # Every Ritz pair is kept for the next sweep: the ones outside the
            # contour track the nearby spectrum the way the extra columns of a
            # linear FEAST subspace do. Inside ones go first, then the rest by
            # distance from the region.
            inside = [isfinite(λ) && (boundary === nothing ?
                      feast_inside_gcontour(λ, Emid, r; fpm=fpm) :
                      _feast_inside_boundary(Complex{T}(λ), boundary)) for λ in λ_red]
            order = sortperm(collect(1:k); by=i -> (inside[i] ? 0 : 1,
                                                    isfinite(μ_red[i]) ? abs(μ_red[i]) : T(Inf)))
            basis = view(state.basis, :, 1:k)
            M = 0
            for (slot, i) in enumerate(order)
                inside[i] && (M += 1)
                lambda[slot] = λ_red[i]
                q_col = view(q, :, slot)
                # Beyn lifts an eigenvector of the reduced matrix back with the
                # truncated left singular basis, not with the raw trial block.
                mul!(q_col, basis, view(v_red, :, i))
                q_norm = norm(q_col)
                q_norm > zero(T) && (q_col ./= q_norm)
            end
            state.refine || (state.room = k < M0)
            state.ncols = k
            state.inside = M
            fpm[52] = M
            # Residuals of every pair: the inside ones decide convergence, and
            # all of them drive the next refinement sweep.
            mode[] = k
            ijob[] = Int(Feast_RCI_MULT_A)
            return
        catch err
            _feast_is_interrupt(err) && rethrow()
            @debug "Polynomial reduced eigenproblem failed" exception=err
            info[] = Int(Feast_ERROR_LAPACK)
            ijob[] = Int(Feast_RCI_DONE)
            fpm[53] = 0  # Clear initialization flag
            state.initialized = false
            return
        end
    end

    if ijob[] == Int(Feast_RCI_MULT_A)
        if state.probe_next > 0
            # workc holds P(z_m) r for the requested evaluation points.
            first = state.probe_next
            count = state.probe_count
            copyto!(view(state.probe_values, :, first:(first + count - 1)),
                    view(workc, :, 1:count))
            state.probe_next = first + count
            if state.probe_next <= dmax + 1
                _feast_poly_request_probes!(state, dmax, M0, lambda, q, mode, ijob)
                return
            end
            state.probe_next = 0
            state.coeff_norms = _feast_poly_coefficient_norms(state.probe_values,
                                                              state.probe_scale, dmax)
            # P(z)⁻¹ D samples the balanced resolvent without changing
            # the caller's solves, explicit seed or residual requests.
            if fpm[5] != 1
                shifts = _feast_poly_row_exponents(state.probe_values)
                if shifts !== nothing
                    block = view(work, :, 1:M0)
                    block .= _feast_scale_complex.(block, shifts)
                end
            end
            fill!(lambda, zero(Complex{T}))
            fill!(q, zero(Complex{T}))
            mode[] = 0
            Ze[] = Zne[1]
            ijob[] = Int(Feast_RCI_FACTORIZE)
            return
        end

        if !state.initialized
            _ensure_poly_rci_state!(state, N, M0)
        end
        k = state.ncols
        M = state.inside
        for j in 1:k
            # The caller writes P(lambda_j) * q_j into workc, so the polynomial
            # residual is that column's norm -- there is no separate lambda*q
            # term to subtract, unlike the linear kernels. Normalized as a
            # backward error, it is the same whatever units P and λ are in.
            qnorm = norm(view(q, :, j))
            scale = _feast_poly_backward_scale(state.coeff_norms, lambda[j])
            (scale > zero(T) && isfinite(scale)) || (scale = max(abs(lambda[j]), one(T)))
            res[j] = norm(view(workc, :, j)) / (scale * max(qnorm, eps(T)))
        end
        epsout[] = M > 0 ? maximum(view(res, 1:M)) : zero(T)

        eps_tolerance = feast_tolerance(fpm, T)
        maxloop = max(1, fpm[4])
        if M > 0 && !state.refine && dmax > 1 && !state.unresolved
            state.unresolved = _feast_poly_missing_direction(state, q, res, eps_tolerance)
        end

        if M == 0
            # On the first sweep the moments of an integrand without poles
            # inside cancel to quadrature error. Check all d moments because S0
            # alone can cancel even when there are roots inside. Later sweeps
            # refine the current Ritz pairs, so an accurate exterior pair can
            # persist even when the first sweep missed an interior root.
            empty = !state.refine && _feast_poly_moments_cancel!(state)
            # S0 cancelled to rounding while a higher moment did not: the roots
            # inside cancel in S0 (each with its negative, say), so Beyn's
            # reduced pencil has nothing to work with, and refinement only
            # corrects the pairs that pencil produced -- here rounding noise.
            lost = !empty && !state.refine && _feast_poly_first_moment_lost(state)
            # More sweeps cannot help once every pair has settled outside.
            settled = state.refine && _feast_poly_settled(state, res, eps_tolerance)
            if empty || lost || settled || state.unresolved || loop[] >= maxloop
                epsout[] = zero(T)
                mode[] = 0
                info[] = empty && !state.unresolved ? Int(Feast_SUCCESS) : Int(Feast_ERROR_NO_CONVERGENCE)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0
                state.initialized = false
                return
            end
        else
            # A full-rank moment may hide additional roots. Only a linear
            # problem spanning all N dimensions is complete by construction;
            # higher-degree problems can contain up to dmax*N roots.
            saturated = M == min(N, M0) && M < dmax * N
            converged = epsout[] <= eps_tolerance && !state.unresolved
            if converged && !saturated && k < dmax * N
                edge = boundary isa AbstractVector ? boundary :
                       _feast_region_boundary(T, Emid, r, fpm)
                floor = _feast_filter_floor(edge, Zne, Wne)
                converged = _feast_poly_complete(state, lambda, res, eps_tolerance, floor,
                                                 loop[] + 1, Zne, Wne)
                # More sweeps cannot help once every pair has settled.
                state.crowded = !converged && (loop[] >= maxloop ||
                                               _feast_poly_settled(state, res, eps_tolerance))
            end
            if converged || state.unresolved || state.crowded || loop[] >= maxloop
                feast_sort_general!(lambda, q, res, M)
                mode[] = M
                info[] = saturated ? Int(Feast_ERROR_M0) :
                         converged ? Int(Feast_SUCCESS) : Int(Feast_ERROR_NO_CONVERGENCE)
                ijob[] = Int(Feast_RCI_DONE)
                fpm[53] = 0  # Clear initialization flag
                state.initialized = false
                return
            end
        end

        # Refinement sweep. Re-running the first sweep from the Ritz vectors
        # would only reproduce its quadrature error: Beyn's moments are as
        # accurate as the contour rule, whatever block they are applied to.
        # Instead each pair (λ_j, x_j) is corrected through its residual
        # r_j = P(λ_j) x_j (now in workc): the sweep solves P(z_e) Y = R for the
        # block of residuals and accumulates
        #     S0_j = ρ(λ_j) x_j - Σ_e w_e/(z_e - λ_j) Y_e,j,   ρ(λ) = Σ_e w_e/(z_e - λ),
        # and S1_j likewise with an extra factor μ_e. This is the contour
        # integral of P(z)⁻¹ (P(z) - P(λ_j))/(z - λ_j) x_j, which has the same
        # poles as the resolvent but a quadrature error proportional to r_j:
        # an exact eigenpair makes its two moments exactly ρ x_j and τ x_j, so
        # Beyn's reduction returns its eigenvalue exactly, and components along
        # eigenvectors outside the contour are damped by the filter as in
        # linear FEAST. The refinement therefore converges to working
        # precision instead of stopping at the quadrature error.
        loop[] += 1
        fill!(Aq, zero(Complex{T}))
        fill!(Bq, zero(Complex{T}))
        S0 = state.S0
        S1 = state.S1
        fill!(S0, zero(Complex{T}))
        fill!(S1, zero(Complex{T}))
        @inbounds for j in 1:k
            λ = lambda[j]
            ρ = zero(Complex{T})
            τ = zero(Complex{T})
            for e in eachindex(Zne, Wne)
                c = Wne[e] / (Zne[e] - λ)
                ρ += c
                τ += c * ((Zne[e] - Emid) / r)
            end
            if isfinite(ρ) && isfinite(τ)
                state.ritz[j] = λ
                for row in 1:N
                    S0[row, j] = ρ * q[row, j]
                    S1[row, j] = τ * q[row, j]
                end
            else
                # A Ritz value on a contour node: drop the column from the sweep.
                state.ritz[j] = Complex{T}(NaN, NaN)
            end
        end
        copyto!(view(work, :, 1:k), view(workc, :, 1:k))
        k < M0 && fill!(view(work, :, (k + 1):M0), zero(Complex{T}))
        @inbounds for j in 1:k
            isfinite(state.ritz[j]) || fill!(view(work, :, j), zero(Complex{T}))
        end
        state.refine = true
        fpm[50] = 1  # Reset integration point counter
        Ze[] = Zne[1]
        ijob[] = Int(Feast_RCI_FACTORIZE)
        return
    end

    if ijob[] != Int(Feast_RCI_DONE)
        error("FEAST polynomial RCI kernel: unexpected ijob=$(ijob[]).")
    end
end
