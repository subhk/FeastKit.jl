function _mpi_solver_choice(solver::Symbol)
    solver_choice = solver == :iterative ? :gmres : solver
    solver_choice in (:direct, :gmres) ||
        throw(ArgumentError("Unsupported MPI FEAST solver '$solver'. Use :direct, :gmres, or :iterative."))
    solver_choice == :gmres && !FEAST_KRYLOV_AVAILABLE[] &&
        throw(ArgumentError("Krylov.jl is required for iterative MPI FEAST solves. Run `using Krylov` to load the FeastKitKrylovExt extension."))
    return solver_choice
end

# Inner solves need headroom below the requested outer eigenpair residual.
# Use the same precision-aware outer target as the driver, and never ask a
# default inner solve for accuracy below machine epsilon. Explicit tolerances
# remain a caller-controlled override.
function _mpi_solver_tolerance(fpm, ::Type{T}, solver_tol) where T<:AbstractFloat
    return solver_tol == 0 ? max(T(0.01)*feast_tolerance(fpm,T),eps(T)) : T(solver_tol)
end

function _mpi_complex_setup(A::AbstractMatrix{Complex{T}}, B, region, M0, fpm, comm,
                            solver, solver_tol, solver_restart; general=false) where T
    return _mpi_setup(comm) do
        n = _mpi_check_inputs(A, B, region..., M0, fpm; general)
        choice = _mpi_solver_choice(solver)
        tolerance = _mpi_solver_tolerance(fpm, T, solver_tol)
        workspace = choice === :gmres ? _feast_krylov_workspace(n, T, solver_restart, solver_tol == 0) : nothing
        (n, choice, tolerance, workspace)
    end
end

function _mpi_distribute_complex_contour!(mpi_state::MPIFeastState{T},
                                          Zne_global::Vector{Complex{T}},
                                          Wne_global::Vector{Complex{T}}) where T<:Real
    for (i, global_idx) in enumerate(mpi_state.local_points)
        mpi_state.local_Zne[i] = Zne_global[global_idx]
        mpi_state.local_Wne[i] = Wne_global[global_idx]
    end
    return mpi_state
end

# The drivers use the filtered subspace directly. Reuse their three
# projection buffers and the per-solve Krylov workspace across all sweeps.
function _mpi_iterative_projection!(dest, solution, rhs, A, B, Q, nodes, weights,
                                    tol, maxiter, restart, workspace; coupled=0)
    fill!(dest, zero(eltype(dest)))
    isempty(nodes) && return true
    B === nothing ? copyto!(rhs, Q) : mul!(rhs, B, Q)
    for i in eachindex(nodes, weights)
        FeastKit._feast_shifted_solve!(solution, rhs, A, B, nodes[i], size(Q, 2),
                                      tol, maxiter, restart;
                                      workspace, trial=Q, coupled) || return false
        w = weights[i]
        @. dest += w * solution
    end
    return true
end

# The Ritz reordering scratch is free until the new Ritz vectors are formed.
# Build the thin Q there, retaining the filtered block for convergence tests.
function _mpi_complex_basis!(basis, work, projected)
    if size(projected, 1) == size(projected, 2)
        return copyto!(basis, I)
    end
    return copyto!(basis, qr!(copyto!(work, projected)).Q)
end

function mpi_compute_complex_residuals!(A::AbstractMatrix{Complex{T}},
                                        B::Union{AbstractMatrix{Complex{T}},Nothing},
                                        lambda::AbstractVector,
                                        q::Matrix{Complex{T}},
                                        res::Vector{T},
                                        M::Int,
                                        comm::MPI.Comm;
                                        scale = _feast_default_residual_scale(lambda, M),
                                        interval = nothing,
                                        residual = Vector{Complex{T}}(undef, size(A, 1)),
                                        Bq = similar(residual),
                                        lambda_tmp = nothing) where T<:Real
    rank = MPI.Comm_rank(comm)
    nprocs = MPI.Comm_size(comm)
    eigs_per_rank = div(M, nprocs)
    remainder = M % nprocs
    start_idx = rank * eigs_per_rank + min(rank, remainder) + 1
    local_count = eigs_per_rank + (rank < remainder ? 1 : 0)
    end_idx = start_idx + local_count - 1

    fill!(res, zero(T))
    # With an interval, the owner of a pair also settles its eigenvalue (see
    # _feast_interval_quotient), and the others need the settled value.
    local_lambda = if interval !== nothing
        tmp = lambda_tmp === nothing ? similar(lambda, M) : view(lambda_tmp, 1:M)
        fill!(tmp, zero(eltype(lambda)))
    end
    success = _mpi_collective_try(comm) do
        for j in start_idx:min(end_idx, M)
            qj = view(q, :, j)
            mul!(residual, A, qj)
            bq = B === nothing ? qj : mul!(Bq, B, qj)
            λ = lambda[j]
            if interval !== nothing
                λ = local_lambda[j] = _feast_interval_quotient(λ, qj, residual, bq, interval, scale)
            end
            @. residual = residual - λ * bq
            res[j] = _feast_scaled_residual(residual, bq, λ, scale)
        end
    end
    success || return false
    MPI.Allreduce!(res, +, comm)
    interval === nothing || MPI.Allreduce!(local_lambda, view(lambda, 1:M), +, comm)
    return true
end
