function _feast_auto_limits(A, B, max_subspace_size, initial)
    N = size(A, 1)
    size(A) == (N, N) || throw(ArgumentError("A must be square"))
    B === nothing || size(B) == size(A) || throw(DimensionMismatch("B must match A"))
    limit = max_subspace_size === nothing ? N : max_subspace_size
    limit isa Integer && !(limit isa Bool) && 0 < limit <= N ||
        throw(ArgumentError("max_subspace_size must be an integer between 1 and the matrix dimension"))
    initial === nothing || initial isa AbstractMatrix ||
        throw(ArgumentError("initial_subspace must be a matrix"))
    seed_width = initial === nothing ? 0 : size(initial, 2)
    seed_width <= limit || throw(ArgumentError("initial_subspace exceeds max_subspace_size"))
    return N, limit, seed_width
end

# Automatic sizing is opt-in. A count estimate chooses the first width; a
# saturation status or nonconvergence with inadequate oversampling triggers
# bounded growth. A failed linear solve without Ritz pairs does not trigger it.
function _feast_auto_solve(A, B, region, options; M0=nothing,
                           max_subspace_size=nothing, general::Bool=false)
    M0 === nothing || throw(ArgumentError("M0 cannot be combined with subspace_size=:auto"))
    params = _feast_named_parameters(options.fpm; tol=options.tol, maxiter=options.maxiter,
                                     quadrature_points=options.quadrature_points, general,
                                     mixed_precision=get(options, :mixed_precision, nothing))
    solver_options = _feast_solver_options(options.solver, options.solver_opts;
                                           matrix_free=!(A isa AbstractMatrix))
    initial = options.initial_subspace
    if A isa AbstractMatrix
        function initial_sizing()
            # Include the dimension checks in the root's failure broadcast.
            N, cap, seed = _feast_auto_limits(A, B, max_subspace_size, initial)
            estimate = general ? feast_estimate_count(A, region...; B, fpm=params, nprobe=min(8,N)) :
                                 feast_estimate_count(A, region; B, fpm=params, nprobe=min(8,N))
            isfinite(estimate) || throw(ArgumentError("Eigenvalue count estimate is not finite; specify subspace_size explicitly"))
            proposed = max(4, seed + 2, ceil(Int, 1.5 * clamp(estimate, 0, N)) + 2)
            return min(cap, proposed), cap
        end
        # The MPI root owns the contour (including its process-local registration).
        # The resulting width and cap must agree through all collective retries.
        requested = _normalize_backend(options.parallel, options.backend)
        mpi_sizing = requested in (:auto, :mpi) && _mpi_backend_ready(options.comm) &&
                     _mpi_extension_loaded() &&
                     _feast_backend_control_issue(:mpi, solver_options, A, params, initial; general) === nothing
        width, limit = if mpi_sizing
            _mpi_auto_sizing(initial_sizing, options.comm)
        else
            initial_sizing()
        end
    else
        # Matrix-free sizing starts with the usual estimate of six eigenvalues.
        _, limit, seed_width = _feast_auto_limits(A, B, max_subspace_size, initial)
        width = min(limit, max(11, seed_width + 2))
    end
    while true
        opts = (; options..., fpm=copy(params), subspace_size=width)
        args = _feast_matrix_args(A, B)
        result = general ? feast_general(args..., region...; opts...) : feast(args..., region; opts...)
        saturated = result.info == Int(Feast_ERROR_M0) ||
                    (result.info == Int(Feast_ERROR_NO_CONVERGENCE) && result.M > 0 &&
                     width < ceil(Int, 1.5result.M) + 2)
        saturated && width < limit || return result
        width = min(limit, max(width + 1, 2width))
    end
end
