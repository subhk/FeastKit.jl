# Execution routing; backend compatibility decisions live in core/feast_backend_policy.jl.

_feast_matrix_args(A, B) = B === nothing ? (A,) : (A, B)

function feast_with_backend(A, B, interval, backend, M0, fpm, comm, use_threads;
                            strict_backend::Bool = false)
    # The low-level helper retains its serial fallback when MPI is unavailable.
    if backend === :mpi && !_mpi_backend_ready(comm)
        strict_backend && throw(ArgumentError(
            "backend=:mpi was requested but MPI is not available; " *
            "load MPI.jl and call MPI.Init() first"))
        return feast_serial(A, B, interval, M0, fpm)
    end
    # `use_threads=false` rules out the threaded backend: an explicit request
    # for it is a contradiction, and an automatic one moves to the workers.
    if backend === :threads && !use_threads
        strict_backend && throw(ArgumentError("backend=:threads conflicts with use_threads=false"))
        backend = _distributed_backend_ready() ? :distributed : :serial
    end
    backend = _feast_compatible_backend(backend, A, B, !strict_backend)
    if backend === :mpi
        comm_options = comm === nothing ? (;) : (; comm=comm)
        return mpi_feast(_feast_matrix_args(A, B)..., interval; M0=M0, fpm=fpm, comm_options...)
    elseif backend in (:threads, :distributed)
        # The parallel drivers thread over contour points with use_threads=true
        # and distribute them over the workers otherwise.
        threaded = backend === :threads
        if A isa SparseMatrixCSC
            return pfeast_scsrgv!(A, B, interval[1], interval[2], M0, fpm;
                                  use_threads=threaded)
        end
        return pfeast_sygv!(A, B, interval[1], interval[2], M0, fpm;
                            use_threads=threaded)
    end
    return feast_serial(A, B, interval, M0, fpm)
end

@inline function _execute_feast(A, B, interval, backend, M0, fpm, comm, use_threads, allow_backend_fallback;
                                solver_options=(;))
    # Centralize backend execution so all high-level Hermitian/symmetric methods
    # share the same fallback semantics.
    if backend != :serial
        try
            if backend === :mpi && get(solver_options, :solver, :direct) !== :direct
                comm_options = comm === nothing ? (;) : (; comm=comm)
                return mpi_feast(_feast_matrix_args(A, B)..., interval; M0=M0, fpm=fpm,
                                 comm_options..., solver_options...)
            end
            return feast_with_backend(A, B, interval, backend, M0, fpm, comm, use_threads;
                                      strict_backend=!allow_backend_fallback)
        catch e
            allow_backend_fallback && !_feast_is_interrupt(e) || rethrow()
            @warn "Backend $backend failed; falling back to serial execution" exception=e
        end
    end
    return _feast_run_serial(A, B, interval, M0, fpm; solver_options...)
end

function _feast_run_serial(A, B, interval, M0, fpm; solver_options...)
    return feast_serial(A, B, interval, M0, fpm; solver_options...)
end

@inline function _execute_feast_general(A, B, center, radius, backend, M0, fpm, comm, use_threads, allow_backend_fallback;
                                        solver_options=(;))
    backend = _feast_compatible_backend(backend, A, B, allow_backend_fallback;
                                        general=true, solver=get(solver_options, :solver, :direct))
    if backend === :mpi && _mpi_backend_ready(comm)
        try
            comm_options = comm === nothing ? (;) : (; comm=comm)
            return mpi_feast_general(_feast_matrix_args(A, B)..., center, radius; M0=M0, fpm=fpm,
                                     comm_options..., solver_options...)
        catch e
            allow_backend_fallback && !_feast_is_interrupt(e) || rethrow()
            @warn "MPI backend for general problems failed; falling back to serial execution" exception=e
        end
    end
    return _feast_run_general_serial(A, B, center, radius, M0, fpm; solver_options...)
end

function _feast_run_general_serial(A, B, center, radius, M0, fpm; solver_options...)
    return feast_general_serial(A, B, center, radius, M0, fpm; solver_options...)
end
