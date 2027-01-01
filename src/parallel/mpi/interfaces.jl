# High-level MPI FeastKit interface
function mpi_feast(A::AbstractMatrix{T}, B::AbstractMatrix{T},
                   interval::Tuple{T,T}; M0::Int = 10,
                   fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0) where T<:Real
    params = _ensure_feast_parameters(fpm)
    initialize = !(A isa SparseMatrixCSC && B isa SparseMatrixCSC)
    return _mpi_real_solve(A, B, interval..., M0, params, comm, root; initialize)
end

# Standard eigenvalue problem MPI interface
function mpi_feast(A::AbstractMatrix{T}, interval::Tuple{T,T};
                   M0::Int = 10, fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0) where T<:Real
    params = _ensure_feast_parameters(fpm)
    return _mpi_real_solve(A, nothing, interval..., M0, params, comm, root;
                           initialize=!(A isa SparseMatrixCSC))
end

function mpi_feast(A::SparseMatrixCSC{Complex{T},Int},
                   B::SparseMatrixCSC{Complex{T},Int},
                   interval::Tuple{T,T}; M0::Int = 10,
                   fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0,
                   solver::Symbol = :direct,
                   solver_tol::Real = 0.0,
                   solver_maxiter::Int = 500,
                   solver_restart::Int = 30) where T<:Real
    Emin, Emax = interval
    params = _ensure_feast_parameters(fpm)

    return mpi_feast_hcsrgv!(A, B, Emin, Emax, M0, params;
                             comm=comm, root=root, solver=solver,
                             solver_tol=solver_tol,
                             solver_maxiter=solver_maxiter,
                             solver_restart=solver_restart)
end

function mpi_feast(A::SparseMatrixCSC{Complex{T},Int},
                   interval::Tuple{T,T}; M0::Int = 10,
                   fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0,
                   kwargs...) where T<:Real
    return mpi_feast_hcsrev!(A, interval..., M0, _ensure_feast_parameters(fpm);
                             comm, root, kwargs...)
end

function mpi_feast(A::Matrix{Complex{T}},
                   B::Matrix{Complex{T}},
                   interval::Tuple{T,T}; M0::Int = 10,
                   fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0,
                   solver::Symbol = :direct,
                   solver_tol::Real = 0.0,
                   solver_maxiter::Int = 500,
                   solver_restart::Int = 30) where T<:Real
    Emin, Emax = interval
    params = _ensure_feast_parameters(fpm)

    return mpi_feast_hegv!(A, B, Emin, Emax, M0, params;
                           comm=comm, root=root, solver=solver,
                           solver_tol=solver_tol,
                           solver_maxiter=solver_maxiter,
                           solver_restart=solver_restart)
end

function mpi_feast(A::Matrix{Complex{T}},
                   interval::Tuple{T,T}; M0::Int = 10,
                   fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                   comm::MPI.Comm = MPI.COMM_WORLD,
                   root::Int = 0,
                   kwargs...) where T<:Real
    return mpi_feast_heev!(A, interval..., M0, _ensure_feast_parameters(fpm);
                           comm, root, kwargs...)
end

function mpi_feast_general(A::SparseMatrixCSC{Complex{T},Int},
                           B::SparseMatrixCSC{Complex{T},Int},
                           center::Complex{T}, radius::T; M0::Int = 10,
                           fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                           comm::MPI.Comm = MPI.COMM_WORLD,
                           root::Int = 0,
                           solver::Symbol = :direct,
                           solver_tol::Real = 0.0,
                           solver_maxiter::Int = 500,
                           solver_restart::Int = 30) where T<:Real
    params = _ensure_feast_parameters(fpm)

    return mpi_feast_gcsrgv!(A, B, center, radius, M0, params;
                             comm=comm, root=root, solver=solver,
                             solver_tol=solver_tol,
                             solver_maxiter=solver_maxiter,
                             solver_restart=solver_restart)
end

function mpi_feast_general(A::SparseMatrixCSC{Complex{T},Int},
                           center::Complex{T}, radius::T; M0::Int = 10,
                           fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                           comm::MPI.Comm = MPI.COMM_WORLD,
                           root::Int = 0,
                           kwargs...) where T<:Real
    return mpi_feast_gcsrev!(A, center, radius, M0, _ensure_feast_parameters(fpm);
                             comm, root, kwargs...)
end

function mpi_feast_general(A::Matrix{Complex{T}},
                           B::Matrix{Complex{T}},
                           center::Complex{T}, radius::T; M0::Int = 10,
                           fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                           comm::MPI.Comm = MPI.COMM_WORLD,
                           root::Int = 0,
                           solver::Symbol = :direct,
                           solver_tol::Real = 0.0,
                           solver_maxiter::Int = 500,
                           solver_restart::Int = 30) where T<:Real
    params = _ensure_feast_parameters(fpm)

    return mpi_feast_gegv!(A, B, center, radius, M0, params;
                           comm=comm, root=root, solver=solver,
                           solver_tol=solver_tol,
                           solver_maxiter=solver_maxiter,
                           solver_restart=solver_restart)
end

function mpi_feast_general(A::Matrix{Complex{T}},
                           center::Complex{T}, radius::T; M0::Int = 10,
                           fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                           comm::MPI.Comm = MPI.COMM_WORLD,
                           root::Int = 0,
                           kwargs...) where T<:Real
    return mpi_feast_geev!(A, center, radius, M0, _ensure_feast_parameters(fpm);
                           comm, root, kwargs...)
end
