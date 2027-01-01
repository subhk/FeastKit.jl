# Public assembled symmetric, Hermitian, and general eigenproblem entry points.

# Main Feast interface functions
"""
    feast(A, [B,] interval; subspace_size=10, tol=1e-12, maxiter=20,
          quadrature_points=8, solver=:direct, solver_opts=(;), kwargs...)

Compute symmetric/Hermitian eigenpairs in `interval`. `subspace_size` (legacy
alias `M0`) should exceed the expected eigenvalue count. `tol` rounds down to
a decimal power in `[1e-16, 1]`; Float32 retains its precision floor. Node counts
follow the integration rule configured in `fpm`. Named options cannot conflict
with explicit `fpm` entries and use a copy when overriding its settings.

Use `subspace_size=:auto` with an optional `max_subspace_size` cap for count
estimation and bounded growth. Pass `initial_subspace=previous.vectors` for
serial or matrix-free warm starts. `mixed_precision=true` enables Float32
residual correction solves with Float64 residual checks on serial dense
Float64/ComplexF64 direct problems (`fpm[42]=1`, default 0).

Use `solver=:gmres` after loading Krylov for iterative shifted solves, with
`solver_opts=(rtol=..., maxiter=..., restart=...)`. Outer `maxiter` limits FEAST
refinement; `solver_opts.maxiter` limits each inner solve. Serial assembled
drivers support both solvers; complex MPI drivers also support GMRES. Explicit
unsupported backends raise an error; `backend=:auto` permits serial fallback.

The result provides `values`, `vectors`, `converged`, and a status `message`,
alongside the original FEAST fields. Check `converged` before using eigenpairs.
"""
function feast(A::AbstractMatrix{T}, B::AbstractMatrix{T},
               interval::Tuple{T,T}; M0::Union{Int,Nothing} = nothing,
               fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
               subspace_size=nothing, tol=nothing, maxiter=nothing,
               initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
               quadrature_points=nothing, solver::Symbol=:direct,
               solver_opts::NamedTuple=NamedTuple(),
               backend::Union{Symbol, Nothing} = nothing,
               parallel::Union{Bool, Symbol, Nothing} = nothing,
               strict_backend::Bool = false,
               use_threads::Bool = true,
               comm = nothing) where T<:AbstractFloat
    if subspace_size === :auto
        return _feast_auto_solve(A, B, interval, (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=false)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec, B_exec) =
        _feast_prepare_assembled(A, B, interval; M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace)

    return _execute_feast(A_exec, B_exec, interval, backend_choice, M0, params,
                          comm, use_threads, allow_backend_fallback; solver_options=solver_options)
end

function feast(A::AbstractMatrix{Complex{T}}, B::AbstractMatrix{Complex{T}},
               interval::Tuple{T,T}; M0::Union{Int,Nothing} = nothing,
               fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
               subspace_size=nothing, tol=nothing, maxiter=nothing,
               initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
               quadrature_points=nothing, solver::Symbol=:direct,
               solver_opts::NamedTuple=NamedTuple(),
               backend::Union{Symbol, Nothing} = nothing,
               parallel::Union{Bool, Symbol, Nothing} = nothing,
               strict_backend::Bool = false,
               use_threads::Bool = true,
               comm = nothing) where T<:AbstractFloat
    if subspace_size === :auto
        return _feast_auto_solve(A, B, interval, (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=false)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec, B_exec) =
        _feast_prepare_assembled(A, B, interval; M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace)

    return _execute_feast(A_exec, B_exec, interval, backend_choice, M0, params,
                          comm, use_threads, allow_backend_fallback; solver_options=solver_options)
end

function feast(A::AbstractMatrix{T}, interval::Tuple{T,T};
               M0::Union{Int,Nothing} = nothing, fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
               subspace_size=nothing, tol=nothing, maxiter=nothing,
               initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
               quadrature_points=nothing, solver::Symbol=:direct,
               solver_opts::NamedTuple=NamedTuple(),
               backend::Union{Symbol, Nothing} = nothing,
               parallel::Union{Bool, Symbol, Nothing} = nothing,
               strict_backend::Bool = false,
               use_threads::Bool = true, comm = nothing) where T<:AbstractFloat
    if subspace_size === :auto
        return _feast_auto_solve(A, nothing, interval, (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=false)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec) =
        _feast_prepare_assembled(A, nothing, interval; M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace)

    return _execute_feast(A_exec, nothing, interval, backend_choice, M0, params,
                          comm, use_threads, allow_backend_fallback; solver_options=solver_options)
end

function feast(A::AbstractMatrix{Complex{T}}, interval::Tuple{T,T};
               M0::Union{Int,Nothing} = nothing, fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
               subspace_size=nothing, tol=nothing, maxiter=nothing,
               initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
               quadrature_points=nothing, solver::Symbol=:direct,
               solver_opts::NamedTuple=NamedTuple(),
               backend::Union{Symbol, Nothing} = nothing,
               parallel::Union{Bool, Symbol, Nothing} = nothing,
               strict_backend::Bool = false,
               use_threads::Bool = true, comm = nothing) where T<:AbstractFloat
    if subspace_size === :auto
        return _feast_auto_solve(A, nothing, interval, (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=false)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec) =
        _feast_prepare_assembled(A, nothing, interval; M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace)

    return _execute_feast(A_exec, nothing, interval, backend_choice, M0, params,
                          comm, use_threads, allow_backend_fallback; solver_options=solver_options)
end

"""
    feast_general(A, [B,] center, radius; kwargs...)

Compute general eigenpairs inside a circular complex region. Accepts the same
named options as [`feast`](@ref), with `quadrature_points` setting the full
contour count (default 16). Returns `FeastGeneralResult`. For other full contour
shapes, pass a `FeastContour` directly to `feast(A, contour)`.
"""
function feast_general(A::AbstractMatrix, B::AbstractMatrix,
                       center::Complex{T}, radius::T; M0::Union{Int,Nothing} = nothing,
                       fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                       subspace_size=nothing, tol=nothing, maxiter=nothing,
                       initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
                       quadrature_points=nothing, solver::Symbol=:direct,
                       solver_opts::NamedTuple=NamedTuple(),
                       backend::Union{Symbol, Nothing} = nothing,
                       parallel::Union{Bool, Symbol, Nothing} = nothing,
                       strict_backend::Bool = false,
                       use_threads::Bool = true,
                       comm = nothing) where T<:Real
    if subspace_size === :auto
        return _feast_auto_solve(A, B, (center, radius), (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=true)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec, B_exec, center_exec, radius_exec) =
        _feast_prepare_assembled(A, B, (center, radius); M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace, general=true)

    return _execute_feast_general(A_exec, B_exec, center_exec, radius_exec,
                                  backend_choice, M0, params, comm, use_threads,
                                  allow_backend_fallback; solver_options=solver_options)
end

function feast_general(A::AbstractMatrix, B::AbstractMatrix,
                       center::Complex{Tc}, radius::Tr; kwargs...) where {Tc<:Real, Tr<:Real}
    T = promote_type(Tc, Tr)
    center_promoted = Complex{T}(center)
    radius_promoted = convert(T, radius)
    return feast_general(A, B, center_promoted, radius_promoted; kwargs...)
end

function feast_general(A::AbstractMatrix, center::Complex{T}, radius::T;
                       M0::Union{Int,Nothing} = nothing, fpm::Union{Vector{Int}, FeastParameters, Nothing} = nothing,
                       subspace_size=nothing, tol=nothing, maxiter=nothing,
                       initial_subspace=nothing, max_subspace_size=nothing, mixed_precision=nothing,
                       quadrature_points=nothing, solver::Symbol=:direct,
                       solver_opts::NamedTuple=NamedTuple(),
                       backend::Union{Symbol, Nothing} = nothing,
                       parallel::Union{Bool, Symbol, Nothing} = nothing,
                       strict_backend::Bool = false,
                       use_threads::Bool = true,
                       comm = nothing) where T<:Real
    if subspace_size === :auto
        return _feast_auto_solve(A, nothing, (center, radius), (; fpm, tol, maxiter, quadrature_points, solver, solver_opts, initial_subspace, mixed_precision, backend, parallel, strict_backend, use_threads, comm);
                                 M0=M0, max_subspace_size=max_subspace_size, general=true)
    end
    max_subspace_size === nothing || throw(ArgumentError("max_subspace_size requires subspace_size=:auto"))

    (; params, solver_options, M0, backend_choice, allow_backend_fallback, A_exec, center_exec, radius_exec) =
        _feast_prepare_assembled(A, nothing, (center, radius); M0=M0, subspace_size=subspace_size, fpm=fpm,
                                tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                                solver=solver, solver_opts=solver_opts, parallel=parallel,
                                backend=backend, strict_backend=strict_backend, comm=comm, mixed_precision=mixed_precision, initial_subspace=initial_subspace, general=true)

    return _execute_feast_general(A_exec, nothing, center_exec, radius_exec,
                                  backend_choice, M0, params, comm, use_threads,
                                  allow_backend_fallback; solver_options=solver_options)
end

function feast_general(A::AbstractMatrix, center::Complex{Tc}, radius::Tr; kwargs...) where {Tc<:Real, Tr<:Real}
    T = promote_type(Tc, Tr)
    center_promoted = Complex{T}(center)
    radius_promoted = convert(T, radius)
    return feast_general(A, center_promoted, radius_promoted; kwargs...)
end

function feast(A::AbstractMatrix, interval::Tuple{Real,Real}; kwargs...)
    Ap = _feast_promote_eltype(A)
    Ap === A && typeof(interval) === typeof(_feast_promote_interval(Ap, interval)) &&
        throw(ArgumentError("feast does not support element type $(eltype(A))"))
    return feast(Ap, _feast_promote_interval(Ap, interval); kwargs...)
end

# `I` as the mass matrix is the standard problem, and `c*I` a scaled one.
_feast_with_mass(solve, A, B::UniformScaling, region...; kwargs...) =
    isone(B.λ) ? solve(A, region...; kwargs...) :
                 solve(A, Diagonal(fill(B.λ, size(A, 1))), region...; kwargs...)
feast(A::AbstractMatrix, B::UniformScaling, region::Union{Tuple{Real,Real},FeastContour}; kwargs...) =
    _feast_with_mass(feast, A, B, region; kwargs...)
feast_general(A::AbstractMatrix, B::UniformScaling, center::Number, radius::Real; kwargs...) =
    _feast_with_mass(feast_general, A, B, center, radius; kwargs...)

# A real center is a point on the real axis.
feast_general(A::AbstractMatrix, center::Real, radius::Real; kwargs...) =
    feast_general(A, complex(float(center)), radius; kwargs...)
feast_general(A::AbstractMatrix, B::AbstractMatrix, center::Real, radius::Real; kwargs...) =
    feast_general(A, B, complex(float(center)), radius; kwargs...)

function feast(A::AbstractMatrix, B::AbstractMatrix, interval::Tuple{Real,Real}; kwargs...)
    Ap = _feast_promote_eltype(A)
    Bp = _feast_promote_eltype(B)
    if eltype(Ap) !== eltype(Bp)
        TE = promote_type(eltype(Ap), eltype(Bp))
        Ap = _materialize_matrix_eltype(Ap, TE)
        Bp = _materialize_matrix_eltype(Bp, TE)
    end
    return feast(Ap, Bp, _feast_promote_interval(Ap, interval); kwargs...)
end
