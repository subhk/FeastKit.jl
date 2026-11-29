# Public banded-storage entry point.
function feast_banded(A::Matrix, kla::Int, interval::Tuple{Real,Real};
                      B::Union{Matrix,Nothing}=nothing, klb::Int=0,
                      M0::Union{Int,Nothing}=nothing,
                      fpm::Union{Vector{Int},FeastParameters,Nothing}=nothing,
                      subspace_size=nothing, tol=nothing, maxiter=nothing,
                      quadrature_points=nothing, solver::Symbol=:direct,
                      solver_opts::NamedTuple=NamedTuple())
    # Keyword types do not participate in dispatch. Choose the pencil's common
    # element type before choosing its real symmetric or Hermitian driver.
    T = _feast_float_eltype(B === nothing ? eltype(A) : promote_type(eltype(A), eltype(B)))
    _feast_check_supported_eltype(T)
    A = _feast_promote_eltype(A, T)
    Emin, Emax = _feast_promote_interval(A, interval)
    (; params, solver_options, M0) =
        _feast_prepare_options(size(A, 2); M0=M0, subspace_size=subspace_size, fpm=fpm,
                               tol=tol, maxiter=maxiter, quadrature_points=quadrature_points,
                               solver=solver, solver_opts=solver_opts)

    if B === nothing
        driver = T <: Real ? feast_sbev! : feast_hbev!
        return driver(A, kla, Emin, Emax, M0, params; solver_options...)
    end
    B = _feast_promote_eltype(B, T)
    driver = T <: Real ? feast_sbgv! : feast_hbgv!
    return driver(A, B, kla, klb, Emin, Emax, M0, params; solver_options...)
end
