# Promote all assembled inputs together, including matching complex integer
# coefficients and center. The companion linearization needs dense matrices.
function feast_polynomial(coeffs::AbstractVector{<:AbstractMatrix}, center::Number, radius::Real;
                          M0::Union{Int,Nothing}=nothing,
                          fpm::Union{Vector{Int}, FeastParameters, Nothing}=nothing)
    isempty(coeffs) && throw(ArgumentError("feast_polynomial needs at least one coefficient matrix"))
    T = float(mapreduce(C -> _real_component_type(eltype(C)), promote_type, coeffs;
                        init=promote_type(_real_component_type(typeof(center)), typeof(radius))))
    _feast_check_supported_eltype(T)
    width = isnothing(M0) ? min(10, size(first(coeffs), 1)) : M0
    dense_coeffs = Matrix{Complex{T}}[Matrix{Complex{T}}(C) for C in coeffs]
    return feast_pep!(dense_coeffs, length(coeffs) - 1, Complex{T}(center), T(radius),
                      width, _ensure_feast_parameters(fpm))
end
