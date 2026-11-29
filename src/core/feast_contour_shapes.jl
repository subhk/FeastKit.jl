# Vertices of the boundary polygon that decides membership for the built-in
# circle and ellipse (see `feast_ellipse`).
const _FEAST_SHAPE_BOUNDARY_POINTS = 4096

"""
    feast_circle(center, radius; n=64)

Construct a full circular `FeastContour` using `n ≥ 3` midpoint trapezoidal
nodes. `center` may be real or complex; `radius` must be finite and positive.
Weights already include `dz/(2π*im)`. Solve with `feast(A, contour)` or
`feast(A, B, contour)`. No parameters are modified here.
See also [`feast_ellipse`](@ref) and [`feast_rectangle`](@ref).
"""
feast_circle(center::Number, radius::Real; n::Int=64) =
    feast_ellipse(center, radius, radius; n=n)

"""
    feast_ellipse(center, a, b; n=64, rotation=0)

Construct a full elliptical `FeastContour` with positive finite semiaxes
`a` and `b`, rotated counterclockwise by `rotation` **radians**. `n ≥ 3`
midpoint trapezoidal nodes follow the boundary counterclockwise. All geometry
must be finite. Weights include `dz/(2π*im)`; do not normalize them again.

Use with `feast(A, contour)` or `feast(A, B, contour)`.
These full contours are not the half-contours returned
by [`feast_contour_expert`](@ref) for symmetric/Hermitian interval problems.
"""
function feast_ellipse(center::Number, a::Real, b::Real;
                       n::Int=64, rotation::Real=0)
    n >= 3 || throw(ArgumentError("n must be at least 3"))
    isfinite(center) && isfinite(a) && isfinite(b) && isfinite(rotation) ||
        throw(ArgumentError("Contour geometry must be finite"))
    a > 0 && b > 0 || throw(ArgumentError("Semiaxes must be positive"))
    T = float(promote_type(typeof(real(center)), typeof(a), typeof(b), typeof(rotation)))
    # Keep consecutive boundary angles distinct before rounding the vertices
    # to the requested storage type (a Float16 cannot represent every index).
    R = promote_type(T, Float32)
    c, aa, bb = Complex{R}(center), R(a), R(b)
    rot = cis(R(rotation))
    nodes = Vector{Complex{T}}(undef, n)
    weights = similar(nodes)
    for j in 1:n
        θ = 2R(π) * ((R(j) - R(0.5)) / n)
        nodes[j] = c + rot * complex(aa * cos(θ), bb * sin(θ))
        weights[j] = rot * complex(bb * cos(θ), aa * sin(θ)) / n
    end
    # Membership is decided by the ellipse, not by the polygon through the
    # quadrature nodes: that polygon cuts off a sliver of relative width
    # 1 - cos(π/n) which the filter still captures. A fine boundary polygon
    # makes the difference negligible (3e-7 of the semiaxes).
    m = max(n, _FEAST_SHAPE_BOUNDARY_POINTS)
    boundary = Vector{Complex{T}}(undef, m)
    for j in 1:m
        θ = 2R(π) * ((R(j) - R(0.5)) / m)
        boundary[j] = c + rot * complex(aa * cos(θ), bb * sin(θ))
    end
    return FeastContour{T}(nodes, weights, boundary)
end

"""
    feast_rectangle(xmin, xmax, ymin, ymax; points_per_edge=32)

Construct a full counterclockwise box contour with strictly increasing finite
real and imaginary bounds. Uses midpoint quadrature with `points_per_edge ≥ 1`
nodes on each edge (total `4points_per_edge`). Weights include `dz/(2π*im)`.
Increase the count for eigenvalues close to an edge; avoid eigenvalues on the
boundary. Solve with `feast(A, contour)` or `feast(A, B, contour)`; the rectangle
selects eigenvalues, including close to its corners.
"""
function feast_rectangle(xmin::Real, xmax::Real, ymin::Real, ymax::Real;
                         points_per_edge::Int=32)
    all(isfinite, (xmin, xmax, ymin, ymax)) ||
        throw(ArgumentError("Rectangle bounds must be finite"))
    xmin < xmax && ymin < ymax || throw(ArgumentError("Rectangle bounds must increase"))
    points_per_edge >= 1 || throw(ArgumentError("points_per_edge must be positive"))
    T = float(promote_type(typeof(xmin), typeof(xmax), typeof(ymin), typeof(ymax)))
    corners = Complex{T}[complex(xmin, ymin), complex(xmax, ymin),
                          complex(xmax, ymax), complex(xmin, ymax)]
    n = points_per_edge
    nodes = Vector{Complex{T}}(undef, 4n)
    weights = similar(nodes)
    for edge in 1:4
        start = corners[edge]
        step = (corners[mod1(edge+1, 4)] - start) / n
        for j in 1:n
            k = (edge-1)*n+j
            nodes[k] = start + (T(j)-T(0.5))*step
            weights[k] = step / (2T(π)*im)
        end
    end
    return FeastContour{T}(nodes, weights, corners)
end
