# Feast auxiliary routines
# Translated from feast_aux.f90

using Printf

# Custom contour registry keyed by integer ID stored in fpm[29].
# Using an Int key (instead of IdDict keyed by Vector identity) ensures that
# copy(fpm) preserves the contour association since the ID travels with the data.
const FEAST_CUSTOM_CONTOURS = Dict{Int, FeastContour}()
const _feast_contour_next_id = Threads.Atomic{Int}(1)
const _feast_contour_lock = ReentrantLock()

function _next_contour_id()
    # IDs are never reused. Recycling them (the old code reset the counter to 1
    # whenever the registry emptied) meant a stale fpm[29] left over from a
    # `copy(fpm)` could silently resolve to an unrelated contour registered
    # later. The counter is an Int, so monotonic growth costs nothing; the
    # registry itself is bounded by delete! and feast_clear_all_contours!.
    return Threads.atomic_add!(_feast_contour_next_id, 1)
end

function _copy_contour(contour::FeastContour{T}) where T<:Real
    vertices = contour.vertices === nothing ? nothing : copy(contour.vertices)
    return FeastContour{T}(copy(contour.Zne), copy(contour.Wne), vertices, contour.ellipse)
end

function feast_distribution_type(N::Int,
                                 ia::AbstractVector{<:Integer},
                                 ja::AbstractVector{<:Integer};
                                 comm::Any = nothing)
    # `ia`/`ja` are the CSR row-pointer / column-index arrays (renamed from
    # `isa`/`jsa`, which shadowed `Base.isa`).
    if length(ia) == N + 1 && !isempty(ja)
        return :csr
    else
        return :unknown
    end
end

"""
    _feast_copy_real!(dest, src)

Copy the real part of `src` into the already allocated real array `dest`.
This replaces `real.(src)` in hot loops, where broadcasting would allocate a
new array before the caller copies it into its workspace.
"""
function _feast_copy_real!(dest::AbstractArray{T}, src::AbstractArray) where T<:Real
    @boundscheck axes(dest) == axes(src) || throw(DimensionMismatch("source and destination axes must match"))
    @inbounds @simd for i in eachindex(dest, src)
        dest[i] = real(src[i])
    end
    return dest
end

"""
    _feast_dense_shifted_identity_minus!(dest, z, A)

Write `z * I - A` into `dest` without materializing the dense identity matrix.
Used by standard Hermitian/symmetric FEAST paths where `B = I`.
"""
function _feast_dense_shifted_identity_minus!(dest::AbstractMatrix{Complex{T}},
                                              z::Complex{T},
                                              A::AbstractMatrix{Complex{T}}) where T<:Real
    @boundscheck begin
        size(A, 1) == size(A, 2) || throw(DimensionMismatch("A must be square"))
        size(dest) == size(A) || throw(DimensionMismatch("destination must match A"))
    end

    @inbounds @simd for i in eachindex(dest, A)
        dest[i] = -A[i]
    end
    @inbounds for i in axes(A, 1)
        dest[i, i] += z
    end
    return dest
end

"""
    _feast_hermitian_part!(dest, src)

Write `(src + src') / 2` into `dest` without allocating temporary adjoint or
broadcast arrays. Hermitian FEAST accumulates complex moment matrices over a
half contour; this helper restores the Hermitian reduced matrices before the
small projected eigenproblem is solved.
"""
function _feast_hermitian_part!(dest::AbstractMatrix{Complex{T}},
                                src::AbstractMatrix{Complex{T}}) where T<:Real
    @boundscheck size(dest) == size(src) || throw(DimensionMismatch("source and destination sizes must match"))
    half = T(0.5)
    @inbounds for j in axes(src, 2), i in axes(src, 1)
        dest[i, j] = half * (src[i, j] + conj(src[j, i]))
    end
    return dest
end

"""
    _feast_real_column!(dest, src)

Write the real eigenvector represented by the complex column `src` into `dest`,
normalized to unit 2-norm. Returns the norm before normalization.

Eigenvectors of a real symmetric pencil are real only up to one global complex
phase. Calling `real.(src)` without removing that phase collapses the column
whenever the phase sits near ±i, which silently returns a near-zero vector in
place of an eigenvector. The largest-magnitude entry fixes the phase.
"""
function _feast_real_column!(dest::AbstractVector{T},
                             src::AbstractVector{Complex{T}}) where T<:Real
    n = length(dest)
    @boundscheck n == length(src) || throw(DimensionMismatch("dest and src must have equal length"))

    pivot = 1
    pivot_mag = zero(T)
    @inbounds for i in 1:n
        mag = abs(src[i])
        if mag > pivot_mag
            pivot_mag = mag
            pivot = i
        end
    end
    rotation = pivot_mag > 0 ? conj(src[pivot]) / pivot_mag : one(Complex{T})

    colnorm = zero(T)
    @inbounds for i in 1:n
        value = real(rotation * src[i])
        dest[i] = value
        colnorm += value * value
    end
    colnorm = sqrt(colnorm)
    if colnorm > 0
        inv_norm = inv(colnorm)
        @inbounds for i in 1:n
            dest[i] *= inv_norm
        end
    end
    return colnorm
end

"""
    _feast_symmetric_part!(A)

Replace `A` by `(A + Aᵀ) / 2` in place. Reduced FEAST pencils are symmetric in
exact arithmetic; forcing the symmetry lets the small eigenproblem use the
symmetric-definite LAPACK path instead of the general one, which would return
complex eigenvalues that the real kernels then have to discard.
"""
function _feast_symmetric_part!(A::AbstractMatrix{T}) where T<:Real
    n = size(A, 1)
    @boundscheck size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    half = T(0.5)
    @inbounds for j in 1:n, i in (j + 1):n
        avg = half * (A[i, j] + A[j, i])
        A[i, j] = avg
        A[j, i] = avg
    end
    return A
end

"""
    _feast_hermitian_part!(A)

In-place `(A + Aᴴ) / 2`, the complex counterpart of [`_feast_symmetric_part!`](@ref).
"""
function _feast_hermitian_part!(A::AbstractMatrix{Complex{T}}) where T<:Real
    n = size(A, 1)
    @boundscheck size(A, 2) == n || throw(DimensionMismatch("A must be square"))
    half = T(0.5)
    @inbounds for j in 1:n
        A[j, j] = complex(real(A[j, j]), zero(T))
        for i in (j + 1):n
            avg = half * (A[i, j] + conj(A[j, i]))
            A[i, j] = avg
            A[j, i] = conj(avg)
        end
    end
    return A
end

# Allow for factorization roundoff while keeping the relative cutoff bounded
# on tall, thin blocks. In Float16, height * eps reaches one at 1024 rows.
function _feast_rank_threshold(rank_tol::T, nrows, scale) where T
    roundoff = min(nrows * eps(T), sqrt(eps(T)))
    return max(rank_tol, roundoff) * scale
end

"""
    _feast_qr_compress!(basis, src, ncols; rank_tol=sqrt(eps(T)), response=Inf, scratch=nothing)

Use pivoted QR to write an orthonormal basis for the numerical column space of
`src[:, 1:ncols]` into `basis`. Returns the detected rank. `rank_tol` is a
threshold relative to the leading `R` diagonal entry, or to `response` if that
is smaller: the filter can amplify an eigenvector next to a quadrature node by
many orders of magnitude, which does not make the other ones negligible.
The optional QR scratch must be separate from the source and basis.
"""
function _feast_qr_compress!(basis::AbstractMatrix{Tv},
                             src::AbstractMatrix{Tv},
                             ncols::Int;
                             rank_tol::T = sqrt(eps(T)),
                             response::T = T(Inf),
                             scratch=nothing) where {T<:Real,Tv<:Union{T,Complex{T}}}
    @boundscheck begin
        0 <= ncols <= size(src, 2) || throw(BoundsError(src, (1, ncols)))
        size(basis, 1) == size(src, 1) || throw(DimensionMismatch("basis row count must match source"))
        size(basis, 2) >= ncols || throw(BoundsError(basis, (1, ncols)))
    end
    ncols == 0 && return 0

    src_block = view(src, :, 1:ncols)
    # AQ is free until the caller forms A times the new basis. Reuse it
    # for the reflectors while preserving the filtered block for screening.
    F = if scratch !== nothing && Tv <: LinearAlgebra.BlasFloat
        qr!(copyto!(view(scratch, :, 1:ncols), src_block), ColumnNorm())
    else
        qr(src_block, ColumnNorm())
    end
    # The diagonal of R is already present in the packed QR storage.
    # Accessing F.R materializes the entire triangular matrix.
    packed = F.factors
    isempty(packed) && return 0

    scale = min(abs(packed[1, 1]), response)
    scale == zero(T) && return 0
    threshold = _feast_rank_threshold(rank_tol, max(size(src_block)...), scale)
    rank = 0
    @inbounds for j in 1:min(size(packed)...)
        abs(packed[j, j]) > threshold || break
        rank += 1
    end

    if rank > 0
        # First `rank` columns of Q without materializing the full thin Q:
        # apply the Householder reflectors to an identity block in place.
        basis_block = view(basis, :, 1:rank)
        fill!(basis_block, zero(Tv))
        @inbounds for i in 1:rank
            basis_block[i, i] = one(Tv)
        end
        lmul!(F.Q, basis_block)
    end
    return rank
end

# With room for the entire space, use I for Rayleigh-Ritz. This preserves
# directions damped below the QR cutoff and avoids moving small eigenvalues
# across an endpoint by O(eps(T) * norm(A)) when rotating a badly scaled pencil.
function _feast_projection_basis!(basis, filtered, ncols; kwargs...)
    ncols == size(filtered, 1) || return _feast_qr_compress!(basis, filtered, ncols; kwargs...)
    fill!(basis, zero(eltype(basis)))
    @inbounds for i in 1:ncols
        basis[i, i] = one(eltype(basis))
    end
    return ncols
end

# Ctrl-C asks a solve to stop. The drivers turn numerical failures into info
# codes, but must let an interrupt through, also one that a task has wrapped.
_feast_is_interrupt(err) = err isa InterruptException
_feast_is_interrupt(err::TaskFailedException) = _feast_is_interrupt(err.task.result)
_feast_is_interrupt(err::CompositeException) = any(_feast_is_interrupt, err.exceptions)
_feast_is_interrupt(err::RemoteException) = _feast_is_interrupt(err.captured.ex)

# Rounding error of a computed eigenvalue, in units of eps on the local scale.
const _FEAST_ENDPOINT_ULPS = 16

# An endpoint eigenvalue can round to either side. Use the spectral scale
# only to select candidates for a separate Rayleigh quotient check.
@inline function _feast_endpoint_slack(Emin::Real, Emax::Real, scale)
    T = float(promote_type(typeof(Emin), typeof(Emax)))
    scale === nothing && return zero(T), zero(T)
    lo, hi = T(Emin), T(Emax)
    half = hi/2 - lo/2
    function slack(endpoint)
        magnitude = max(abs(endpoint), T(scale))
        δ = _FEAST_ENDPOINT_ULPS * eps(T) * magnitude
        return min(δ, half / 64)
    end
    return slack(lo), slack(hi)
end

# Weight the row norm estimates by the support of an individual vector.
function _feast_weighted_rows(x, rows)
    R = promote_type(eltype(rows), Float64)
    s = zero(R)
    for i in eachindex(x, rows)
        s += R(abs(x[i])) * R(rows[i])
    end
    return s
end

# A Ritz vector can mix an exact endpoint with a close exterior root. Both
# Rayleigh quotients can then lie outside. Project just that cluster again,
# away from large eigenvalues in the rest of the pencil. Use the existing
# products, so this requires no extra operator applications or RCI jobs.
function _feast_refine_endpoint_cluster!(lambda, vectors, pencil, perm, m,
                                         endpoint, slack, radius)
    near = false
    count = 0
    for j in 1:m
        gap = abs(lambda[j] - endpoint)
        near |= gap <= slack
        if gap <= radius
            count += 1
            perm[count] = j
        end
    end
    near && count > 1 || return

    AQ, Bq, V, _ = pencil
    cols = view(perm, 1:count)
    W = promote_type(eltype(V), Float64)
    Z = Matrix{W}(view(V, :, cols))
    X = Matrix{W}(view(vectors, :, cols))
    # Write mixed-precision products directly into the small cluster
    # workspaces to avoid promoting all N × m entries of AQ and m × m of Bq.
    AX = similar(X)
    BZ = similar(Z)
    H = X' * mul!(AX, view(AQ, :, 1:m), Z)
    G = Z' * mul!(BZ, Bq, Z)
    F = try
        eigen(Hermitian((H + H') / 2), Hermitian((G + G') / 2))
    catch err
        # A singular reduced mass matrix cannot support this refinement.
        # Retain the original pairs for the quotient and residual checks.
        err isa PosDefException || err isa LinearAlgebra.LAPACKException ||
            err isa SingularException || rethrow()
        return
    end
    vectors[:, cols] .= mul!(AX, X, F.vectors)
    V[:, cols] .= mul!(BZ, Z, F.vectors)
    lambda[cols] .= F.values
    return nothing
end

# Recompute x' (A Q) v / (v' Bq v), where x = Q v. Forming x first keeps
# unrelated, large entries in A from determining the rounding allowance.
# In the full basis Q = I, only terms supported on x contribute.
function _feast_endpoint_quotient(pencil, x, j, value::T, endpoint) where T<:Real
    AQ, Bq, V, rows = pencil
    R = promote_type(T, Float64)
    W = eltype(V) <: Complex ? Complex{R} : R
    a = b = aabs = babs = zero(R)
    for k in axes(V, 1)
        vk = W(V[k, j])
        for i in eachindex(x)
            term = conj(W(x[i])) * W(AQ[i, k]) * vk
            a += real(term)
            aabs += abs(term)
        end
        for i in axes(V, 1)
            term = conj(W(V[i, j])) * W(Bq[i, k]) * vk
            b += real(term)
            babs += abs(term)
        end
    end
    b > 0 && isfinite(b) && isfinite(a) || return value
    gap = abs(a - endpoint * b)
    # With Q = I we see the original entries. Allow for their storage
    # precision and the (possibly wider) quotient arithmetic. A partial
    # projection also rounds A*Q. Even if that product nearly cancels,
    # |x|' |A| |x| <= ‖x‖ ∑ |xᵢ| ‖A[i,:]‖ supplies a local error scale.
    full = length(x) == size(V, 1)
    precision = full ? eps(T) + 2eps(R) : 4eps(T)
    allowance = precision * max(aabs, abs(endpoint) * babs)
    if !full
        allowance = max(allowance, (eps(T) / 2) * norm(x) * _feast_weighted_rows(x, rows))
    end
    return isfinite(allowance) && gap <= allowance ? T(endpoint) : T(a / b)
end

"""
    _feast_reorder_by_interval!(lambda, vectors, perm, lambda_tmp,
                                vector_tmp, Emin, Emax, M0; scale=nothing, pencil=nothing)

Move eigenpairs with eigenvalues in `[Emin, Emax]` to the front of `lambda`
and the matching columns of `vectors`. All scratch storage is provided by the
caller for the permutation. Only a cluster requiring a second projection
needs additional storage.

`scale` is the spectral scale used for residuals. For values near an endpoint,
`pencil = (A*Q, Q'*B*Q, V, rows)` supplies the products, reduced eigenvectors
and estimated row norms for a local Rayleigh quotient check.

Returns the number of eigenvalues inside the interval.
"""
function _feast_reorder_by_interval!(lambda::AbstractVector{Tλ},
                                     vectors::AbstractMatrix{Tv},
                                     perm::AbstractVector{Int},
                                     lambda_tmp::AbstractVector{Tλ},
                                     vector_tmp::AbstractMatrix{Tv},
                                     Emin, Emax, M0::Int; scale=nothing, pencil=nothing) where {Tλ,Tv}
    @boundscheck begin
        length(lambda) >= M0 || throw(BoundsError(lambda, M0))
        length(perm) >= M0 || throw(BoundsError(perm, M0))
        length(lambda_tmp) >= M0 || throw(BoundsError(lambda_tmp, M0))
        size(vectors, 2) >= M0 || throw(BoundsError(vectors, (1, M0)))
        size(vector_tmp, 1) == size(vectors, 1) || throw(DimensionMismatch("vector scratch row count mismatch"))
        size(vector_tmp, 2) >= M0 || throw(BoundsError(vector_tmp, (1, M0)))
    end

    below, above = _feast_endpoint_slack(Emin, Emax, scale)
    if pencil !== nothing && 1 < M0 < size(vectors, 1)
        # Include neighbors within twice the maximum endpoint slack.
        radius = (Emax/2 - Emin/2) / 32
        _feast_refine_endpoint_cluster!(lambda, vectors, pencil, perm, M0, Emin, below, radius)
        _feast_refine_endpoint_cluster!(lambda, vectors, pencil, perm, M0, Emax, above, radius)
    end
    lo, hi = Emin - below, Emax + above
    ninside = 0
    # First pass stores in-interval eigenpairs at the front of `perm`.
    @inbounds for i in 1:M0
        value = lambda[i]
        if pencil !== nothing && (lo <= value <= Emin + below || Emax - above <= value <= hi)
            endpoint = value <= Emin + below ? Emin : Emax
            value = _feast_endpoint_quotient(pencil, view(vectors, :, i), i, value, endpoint)
            lambda[i] = value
        end
        if Emin <= value <= Emax
            ninside += 1
            perm[ninside] = i
        end
    end

    next_index = ninside
    # Second pass appends the out-of-interval eigenpairs, preserving input order.
    @inbounds for i in 1:M0
        value = lambda[i]
        if !(Emin <= value <= Emax)   # an included value now lies in here
            next_index += 1
            perm[next_index] = i
        end
    end

    nrows = size(vectors, 1)
    # Gather into scratch first so overlapping source/destination columns are safe.
    @inbounds for j in 1:M0
        src_col = perm[j]
        lambda_tmp[j] = lambda[src_col]
        for i in 1:nrows
            vector_tmp[i, j] = vectors[i, src_col]
        end
    end

    @inbounds for j in 1:M0
        lambda[j] = lambda_tmp[j]
        for i in 1:nrows
            vectors[i, j] = vector_tmp[i, j]
        end
    end

    return ninside
end

"""
    _feast_reorder_by_gcontour!(lambda, vectors, perm, lambda_tmp,
                                vector_tmp, Emid, r, fpm, M0)

Move eigenpairs inside the FEAST general complex contour to the front of the
eigenvalue and eigenvector workspaces. The caller owns all scratch buffers so
general-problem solvers can reorder Ritz pairs without allocating masks or
temporary column slices during refinement.
"""
function _feast_reorder_by_gcontour!(lambda::AbstractVector{Complex{T}},
                                     vectors::AbstractMatrix{Complex{T}},
                                     perm::AbstractVector{Int},
                                     lambda_tmp::AbstractVector{Complex{T}},
                                     vector_tmp::AbstractMatrix{Complex{T}},
                                     Emid::Complex{T}, r::T,
                                     fpm::Vector{Int}, M0::Int;
                                     contour=feast_get_custom_contour(T, fpm)) where T<:Real
    @boundscheck begin
        length(lambda) >= M0 || throw(BoundsError(lambda, M0))
        length(perm) >= M0 || throw(BoundsError(perm, M0))
        length(lambda_tmp) >= M0 || throw(BoundsError(lambda_tmp, M0))
        size(vectors, 2) >= M0 || throw(BoundsError(vectors, (1, M0)))
        size(vector_tmp, 1) == size(vectors, 1) || throw(DimensionMismatch("vector scratch row count mismatch"))
        size(vector_tmp, 2) >= M0 || throw(BoundsError(vector_tmp, (1, M0)))
    end

    # Single pass: in-contour eigenpairs fill perm from the front, outside ones
    # from the back. The ellipse membership test (with rotation/aspect) is the
    # costly part, so evaluating it once per eigenvalue instead of twice halves
    # that work. Outside ordering is irrelevant — only the leading `ninside`
    # pairs are consumed by callers.
    ninside = 0
    tail = M0
    @inbounds for i in 1:M0
        inside = contour === nothing ? feast_inside_gcontour(lambda[i], Emid, r; fpm=fpm) :
                                       _feast_inside_custom_contour(lambda[i], contour)
        if inside
            ninside += 1
            perm[ninside] = i
        else
            perm[tail] = i
            tail -= 1
        end
    end

    nrows = size(vectors, 1)
    @inbounds for j in 1:M0
        src_col = perm[j]
        lambda_tmp[j] = lambda[src_col]
        for i in 1:nrows
            vector_tmp[i, j] = vectors[i, src_col]
        end
    end

    @inbounds for j in 1:M0
        lambda[j] = lambda_tmp[j]
        for i in 1:nrows
            vectors[i, j] = vector_tmp[i, j]
        end
    end

    return ninside
end

function feast_set_custom_contour!(fpm::Vector{Int}, contour::FeastContour{T}) where T<:Real
    validate_contour(contour.Zne, contour.Wne)
    lock(_feast_contour_lock) do
        # Clear previous contour if one was registered
        old_id = fpm[29]
        if old_id > 0
            delete!(FEAST_CUSTOM_CONTOURS, old_id)
        end
        # Assign a new unique ID and store contour
        id = _next_contour_id()
        FEAST_CUSTOM_CONTOURS[id] = _copy_contour(contour)
        fpm[29] = id   # Store ID in fpm (any value > 0 means custom contour active)
        fpm[2] = length(contour.Zne)
        return FEAST_CUSTOM_CONTOURS[id]
    end
end

function feast_set_custom_contour!(fpm::Vector{Int},
                                   Zne::AbstractVector{Complex{T1}},
                                   Wne::AbstractVector{Complex{T2}}) where {T1<:Real, T2<:Real}
    base = promote_type(T1, T2)
    Zvec = Vector{Complex{base}}(Zne)
    Wvec = Vector{Complex{base}}(Wne)
    contour = FeastContour{base}(Zvec, Wvec)
    return feast_set_custom_contour!(fpm, contour)
end

function feast_get_custom_contour(fpm::Vector{Int})
    id = fpm[29]
    if id <= 0
        return nothing
    end
    lock(_feast_contour_lock) do
        return get(FEAST_CUSTOM_CONTOURS, id, nothing)
    end
end

function feast_get_custom_contour(::Type{T}, fpm::Vector{Int}) where T<:Real
    id = fpm[29]
    if id <= 0
        return nothing
    end
    lock(_feast_contour_lock) do
        contour = get(FEAST_CUSTOM_CONTOURS, id, nothing)
        if contour === nothing
            return nothing
        elseif contour isa FeastContour{T}
            return contour
        else
            e = contour.ellipse
            return FeastContour{T}(Complex{T}.(contour.Zne),
                                   Complex{T}.(contour.Wne),
                                   contour.vertices === nothing ? nothing : Complex{T}.(contour.vertices),
                                   e === nothing ? nothing : _FeastEllipse{T}(e.center, e.a, e.b, e.rotation))
        end
    end
end

function feast_clear_custom_contour!(fpm::Vector{Int})
    lock(_feast_contour_lock) do
        id = fpm[29]
        if id > 0
            delete!(FEAST_CUSTOM_CONTOURS, id)
        end
        fpm[29] = 0
    end
    return nothing
end

# The custom nodes define the search region, not just its quadrature. Ray
# crossing supports concave polygons and either orientation in linear time.
function _feast_inside_polygon(z::Complex{T}, nodes::AbstractVector{Complex{T}}) where T<:Real
    isfinite(z) || return false
    length(nodes) >= 3 || return false
    # Work in translated, dimensionless coordinates. An absolute unit floor
    # expands tiny contours; cross products in the original units can also
    # underflow/overflow. Translation prevents a large offset from setting the
    # tolerance for a small local polygon.
    # Evaluate short edges and their cross products in at least Float32.
    R = promote_type(T, Float32)
    origin = Complex{R}(nodes[1])
    scale = abs(Complex{R}(z) - origin)
    for node in nodes
        isfinite(node) || return false
        scale = max(scale, abs(node - origin))
    end
    isfinite(scale) || return false
    iszero(scale) && return true
    point = (z - origin) / scale
    tol = R(32) * eps(R)
    inside = false
    a = (nodes[end] - origin) / scale
    for node in nodes
        b = (node - origin) / scale
        edge = b - a
        offset = point - a
        if iszero(edge)
            abs(offset) <= tol && return true
        else
            cross = real(edge)*imag(offset) - imag(edge)*real(offset)
            dot = real(offset)*real(edge) + imag(offset)*imag(edge)
            if abs(cross) <= tol*abs(edge) && -tol*abs(edge) <= dot <= abs2(edge)+tol*abs(edge)
                return true
            end
            if (imag(a) > imag(point)) != (imag(b) > imag(point))
                xcross = real(a) + (imag(point)-imag(a))*real(edge)/imag(edge)
                real(point) < xcross && (inside = !inside)
            end
        end
        a = b
    end
    return inside
end

_feast_membership_boundary(contour::FeastContour) = something(contour.ellipse, contour.vertices, contour.Zne)

function _feast_inside_boundary(z::Complex{T}, e::_FeastEllipse{T}) where T
    R = promote_type(T, Float32)
    w = Complex{R}(z) - Complex{R}(e.center)
    iszero(e.rotation) || (w *= cis(-R(e.rotation)))
    return hypot(real(w) / e.a, imag(w) / e.b) <= one(R)
end

function _feast_inside_boundary(z::Complex, vertices::AbstractVector)
    length(vertices) >= 3 || throw(ArgumentError(
        "A custom contour for a non-Hermitian problem must have at least 3 points to enclose a region"))
    return _feast_inside_polygon(z, vertices)
end

_feast_inside_custom_contour(z::Complex, contour::FeastContour) =
    _feast_inside_boundary(z, _feast_membership_boundary(contour))

function _feast_inside_general_region(z::Number, center::Complex{T}, radius::T,
                                      fpm::Vector{Int}) where T<:Real
    # LAPACK may return real Ritz values for a complex pencil with real spectrum.
    point = Complex{T}(z)
    contour = feast_get_custom_contour(T, fpm)
    return contour === nothing ? feast_inside_gcontour(point, center, radius; fpm=fpm) :
                                 _feast_inside_custom_contour(point, contour)
end

"""
    feast_clear_all_contours!()

Remove all entries from the custom contour registry, freeing memory.
Call this in long-running applications to prevent unbounded registry growth.
"""
function feast_clear_all_contours!()
    lock(_feast_contour_lock) do
        empty!(FEAST_CUSTOM_CONTOURS)
    end
    return nothing
end

function with_custom_contour(solver::Function, fpm::Vector{Int}, contour::FeastContour{T}) where T<:Real
    old_id = fpm[29]
    old_ne = fpm[2]
    # A copy of fpm may still be using old_id. Give this scope a separate
    # registration so the original contour stays available throughout.
    fpm[29] = 0
    try
        feast_set_custom_contour!(fpm, contour)
        return solver()
    finally
        feast_clear_custom_contour!(fpm)
        fpm[29] = old_id
        fpm[2] = old_ne
    end
end

function with_custom_contour(solver::Function,
                             fpm::Vector{Int},
                             Zne::AbstractVector{Complex{T1}},
                             Wne::AbstractVector{Complex{T2}}) where {T1<:Real, T2<:Real}
    base = promote_type(T1, T2)
    contour = FeastContour{base}(Vector{Complex{base}}(Zne),
                                 Vector{Complex{base}}(Wne))
    return with_custom_contour(solver, fpm, contour)
end

# The reduced eigenproblems go through LAPACK, which covers Float32 and Float64
# (and Float16, by promotion) and their complex forms. Other element types used
# to get as far as the first reduced solve and stop there with info = 8.
function _feast_check_supported_eltype(::Type{T}) where T
    real(T) <: Union{Float16, Float32, Float64} && return nothing
    throw(ArgumentError("FeastKit solves Float16, Float32 and Float64 problems and their " *
                        "complex forms; got element type $T. Convert the matrices first, " *
                        "e.g. with Float64.(A)."))
end

function check_feast_srci_input(N::Int, M0::Int, Emin::T, Emax::T, 
                               fpm::Vector{Int}) where T<:Real
    # Check validity of RCI Feast inputs for symmetric/Hermitian problems
    _feast_check_supported_eltype(T)

    if N <= 0
        throw(ArgumentError("Matrix size N must be positive"))
    end
    
    if M0 <= 0 || M0 > N
        throw(ArgumentError("Number of eigenvalues M0 must be between 1 and N"))
    end
    
    if !(isfinite(Emin) && isfinite(Emax) && Emin < Emax)
        throw(ArgumentError("Search interval [Emin, Emax] must be valid"))
    end
    
    if length(fpm) < 64
        throw(ArgumentError("fpm array must have at least 64 elements"))
    end
    
    # fpm[2] counts half-contour points; FEAST accepts any positive count, and
    # feastdefault! checks it against the integration rule.

    return true
end

function check_feast_grci_input(N::Int, M0::Int, Emid::Complex{T}, r::T,
                               fpm::Vector{Int}) where T<:Real
    # Check validity of RCI Feast inputs for general problems
    # Matches Fortran dcheck_feast_grci_input (validates r, M0, N only)
    _feast_check_supported_eltype(T)

    if N <= 0
        throw(ArgumentError("Matrix size N must be positive"))
    end

    if M0 <= 0 || M0 > N
        throw(ArgumentError("Number of eigenvalues M0 must be between 1 and N"))
    end

    if !(isfinite(Emid) && isfinite(r) && r > 0)
        throw(ArgumentError("Contour radius must be positive"))
    end

    if length(fpm) < 64
        throw(ArgumentError("fpm array must have at least 64 elements"))
    end

    # Note: Fortran dcheck_feast_grci_input does not validate fpm[2] or fpm[8]
    # Integration point validation is handled by feastdefault!

    return true
end

function feast_inside_contourx(lambda::Complex{T}, Zne::Vector{Complex{T}},
                              Wne::Vector{Complex{T}}) where T<:Real
    # Is the eigenvalue inside the polygon through the contour nodes? Fortran's
    # zfeast_inside_contourx fans triangles out from the first node, which
    # covers the convex hull and so accepts points in the notches of a concave
    # contour; the even-odd test below does not. `Wne` is unused.
    isempty(Zne) && throw(ArgumentError("The contour has no nodes"))
    return _feast_inside_polygon(lambda, Zne)
end

# Internal: Compute signed area (barycentric-style coefficient) for triangle check
function _feast_bary_coef_triangle(v1::Complex{T}, v2::Complex{T}, v3::Complex{T}) where T<:Real
    adbc1 = real(v2) * imag(v3) - real(v3) * imag(v2)
    adbc2 = real(v1) * imag(v3) - real(v3) * imag(v1)
    adbc3 = real(v1) * imag(v2) - real(v2) * imag(v1)
    return adbc1 - adbc2 + adbc3
end

# Internal: Compute normalized Cauchy kernel weights for eigenvalue filtering
function feast_cauchy_weights(lambda::Vector{T}, Zne::Vector{Complex{T}}) where T<:Real
    M = length(lambda)
    ne = length(Zne)

    coef = Matrix{Complex{T}}(undef, M, ne)

    for j in 1:M
        # Check if eigenvalue coincides with any contour node
        coincident = 0
        for i in 1:ne
            if abs(Zne[i] - lambda[j]) < eps(T)
                coincident = i
                break
            end
        end

        if coincident > 0
            # Eigenvalue on contour node: the limit gives weight 1 at that node, 0 elsewhere
            fill!(view(coef, j, :), zero(Complex{T}))
            coef[j, coincident] = one(Complex{T})
        else
            for i in 1:ne
                coef[j, i] = one(T) / (Zne[i] - lambda[j])
            end
            # Normalize
            coef[j, :] ./= sum(view(coef, j, :))
        end
    end

    return coef
end

# Legacy alias for backward compatibility
const feast_bary_coef = feast_cauchy_weights

# Report a finished solve as fpm[1] asks, and hand the result back. As in Fortran
# FEAST, 1 prints on the screen and -k appends to the file feastk.log. `region`
# is the interval (Emin, Emax) or the center and radius of a contour.
function _feast_report(result, fpm::Vector{Int}, N::Integer, M0, region...)
    level = fpm[1]
    (level == 0 || level == FEAST_UNINITIALIZED) && return result
    text = sprint(_feast_print_report, result, fpm, N, M0, region...)
    if level > 0
        print(text)
    else
        file = "feast$(-level).log"
        try
            open(io -> print(io, text), file, "a")
        catch err
            # The solve is done; an unwritable log must not cost its result.
            _feast_is_interrupt(err) && rethrow()
            @warn "Could not write the FEAST summary to $file" exception=err
        end
    end
    return result
end

_feast_region_text(Emin::Real, Emax::Real) = "[$Emin, $Emax]"
_feast_region_text(Emid::Number, r::Real) = "center $Emid, radius $r"

function _feast_print_report(io::IO, result, fpm, N, M0, region...)
    custom = fpm[29] > 0
    points = custom || first(region) isa Real ? fpm[2] : fpm[8]
    println(io, "FeastKit solve summary")
    println(io, "  matrix size (N):    ", N)
    println(io, "  subspace size (M0): ", M0)
    println(io, "  search region:      ", _feast_region_text(region...))
    println(io, "  contour points:     ", points, custom ? " (custom contour)" : "")
    println(io, "  eigenvalues found:  ", result.M)
    println(io, "  largest residual:   ", result.epsout)
    println(io, "  refinement loops:   ", result.loop)
    println(io, "  status:             ", result.message, " (info=", result.info, ")")
end

# Additional helper functions for contour generation and validation

function validate_contour(Zne::Vector{Complex{T}}, Wne::Vector{Complex{T}}) where T<:Real
    # Validate integration contour
    
    ne = length(Zne)
    if length(Wne) != ne
        throw(ArgumentError("Number of nodes and weights must match"))
    end
    
    # A Hermitian half contour may have a single node; a full contour that
    # selects a region of the plane needs three (`_feast_inside_custom_contour`).
    if ne < 1
        throw(ArgumentError("Contour must have at least one point"))
    end
    
    # Check for repeated nodes
    for i in 1:ne
        for j in i+1:ne
            if abs(Zne[i] - Zne[j]) < 1e-14
                @warn "Contour has nearly identical nodes at positions $i and $j"
            end
        end
    end
    
    return true
end

function feast_trace_eigenvalues(lambda::Vector{T}, q::Matrix{VT}, 
                                res::Vector{T}, M::Int, 
                                Emin::T, Emax::T) where {T<:Real, VT}
    # Trace eigenvalue convergence information
    
    println("Eigenvalues in search interval [", Emin, ", ", Emax, "]:")
    println("-"^60)
    println(@sprintf("%-5s %-15s %-15s", "No.", "Eigenvalue", "Residual"))
    println("-"^60)
    
    for i in 1:M
        if VT <: Real
            println(@sprintf("%-5d %-15.8e %-15.8e", i, lambda[i], res[i]))
        else
            println(@sprintf("%-5d %-15.8e %-15.8e", i, real(lambda[i]), res[i]))
        end
    end
    
    println("-"^60)
end

function feast_memory_estimate(N::Int, M0::Int, precision::Type{T}) where T<:Real
    # Estimate memory requirements for FeastKit. The products are formed in
    # Int128: N * M0 * 16 overflows Int64 (and printed a negative size) near
    # N*M0 = 5e17.
    n, m = Int128(N), Int128(M0)
    work_size = n * m * sizeof(T)
    workc_size = n * m * sizeof(Complex{T})
    reduced_size = 2 * m * m * sizeof(T)  # Aq and Sq
    eigen_size = (n * m + 2 * m) * sizeof(T)  # eigenvectors and eigenvalues
    
    total_size = work_size + workc_size + reduced_size + eigen_size
    
    println("FeastKit Memory Estimate:")
    println("  Workspace (real): ", @sprintf("%.2f MB", work_size / 1024^2))
    println("  Workspace (complex): ", @sprintf("%.2f MB", workc_size / 1024^2))
    println("  Reduced matrices: ", @sprintf("%.2f MB", reduced_size / 1024^2))
    println("  Eigendata: ", @sprintf("%.2f MB", eigen_size / 1024^2))
    println("  Total estimate: ", @sprintf("%.2f MB", total_size / 1024^2))
    
    return total_size
end
@inline function check_complex_symmetric(A::AbstractMatrix{Complex{T}}) where T<:Real
    issymmetric(A) || throw(ArgumentError("Matrix must be complex-symmetric (equal to its transpose)."))
    return true
end
