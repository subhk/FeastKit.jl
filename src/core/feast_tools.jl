# Feast utility and contour generation tools
# Translated from feast_tools.f90

using Random

@inline function _feast_seeded_subspace!(work::AbstractMatrix{T}) where T<:Real
    N, M0 = size(work)
    seed = hash((N, M0))
    rng = MersenneTwister(seed)
    for j in 1:M0
        column = view(work, :, j)
        randn!(rng, column)
        col_norm = norm(column)
        if col_norm == 0
            column[1] = one(T)
            col_norm = one(T)
        end
        column ./= col_norm
    end
    return work
end

@inline function _feast_seeded_subspace_complex!(work::AbstractMatrix{Complex{T}}) where T<:Real
    # Keep the deterministic real probes used by the complex drivers.
    N, M0 = size(work)
    M0 == 0 && return work
    seed = hash((N, M0, :complex))
    rng = MersenneTwister(seed)
    for j in 1:M0
        column = view(work, :, j)
        for i in 1:N
            column[i] = Complex{T}(randn(rng, T), zero(T))
        end
        col_norm = norm(column)
        if col_norm == 0
            column[1] = one(Complex{T})
            col_norm = one(T)
        end
        column ./= col_norm
    end
    return work
end

# Zolotarev quadrature tables - precomputed optimal rational approximation points
# Format: ZOLOTAREV_TABLES[n] = (we0, [(xe1, we1), (xe2, we2), ...])
# where we0 is the weight for k=0 (initialization), and (xek, wek) are nodes/weights for k=1..n
#
# A Zolotarev filter is within E of 1 on |x| <= 1/G and within E of 0 on |x| >= G, with
# the smallest possible E, and 1/2 at the endpoints ±1. From 4 nodes on, the tables are
# those of FEAST libnum.f90 (Stefan Guettel, Eric Polizzi 2013-2015), with G = 1.002. That
# steep a filter needs several nodes: with 1 to 3, E is 0.498, 0.418 and 0.264, hardly
# below the 1/2 at the endpoints, and a solve would take 26 loops (3 nodes), about 150 (2)
# or thousands (1). The rules for 1 to 3 nodes are therefore for G = 2.
# rate = E / (1 - E)

const ZOLOTAREV_TABLES = Dict{Int, Tuple{ComplexF64, Vector{Tuple{ComplexF64, ComplexF64}}}}(
    # n=1: rate = 1.43e-1
    1 => (complex(-0.125, 0.0),
          [(complex(0.0, 1.0), complex(0.0, 0.625))]),

    # n=2: rate = 8.13e-3
    2 => (complex(0.0080666151680218301, 0.0),
          [(complex(-0.79056941504209488, 0.61237243569579447), complex(-0.19445374414314737, 0.15062322253481755)),
           (complex(0.79056941504209488, 0.61237243569579447), complex(0.19445374414314737, 0.15062322253481755))]),

    # n=3: rate = 5.13e-4
    3 => (complex(-0.0005123471094089022, 0.0),
          [(complex(-0.91409579586368106, 0.40549830577247004), complex(-0.13199735374078425, 0.058554807439809689)),
           (complex(0.0, 1.0), complex(0.0, 0.21170814444689276)),
           (complex(0.91409579586368106, 0.40549830577247004), complex(0.13199735374078425, 0.058554807439809689))]),

    # n=4: rate = 1.71e-1
    4 => (complex(0.14575533545956809, 0.0),
          [(complex(-0.99997862836826079, 0.0065377983092055223), complex(-0.0040449611415998383, 2.6445705300228226e-5)),
           (complex(-0.95625772508631735, 0.29252549156054936), complex(-0.16550649051159086, 0.050629517778791600)),
           (complex(0.95625772508631735, 0.29252549156054936), complex(0.16550649051159086, 0.050629517778791600)),
           (complex(0.99997862836826079, 0.0065377983092055223), complex(0.0040449611415998383, 2.6445705300228226e-5))]),

    # n=5: rate = 8.39e-2
    5 => (complex(-0.077374834133583259, 0.0),
          [(complex(-0.99999051974059949, 0.0043543574641737573), complex(-0.0023046399755639315, 1.0035321417280235e-5)),
           (complex(-0.99543837740544383, 0.095406691528514928), complex(-0.045688379331906018, 0.0043789522408392290)),
           (complex(0.0, 1.0), complex(0.0, 0.48097001541667800)),
           (complex(0.99543837740544383, 0.095406691528514928), complex(0.045688379331906018, 0.0043789522408392290)),
           (complex(0.99999051974059949, 0.0043543574641737573), complex(0.0023046399755639315, 1.0035321417280235e-5))]),

    # n=6: rate = 4.23e-2
    6 => (complex(0.040601929796073799, 0.0),
          [(complex(-0.99999466072397813, 0.0032678010245045879), complex(-0.0015423558061466516, 5.0401387941688375e-6)),
           (complex(-0.99900149850137365, 0.044676682867128663), complex(-0.017985701250813335, 0.00080434461022422783)),
           (complex(-0.85293349191434553, 0.52201959577280344), complex(-0.17924652624997453, 0.10970398051397839)),
           (complex(0.85293349191434553, 0.52201959577280344), complex(0.17924652624997453, 0.10970398051397839)),
           (complex(0.99900149850137365, 0.044676682867128663), complex(0.017985701250813335, 0.00080434461022422783)),
           (complex(0.99999466072397813, 0.0032678010245045879), complex(0.0015423558061466516, 5.0401387941688375e-6))]),

    # n=7: rate = 2.17e-2
    7 => (complex(-0.021237706090261987, 0.0),
          [(complex(-0.99999655648000429, 0.0026243147931738105), complex(-0.0011399193084610077, 2.9915174055686861e-6)),
           (complex(-0.99966343892137466, 0.025942414765997054), complex(-0.0089861107855352777, 0.00023319989914114602)),
           (complex(-0.97434899659958563, 0.22504229119296795), complex(-0.075755925208015523, 0.017497105287481524)),
           (complex(0.0, 1.0), complex(0.0, 0.34547899051275072)),
           (complex(0.97434899659958563, 0.22504229119296795), complex(0.075755925208015523, 0.017497105287481524)),
           (complex(0.99966343892137466, 0.025942414765997054), complex(0.0089861107855352777, 0.00023319989914114602)),
           (complex(0.99999655648000429, 0.0026243147931738105), complex(0.0011399193084610077, 2.9915174055686861e-6))]),

    # n=8: rate = 1.12e-2 (DEFAULT for symmetric/Hermitian problems)
    8 => (complex(0.011099137041258145, 0.0),
          [(complex(-0.99999758153396057, 0.0021993013049440135), complex(-0.00089892014626439772, 1.9770010320296091e-6)),
           (complex(-0.99985147448075562, 0.017234528675274002), complex(-0.0052457912271928649, 9.0422169329207065e-5)),
           (complex(-0.99333587640998278, 0.11525552757595411), complex(-0.034625385252140740, 0.0040175404307143140)),
           (complex(-0.73983485714849262, 0.67278851368618764), complex(-0.15051737271560608, 0.13687697801045523)),
           (complex(0.73983485714849262, 0.67278851368618764), complex(0.15051737271560608, 0.13687697801045523)),
           (complex(0.99333587640998278, 0.11525552757595411), complex(0.034625385252140740, 0.0040175404307143140)),
           (complex(0.99985147448075562, 0.017234528675274002), complex(0.0052457912271928649, 9.0422169329207065e-5)),
           (complex(0.99999758153396057, 0.0021993013049440135), complex(0.00089892014626439772, 1.9770010320296091e-6))]),

    # n=10: rate = 3.04e-3
    10 => (complex(0.0030298206493477586, 0.0),
           [(complex(-0.99999860413950714, 0.0016708438099384962), complex(-0.00063052218358594105, 1.0535055580202612e-6)),
            (complex(-0.99995317824297625, 0.0096768446184941678), complex(-0.0023906025222613010, 2.3134572353828454e-5)),
            (complex(-0.99900149850137365, 0.044676682867128663), complex(-0.010809177648659182, 0.00048340087836508665)),
            (complex(-0.97930459779150147, 0.20239195820097600), complex(-0.047956018043409793, 0.0099110250490149158)),
            (complex(-0.64113075594177837, 0.76743166066140622), complex(-0.11904157484648165, 0.14249242081357993)),
            (complex(0.64113075594177837, 0.76743166066140622), complex(0.11904157484648165, 0.14249242081357993)),
            (complex(0.97930459779150147, 0.20239195820097600), complex(0.047956018043409793, 0.0099110250490149158)),
            (complex(0.99900149850137365, 0.044676682867128663), complex(0.010809177648659182, 0.00048340087836508665)),
            (complex(0.99995317824297625, 0.0096768446184941678), complex(0.0023906025222613010, 2.3134572353828454e-5)),
            (complex(0.99999860413950714, 0.0016708438099384962), complex(0.00063052218358594105, 1.0535055580202612e-6))]),

    # n=12: rate = 8.28e-4
    12 => (complex(0.00082698721091084559, 0.0),
           [(complex(-0.99999908436863361, 0.0013532412550538205), complex(-0.00048687164580549528, 6.5885540028861806e-7)),
            (complex(-0.99997862836826079, 0.0065377983092055223), complex(-0.0013784196581295379, 9.0120223119170229e-6)),
            (complex(-0.99971931159972960, 0.023691728821737014), complex(-0.0047923676064111223, 0.00011357135190625232)),
            (complex(-0.99645774817202859, 0.084094923199501848), complex(-0.016899924452230135, 0.0014262499855059792)),
            (complex(-0.95625772508631735, 0.29252549156054936), complex(-0.056400393497717298, 0.017253249201870668)),
            (complex(-0.56039535450830469, 0.82822523907781964), complex(-0.093578819652718012, 0.13830296710345763)),
            (complex(0.56039535450830469, 0.82822523907781964), complex(0.093578819652718012, 0.13830296710345763)),
            (complex(0.95625772508631735, 0.29252549156054936), complex(0.056400393497717298, 0.017253249201870668)),
            (complex(0.99645774817202859, 0.084094923199501848), complex(0.016899924452230135, 0.0014262499855059792)),
            (complex(0.99971931159972960, 0.023691728821737014), complex(0.0047923676064111223, 0.00011357135190625232)),
            (complex(0.99997862836826079, 0.0065377983092055223), complex(0.0013784196581295379, 9.0120223119170229e-6)),
            (complex(0.99999908436863361, 0.0013532412550538205), complex(0.00048687164580549528, 6.5885540028861806e-7))]),

    # n=16: rate = 6.16e-5
    16 => (complex(6.1610602189565711e-5, 0.0),
           [(complex(-0.99999951365073736, 0.00098625467737379399), complex(-0.00033720271377405092, 3.3256791542695477e-7)),
            (complex(-0.99999232430038310, 0.0039180786512652823), complex(-0.00066519220239713778, 2.6062953723407513e-6)),
            (complex(-0.99994317254293952, 0.010660754418012596), complex(-0.0016400960309060023, 1.7485654672736178e-5)),
            (complex(-0.99961437632196248, 0.027768663101670359), complex(-0.0042082918803256564, 0.00011690372030085671)),
            (complex(-0.99741833534204793, 0.071809918002307196), complex(-0.010834902847825161, 0.00078006735739269233)),
            (complex(-0.98285560240079251, 0.18437696393360870), complex(-0.027404178905123672, 0.0051408358392403394)),
            (complex(-0.89067323792710495, 0.45464401815095595), complex(-0.061233481833219840, 0.031256621441574164)),
            (complex(-0.44227617016573273, 0.89687891563105204), complex(-0.059982325962616087, 0.12163640524928188)),
            (complex(0.44227617016573273, 0.89687891563105204), complex(0.059982325962616087, 0.12163640524928188)),
            (complex(0.89067323792710495, 0.45464401815095595), complex(0.061233481833219840, 0.031256621441574164)),
            (complex(0.98285560240079251, 0.18437696393360870), complex(0.027404178905123672, 0.0051408358392403394)),
            (complex(0.99741833534204793, 0.071809918002307196), complex(0.010834902847825161, 0.00078006735739269233)),
            (complex(0.99961437632196248, 0.027768663101670359), complex(0.0042082918803256564, 0.00011690372030085671)),
            (complex(0.99994317254293952, 0.010660754418012596), complex(0.0016400960309060023, 1.7485654672736178e-5)),
            (complex(0.99999232430038310, 0.0039180786512652823), complex(0.00066519220239713778, 2.6062953723407513e-6)),
            (complex(0.99999951365073736, 0.00098625467737379399), complex(0.00033720271377405092, 3.3256791542695477e-7))]),

    # n=20: rate = 5.32e-6
    20 => (complex(5.3206481313953855e-6, 0.0),
           [(complex(-0.99999969803306787, 0.00077719987397691893), complex(-0.00026587073269648168, 2.0663574649551199e-7)),
            (complex(-0.99999527008414571, 0.0030749612451655949), complex(-0.00046027251440315831, 1.4155766905424915e-6)),
            (complex(-0.99996337012912316, 0.0085586003234654379), complex(-0.00097668527058618232, 8.3610108892660893e-6)),
            (complex(-0.99971931159972960, 0.023691728821737014), complex(-0.0021356851685330131, 5.0603291695653665e-5)),
            (complex(-0.99857010050426131, 0.053469972795268089), complex(-0.0046698618773687553, 0.00026491556046687499)),
            (complex(-0.99371422051491652, 0.11192883656509048), complex(-0.010038792633579628, 0.0011191135813893063)),
            (complex(-0.96909936851788621, 0.21556858668095908), complex(-0.020726655887702879, 0.0042084686679282303)),
            (complex(-0.89067323792710495, 0.45464401815095595), complex(-0.039414579440067499, 0.013614046698279809)),
            (complex(-0.64113075594177837, 0.76743166066140622), complex(-0.060380633098199696, 0.054553700551279195)),
            (complex(-0.19656148888024621, 0.98049167291399236), complex(-0.031556785908093972, 0.12036696715174568)),
            (complex(0.19656148888024621, 0.98049167291399236), complex(0.031556785908093972, 0.12036696715174568)),
            (complex(0.64113075594177837, 0.76743166066140622), complex(0.060380633098199696, 0.054553700551279195)),
            (complex(0.89067323792710495, 0.45464401815095595), complex(0.039414579440067499, 0.013614046698279809)),
            (complex(0.96909936851788621, 0.21556858668095908), complex(0.020726655887702879, 0.0042084686679282303)),
            (complex(0.99371422051491652, 0.11192883656509048), complex(0.010038792633579628, 0.0011191135813893063)),
            (complex(0.99857010050426131, 0.053469972795268089), complex(0.0046698618773687553, 0.00026491556046687499)),
            (complex(0.99971931159972960, 0.023691728821737014), complex(0.0021356851685330131, 5.0603291695653665e-5)),
            (complex(0.99996337012912316, 0.0085586003234654379), complex(0.00097668527058618232, 8.3610108892660893e-6)),
            (complex(0.99999527008414571, 0.0030749612451655949), complex(0.00046027251440315831, 1.4155766905424915e-6)),
            (complex(0.99999969803306787, 0.00077719987397691893), complex(0.00026587073269648168, 2.0663574649551199e-7))]),
)

function zolotarev_point(n::Int, k::Int)
    # Zolotarev rational approximation points and weights
    # Uses precomputed optimal tables from FEAST libnum.f90

    if haskey(ZOLOTAREV_TABLES, n)
        we0, nodes = ZOLOTAREV_TABLES[n]
        if k == 0  # Special case for initialization
            return complex(0.0, 0.0), we0
        elseif 1 <= k <= length(nodes)
            xe, we = nodes[k]
            return xe, we
        end
    end

    throw(ArgumentError("Zolotarev quadrature is tabulated only for " *
                        "$(_FEAST_ZOLOTAREV_POINTS) contour points; got n=$n"))
end

# Integer or mixed bounds are natural to type -- feast_contour_expert(-2, 2, 16)
# used to die with InexactError deep inside, on `T(0.01)`. Promote first: the
# contour is complex-valued regardless, so there is nothing to gain from an
# integer element type.
function feast_contour(Emin::Real, Emax::Real, fpm::Vector{Int})
    T = float(promote_type(typeof(Emin), typeof(Emax)))
    return feast_contour(T(Emin), T(Emax), fpm)
end

function feast_contour(Emin::T, Emax::T, fpm::Vector{Int}) where T<:AbstractFloat
    # Resolve defaults if ANY parameter this builder reads is still the
    # -111 sentinel, not just the point count. Guarding on fpm[2] alone meant
    # `feastinit!(fpm); fpm[2] = 12` left fpm[18] (ellipse aspect ratio, in
    # percent) at -111, which mirrors the contour, reverses its orientation and
    # flips the rational filter to -1 inside.
    # A zero aspect ratio (what a bare `zeros(Int, 64)` leaves) collapses the
    # contour onto the real axis, and an unknown fpm[16] used to fall through
    # to the trapezoidal rule; feastdefault! repairs the first and rejects the
    # second.
    if fpm[2] == FEAST_UNINITIALIZED || fpm[2] <= 0 ||
       fpm[16] == FEAST_UNINITIALIZED || !(fpm[16] in (0, 1, 2)) ||
       fpm[18] == FEAST_UNINITIALIZED || fpm[18] <= 0
        @debug "feast_contour calling feastdefault!" fpm2=fpm[2] fpm16=fpm[16] fpm18=fpm[18]
        feastdefault!(fpm)
    end

    ne = fpm[2]   # Number of integration points (half-contour)
    fpm16 = fpm[16]  # Integration type: 0=Gauss, 1=Trapezoidal, 2=Zolotarev
    fpm18 = fpm[18]  # Ellipse ratio a/b * 100 (default: 100 = circle)

    # Parameters from Fortran implementation (matches zfeast_contour)
    r = (Emax - Emin) / T(2)  # Semi-major axis (horizontal)
    Emid = Emin + r           # Center point
    aspect_ratio = fpm18 * T(0.01)  # a/b ratio (vertical/horizontal)

    # Integration limits for parametrization (matches Fortran ba, ab)
    ba = -T(π) / 2
    ab = T(π) / 2

    # Generate half-contour (symmetric about real axis)
    Zne = Vector{Complex{T}}(undef, ne)
    Wne = Vector{Complex{T}}(undef, ne)

    # Precompute Gauss–Legendre nodes/weights if needed. Typed empty fallback
    # keeps x_gl/w_gl concrete (Vector{Float64}) instead of Union{Nothing, ...}.
    x_gl, w_gl = fpm16 == 0 ? FastGaussQuadrature.gausslegendre(ne) :
                              (Float64[], Float64[])

    for e in 1:ne
        if fpm16 == 0  # Gauss-Legendre integration (matches Fortran exactly)
            xe = x_gl[e]
            we = w_gl[e]

            # Map x ∈ [-1, 1] to θ: theta = ba*xe + ab = -π/2*xe + π/2
            # This gives θ ∈ [π, 0] as xe goes from -1 to 1 (Fortran convention)
            theta = ba * xe + ab

            # Elliptical contour point: z(θ) = Emid + r*cos(θ) + i*r*aspect*sin(θ)
            Zne[e] = Emid + r * cos(theta) + im * r * aspect_ratio * sin(theta)

            # Jacobian (Fortran formula): jac = r*i*sin(θ) + r*aspect*cos(θ)
            jac = r * im * sin(theta) + r * aspect_ratio * cos(theta)

            # Weight: Wne = (1/4) * we * jac (matches Fortran exactly)
            Wne[e] = T(0.25) * we * jac

        elseif fpm16 == 2  # Zolotarev integration (optimal for ellipses)
            zxe, zwe = zolotarev_point(ne, e)
            Zne[e] = zxe * r + Emid
            Wne[e] = zwe * r

        else  # Trapezoidal integration (fpm16 == 1)
            # Fortran: theta = π - (π/ne)/2 - (π/ne)*(e-1)
            theta = T(π) - (T(π)/ne)/2 - (T(π)/ne) * (e-1)

            # Elliptical contour point
            Zne[e] = Emid + r * cos(theta) + im * r * aspect_ratio * sin(theta)

            # Jacobian (Fortran formula)
            jac = r * im * sin(theta) + r * aspect_ratio * cos(theta)

            # Weight: Wne = (1/(2*ne)) * jac (matches Fortran)
            Wne[e] = (one(T) / (2 * ne)) * jac
        end
    end

    return FeastContour{T}(Zne, Wne)
end

# True when the nodes and weights already form a conjugate-closed (full) path:
# every node off the real axis pairs with a DISTINCT node carrying the
# conjugate weight, and there is at least one such pair. A node on the real
# axis is its own conjugate and needs a real weight (a closed path with an odd
# number of nodes crosses the axis at one). A Hermitian half contour lies on
# one side of the real axis, so it has no pairs and reads as "not yet
# completed", which is also the safe direction: the documented public
# convention is a half contour.
function _feast_hermitian_contour_is_closed(contour::FeastContour{T}) where T
    Zne, Wne = contour.Zne, contour.Wne
    n = length(Zne)
    n > 1 || return false
    all(isfinite, Zne) && all(isfinite, Wne) || return false
    # Tolerances are relative to the contour's own extent and to its largest
    # weight, so tiny contours and tiny weights still need distinct conjugate
    # partners and a large real translation cannot mask a mismatch. They must
    # absorb the rounding of sin/cos in generated nodes (a dozen ulps), which
    # is far below the separation between distinct nodes.
    center = sum(Zne) / n
    ztol = sqrt(eps(T)) * maximum(z -> abs(z - center), Zne)
    wtol = sqrt(eps(T)) * maximum(abs, Wne)
    matched = falses(n)
    npairs = 0
    for i in 1:n
        matched[i] && continue
        if abs(imag(Zne[i])) <= ztol
            abs(imag(Wne[i])) <= wtol || return false
            matched[i] = true
            continue
        end
        zc = conj(Zne[i])
        wc = conj(Wne[i])
        partner = 0
        for j in 1:n
            (j == i || matched[j]) && continue
            signbit(imag(Zne[i])) == signbit(imag(Zne[j])) && continue
            if abs(real(Zne[j]) - real(zc)) <= ztol &&
               abs(imag(Zne[j]) - imag(zc)) <= ztol &&
               abs(Wne[j] - wc) <= wtol
                partner = j
                break
            end
        end
        partner == 0 && return false
        matched[i] = true
        matched[partner] = true
        npairs += 1
    end
    return npairs > 0
end

# Public Hermitian contours contain one half of the conjugate-symmetric path.
# For a complex trial block, the lower-half solve is NOT the conjugate of the
# upper-half solution: both must be applied to the same B*Q. Expand the shifts
# explicitly so direct, iterative, banded and RCI drivers share that contract.
# Already-closed paths are returned untouched: `feast_hrcix!` and
# `feast_set_custom_contour!` take arbitrary user paths, and completing one of
# those twice would double every weight in the projector.
function _feast_complete_hermitian_contour(contour::FeastContour{T}) where T
    _feast_hermitian_contour_is_closed(contour) && return contour
    return FeastContour{T}(vcat(contour.Zne, conj.(contour.Zne)),
                           vcat(contour.Wne, conj.(contour.Wne)))
end

function feast_gcontour(Emid::Complex{T}, r::T, fpm::Vector{Int}) where T<:AbstractFloat
    # Same sentinel resolution as feast_contour: fpm[8] alone is not enough,
    # this builder also reads fpm[16], fpm[18] and the rotation fpm[19].
    if fpm[8] == FEAST_UNINITIALIZED || fpm[8] <= 0 ||
       fpm[16] == FEAST_UNINITIALIZED || !(fpm[16] in (0, 1, 2)) ||
       fpm[18] == FEAST_UNINITIALIZED || fpm[18] <= 0 ||
       fpm[19] == FEAST_UNINITIALIZED
        feastdefault!(fpm)
    end
    # Zolotarev rules approximate the step function of a real interval; there
    # is no full-contour version, and fpm[16] = 2 used to become trapezoidal.
    fpm[16] == 2 && throw(ArgumentError(
        "fpm[16]=2 (Zolotarev) applies to symmetric/Hermitian interval contours; " *
        "use 0 (Gauss) or 1 (trapezoidal) for a full contour"))

    # For non-Hermitian problems, use fpm[8] for full-contour point count
    ne = fpm[8]      # Number of integration points (full contour)
    fpm16 = fpm[16]  # Integration type: 0=Gauss, 1=Trapezoidal
    fpm18 = fpm[18]  # Ellipse ratio a/b * 100 (100 = circle)
    fpm19 = fpm[19]  # Rotation angle in degrees [-180, 180]

    aspect_ratio = fpm18 * T(0.01)  # a/b ratio

    # Ellipse axis rotation (convert degrees to radians)
    rotation_theta = (fpm19 / T(180)) * T(π)
    nr = r * (cos(rotation_theta) + im * sin(rotation_theta))

    # Integration limits (matches Fortran ba, ab for half-contour)
    ba = -T(π) / 2
    ab = T(π) / 2

    # Generate full contour in complex plane (matches zfeast_gcontour)
    Zne = Vector{Complex{T}}(undef, ne)
    Wne = Vector{Complex{T}}(undef, ne)

    if fpm16 == 0  # Gauss-Legendre integration
        # Fortran: uses two half-contours (upper and lower)
        x_gl_upper, w_gl_upper = FastGaussQuadrature.gausslegendre(ne ÷ 2)
        x_gl_lower, w_gl_lower = FastGaussQuadrature.gausslegendre(ne - ne ÷ 2)

        # Upper half (e = 1 to ne/2)
        for e in 1:(ne ÷ 2)
            xe = x_gl_upper[e]
            we = w_gl_upper[e]

            # theta = ba*xe + ab = -π/2*xe + π/2 (upper half: θ ∈ [π, 0])
            theta = ba * xe + ab

            # Elliptical contour with rotation
            Zne[e] = Emid + nr * cos(theta) + nr * im * aspect_ratio * sin(theta)

            # Jacobian
            jac = nr * im * sin(theta) + nr * aspect_ratio * cos(theta)

            # Weight: (1/4) * we * jac
            Wne[e] = T(0.25) * we * jac
        end

        # Lower half (e = ne/2+1 to ne)
        for e in (ne ÷ 2 + 1):ne
            # Continue from the upper half's right endpoint around the lower
            # half to the left. Quadrature is unchanged, but the node sequence
            # must trace a closed polygon when reused as a custom contour.
            idx = ne - e + 1
            xe = x_gl_lower[idx]
            we = w_gl_lower[idx]

            # theta = -ba*xe - ab = π/2*xe - π/2 (lower half: θ ∈ [0, -π] -> [-π, 0])
            theta = -ba * xe - ab

            # Elliptical contour with rotation
            Zne[e] = Emid + nr * cos(theta) + nr * im * aspect_ratio * sin(theta)

            # Jacobian (same formula)
            jac = nr * im * sin(theta) + nr * aspect_ratio * cos(theta)

            # Weight: (1/4) * we * jac
            Wne[e] = T(0.25) * we * jac
        end

    else  # Trapezoidal integration (fpm16 == 1)
        # Fortran: theta = π - (2π/ne)/2 - (2π/ne)*(e-1)
        for e in 1:ne
            theta = T(π) - (2 * T(π) / ne) / 2 - (2 * T(π) / ne) * (e - 1)

            # Elliptical contour with rotation
            Zne[e] = Emid + nr * cos(theta) + nr * im * aspect_ratio * sin(theta)

            # Jacobian
            jac = nr * im * sin(theta) + nr * aspect_ratio * cos(theta)

            # Weight: (1/ne) * jac (full contour trapezoidal)
            Wne[e] = (one(T) / ne) * jac
        end
    end

    return FeastContour{T}(Zne, Wne)
end

# Constant term of the filter a built-in interval contour stands for. Zolotarev
# rules approximate the step function by w0 + Σ w_e/(z_e - λ) (+ conjugates), and
# `feast_rational` has always included w0; the solvers add w0 X to the filtered
# block, which halves the filter's worst response outside the interval
# relative to its smallest response inside (0.41 -> 0.17 for 4 nodes, 0.023 ->
# 0.011 for 8). Gauss, trapezoidal and custom contours have no constant term.
function _feast_filter_offset(::Type{T}, fpm::Vector{Int}, custom::Bool) where T<:Real
    (custom || fpm[16] != 2) && return zero(T)
    return T(real(zolotarev_point(fpm[2], 0)[2]))
end

# Convenience overloads: a real center, and integer or mixed-precision inputs.
function feast_gcontour(Emid::Real, r::Real, fpm::Vector{Int})
    T = float(promote_type(typeof(Emid), typeof(r)))
    return feast_gcontour(Complex{T}(Emid, zero(T)), T(r), fpm)
end

function feast_gcontour(Emid::Complex, r::Real, fpm::Vector{Int})
    T = float(promote_type(real(typeof(Emid)), typeof(r)))
    return feast_gcontour(Complex{T}(Emid), T(r), fpm)
end

function feast_customcontour(Zne::Vector{Complex{T}},
                           fpm::Vector{Int}) where T<:Real
    ne = length(Zne)
    ne >= 3 || throw(ArgumentError("A closed custom contour needs at least 3 nodes, got $ne"))
    # Record the count both for interval (fpm[2]) and full-contour (fpm[8]) use.
    # fpm[29] (the custom contour registry ID) is left alone: this function
    # returns a contour rather than registering one.
    fpm[2] = ne
    fpm[8] = ne

    # Trapezoidal weights for the Cauchy integral (1/2πi) ∮ f(z) dz, taking the
    # nodes as samples of a closed curve z(t) at equally spaced parameter values
    # t_j = 2πj/ne, in counterclockwise order: w_j = z'(t_j) (2π/ne) / (2πi). The
    # derivative is that of the trigonometric interpolant through the nodes:
    # exact for circles and ellipses, whose weights then match feast_circle and
    # feast_ellipse, and spectrally accurate for other smooth curves. Central
    # differences of neighbouring nodes, used before,
    # are only second order: on a circle they scale the filter by
    # sin(2π/ne)/(2π/ne), 0.90 at 8 nodes, and two nodes gave zero weights.
    # A constant translation has zero derivative. Remove it before the DFT
    # so rounding in the nonzero-frequency sums is set by the contour's extent.
    # Evaluate each phase once on a single period. Forming 2π*k*j in the
    # input precision can overflow Float16 and corrupt high modes in Float32.
    R = promote_type(T, Float64)
    roots = [cispi(2 * R(k) / ne) for k in 0:(ne - 1)]
    samples = Complex{R}.(Zne) .- Complex{R}(first(Zne))
    coeffs = Vector{Complex{R}}(undef, ne)
    for k in 1:(ne - 1)
        acc = zero(Complex{R})
        for j in 0:(ne - 1)
            acc += samples[j + 1] * conj(roots[mod(k * j, ne) + 1])
        end
        coeffs[k + 1] = acc / ne
    end
    # Wavenumber of DFT index k; the Nyquist mode of an even count has no
    # well-defined derivative and is dropped.
    wavenumber(k) = 2k < ne ? k : (2k == ne ? 0 : k - ne)
    Wne = Vector{Complex{T}}(undef, ne)
    for j in 0:(ne - 1)
        deriv = zero(Complex{R})
        for k in 1:(ne - 1)
            κ = wavenumber(k)
            κ == 0 && continue
            deriv += (im * κ) * coeffs[k + 1] * roots[mod(k * j, ne) + 1]
        end
        Wne[j + 1] = deriv / (im * ne)
    end

    return FeastContour{T}(Zne, Wne)
end

# Advanced contour generation functions following Fortran interface

"""
    feast_contour_expert(Emin, Emax, ne, integration_type, ellipse_ratio)

Generate Feast integration contour with expert-level control matching original Fortran implementation.

# Arguments
- `Emin, Emax`: Search interval bounds
- `ne`: Number of integration points (half-contour)
- `integration_type`: 0=Gauss-Legendre, 1=Trapezoidal, 2=Zolotarev  
- `ellipse_ratio`: Vertical/horizontal semiaxis ratio * 100
  (100 = circle, 50 = half as tall as it is wide)

# Returns
- `FeastContour` with integration nodes and weights
"""
function feast_contour_expert(Emin::Real, Emax::Real, ne::Int,
                            integration_type::Int=0,
                            ellipse_ratio::Int=100)
    T = float(promote_type(typeof(Emin), typeof(Emax)))
    return _feast_contour_expert(T(Emin), T(Emax), ne, integration_type, ellipse_ratio)
end

function _feast_contour_expert(Emin::T, Emax::T, ne::Int,
                               integration_type::Int,
                               ellipse_ratio::Int) where T<:AbstractFloat
    if ne <= 0
        throw(ArgumentError("Number of integration points ne must be positive, got $ne"))
    end
    if integration_type < 0 || integration_type > 2
        throw(ArgumentError("integration_type must be 0 (Gauss), 1 (Trapezoidal), or 2 (Zolotarev), got $integration_type"))
    end
    if ellipse_ratio <= 0
        throw(ArgumentError("ellipse_ratio must be positive, got $ellipse_ratio"))
    end

    fpm = zeros(Int, 64)
    feastinit!(fpm)
    fpm[2] = ne
    fpm[16] = integration_type
    fpm[18] = ellipse_ratio

    return feast_contour(Emin, Emax, fpm)
end

"""
    feast_contour_custom_weights!(Zne, Wne)

Custom contour integration with user-provided nodes and weights.
Follows the Fortran expert interface pattern.

# Arguments  
- `Zne`: Complex integration nodes
- `Wne`: Complex integration weights (modified in-place)

# Returns
- `FeastContour` using provided nodes and computed/modified weights
"""  
function feast_contour_custom_weights!(Zne::Vector{Complex{T}}, 
                                     Wne::Vector{Complex{T}}) where T<:Real
    ne = length(Zne)
    
    # Validate input
    if length(Wne) != ne
        throw(ArgumentError("Zne and Wne must have same length"))
    end
    
    # User is responsible for providing correct weights
    # This interface allows maximum flexibility like the Fortran version
    
    return FeastContour{T}(copy(Zne), copy(Wne))
end

"""
    feast_rationalx(Zne, Wne, lambda)

Compute rational function values using custom integration nodes and weights.
Direct translation of dfeast_rationalx from Fortran.

For eigenvalues inside the contour, the rational function returns ≈1.
For eigenvalues outside, it returns ≈0.

# Arguments
- `Zne`: Integration nodes (half-contour)
- `Wne`: Integration weights (half-contour)
- `lambda`: Real eigenvalues to evaluate

# Returns
- Vector of rational function values
"""
function feast_rationalx(Zne::AbstractVector{Complex{T}},
                         Wne::AbstractVector{Complex{T}},
                         lambda::AbstractVector{<:Real}) where T<:Real
    ne = length(Zne)
    ne == length(Wne) ||
        throw(ArgumentError("Zne and Wne must have the same length; got $(ne) and $(length(Wne)). " *
                            "The argument order is (Zne, Wne, lambda)."))
    M = length(lambda)
    f = zeros(T, M)

    # Compute rational function (matches dfeast_rationalx exactly)
    # f(λ) = 2 * Re(Σ Wne[e] / (Zne[e] - λ))
    # Factor of 2 accounts for symmetric half-contour
    for j in 1:M
        for e in 1:ne
            f[j] += 2 * real(Wne[e] / (Zne[e] - lambda[j]))
        end
    end

    return f
end

"""
    feast_rational(lambda, Emin, Emax, fpm)

Compute rational function values for real eigenvalues using default ellipsoid contour.
Follows dfeast_rational from Fortran, with the eigenvalues as the first argument.

# Arguments
- `lambda`: Real eigenvalues to evaluate
- `Emin, Emax`: Search interval bounds
- `fpm`: FEAST parameters (fpm[2]=nodes, fpm[16]=integration type, fpm[18]=aspect ratio)

# Returns
- Vector of rational function values
"""
function feast_rational(lambda::AbstractVector{T}, Emin::T, Emax::T,
                        fpm::Vector{Int}) where T<:Real
    # Generate contour (matches dfeast_rational calling zfeast_contour)
    contour = feast_contour(Emin, Emax, fpm)

    # Compute rational using feast_rationalx
    f = feast_rationalx(contour.Zne, contour.Wne, lambda)

    # Add Zolotarev initialization if needed (matches Fortran)
    if fpm[16] == 2  # Zolotarev
        _, zwe = zolotarev_point(fpm[2], 0)
        f .+= real(zwe)
    end

    return f
end

"""
    feast_grationalx(Zne, Wne, lambda)

Compute rational function values for complex eigenvalues using custom contour.
Direct translation of zfeast_grationalx from Fortran.

Nodes, weights and evaluation points may have different precisions. The
calculation uses their promoted floating-point type in the order shown above.

# Arguments
- `Zne`: Integration nodes (full contour)
- `Wne`: Integration weights (full contour)
- `lambda`: Complex eigenvalues to evaluate

# Returns
- Vector of complex rational function values
"""
function feast_grationalx(Zne::AbstractVector{Complex{TZ}},
                          Wne::AbstractVector{Complex{TW}},
                          lambda::AbstractVector{Complex{TL}}) where {TZ<:Real,TW<:Real,TL<:Real}
    ne = length(Zne)
    ne == length(Wne) ||
        throw(ArgumentError("Zne and Wne must have the same length; got $(ne) and $(length(Wne)). " *
                            "The argument order is (Zne, Wne, lambda)."))
    CT = Complex{float(promote_type(TZ, TW, TL))}
    f = Vector{CT}(undef, length(lambda))

    # Compute rational function (matches zfeast_grationalx exactly)
    # f(λ) = Σ Wne[e] / (Zne[e] - λ)  (full contour, no factor of 2)
    for (j, value) in enumerate(lambda)
        λ = CT(value)
        acc = zero(CT)
        for (z, w) in zip(Zne, Wne)
            acc += CT(w) / (CT(z) - λ)
        end
        f[j] = acc
    end

    return f
end

"""
    feast_grational(lambda, Emid, r, fpm)

Compute rational function values for complex eigenvalues using default ellipsoid contour.
Follows zfeast_grational from Fortran, with the eigenvalues as the first argument.

# Arguments
- `lambda`: Complex eigenvalues to evaluate
- `Emid`: Center of search region (complex)
- `r`: Radius of search region
- `fpm`: FEAST parameters (fpm[8]=nodes, fpm[16]=integration type, etc.)

# Returns
- Vector of complex rational function values
"""
function feast_grational(lambda::AbstractVector{Complex{T}}, Emid::Complex{T},
                         r::T, fpm::Vector{Int}) where T<:Real
    # Generate contour (matches zfeast_grational calling zfeast_gcontour)
    contour = feast_gcontour(Emid, r, fpm)

    # Compute rational using feast_grationalx
    return feast_grationalx(contour.Zne, contour.Wne, lambda)
end

# Convenience overloads for type flexibility
function feast_rationalx(lambda::AbstractVector{T},
                         Zne::AbstractVector{Complex{TZ}},
                         Wne::AbstractVector{Complex{TW}}) where {T<:Real, TZ<:Real, TW<:Real}
    ne = length(Zne)
    ne == length(Wne) || throw(ArgumentError("Zne and Wne must have the same length"))
    base = promote_type(T, TZ, TW)
    return feast_rationalx(
        Vector{Complex{base}}(Zne),
        Vector{Complex{base}}(Wne),
        Vector{base}(lambda))
end

# Legacy alias for backward compatibility
const feast_rational_expert = feast_rationalx

# Check if eigenvalue is inside contour
function feast_inside_contour(lambda::T, Emin::T, Emax::T) where T<:Real
    return Emin <= lambda <= Emax
end

function feast_inside_gcontour(lambda::Complex{T}, Emid::Complex{T}, r::T;
                               fpm::Union{Vector{Int},Nothing} = nothing) where T<:Real
    w = lambda - Emid

    # Extract ellipse parameters from fpm if available
    aspect_ratio = one(T)
    rotation_theta = zero(T)
    if fpm !== nothing && length(fpm) >= 19
        fpm18 = fpm[18]
        fpm19 = fpm[19]
        if fpm18 > 0
            aspect_ratio = fpm18 * T(0.01)
        end
        if fpm19 != 0 && fpm19 != FEAST_UNINITIALIZED
            rotation_theta = (fpm19 / T(180)) * T(π)
        end
    end

    # Un-rotate the displacement to align with ellipse axes
    if rotation_theta != zero(T)
        w *= exp(-im * rotation_theta)
    end

    # Check (Re(w)/r)^2 + (Im(w)/(r*aspect))^2 <= 1
    x = real(w) / r
    y = imag(w) / (r * aspect_ratio)
    return x * x + y * y <= one(T)
end

function feast_inside_gcontour(lambda::T, Emid::Complex{T}, r::T;
                               fpm::Union{Vector{Int},Nothing} = nothing) where T<:Real
    return feast_inside_gcontour(Complex{T}(lambda), Emid, r; fpm=fpm)
end

# Sort eigenvalues and eigenvectors
function feast_sort!(lambda::Vector{T}, q::Matrix{VT}, 
                    res::Vector{T}, M::Int) where {T<:Real, VT}
    # Sort by eigenvalue without allocating permutation or column-copy buffers.
    @inbounds for i in 2:M
        λ = lambda[i]
        r = res[i]
        insert_at = i
        while insert_at > 1 && isless(λ, lambda[insert_at - 1])
            insert_at -= 1
        end
        insert_at == i && continue

        for j in (i - 1):-1:insert_at
            lambda[j + 1] = lambda[j]
            res[j + 1] = res[j]
        end
        lambda[insert_at] = λ
        res[insert_at] = r

        for row in axes(q, 1)
            q_value = q[row, i]
            for j in (i - 1):-1:insert_at
                q[row, j + 1] = q[row, j]
            end
            q[row, insert_at] = q_value
        end
    end
    return nothing
end

# Sort function for complex eigenvalues (general case)
function feast_sort_general!(lambda::Vector{Complex{T}}, q::Matrix{Complex{T}}, 
                           res::Vector{T}, M::Int) where T<:Real
    # Sort by eigenvalue magnitude without allocating abs/permutation buffers.
    @inbounds for i in 2:M
        λ = lambda[i]
        r = res[i]
        λ_abs2 = abs2(λ)
        insert_at = i
        while insert_at > 1 && isless(λ_abs2, abs2(lambda[insert_at - 1]))
            insert_at -= 1
        end
        insert_at == i && continue

        for j in (i - 1):-1:insert_at
            lambda[j + 1] = lambda[j]
            res[j + 1] = res[j]
        end
        lambda[insert_at] = λ
        res[insert_at] = r

        for row in axes(q, 1)
            q_value = q[row, i]
            for j in (i - 1):-1:insert_at
                q[row, j + 1] = q[row, j]
            end
            q[row, insert_at] = q_value
        end
    end
    return nothing
end

# Residuals are measured as ||A x - λ B x|| / (||B x|| max(|λ|, σ)), where σ is
# the spectral scale of the pencil. An eigenpair with |λ| >= σ is judged
# relative to its eigenvalue; one with |λ| < σ by backward error, which is what
# floating point -- and an inexact inner solver -- can actually deliver. Because
# σ scales with the pencil, rescaling A (a change of units) leaves every
# residual, and so every convergence decision, unchanged. The previous floor
# was a fixed 1, which made the test absolute for small-magnitude problems:
# any vector passed at scale 1e-8, and near-zero eigenvalues of large matrices
# could never converge.

# For unit random probes, E‖(AR)[i,:]‖² = (M0/N) ‖A[i,:]‖². Retain this
# estimate for endpoint checks in partial bases. In the full basis the
# actual entries of A are available at the projection step.
function _feast_probe_row_norms!(rows::Vector{T}, AR) where T
    n, m = size(AR)
    n == m && return empty!(rows)
    resize!(rows, n)
    factor = T(sqrt(n / m))
    for i in 1:n
        rows[i] = factor * norm(view(AR, i, :))
    end
    return rows
end

# σ estimated from a probe block R as ||A R||_F / ||B R||_F: the root-mean-square
# eigenvalue magnitude for a normal pencil. Returns zero when the probes give
# no usable scale (for example A = 0), so the caller can fall back.
function _feast_spectral_scale(AR::AbstractMatrix, BR::AbstractMatrix; rows=nothing)
    rows === nothing || _feast_probe_row_norms!(rows, AR)
    na = norm(AR)
    nb = norm(BR)
    σ = nb > zero(nb) ? na / nb : zero(na)
    return isfinite(σ) ? σ : zero(σ)
end

# Use the driver's projection scratch for the initial probe products.
function _feast_spectral_scale!(AR, BR, A, B, R; rows=nothing)
    mul!(AR, A, R)
    B === nothing || mul!(BR, B, R)
    return _feast_spectral_scale(AR, B === nothing ? R : BR; rows)
end

# The same estimate for storage that is only reachable through mat-vecs, such
# as LAPACK band storage: `applyA!(y, x)` and `applyB!(y, x)` write A*x and B*x.
function _feast_banded_spectral_scale(R::AbstractMatrix, applyA!, applyB!; rows=nothing)
    AR = similar(R)
    BR = similar(R)
    for j in axes(R, 2)
        applyA!(view(AR, :, j), view(R, :, j))
        applyB!(view(BR, :, j), view(R, :, j))
    end
    return _feast_spectral_scale(AR, BR; rows)
end

"""
    _feast_polynomial_balance(norms) -> (γ, exponents)

Balance the polynomial in μ = λ/γ. Choose a power of two γ that brings the
constant and leading coefficient to comparable sizes, then scale every
coefficient by a common power of two so the largest has norm in [1, 2).
Coefficient i is multiplied by 2^exponents[i] using `ldexp`: the multiplier
itself can overflow even when the balanced coefficient is representable.
"""
function _feast_polynomial_balance(norms::AbstractVector{T}) where T<:AbstractFloat
    all(isfinite, norms) || throw(ArgumentError("Polynomial coefficient norms must be finite"))
    d = length(norms) - 1
    shift = 0
    if d >= 1 && first(norms) > 0 && last(norms) > 0
        shift = round(Int, (log2(first(norms)) - log2(last(norms))) / d)
        shift = clamp(shift, exponent(nextfloat(zero(T))), exponent(floatmax(T)))
    end
    exponents = [k * shift for k in 0:d]
    nonzero = findall(!iszero, norms)
    if !isempty(nonzero)
        largest = maximum(i -> exponent(norms[i]) + exponents[i], nonzero)
        exponents .-= largest
    end
    return ldexp(one(T), shift), exponents
end

@inline _feast_scale_complex(z::Complex, exponent::Int) =
    complex(ldexp(real(z), exponent), ldexp(imag(z), exponent))

# Run `f(fpm_inner)` on a copy of `fpm` whose registered custom contour, if any,
# is rescaled for the balanced variable μ = λ/γ; `f` sees the scaled region.
# The caller's registration is left untouched.
function _feast_with_scaled_contour(f, fpm::Vector{Int}, ::Type{T}, γ::T) where T<:Real
    inner = copy(fpm)
    inner[1] = 0    # only the original problem is reported, by the caller
    contour = feast_get_custom_contour(T, fpm)
    contour === nothing && return f(inner)
    inner[29] = 0   # a fresh registration must not replace the caller's
    e = contour.ellipse
    scaled = FeastContour{T}(contour.Zne ./ γ, contour.Wne ./ γ,
                             contour.vertices === nothing ? nothing : contour.vertices ./ γ,
                             e === nothing ? nothing : _FeastEllipse{T}(e.center / γ, e.a / γ, e.b / γ, e.rotation))
    feast_set_custom_contour!(inner, scaled)
    try
        return f(inner)
    finally
        feast_clear_custom_contour!(inner)
    end
end

# Magnitude of the search region: the fallback floor when no spectral scale is
# available (FEAST's own convention, α = max(|Emin|, |Emax|)). A closed contour
# uses its farthest node, which also covers user-registered contours that
# (Emid, r) do not describe.
_feast_residual_scale(Emin::Real, Emax::Real) = max(abs(Emin), abs(Emax))
_feast_residual_scale(interval::Tuple{Real,Real}) = _feast_residual_scale(interval...)
_feast_residual_scale(Zne::AbstractVector{<:Complex}) =
    isempty(Zne) ? zero(real(eltype(Zne))) : maximum(abs, Zne)

# The residual floor: the measured spectral scale, or the region magnitude.
_feast_residual_floor(spectral::Real, region::Real) =
    spectral > zero(spectral) ? oftype(float(region), spectral) : float(region)

# Projection can lose digits near an endpoint or far below the spectral
# scale. Re-evaluate the quotient from the products needed for the residual.
@inline function _feast_interval_quotient(λ::T, x, Ax, Bx, interval, scale) where T<:Real
    interval === nothing && return λ
    lo, hi = interval
    # The projection has already checked a value rounded to either endpoint.
    (λ == lo || λ == hi) && return λ
    small = scale !== nothing && abs(λ) < sqrt(sqrt(eps(T))) * scale
    near = (T === Float32 || T === Float16) &&
           min(λ - lo, hi - λ) < sqrt(sqrt(eps(T))) * (hi/2 - lo/2)
    small || near || return λ
    W = eltype(x) <: Complex ? ComplexF64 : Float64
    a = b = 0.0
    @inbounds for i in eachindex(x, Ax, Bx)
        xi = conj(W(x[i]))
        a += real(xi * W(Ax[i]))
        b += real(xi * W(Bx[i]))
    end
    b > 0 || return λ
    updated = T(a / b)
    return lo <= updated <= hi ? updated : λ
end

# Normalize by B*q so a common rescaling of A and B cannot change convergence,
# and by max(|λ|, scale) so that rescaling A alone cannot either (see above).
# The floor also handles zero eigenvalues without dividing by norm(A*q). A
# common null vector of A and B cannot certify a finite eigenvalue, so a zero
# B*q is rejected.
@inline function _feast_scaled_residual(residual, Bq, lambda, scale)
    bnorm = norm(Bq)
    denom = max(abs(lambda), abs(scale))
    return bnorm > zero(bnorm) && denom > zero(denom) ?
        (norm(residual) / bnorm) / denom : oftype(bnorm, Inf)
end

# A contour filter maps an eigenvector with eigenvalue λ to ρ(λ) times itself:
# |ρ(λ)| is roughly 1 inside the region (about 1/2 on the boundary) for the
# built-in quadratures, and small outside. A Ritz vector whose filtered image
# has shrunk below this fraction of what the filter does at its own Ritz value
# is dominated by out-of-region eigenvectors, even though its Rayleigh quotient
# happens to land inside the region.
const _FEAST_SPURIOUS_RESPONSE = 0.25

"""
    _feast_filter_response(lambda, Zne, Wne, half)

Magnitude `|ρ(λ)|` of the rational filter `ρ(λ) = Σ Wne[e] / (Zne[e] - λ)` that a
contour sweep applies to an eigenvector with eigenvalue `lambda`. `half=true`
is for kernels that integrate over the upper half contour only and keep the
real part of `2 Σ Wne[e] (Zne[e] B - A)⁻¹ B`. `offset` is the filter's constant
term ([`_feast_filter_offset`](@ref)), which the Zolotarev filters have.

The spurious-pair screen measures responses against this value rather than
against 1: a flat ellipse with few nodes, or user weights that are rescaled,
give a filter whose in-region value is far from 1 without making FEAST any
less valid. A value that cannot be evaluated (a Ritz value on a node) falls
back to 1.
"""
function _feast_filter_response(lambda::Number, Zne::AbstractVector,
                                Wne::AbstractVector, half::Bool; offset::Real = 0)
    ρ = abs(_feast_filter_value(lambda, Zne, Wne, half; offset))
    return isfinite(ρ) ? ρ : one(ρ)
end

function _feast_filter_value(lambda, Zne, Wne, half; offset)
    acc = zero(promote_type(eltype(Wne), eltype(Zne), typeof(lambda)))
    @inbounds for e in eachindex(Zne, Wne)
        acc += Wne[e] / (Zne[e] - lambda)
    end
    return half ? 2 * real(acc) + offset : acc + offset
end

# Certify a lower bound on |ρ| throughout a real interval. For x in [a,b]
# and midpoint c, the change in each w/(z-x) is at most
# |w/(z-c)| * |x-c| / dist(z,[a,b]). Bisect only inconclusive intervals.
# A pole or an unresolved bound gives no evidence for discarding a pair.
function _feast_interval_response_exceeds(bound, lo, hi, Zne, Wne, half; offset=0)
    R = promote_type(Float64, real(eltype(Zne)))
    # A near-boundary exterior value may require deep refinement at one end.
    # Limit total work for nearly flat or singular filters separately.
    splits_left = Ref(4095)
    function exceeds(a, b, depth)
        c, h = a/2 + b/2, b/2 - a/2
        acc = zero(Complex{R})
        variation = zero(R)
        mass = zero(R)
        for i in eachindex(Zne, Wne)
            z = Complex{R}(Zne[i])
            distance = hypot(real(z) - clamp(real(z), a, b), imag(z))
            iszero(distance) && return false
            term = Complex{R}(Wne[i]) / (z - c)
            mass += abs(term)
            acc += term
            variation += abs(term) * (h / distance)
        end
        response = half ? abs(2 * real(acc) + offset) : abs(acc + offset)
        response > bound || return false
        halves = half ? 2 : 1
        roundoff = (length(Zne) + 4) * eps(R) * (halves * mass + abs(offset))
        response - halves * variation > bound + roundoff && return true
        depth > 0 && splits_left[] > 0 && a < c < b || return false
        splits_left[] -= 1
        return exceeds(a, c, depth - 1) && exceeds(c, b, depth - 1)
    end
    return exceeds(R(lo), R(hi), precision(R))
end

# Strongest observed column response of this contour sweep. Check all active
# columns so a direction supported on a small mass entry is visible.
function _feast_max_filter_gain(Y, X, ncols)
    gain = zero(real(eltype(X)))
    for j in 1:ncols
        xnorm = norm(view(X, :, j))
        iszero(xnorm) && continue
        gain = max(gain, norm(view(Y, :, j)) / xnorm)
    end
    return gain
end

# Refinement loops that must have completed before a Ritz pair may be declared
# spurious. By then every in-region eigendirection has been amplified relative
# to the out-of-region ones at least twice, so a genuine pair that is still
# converging has a filter response near |ρ(λ)| >= 1/2.
const _FEAST_SPURIOUS_MIN_LOOPS = 2

# Random columns that a search follows. More of them hardly help.
const _FEAST_PROBES = 16

function _FeastSearch(Zne::Vector{Complex{T}}, Wne::Vector{Complex{T}}, boundary) where T<:Real
    edge = _feast_edge_values(boundary, Zne, Wne)
    _, radius = _feast_contour_extent(Zne)
    return _FeastSearch{T}(Zne, Wne, radius, boundary, filter(isfinite, edge), _feast_filter_floor(edge),
                           Matrix{Complex{T}}(undef, 0, 0), zero(T), T(Inf), zero(T), 0, 0, 0, false,
                           T[], T[], Matrix{Complex{T}}(undef, 0, 0))
end

# (Re)start a search with random unit vectors: the first columns of `probes`.
function _feast_start_search!(search::_FeastSearch{T}, probes;
                              count=min(size(probes, 2), _FEAST_PROBES)) where T<:Real
    search.image = probes[:, 1:count]
    search.share = _feast_probe_share(T, count, size(probes, 1))
    search.hidden, search.lost, search.needed, search.members = T(Inf), zero(T), 0, 0
    search.sweeps, search.drowned = 0, false
    search.parts, search.errors = T[], T[]
    return search
end

# The components of `p` random unit vectors of length N along a given direction have
# about the norm √(p/N). It is smaller than this with a probability of P at most:
# a χ variable with p degrees of freedom is below q with less than
# (q²/2)^(p/2) / Γ(p/2 + 1).
function _feast_probe_share(::Type{T}, p::Integer, N::Integer) where T<:Real
    P = max(1e-6, sqrt(eps(T)))
    logΓ = sum(log, (p / 2):-1:0.5) + (isodd(p) ? log(pi) / 2 : 0.0)
    return T(sqrt(2 / N) * exp((log(P) + logΓ) / p))
end

"""
    _feast_follow_probes!(search, Y, X, ritz, res, keep, scale)

Take the random probes of a general solve through one more contour sweep, which has
filtered the trial vectors `X` to `Y`. Return whether they show that the pairs marked
in `keep`, which had converged before, are all that the contour encloses.

An enclosed eigenvector with eigenvalue `λ` has a left eigenvector `w`, taken of unit
length, that is orthogonal to all the other eigenvectors. A sweep multiplies `wᴴv` by
`ρ(λ)` for every vector `v`. Divided by `floor <= |ρ(λ)|` after each sweep, the image
of the probes therefore keeps at least the `share` in the direction `w` that they had
at random. This holds however far from normal the problem is, and for sweeps in
which strong eigenvectors cancel each other. The image is a combination `X * A`, so
the eigenvector can be missing only if some trial vector `x` has enough of it. Of a
unit vector `x`, that part `|wᴴx|` is at most

- `‖y‖ / floor`, where `y` is the filtered `x`,
- `‖y - ρ(θ)x‖ / |ρ(λ) - ρ(θ)|` for a pair with its Ritz value `θ` outside,
- about `r / |λ - θ|` for one inside with the residual `r`. This leaves nothing in a
  converged pair. The final pairs have to include it, or its own eigenvector would
  be missing (`needed`).

`ritz` holds the Ritz values of `X` as far as they are known, those inside first,
and `res` the residuals of these, which were divided by `max(|θ|, scale)`.
"""
function _feast_follow_probes!(search::_FeastSearch{T}, Y, X, ritz, res, keep, scale) where T<:Real
    N, n = size(X)
    M = length(res)
    block = length(search.parts)
    search.sweeps += 1
    A = _feast_probe_coefficients!(X, search.image)
    if A === nothing
        search.lost, search.drowned = T(Inf), true
        return false
    end
    search.lost += opnorm(search.image)
    search.hidden, search.needed = zero(T), 0
    ρ = [_feast_filter_value(θ, search.Zne, search.Wne, false; offset=0) for θ in ritz]
    strong = _feast_strong_vectors(search, Y, X, ρ, ritz, res, scale)
    strongest = unsettled = zero(T)
    accurate = count(<=(_feast_ritz_dependence_tol(T) * scale), search.errors)
    if block > 0
        ρ[1:block] .= argmax(abs, view(ρ, 1:block))
        kept = findall(view(keep, 1:block))
        if length(kept) < block
            # What of the image lies inside, but not in the converged Ritz vectors?
            K = Matrix(qr(search.mix[:, kept]).Q)
            C = A[1:block, :]
            unsettled = opnorm(C - K * (K' * C))
        end
    end
    for j in 1:n
        x, y, a = view(X, :, j), view(Y, :, j), view(A, j, :)
        weight = norm(x) * norm(a)
        iszero(weight) && continue
        gain = norm(y) / (norm(x) * search.floor)
        part = min(one(T), _feast_unexplained_norm(y, strong, j) / (norm(x) * search.floor))
        if j <= M
            if part * weight > search.share / (10 * M)
                search.needed += 1
                full = part
                part = min(part, _feast_known_part(search, j, ritz, res, scale, N))
                j <= block || keep[j] || (unsettled += (full - part) * weight)
            end
        elseif j <= length(ritz)
            part = min(part, _feast_outside_part(search, ritz[j], ρ[j], y, x, scale, strong, j))
        end
        part *= weight
        # Rounding leaves a trace of the others even in the most accurate vector.
        trace = _feast_residual_roundoff(T, N) * weight
        # Rounding errors grow with the image. Cut down a vector that hides less of
        # an enclosed eigenvector than they soon would. Its own eigenvector has to stay
        # visible (`needed`), so allow only for the growth of that one. The first vectors
        # of a block can be all that shows its nearly parallel eigenvectors. Leave them
        # until rounding errors matter. From then on, as many pairs have to stay as the
        # block has accurate directions.
        growth = max(one(T), j <= length(ritz) ? min(gain, abs(ρ[j]) / search.floor) : gain)
        strength = weight * growth
        negligible = search.share / (1000 * n)
        if strength > 100 * search.share && part < max(negligible, eps(T) * strength) &&
           (j > block || trace * growth > negligible)
            j <= block && (search.members = max(search.members, accurate))
            a .*= 100 * search.share / strength
            search.lost += max(part, trace)
        else
            search.hidden += max(part, trace)
            strongest = max(strongest, gain * weight)
        end
    end
    mul!(search.image, Y, A, inv(search.floor), false)
    # The rounding errors of this sweep. The next one will measure them.
    noise = 10 * eps(T) * strongest
    search.drowned = search.lost + noise >= search.share
    if noise >= search.share && search.sweeps == 1
        @warn "An eigenvalue lies on a contour node, which hides the others. Move the contour slightly." maxlog=1
    end
    return count(view(keep, 1:M)) >= search.members &&
           search.hidden + search.lost + unsettled < search.share
end

"""
    _feast_next_trial!(search, Q, X, ritz, res, M, rank) -> (M, known, active)

Fill the trial space `Q` of a general solve for the next sweep with the first `rank` Ritz
vectors in `X`, those of the `M` pairs inside first.

An eigenvalue next to a contour node can amplify the random probes until its rounding
errors drown them, before its own vector is accurate enough to be cut down. Then follow
new probes behind the strongly amplified Ritz vectors, which are accurate by now.

Returned are the numbers of pairs inside, of trial vectors with a Ritz value, and of
trial vectors. `ritz` and `res` are updated to match.
"""
function _feast_next_trial!(search::_FeastSearch{T}, Q, X, ritz, res, M, rank) where T<:Real
    M0 = size(Q, 2)
    search.parts, search.errors = T[], T[]
    if search.drowned && search.sweeps > 1
        ρ(θ) = _feast_filter_value(θ, search.Zne, search.Wne, false; offset=0)
        strong = findall(j -> abs(ρ(ritz[j])) > 10 * search.floor, 1:rank)
        known = length(strong)
        if 0 < known < M0
            inside = count(<=(M), strong)
            ritz[1:known] = ritz[strong]
            res[1:inside] = res[strong[1:inside]]
            Q[:, 1:known] = view(X, :, strong)
            # A block of another size gets other random numbers than the first one.
            probes = _feast_seeded_subspace_complex!(view(Q, :, (known + 1):M0))
            _feast_start_search!(search, probes)
            return inside, known, M0
        end
    end
    copyto!(view(Q, :, 1:rank), view(X, :, 1:rank))
    return M, rank, rank
end

# Least squares coefficients A of the image X * A, or nothing if that fails. Only the
# rest is left in `image`.
function _feast_probe_coefficients!(X::AbstractMatrix{CT}, image) where CT
    try
        gram = cholesky!(Hermitian(X' * X); check=false)
        # It squares the conditioning of X, so use it only well inside sqrt(eps), and
        # correct the result once.
        d = abs.(diag(gram.factors))
        accurate = issuccess(gram) && minimum(d) > eps(real(CT))^(1 // 4) * maximum(d)
        A = accurate ? ldiv!(gram, X' * image) : qr(X, ColumnNorm()) \ image
        mul!(image, X, A, -1, 1)
        if accurate
            correction = ldiv!(gram, X' * image)
            mul!(image, X, correction, -1, 1)
            A .+= correction
        end
        return A
    catch err
        _feast_is_interrupt(err) && rethrow()
        @debug "The probes could not be expressed in the trial vectors" exception=err
        return nothing
    end
end

# Part of a missing enclosed eigenvector that a trial vector can have, beyond what
# rounding leaves in it, if its Ritz value θ lies inside. No enclosed eigenvalue is
# taken to be closer to θ than radius / 4: the probes have independent components
# along two such eigenvectors, which no single trial vector can represent.
_feast_inside_part(search::_FeastSearch{T}, θ, res, scale, N) where T<:Real =
    4 * max(res - _feast_residual_roundoff(T, N), zero(T)) * max(abs(θ), scale) / search.radius

# The same for the trial vector j of those inside, which may belong to a block.
_feast_known_part(search::_FeastSearch, j, ritz, res, scale, N) =
    j <= length(search.parts) ? search.parts[j] : _feast_inside_part(search, ritz[j], res[j], scale, N)

# The same if θ lies outside, where ρ is the filter's value and y the filtered trial
# vector x. The filter takes its values inside away from ρ if it does so along the boundary.
function _feast_outside_part(search::_FeastSearch{T}, θ, ρ, y, x, scale, strong=nothing, j=0) where T<:Real
    (; Zne, Wne) = search
    slope = abs(sum(e -> Wne[e] / (Zne[e] - θ)^2, eachindex(Zne, Wne)))
    isfinite(ρ) && isfinite(slope) || return one(T)
    # An eigenvalue on the boundary to rounding accuracy may be on either side.
    distance = max(_feast_polygon_distance(θ, search.boundary), sqrt(eps(T)) * search.radius)
    gap = min(minimum(v -> abs(v - ρ), search.edge; init=T(Inf)), slope * distance)
    gap = max(gap, search.floor - abs(ρ))
    defect = strong === nothing ? sqrt(sum(i -> abs2(y[i] - ρ * x[i]), eachindex(x, y))) :
             _feast_unexplained_norm(y - ρ * x, strong, j)
    defect = defect / norm(x) - _feast_filter_roundoff(θ, Zne, Wne, false, scale, length(x))
    return max(defect, zero(T)) / gap
end

# Trial vectors with an eigenvalue next to a contour node, if any. The filter amplifies
# them so much that small traces of them dominate the images of the other vectors.
function _feast_strong_vectors(search::_FeastSearch{T}, Y, X, ρ, ritz, res, scale) where T<:Real
    columns = findall(v -> abs(v) > 10 * search.floor, ρ)
    isempty(columns) && return nothing
    block = length(search.parts)
    first(columns) <= block && (columns = union(1:block, columns))
    parts = map(columns) do j
        part = j <= length(res) ? _feast_known_part(search, j, ritz, res, scale, size(X, 1)) :
               _feast_outside_part(search, ritz[j], ρ[j], view(Y, :, j), view(X, :, j), scale)
        max(part, _feast_residual_roundoff(T, size(X, 1)))
    end
    F = qr(X[:, columns])
    return (; columns, parts, Q=Matrix(F.Q), R=UpperTriangular(F.R))
end

# Norm of a vector v, or of what the `strong` vectors leave of it plus the part of a
# missing eigenvector that they can have, if that is less. The trial vector j belongs to v.
function _feast_unexplained_norm(v, strong, j)
    (strong === nothing || j in strong.columns) && return norm(v)
    c = strong.Q' * v
    rest = norm(v - strong.Q * c)
    return min(norm(v), rest + dot(strong.parts, abs.(strong.R \ c)))
end

# Is there no room in the probes for an enclosed eigenvector besides those of the
# converged pairs X, or of the `block` that they form? This needs no further sweep of these.
function _feast_probes_explained(search::_FeastSearch{T}, X, ritz, res, scale,
                                 block::_FeastRitzBlock{T}=_FeastRitzBlock{T}()) where T<:Real
    N, M = size(X)
    M == 0 && return opnorm(search.image) + search.lost < search.share
    parts = block.parts
    if size(block.Z, 2) == M
        X = block.Z
    else
        parts = [min(one(T), _feast_inside_part(search, ritz[j], res[j], scale, N)) for j in 1:M]
    end
    rest = copy(search.image)
    A = _feast_probe_coefficients!(X, rest)
    A === nothing && return false
    hidden = search.lost + opnorm(rest)
    for j in 1:M
        hidden += parts[j] * norm(view(X, :, j)) * norm(view(A, j, :))
    end
    return hidden < search.share
end

# Scaled residual that rounding leaves in a converged pair. The backward error
# of a dense factorization grows about linearly with the matrix size N: pairs
# next to an endpoint of a complex Hermitian problem stall near 0.15 N eps
# (N = 100 to 1000), real and sparse ones well below that.
_feast_residual_roundoff(::Type{T}, N::Integer) where T<:Real = max(8, N ÷ 4) * eps(T)

# Keep convergence local when a translation or a distant eigenvalue makes the
# spectral-relative tolerance cover the search region.
function _feast_contour_residual_limits(tol::Real, residual_scale, Zne::AbstractVector, N::Integer)
    residual_scale === nothing && return tol, sqrt(tol)
    return _feast_contour_residual_limits(tol, residual_scale, _feast_contour_extent(Zne)..., N)
end

function _feast_contour_residual_limits(tol::Real, residual_scale, interval::Tuple{Real,Real}, N::Integer)
    lo, hi = interval
    return _feast_contour_residual_limits(tol, residual_scale, lo/2 + hi/2, hi/2 - lo/2, N)
end

function _feast_contour_residual_limits(tol::Real, residual_scale, center, radius, N::Integer)
    near_tol = sqrt(tol)
    residual_scale === nothing && return tol, near_tol
    scale = max(residual_scale, abs(center) + radius)
    if zero(radius) < radius < near_tol * scale
        # A rounding allowance larger than the search region would let a
        # mixture of exterior eigenvectors pass as an interior eigenpair.
        relative_radius = radius / scale
        roundoff = min(_feast_residual_roundoff(typeof(radius), N), relative_radius / 32)
        local_limit = max(near_tol * relative_radius, roundoff)
        return min(tol, local_limit), min(near_tol, local_limit)
    end
    return tol, near_tol
end

# An outlier can make even roundoff on the spectral scale exceed the distance
# to the boundary. Accept such a pair only if it meets the requested accuracy
# locally or its residual fits between the Ritz value and the boundary.
@inline function _feast_pair_converged(res, λ, limit, tol, scale, magnitude, boundary, N)
    scale === nothing && return res <= limit
    res <= limit || return false
    normalization = max(abs(λ), scale)
    attainable = _feast_residual_roundoff(typeof(res), N)
    if boundary isa Tuple
        lo, hi = boundary
        distance = min(λ - lo, hi - λ)
        # An endpoint may have been rounded after the local quotient check.
        # Allow that precision in the separation test, without changing the
        # measured residual or relaxing the requested convergence limit.
        if iszero(distance)
            return res <= max(attainable, _FEAST_ENDPOINT_ULPS * eps(typeof(res)))
        end
        # A pair close to an endpoint can satisfy a spectral tolerance
        # while still mixing appreciably with the cluster on the other
        # side. Resolve it on the scale of that separation, down to the
        # accuracy attainable in the working precision. Eigenvalues beyond
        # the endpoint are at least `distance` away, so a residual r leaves
        # an error of at most r^2 / distance <= tol * distance in λ.
        near = sqrt(tol) * (hi/2 - lo/2)
        if distance < near
            # A resolved interior value needs a residual smaller than its
            # distance to the endpoint, even if a distant outlier makes
            # that residual look negligible on the spectral scale.
            res >= distance / normalization && return false
            res <= max(attainable, sqrt(tol) * (distance / normalization)) || return false
        end
        # A residual below roundoff also needs to be small against the interval.
        res <= attainable && res * normalization <= near && return true
    end
    normalization <= magnitude && return true
    local_tol = max(tol, 8eps(typeof(res))) * (magnitude / normalization)
    res <= local_tol && return true
    if !(boundary isa Tuple)
        # The same holds next to a contour.
        _, radius = _feast_contour_extent(boundary)
        res <= attainable && res * normalization <= sqrt(tol) * radius && return true
        # The polygon through ellipse samples is inscribed. Its edge distance
        # is a lower bound only for points inside that polygon.
        _feast_inside_polygon(complex(λ), boundary) || return false
        distance = _feast_polygon_distance(λ, boundary)
    end
    return res < distance / normalization
end

# Which of the first M pairs have converged? They are marked in `keep` and counted. The
# `boundary` is that of an interval, a tuple, or a closed polygon.
function _feast_mark_converged!(keep, res, lambda, M, tol, scale, boundary, N)
    limit, _ = _feast_contour_residual_limits(tol, scale, boundary, N)
    magnitude = _feast_residual_scale(boundary)
    for j in 1:M
        keep[j] = _feast_pair_converged(res[j], lambda[j], limit, tol, scale, magnitude, boundary, N)
    end
    return count(view(keep, 1:M))
end

# The same for a general solve. Next to a defective eigenvalue there can be more pairs with
# small residuals than eigenvalues, because their vectors are nearly dependent. So a block
# that they form needs as many directions with small `errors`. Those need not be as small,
# since rounding errors add up along the block.
function _feast_mark_converged!(keep, res, lambda, M, tol, scale, search::_FeastSearch, N,
                                errors=search.errors)
    converged = _feast_mark_converged!(keep, res, lambda, M, tol, scale, search.boundary, N)
    converged > 0 && length(errors) == M || return converged
    _, near_tol = _feast_contour_residual_limits(tol, scale, search.boundary, N)
    errors[converged] <= near_tol * scale && return converged
    keep[1:M] .= false
    return 0
end

_feast_pairs_converged(res, lambda, M, args...) =
    _feast_mark_converged!(Vector{Bool}(undef, M), res, lambda, M, args...) == M

function _feast_interval_converged(res, lambda, M, rank, N, tol, scale, interval,
                                   Zne, Wne, half, X, Y; offset, M0, sweeps, probes, vectors, rows)
    _feast_pairs_converged(res, lambda, M, tol, scale, interval, N) || return false
    rank == N && return true
    # A partial subspace can still be refined. When spectral roundoff would
    # obscure the whole interval, only allow for the part of the matrix that
    # acts on this vector. For Hermitian A the column and row norms agree.
    lo, hi = interval
    T = eltype(res)
    if hi/2 - lo/2 < sqrt(eps(T)) * scale
        total = norm(rows)
        for j in 1:M
            λ = lambda[j]
            distance = min(λ - lo, hi - λ)
            iszero(distance) && continue
            res[j] <= sqrt(tol) * (max(abs(λ), distance) / scale) && continue
            x = view(vectors, :, j)
            support = _feast_weighted_rows(x, rows) / norm(x) / total
            res[j] <= _feast_residual_roundoff(T, N) * support || return false
        end
    end
    M == rank && return true
    bound = _feast_spare_bound(lambda, M, rank, Zne, Wne, half, X, Y; interval, offset, scale,
                               sweeps, probes, room=rank < M0)
    return _feast_interval_response_exceeds(bound, interval..., Zne, Wne, half; offset)
end

# Error that rounding leaves in the filtered image of an exact eigenvector with
# eigenvalue λ: the backward error of the shifted solves, magnified by the slope
# of the filter.
function _feast_filter_roundoff(λ, Zne, Wne, half, scale, N)
    RT = float(real(eltype(Zne)))
    scale === nothing && return zero(RT)
    slope = zero(RT)
    @inbounds for e in eachindex(Zne, Wne)
        slope += abs(Wne[e]) / abs2(Zne[e] - λ)
    end
    return _feast_residual_roundoff(RT, N) * max(RT(scale), RT(abs(λ))) * (half ? 2 : 1) * slope
end

# Response, as a fraction of the interval's, below which a column of the trial
# space holds no enclosed eigenvector. At least one of the random `probes` that
# started the search overlaps it by their share (`_feast_probe_share`) divided by √probes.
# Every sweep amplifies that part over the rest of the column by the inverse of
# this fraction, so after enough sweeps even a modest damping leaves no doubt.
function _feast_weak_limit(::Type{T}, N::Integer, sweeps::Integer, probes::Integer) where T<:Real
    p = clamp(probes, 1, _FEAST_PROBES)
    return (_feast_probe_share(T, p, N) / sqrt(T(p)))^inv(T(max(sweeps, 1)))
end

# Part of an enclosed eigenvector that a settled exterior column can hide: less than
# what an unlucky start leaves of it, compared with an exterior one. That matters for one
# or two probes only.
function _feast_settled_limit(::Type{T}, N::Integer, probes::Integer) where T<:Real
    p = clamp(probes, 1, _FEAST_PROBES)
    return min(T(1e-3), _feast_weak_limit(T, N, 1, p) * sqrt(T(N)) / 2p)
end

# At least one exterior direction must be weak enough for any enclosed
# eigenvector to displace it. Other directions can be strongly amplified,
# but must not hide a growing component. Compare the actual filtered
# columns with the responses their Ritz values predict. `room` says that rank
# compression has dropped a direction, which was then weaker than any of these.
# `sweeps` counts the sweeps since the space was filled with random `probes`.
function _feast_spare_bound(lambda, M, rank, Zne, Wne, half, X, Y;
                            interval, offset=0, sweeps, probes, scale=nothing, room=false)
    RT = real(eltype(X))
    weakest = room ? zero(RT) : RT(Inf)
    bound = zero(weakest)
    roundoff = zero(weakest)
    # A weak column can be discarded. A stronger one must settle first.
    weak_limit = _feast_weak_limit(RT, size(X, 1), sweeps, probes)
    settled_limit = _feast_settled_limit(RT, size(X, 1), probes)
    # Real RCI retains the complex half-contour sum before adding the offset.
    raw = half && eltype(Y) <: Complex
    lo, hi = interval
    ρlo = _feast_filter_value(lo, Zne, Wne, half; offset)
    ρhi = _feast_filter_value(hi, Zne, Wne, half; offset)
    for j in M+1:rank
        ρ = _feast_filter_value(lambda[j], Zne, Wne, half; offset)
        weakest = min(weakest, abs(ρ))
        xnorm = norm(view(X, :, j))
        xnorm > 0 || return RT(Inf)
        gain = defect = zero(RT)
        @inbounds for i in axes(X, 1)
            y = raw ? real(Y[i, j]) + offset * X[i, j] : Y[i, j]
            gain += abs2(y / xnorm)
            defect += abs2((y - ρ * X[i, j]) / xnorm)
        end
        # As in the spurious-pair screen, strongly damped mixtures need
        # never converge to individual eigenvectors. For surviving columns
        # the defect must be small relative to the filter gap, which can be
        # tiny when two eigenvalues straddle an endpoint.
        error = sqrt(defect)
        # A large spectral scale can make the roundoff estimate cover the
        # entire filter gap. Require the measured response to be closer to
        # the exterior value than to the endpoint, up to arithmetic error.
        gap = abs(ρ - (lambda[j] <= lo ? ρlo : ρhi))
        allowance = _feast_filter_roundoff(lambda[j], Zne, Wne, half, scale, size(X, 1))
        if error <= max(32eps(RT) * abs(ρ), min(allowance, gap / 2))
            # A resolved exterior eigenvector may be stronger than the
            # entire interval. Charge its numerical error against the
            # available gap, without requiring this vector to be displaceable.
            roundoff = max(roundoff, error)
        else
            weak = sqrt(gain) / weak_limit
            settled = abs(ρ) + error / settled_limit
            bound = max(bound, min(weak, settled))
        end
    end
    # That charge matters while every direction is about as strong as the
    # interval. One that is much weaker leaves room for any enclosed eigenvector.
    available = min(weakest + roundoff / settled_limit,
                    weakest / _FEAST_SPURIOUS_RESPONSE)
    return max(available, bound)
end

# A general solve is finished when all its pairs, with the vectors in the first M
# columns of X or in a `block`, have converged and no enclosed eigenvector can be missing:
# the subspace spans the whole space or the `search` shows it. One full of enclosed pairs is
# finished too, but reported as too small.
function _feast_general_converged(res, lambda, M, X, rank, M0, tol, scale, search,
                                  block=_FeastRitzBlock{eltype(res)}())
    N = size(X, 1)
    _feast_pairs_converged(res, lambda, M, tol, scale, search, N, block.errors) || return false
    (rank == N || M == M0) && return true
    M >= search.members || return false
    return (M >= search.needed && search.hidden + search.lost < search.share) ||
           _feast_probes_explained(search, view(X, :, 1:M), lambda, res, scale, block)
end

"""
    _feast_screen_spurious!(keep, Y, X, res, M, tol, lambda, Zne, Wne; interval,
                            half=false, active=size(Y, 2), sweeps, probes)

Classify the previous loop's Ritz pairs inside an `interval` using the contour
sweep that has just filtered their vectors: column `j` of `Y` is
`ρ(B⁻¹A) * X[:, j]`, and `lambda[j]` is the pair's Ritz value. `Zne`, `Wne` are
the nodes and weights of that sweep, and `half` says whether it covered only the
upper half contour (see [`_feast_filter_response`](@ref)).

Converged pairs are kept. For a translated narrow contour, the convergence
and near-convergence limits also account for the extent of the region.
An unconverged pair whose filter
response `‖Y[:, j]‖ / ‖X[:, j]‖` is a small fraction of the
filter's own value `|ρ(lambda[j])|` is spurious: its vector is made of
out-of-region eigenvectors mixed so that its Rayleigh quotient falls inside the
region. The fraction is `_FEAST_SPURIOUS_RESPONSE` at first and grows with the
`sweeps`, as for any other weak column (`_feast_weak_limit`): a filter with few
nodes may damp everything outside only moderately, but equally. Measuring
against `|ρ(lambda[j])|` keeps the test independent of how the filter is
normalized. Nothing further filtering can do separates such a mixture when the
out-of-region eigenvalues are damped equally, so left alone it blocks
convergence until the loop budget runs out, and is reported as an eigenvalue.

The `active` columns of `X` after the first `M` are the
exterior Ritz pairs. One of them may be an enclosed eigenvector whose Ritz value
has yet to move in, so they have to meet the same evidence as at a normal exit
([`_feast_spare_bound`](@ref)) after `sweeps` contour sweeps.

Returns the number of genuine pairs when every unconverged pair is spurious,
so that the caller can finish with the converged ones (`keep` marks them), and
`nothing` while some genuine pair is still converging. Kernels that integrate
over half the contour must pass the real part of their accumulator, which is
the filtered vector. General solvers follow their probes instead
([`_feast_follow_probes!`](@ref)).
"""
function _feast_screen_spurious!(keep::AbstractVector{Bool}, Y::AbstractMatrix,
                                 X::AbstractMatrix, res::AbstractVector, M::Int,
                                 tol::Real, lambda::AbstractVector,
                                 Zne::AbstractVector, Wne::AbstractVector;
                                 interval::Tuple{Real,Real}, half::Bool = false,
                                 residual_scale = nothing, offset::Real = 0,
                                 active::Int = size(Y, 2), sweeps::Integer, probes::Integer)
    M > 0 || return nothing
    lo, hi = interval
    nconverged = 0
    max_gain = zero(float(real(eltype(Zne))))
    N = size(X, 1)
    limit, near_tol = _feast_contour_residual_limits(tol, residual_scale, interval, N)
    magnitude = _feast_residual_scale(interval)
    limit_weak = _feast_weak_limit(typeof(max_gain), N, sweeps, probes)
    weak = max(oftype(max_gain, _FEAST_SPURIOUS_RESPONSE), limit_weak)
    @inbounds for j in 1:M
        keep[j] = _feast_pair_converged(res[j], lambda[j], limit, tol, residual_scale, magnitude,
                                        interval, N)
        if keep[j]
            nconverged += 1
            continue
        end
        # Protect pairs with small residuals on the interval's scale,
        # allowing for roundoff on the scale of the eigenproblem.
        res[j] <= near_tol && return nothing
        # A spurious pair mixes eigenvectors from outside the interval, so its
        # residual ‖A x - λ B x‖ / ‖B x‖ is at least the distance from λ to the
        # nearest of them, hence to the nearer endpoint. A smaller residual means
        # an eigenvalue nearby inside the interval. `residual_scale` is the
        # σ that `res` was divided by (with max(|λ|, σ)).
        if residual_scale !== nothing
            absres = res[j] * max(abs(lambda[j]), residual_scale)
            absres < min(lambda[j] - lo, hi - lambda[j]) && return nothing
        end
        ρ = _feast_filter_response(lambda[j], Zne, Wne, half; offset=offset)
        xnorm = norm(view(X, :, j))
        ynorm = norm(view(Y, :, j))
        xnorm > zero(xnorm) && ynorm < weak * ρ * xnorm || return nothing
        max_gain = max(max_gain, ynorm / xnorm)
    end
    nconverged == M && return nothing
    nconverged == 0 && hi/2 - lo/2 <= 8eps(abs(lo/2 + hi/2)) && return nothing
    # The weak pairs leave room for any enclosed eigenvector.
    bound = max(max_gain / limit_weak,
                _feast_spare_bound(lambda, M, active, Zne, Wne, half, X, Y; interval, offset, sweeps,
                                   probes, scale=residual_scale, room=true))
    return _feast_interval_response_exceeds(bound, interval..., Zne, Wne, half; offset) ?
           nconverged : nothing
end

"""
    _feast_region_looks_empty(ritz, center, radius, Zne, Wne, half, prev_dist;
                              filtered_ratio, trial, filtered, sweeps, probes)

Decide what a Rayleigh-Ritz step that put no Ritz value inside an interval
means. `ritz` holds all of its Ritz values, `center` and `radius` describe the
interval, and `prev_dist` is the distance returned by the previous call if the
loop before this one also found nothing (negative otherwise).

A complete trial basis covers every eigenvalue. A partial
basis must show a weaker response in every trial column (at most `filtered_ratio`) than
the filter has anywhere in the interval, so weak that an enclosed eigenvector would have
emerged within the `sweeps` made since the start with random `probes`
(`_feast_weak_limit`). Failing that, the nearest exterior Ritz value must have settled.
Then compare the filter images in `filtered` with
the predicted responses of the columns of `trial`. This allows a slowly
growing enclosed direction to emerge even when the Ritz values barely move.

Returns `(empty, dist)`. Pass `dist` into the next sweep if refinement continues.
"""
function _feast_region_looks_empty(ritz::AbstractVector, center::Real, radius::Real,
                                   Zne::AbstractVector, Wne::AbstractVector,
                                   half::Bool, prev_dist::Real;
                                   filtered_ratio, trial, filtered, offset::Real = 0,
                                   complete_subspace::Bool = false, scale = nothing,
                                   sweeps::Integer, probes::Integer, room::Bool = false)
    RT = typeof(float(radius))
    isempty(ritz) && return true, -one(RT)
    dist = RT(Inf)
    for v in ritz
        d = RT(abs(v - center))
        d < dist && (dist = d)
    end
    isfinite(dist) || return true, -one(RT)
    # An exterior Ritz value within rounding distance of the interval is
    # inconclusive even when repeated projection rounds to the same value.
    rounding = 8eps(RT(abs(center)))
    radius <= rounding && dist <= radius + rounding && return false, dist
    complete_subspace && return true, dist
    # Even a well-filtered first subspace can have only exterior Ritz
    # values when an enclosed eigenvector has very small B-norm.
    exceeds(bound) = _feast_interval_response_exceeds(bound, center - radius, center + radius,
                                                      Zne, Wne, half; offset)
    exceeds(filtered_ratio / _feast_weak_limit(RT, size(trial, 1), sweeps, probes)) &&
        return true, dist
    prev_dist >= zero(prev_dist) && abs(dist - prev_dist) <= sqrt(eps(RT)) * radius ||
        return false, dist
    # A clustered exterior spectrum can barely move the nearest
    # Ritz value while an interior component is still growing.
    # Require the same evidence as for a nonempty interval.
    interval = (center - radius, center + radius)
    gain = max(filtered_ratio, _feast_spare_bound(ritz, 0, length(ritz), Zne, Wne, half,
                                                  trial, filtered; interval, offset, sweeps,
                                                  probes, scale, room))
    return exceeds(gain), dist
end

# The filter's values along the closed polygon `boundary` (see `_feast_region_boundary`),
# at 1024 points at least. On a long edge the lowest ones are next to the corners, so the
# points crowd there. Some more of them close in on the lowest one.
function _feast_edge_values(boundary::AbstractVector{Complex{T}}, Zne::AbstractVector, Wne::AbstractVector) where T<:Real
    n = length(boundary)
    n == 0 && return eltype(Zne)[]
    m = cld(1024, n)
    function value(s)
        s = mod(s, n)
        i = min(floor(Int, s), n - 1)
        from, to = boundary[i + 1], boundary[mod1(i + 2, n)]
        return _feast_filter_value(from + T((1 - cospi(s - i)) / 2) * (to - from), Zne, Wne, false; offset=0)
    end
    values = eltype(Zne)[value(k / m) for k in 0:(n * m - 1)]
    lowest = (argmin(_feast_modulus.(values)) - 1) / m
    for step in (1 / 8m, 1 / 64m, 1 / 512m)
        nearby = [lowest + k * step for k in -7:7]
        found = value.(nearby)
        append!(values, found)
        lowest = nearby[argmin(_feast_modulus.(found))]
    end
    return values
end

# Next to a node the filter's modulus is large. Count one on the boundary as 1.
_feast_modulus(v::Complex) = isfinite(v) ? abs(v) : one(real(v))

# A lower bound for the filter's modulus inside the region, which every
# in-region eigenvector is amplified by at least. The filter is analytic inside
# the contour and has no zeros there, so its smallest modulus is on the
# boundary: that of its values there, with a 2% margin for what falls between
# samples. About half the central value for the built-in circles and ellipses,
# lower at the corners of a polygon.
_feast_filter_floor(edge::AbstractVector{Complex{T}}) where T<:Real =
    T(0.98) * minimum(_feast_modulus, edge; init=T(Inf))
_feast_filter_floor(boundary::AbstractVector, Zne::AbstractVector, Wne::AbstractVector) =
    _feast_filter_floor(_feast_edge_values(boundary, Zne, Wne))

# Center and radius of a closed contour, for kernels whose region is described
# by its nodes rather than by an interval.
function _feast_contour_extent(Zne::AbstractVector{Complex{T}}) where T<:Real
    isempty(Zne) && return zero(Complex{T}), zero(T)
    center = sum(Zne) / length(Zne)
    return center, maximum(z -> abs(z - center), Zne)
end

# Return (accept, add_probes, checked) for the RCI and sparse kernels.
# A caller's seed can have zero overlap with an enclosed direction. Retain
# its converged pairs and fill the unused columns with independent probes.
# On their first sweep, even a large filter gain on a missing eigenvector
# can look small because a random probe's overlap scales as 1/sqrt(N).
# Measure surviving spare directions again on the resulting Ritz vectors.
function _feast_seed_check(checked, seed_M, converged, M, rank, M0, N)
    (checked || rank == N) && return converged, false, true
    seed_M > 0 && return converged && M == rank, false, true
    M == M0 && return converged, false, false
    return false, converged, false
end

function _feast_seed_check!(state, converged, M, M0, N)
    accept, refill, state.checked_subspace = _feast_seed_check(
        state.checked_subspace, state.seed_M, converged, M, state.rank, M0, N)
    return accept, refill
end

# Retain the latest Ritz pairs, including unresolved candidates. If the check
# lost directions that already converged, return the saved pairs and report
# incomplete verification.
function _feast_seed_check_result!(lambda::AbstractVector, q::AbstractMatrix,
                                   res::AbstractVector, M::Int, converged::Bool, state)
    M >= state.seed_M && return M, converged
    return _feast_restore_seed_pairs!(lambda, q, res, state), false
end

function _feast_restore_seed_pairs!(lambda::AbstractVector, q::AbstractMatrix,
                                    res::AbstractVector, state)
    Ms = state.seed_M
    copyto!(view(lambda, 1:Ms), state.seed_lambda)
    copyto!(view(q, :, 1:Ms), state.seed_q)
    copyto!(view(res, 1:Ms), state.seed_res)
    return Ms
end

# Keep the converged pairs a seed check is about to verify (see above).
function _feast_save_seed_pairs!(state, lambda::AbstractVector, q::AbstractMatrix,
                                 res::AbstractVector, M::Int)
    state.seed_M = M
    state.seed_lambda = lambda[1:M]
    state.seed_q = q[:, 1:M]
    state.seed_res = res[1:M]
    return state
end

# Points along the boundary of a full-contour search region: a custom contour's
# vertices (or nodes), else 256 points of the built-in ellipse. The polygon
# through the few quadrature nodes is a poor stand-in: inscribed in the
# ellipse, it cuts off up to 1 - cos(π/ne) of the radius.
function _feast_region_boundary(::Type{T}, center::Number, radius::Real,
                                fpm::Vector{Int}) where T<:Real
    contour = feast_get_custom_contour(T, fpm)
    contour !== nothing && return contour.vertices === nothing ? contour.Zne : contour.vertices
    aspect = (fpm[18] > 0 ? fpm[18] : 100) * T(0.01)
    rot = cis(T(fpm[19] == FEAST_UNINITIALIZED ? 0 : fpm[19]) * T(π) / 180)
    m = 256
    return [Complex{T}(center) + T(radius) * rot * complex(cos(θ), aspect * sin(θ))
            for θ in (T(2π) .* (0:(m - 1)) ./ m)]
end

# Distance from z to the closed polygon through `nodes`.
function _feast_polygon_distance(z::Number, nodes::AbstractVector)
    n = length(nodes)
    n == 0 && return oftype(abs(float(z)), Inf)
    n == 1 && return abs(z - nodes[1])
    best = oftype(abs(float(z)), Inf)
    @inbounds for i in 1:n
        a = nodes[i]
        b = nodes[i == n ? 1 : i + 1]
        edge = b - a
        len2 = abs2(edge)
        t = len2 > 0 ? clamp(real(conj(edge) * (z - a)) / len2, 0, 1) : zero(real(edge))
        best = min(best, abs(z - (a + t * edge)))
    end
    return best
end

# Move the pairs marked in `keep[1:M]` to the front of `lambda`, the columns of
# `vectors`, and `res`, preserving their order. Returns how many were kept.
function _feast_compact_pairs!(lambda::AbstractVector, vectors::AbstractMatrix,
                               res::AbstractVector, keep::AbstractVector{Bool}, M::Int)
    kept = 0
    @inbounds for j in 1:M
        keep[j] || continue
        kept += 1
        if kept != j
            lambda[kept] = lambda[j]
            res[kept] = res[j]
            copyto!(view(vectors, :, kept), view(vectors, :, j))
        end
    end
    return kept
end

# Defective eigenvalues. The in-region Ritz vectors of an eigenvalue with a
# Jordan block of size k converge to eigenvectors of the rounding-perturbed
# pencil, which lie within about eps^(1/k) of each other, so the block becomes
# numerically dependent although the invariant subspace it spans is well
# conditioned. Swept as they are, the Ritz vectors are compressed to fewer
# columns at the next rank compression (`rank_tol = sqrt(eps)`): the general
# solvers then reported one eigenvalue where the region held k, and the
# complex-symmetric ones -- whose one-dimensional Rayleigh quotient xᵀAx / xᵀx
# is 0/0 at such an eigenvector -- stopped converging. When the in-region Ritz
# vectors are this close to dependent, the next sweep filters an orthonormal
# basis of their span instead (`_FeastRitzBlock`); the Ritz vectors are kept for the
# result.
_feast_ritz_dependence_tol(::Type{T}) where T<:Real = eps(T)^(one(T) / 4)

# Whether vectors of unit norm with Gram matrix G (M×M, overwritten) are within
# `_feast_ritz_dependence_tol` of dependent. The Cholesky factor's diagonal is
# the |R_jj| of their QR factorization; through the Gram matrix it is accurate
# to about sqrt(eps), well below the threshold.
function _feast_gram_dependent!(G::AbstractMatrix{CT}) where CT<:Complex
    M = size(G, 1)
    _, info = LinearAlgebra.LAPACK.potrf!('U', G)
    info > 0 && return true
    tol = _feast_ritz_dependence_tol(real(CT))
    @inbounds for j in 1:M
        real(G[j, j]) < tol && return true
    end
    return false
end

# Orthonormal basis W, in the reduced space, of the Ritz vectors `inside` the region if
# they are nearly dependent, and nothing otherwise. The reduced pencil (A, B) has the
# eigenvalues λ with the eigenvectors V. Such vectors determine their span only to
# about eps times their conditioning; a Schur form gives it to working precision.
# Returned with it is the upper triangular S for which A*W = B*W*S.
function _feast_dependent_ritz_basis(A, B, λ, V, inside)
    members = findall(inside, λ)
    M = length(members)
    M < 2 && return nothing
    X = V[:, members]
    foreach(normalize!, eachcol(X))
    G = X' * X
    all(isfinite, G) && _feast_gram_dependent!(G) || return nothing
    try
        F = schur(A, B)
        chosen = map((α, β) -> !iszero(β) && inside(α / β), F.α, F.β)
        if count(chosen) == M
            ordschur!(F, chosen)
            return F.Z[:, 1:M], triu(UpperTriangular(F.T[1:M, 1:M]) \ F.S[1:M, 1:M])
        end
    catch err
        _feast_is_interrupt(err) && rethrow()
        @debug "No Schur basis of the nearly dependent Ritz vectors" exception=err
    end
    W = Matrix(qr(X).Q)
    F = schur((B * W) \ (A * W))
    return W * F.Z, F.T
end

"""
    _feast_judge_block(search, Z, S, AZ, BZ) -> _FeastRitzBlock

Find out how much of an enclosed eigenvector that is missing the vectors of an
orthonormal basis `Z` can have. It spans the pairs inside, whose Ritz values are the
diagonal of the upper triangular `S`.

The left eigenvector `w` of such an eigenvector, with the eigenvalue `λ`, satisfies
`wᴴB⁻¹(AZ - BZ*S) = wᴴZ(λ - S)`. The residual in parentheses therefore bounds `wᴴZ`
unless `λ` is a Ritz value. As for a single pair (`_feast_inside_part`), no enclosed eigenvalue
is taken to be closer to one than radius / 4. The residuals of the pairs themselves say
much less if their vectors are nearly dependent: these can all be accurate although the
small differences between them are not.

`Z` is rotated so that vectors with little of `w` are separated from the others.
"""
function _feast_judge_block(search::_FeastSearch{T}, Z, S, AZ, BZ) where T<:Real
    residual = qr!(AZ - BZ * S).R
    smallest = minimum(svdvals(BZ))
    errors = reverse(svdvals(residual)) ./ smallest
    # The bound is largest where λ is closest to a Ritz value. A few of them stand for all.
    distance = search.radius / 4
    ritz = diag(S)
    centers = Complex{T}[]
    responses = Matrix{Complex{T}}[]
    for θ in ritz
        length(centers) < 8 && all(c -> abs(θ - c) > distance / 2, centers) || continue
        push!(centers, θ)
        for m in 1:8
            λ = θ + distance * cispi(T(m) / 4)
            all(ϑ -> abs(λ - ϑ) > distance / 4, ritz) || continue
            push!(responses, residual / UpperTriangular(λ * I - S))
        end
    end
    unknown = _FeastRitzBlock{T}(Z, S, errors, ones(T, size(Z, 2)))
    isempty(responses) && return unknown
    V = eigen(Hermitian(sum(K -> K' * K, responses))).vectors
    parts = [maximum(K -> norm(K * v), responses) for v in eachcol(V)] ./ smallest
    all(isfinite, parts) || return unknown
    return _FeastRitzBlock{T}(Z * V, S, errors, min.(parts, one(T)))
end

# The block of the Ritz vectors inside for a projection onto the orthonormal basis Q
# with the products AQ and BQ, which gave the reduced pencil (Ared, Bred).
function _feast_ritz_block(search::_FeastSearch{T}, Q, AQ, BQ, Ared, Bred, λ, V, inside) where T<:Real
    basis = _feast_dependent_ritz_basis(Ared, Bred, λ, V, inside)
    basis === nothing && return _FeastRitzBlock{T}()
    W, S = basis
    return _feast_judge_block(search, Q * W, S, AQ * W, BQ * W)
end

# Sweep the `block` instead of the M Ritz vectors inside, the first of the `active` columns
# of Q_basis, which are kept in Xr. Returns whether there is such a block.
function _feast_sweep_block!(search::_FeastSearch, Q_basis, Xr, block, M, active)
    M > 0 && size(block.Z, 2) == M || return false
    copyto!(view(Xr, :, 1:active), view(Q_basis, :, 1:active))
    copyto!(view(Q_basis, :, 1:M), block.Z)
    search.parts, search.errors = block.parts, block.errors
    search.mix = block.Z' * view(Xr, :, 1:M)
    return true
end

# Without a search region to measure against, fall back to the largest Ritz
# value so that the residual stays unit-free.
function _feast_default_residual_scale(lambda::AbstractVector, M::Int)
    T = real(eltype(lambda))
    M > 0 || return one(T)
    scale = maximum(abs, view(lambda, 1:M))
    return scale > zero(scale) ? T(scale) : one(T)
end

# Compute residual norms. `scale` is the residual floor σ (see
# `_feast_scaled_residual`); solvers pass their spectral scale, and without it
# the largest |λ| among the pairs is used so the result stays unit-free.
function feast_residual!(A::AbstractMatrix{T}, B::AbstractMatrix{T},
                        lambda::Vector{T}, q::Matrix{T}, res::Vector{T},
                        M::Int; scale = nothing) where T<:Real
    N = size(A, 1)
    Aq = Vector{T}(undef, N)
    Bq = Vector{T}(undef, N)
    residual = Vector{T}(undef, N)
    return feast_residual!(A, B, lambda, q, res, M, Aq, Bq, residual; scale=scale)
end

function feast_residual!(A::AbstractMatrix{T}, B::Union{AbstractMatrix{T},Nothing},
                        lambda::Vector{T}, q::Matrix{T}, res::Vector{T},
                        M::Int, Aq::AbstractVector{T}, Bq::AbstractVector{T},
                        residual::AbstractVector{T}; scale = nothing,
                        interval = nothing) where T<:Real
    N = size(A, 1)
    @boundscheck begin
        size(A, 2) == N || throw(DimensionMismatch("A must be square"))
        B === nothing || size(B) == size(A) || throw(DimensionMismatch("A and B must have the same size"))
        size(q, 1) == N || throw(DimensionMismatch("q row count must match A"))
        length(lambda) >= M || throw(BoundsError(lambda, M))
        length(res) >= M || throw(BoundsError(res, M))
        length(Aq) >= N || throw(BoundsError(Aq, N))
        length(Bq) >= N || throw(BoundsError(Bq, N))
        length(residual) >= N || throw(BoundsError(residual, N))
    end

    α = scale === nothing ? _feast_default_residual_scale(lambda, M) : scale
    for j in 1:M
        # Relative residual, independent of the scaling of the pencil and q.
        qj = view(q, :, j)
        mul!(Aq, A, qj)
        B === nothing ? copyto!(Bq, qj) : mul!(Bq, B, qj)
        λ = _feast_interval_quotient(lambda[j], qj, Aq, Bq, interval, scale)
        interval !== nothing && (lambda[j] = λ)
        @inbounds @simd for i in 1:N
            residual[i] = Aq[i] - λ * Bq[i]
        end
        res[j] = _feast_scaled_residual(residual, Bq, λ, α)
    end

    return nothing
end

# Extract name from Feast code (similar to feast_name subroutine)
function feast_name(code::Int)
    digits = Vector{Int}(undef, 6)
    rem = code
    
    for i in 1:6
        digits[6-i+1] = rem % 10
        rem = rem ÷ 10
    end
    
    name = ""
    
    # Parallel/serial
    if digits[1] == 2
        name *= "p"
    end
    
    # Precision
    if digits[2] == 1
        name *= "s"
    elseif digits[2] == 2
        name *= "d"
    elseif digits[2] == 3
        name *= "c"
    elseif digits[2] == 4
        name *= "z"
    end
    
    # Direct/iterative
    if digits[3] == 2
        name *= "i"
    end
    
    name *= "feast_"
    
    # Matrix type
    if digits[4] == 1
        name *= "s"
    elseif digits[4] == 2
        name *= "h"
    elseif digits[4] == 3
        name *= "g"
    end
    
    # Interface type
    if digits[5] == 1
        name *= "rci"
    elseif digits[5] == 2
        name *= "y"
    elseif digits[5] == 3
        name *= "b"
    elseif digits[5] == 4
        name *= "csr"
    elseif digits[5] == 5
        name *= "e"
    end
    
    # Variant
    if digits[6] == 1
        name *= "x"
    elseif digits[6] == 2
        name *= "ev"
    elseif digits[6] == 3
        name *= "evx"
    elseif digits[6] == 4
        name *= "gv"
    elseif digits[6] == 5
        name *= "gvx"
    elseif digits[6] == 6
        name *= "pev"   # Polynomial eigenvalue (matches Fortran output)
    elseif digits[6] == 7
        name *= "pevx"  # Polynomial eigenvalue with custom contour
    end
    
    return name
end
