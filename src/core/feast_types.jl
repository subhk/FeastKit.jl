# Feast type definitions and structures
# Translated from Feast Fortran library

# Feast parameter structure
# Wraps a Vector{Int} and forwards indexing so it can be used wherever fpm::Vector{Int} is expected.
struct FeastParameters
    fpm::Vector{Int}

    # Start from the "not set" sentinel so every entry takes its default. A
    # zero-filled array is read literally where zero is a legal value: fpm[3] = 0
    # is a convergence tolerance of 10^0.
    function FeastParameters()
        new(fill(-111, 64))
    end

    function FeastParameters(fpm::Vector{Int})
        length(fpm) >= 64 || error("fpm array must have at least 64 elements")
        new(fpm)
    end
end

# Allow FeastParameters to be used transparently as a Vector{Int}
Base.getindex(p::FeastParameters, i) = p.fpm[i]
Base.setindex!(p::FeastParameters, v, i) = (p.fpm[i] = v)
Base.length(p::FeastParameters) = length(p.fpm)
Base.size(p::FeastParameters) = size(p.fpm)
Base.convert(::Type{Vector{Int}}, p::FeastParameters) = p.fpm

# Reusable FEAST workspace for real symmetric problems. The RCI kernels mutate
# these fields in place so storage-specific solvers can avoid inner-loop
# allocations.
mutable struct FeastWorkspaceReal{T<:Real}
    N::Int
    M0::Int
    work::Matrix{T}
    workc::Matrix{Complex{T}}
    Aq::Matrix{T}
    Sq::Matrix{T}
    lambda::Vector{T}
    q::Matrix{T}
    res::Vector{T}
    
    function FeastWorkspaceReal{T}(N::Int, M0::Int) where T<:Real
        work = zeros(T, N, M0)
        workc = zeros(Complex{T}, N, M0)
        Aq = zeros(T, M0, M0)
        Sq = zeros(T, M0, M0)
        lambda = zeros(T, M0)
        q = zeros(T, N, M0)
        res = zeros(T, M0)
        new(N, M0, work, workc, Aq, Sq, lambda, q, res)
    end
end

# Reusable FEAST workspace for complex Hermitian problems. Real work buffers are
# retained for compatibility with FEAST's RCI signatures; complex buffers hold
# contour solves and reduced moment matrices.
mutable struct FeastWorkspaceComplex{T<:Real}
    N::Int
    M0::Int
    work::Matrix{T}
    workc::Matrix{Complex{T}}
    zAq::Matrix{Complex{T}}
    zSq::Matrix{Complex{T}}
    lambda::Vector{T}
    q::Matrix{Complex{T}}
    res::Vector{T}
    
    function FeastWorkspaceComplex{T}(N::Int, M0::Int) where T<:Real
        work = zeros(T, N, M0)
        workc = zeros(Complex{T}, N, M0)
        zAq = zeros(Complex{T}, M0, M0)
        zSq = zeros(Complex{T}, M0, M0)
        lambda = zeros(T, M0)
        q = zeros(Complex{T}, N, M0)
        res = zeros(T, M0)
        new(N, M0, work, workc, zAq, zSq, lambda, q, res)
    end
end

"""
    FeastResult

Result container for Hermitian or symmetric FEAST solves, where eigenvalues are
real and eigenvectors may be real or complex depending on the input storage.
Linear eigenproblem residuals are `norm(A*q - λ*B*q) / norm(B*q) / max(abs(λ), 1)`.
`values` and `vectors` alias `lambda` and `q`. `converged` is true for `info == 0`;
`message` describes the status and suggests a remedy on failure.
"""
struct FeastResult{T<:Real, VT}
    lambda::Vector{T}
    q::Matrix{VT}
    M::Int
    res::Vector{T}
    info::Int
    epsout::T
    loop::Int
end

"""
    FeastGeneralResult

Result container for non-Hermitian FEAST solves over a complex search contour.
Also exposes `values`, `vectors`, `converged`, and `message`, as in `FeastResult`.
"""
struct FeastGeneralResult{T<:Real}
    lambda::Vector{Complex{T}}
    q::Matrix{Complex{T}}
    M::Int
    res::Vector{T}
    info::Int
    epsout::T
    loop::Int
end

# RCI state structures - explicit state objects for thread safety and correctness
# These replace the global Dict{UInt64, Dict{Symbol, Any}} approach that was
# keyed by objectid (not GC-stable, not thread-safe, memory leak on exceptions).

# RCI sub-phases. The FEAST protocol issues MULT_A and MULT_B twice per
# refinement loop -- once to build the reduced Rayleigh-Ritz pencil and once to
# evaluate residuals -- so the kernels record which of the two is outstanding.
# One further MULT_A/MULT_B pair before the first contour sweep measures the
# spectral scale of the pencil on random probes (see `_feast_spectral_scale`).
const FEAST_PHASE_IDLE = 0
const FEAST_PHASE_PROJECT_A = 1
const FEAST_PHASE_PROJECT_B = 2
const FEAST_PHASE_RESIDUAL_A = 3
const FEAST_PHASE_RESIDUAL_B = 4
const FEAST_PHASE_SCALE_A = 5
const FEAST_PHASE_SCALE_B = 6

"""
    FeastSRCIState{T<:Real}

Explicit state object for the `feast_srci!` RCI kernel (real symmetric/Hermitian problems).
Create with `FeastSRCIState{T}()` and pass to `feast_srci!` via the `state` keyword argument.
The same object must be reused for every call in one RCI loop; the kernel stores
the contour, the trial subspace, and the outstanding sub-phase in it.
"""
mutable struct FeastSRCIState{T<:Real}
    initialized::Bool
    Zne::Vector{Complex{T}}
    Wne::Vector{Complex{T}}
    ne::Int
    e::Int
    Q0::Matrix{T}                 # Current trial subspace (N x M0)
    Q_proj::Matrix{Complex{T}}    # Accumulated filtered subspace over the contour
    Qb::Matrix{T}                 # Orthonormal basis after pivoted-QR compression
    AQ::Matrix{T}                 # Holds A*q while B*q is being requested
    phase::Int                    # Which MULT_A / MULT_B request is outstanding
    rank::Int                     # Numerical rank of the filtered subspace
    active::Int                   # Columns of Q0 currently in use
    M::Int
    checked_subspace::Bool        # User seed has had an independent completion sweep
    perm::Vector{Int}
    q_tmp::Matrix{T}
    lambda_tmp::Vector{T}
    residual::Vector{T}
    res_scale::T                  # Search-region magnitude that residuals are relative to
    keep::Vector{Bool}            # Genuine (non-spurious) marks for the in-region pairs
    empty_dist::T                 # Nearest Ritz distance at the last M == 0 loop; < 0 if none
    # Converged pairs of a caller's seed, kept while the completeness check runs
    seed_M::Int
    seed_lambda::Vector{T}
    seed_q::Matrix{T}
    seed_res::Vector{T}
    offset::T                     # constant term of the filter (Zolotarev), see _feast_filter_offset

    function FeastSRCIState{T}() where T<:Real
        new{T}(false, Complex{T}[], Complex{T}[], 0, 1,
               Matrix{T}(undef, 0, 0), Matrix{Complex{T}}(undef, 0, 0),
               Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0),
               FEAST_PHASE_IDLE, 0, 0, 0, false,
               Int[], Matrix{T}(undef, 0, 0), T[], T[], one(T), Bool[], -one(T),
               0, T[], Matrix{T}(undef, 0, 0), T[], zero(T))
    end
end

"""
    FeastHRCIState{T<:Real}

Explicit state object for the `feast_hrci!` RCI kernel (complex Hermitian problems).
"""
mutable struct FeastHRCIState{T<:Real}
    initialized::Bool
    Zne::Vector{Complex{T}}
    Wne::Vector{Complex{T}}
    ne::Int
    e::Int
    Q0::Matrix{Complex{T}}
    Q_proj::Matrix{Complex{T}}
    Qb::Matrix{Complex{T}}
    AQ::Matrix{Complex{T}}
    phase::Int
    rank::Int
    active::Int
    M::Int
    eps::T
    maxloop::Int
    perm::Vector{Int}
    q_tmp::Matrix{Complex{T}}
    lambda_tmp::Vector{T}
    residual::Vector{Complex{T}}
    checked_subspace::Bool
    res_scale::T
    keep::Vector{Bool}
    empty_dist::T
    seed_M::Int
    seed_lambda::Vector{T}
    seed_q::Matrix{Complex{T}}
    seed_res::Vector{T}
    offset::T

    function FeastHRCIState{T}() where T<:Real
        new{T}(false, Complex{T}[], Complex{T}[], 0, 1,
               Matrix{Complex{T}}(undef, 0, 0), Matrix{Complex{T}}(undef, 0, 0),
               Matrix{Complex{T}}(undef, 0, 0), Matrix{Complex{T}}(undef, 0, 0),
               FEAST_PHASE_IDLE, 0, 0, 0, zero(T), 0, Int[],
               Matrix{Complex{T}}(undef, 0, 0), T[], Complex{T}[], false,
               one(T), Bool[], -one(T), 0, T[], Matrix{Complex{T}}(undef, 0, 0), T[], zero(T))
    end
end

"""
    FeastGRCIState{T<:Real}

Explicit state object for the `feast_grci!` RCI kernel (general non-Hermitian problems).
"""
mutable struct FeastGRCIState{T<:Real}
    initialized::Bool
    Q0::Matrix{Complex{T}}
    phase::Int                  # Distinguishes the projection and residual MULT_A/MULT_B calls
    Zne::Vector{Complex{T}}     # Cached contour nodes
    Wne::Vector{Complex{T}}     # Cached contour weights
    perm::Vector{Int}
    workc_tmp::Matrix{Complex{T}}
    Qb::Matrix{Complex{T}}      # Orthonormal basis after pivoted-QR compression
    AQ::Matrix{Complex{T}}      # Holds A*q while B*q is being requested
    rank::Int                   # Numerical rank of the filtered subspace
    active::Int                 # Columns of Q0 currently in use
    residual::Vector{Complex{T}}
    checked_subspace::Bool
    res_scale::T
    keep::Vector{Bool}
    empty_dist::T
    seed_M::Int
    seed_lambda::Vector{Complex{T}}
    seed_q::Matrix{Complex{T}}
    seed_res::Vector{T}
    saturated::Bool             # every direction of the last empty subspace kept by the filter
    filtered_ratio::T           # ‖filtered block‖ / ‖trial block‖ of the last sweep
    # A nearly dependent block of in-region Ritz vectors (a defective eigenvalue)
    # is swept through an orthonormal basis Z of its span: the leading `orth_in`
    # columns of Q0 then hold Z, `Xr` holds the Ritz vectors and `Rin` the
    # triangular factor with X = Z * Rin on that block. `orth_pending` is the
    # size of such a block found by the last projection, not yet applied.
    Xr::Matrix{Complex{T}}
    Rin::Matrix{Complex{T}}
    orth_in::Int
    orth_pending::Int

    function FeastGRCIState{T}() where T<:Real
        new{T}(false, Matrix{Complex{T}}(undef, 0, 0), FEAST_PHASE_IDLE,
               Complex{T}[], Complex{T}[], Int[],
               Matrix{Complex{T}}(undef, 0, 0), Matrix{Complex{T}}(undef, 0, 0),
               Matrix{Complex{T}}(undef, 0, 0), 0, 0,
               Complex{T}[], false, one(T), Bool[], -one(T),
               0, Complex{T}[], Matrix{Complex{T}}(undef, 0, 0), T[], false, zero(T),
               Matrix{Complex{T}}(undef, 0, 0), Matrix{Complex{T}}(undef, 0, 0), 0, 0)
    end
end

"""
    FeastPolyRCIState{T<:Real}

Explicit state object for the polynomial RCI kernel `_feast_poly_grci!`.
"""
mutable struct FeastPolyRCIState{T<:Real}
    initialized::Bool
    # Beyn's two contour moments of the resolvent applied to the trial block,
    # S0 = sum w_e P(z_e)^-1 Q and S1 = sum w_e z_e P(z_e)^-1 Q, kept at full
    # N x M0 size. The earlier kernel only accumulated their M0 x M0
    # projections Q^H S0 and Q^H S1, which leaves no room to detect that S0 is
    # rank deficient -- the ordinary case whenever M0 exceeds the number of
    # eigenvalues inside the contour.
    S0::Matrix{Complex{T}}
    S1::Matrix{Complex{T}}
    basis::Matrix{Complex{T}}   # leading left singular vectors of S0
    rank::Int
    residual::Vector{Complex{T}}
    # Coefficient sizes ‖A_i r‖ for a random unit probe r, measured before the
    # first sweep from P(z) r at d+1 points of a circle (see
    # `_feast_poly_coefficient_norms`). Residuals are Tisseur's backward error
    # ‖P(λ)x‖ / (Σ|λ|^i ‖A_i‖ ‖x‖), which does not depend on units.
    coeff_norms::Vector{T}
    probe::Vector{Complex{T}}
    probe_values::Matrix{Complex{T}}
    probe_next::Int             # next evaluation point to request; 0 once measured
    probe_count::Int            # evaluation points in the outstanding request
    probe_scale::T              # radius of the evaluation circle
    # Refinement (every sweep after the first) corrects the current Ritz pairs
    # through their residuals; see `_feast_poly_grci!`.
    refine::Bool                # the sweep in progress is a refinement sweep
    ritz::Vector{Complex{T}}    # Ritz values of the columns being corrected
    ncols::Int                  # Ritz pairs carried by the sweep / residual request
    inside::Int                 # how many of them lie inside the contour
    unresolved::Bool            # higher moments contain directions missing from S0
    # The first sweep's moments Σ_e w_e μ_e^i P(z_e)⁻¹ X for i = 0:d-1, projected on
    # the probe, and the sums of their terms' sizes: they all cancel only when
    # the contour encloses no eigenvalue.
    moments::Matrix{Complex{T}}
    moment_mass::Vector{T}
    projected::Vector{Complex{T}}   # scratch: one contour point's solves projected on the probe

    function FeastPolyRCIState{T}() where T<:Real
        empty = Matrix{Complex{T}}(undef, 0, 0)
        new{T}(false, copy(empty), copy(empty), copy(empty), 0, Complex{T}[],
               T[], Complex{T}[], copy(empty), 0, 0, one(T),
               false, Complex{T}[], 0, 0, false, copy(empty), T[], Complex{T}[])
    end
end

"""
    FeastContour(nodes, weights)

Integration contour data passed to custom-contour variants. Nodes and weights
must have matching lengths and are copied into RCI state before iteration.
Shape constructors may retain boundary vertices separately from quadrature
nodes, so membership tests use the intended geometry.
"""
struct FeastContour{T<:Real}
    Zne::Vector{Complex{T}}
    Wne::Vector{Complex{T}}
    # Optional boundary vertices, distinct from quadrature nodes on the edges.
    vertices::Union{Nothing,Vector{Complex{T}}}
    
    function FeastContour{T}(nodes::Vector{Complex{T}}, weights::Vector{Complex{T}},
                             vertices::Union{Nothing,Vector{Complex{T}}}=nothing) where T<:Real
        length(nodes) == length(weights) || error("Number of nodes and weights must match")
        new(nodes, weights, vertices)
    end
end

"""
    FeastRCIJob

Feast RCI job identifiers, numbered to match the Fortran FEAST `ijob` values.

Which codes a caller must actually handle depends on the kernel:

| Kernel | Emits |
|:--|:--|
| `feast_srci!`, `feast_hrci!` | `FACTORIZE`, `SOLVE`, `MULT_A`, `MULT_B`, `DONE` |
| `feast_grci!` | `FACTORIZE`, `SOLVE`, `MULT_A`, `MULT_B`, `DONE` |
| `_feast_poly_grci!` | `FACTORIZE`, `SOLVE`, `MULT_A`, `DONE` |

`MULT_A` and `MULT_B` are each issued twice per refinement loop: once on the
compressed basis to build the reduced Rayleigh-Ritz pencil, and once on the Ritz
vectors to evaluate `||A q - λ B q||`. The kernels track which is outstanding
internally, so a caller just multiplies `q[:, 1:mode[]]` every time.

The remaining codes are defined for numbering compatibility with Fortran FEAST
but are **never emitted** by these kernels: `FACTORIZE_T`, `SOLVE_T`,
`MULT_A_H`, `MULT_B_H`, `BIORTHOG` and `REDUCED_SYSTEM`. The non-Hermitian
kernel uses a single (right) contour and does not bi-orthogonalize, so a port of
Fortran RCI code that supplies handlers for those codes will find them unused.
"""
@enum FeastRCIJob begin
    Feast_RCI_INIT = -1              # Initialize RCI loop
    Feast_RCI_DONE = 0               # Convergence achieved, exit

    # Factorization and linear solve operations
    Feast_RCI_FACTORIZE = 10         # Factorize (Ze*B - A)
    Feast_RCI_SOLVE = 11             # Solve linear system using existing factorization

    # Transpose factorization and solve (for non-Hermitian problems).
    # Reserved for Fortran numbering compatibility; not emitted here.
    Feast_RCI_FACTORIZE_T = 20       # Factorize for transpose solve
    Feast_RCI_SOLVE_T = 21           # Solve transpose linear system

    # Matrix-vector products
    Feast_RCI_MULT_A = 30            # Compute A * X
    Feast_RCI_MULT_A_H = 31          # Compute A^H * X (reserved; not emitted)
    Feast_RCI_MULT_B = 40            # Compute B * X
    Feast_RCI_MULT_B_H = 41          # Compute B^H * X (reserved; not emitted)

    # Advanced operations for non-Hermitian problems (reserved; not emitted)
    Feast_RCI_BIORTHOG = 50          # Bi-orthogonalization step
    Feast_RCI_REDUCED_SYSTEM = 60    # Solve reduced eigenvalue system
end

# Backward compatibility aliases
const Feast_RCI_SOLVE_TRANSPOSE = Feast_RCI_SOLVE_T
const Feast_RCI_INNER_PRODUCT = Feast_RCI_FACTORIZE_T    # Deprecated: misleading name
const Feast_RCI_INNER_PRODUCT_T = Feast_RCI_SOLVE_T      # Deprecated: misleading name

# Error codes
@enum FeastError begin
    Feast_SUCCESS = 0
    Feast_ERROR_N = 1
    Feast_ERROR_M0 = 2
    Feast_ERROR_EMIN_EMAX = 3
    Feast_ERROR_EMID_R = 4
    Feast_ERROR_NO_CONVERGENCE = 5
    Feast_ERROR_MEMORY = 6
    Feast_ERROR_INTERNAL = 7
    Feast_ERROR_LAPACK = 8
    Feast_ERROR_FPM = 9
end

# Provide `.value` property for enum constants as expected by tests
Base.getproperty(x::FeastError, s::Symbol) = s === :value ? Int(x) : getfield(x, s)
