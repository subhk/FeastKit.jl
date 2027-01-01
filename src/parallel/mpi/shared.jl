# MPI-based parallel FeastKit implementation
# True MPI support for HPC clusters and distributed computing

# Note: MPI should already be loaded when this file is included
using LinearAlgebra
using SparseArrays

function _mpi_check_runtime(; initialize=false)
    MPI.Finalized() && throw(ArgumentError("MPI has already been finalized"))
    if !MPI.Initialized()
        initialize || throw(ArgumentError("Call MPI.Init() before using this MPI solver"))
        MPI.Init()
    end
    return nothing
end

function _mpi_check_communicator(comm, root; initialize=false)
    _mpi_check_runtime(; initialize)
    comm == MPI.COMM_NULL && throw(ArgumentError("MPI communicator is null"))
    0 <= root < MPI.Comm_size(comm) || throw(ArgumentError("Invalid MPI root rank $root"))
    return nothing
end

# The public wrappers validate and materialize the user's AbstractMatrix
# before dispatching to a concrete MPI driver. A rank-local exception there
# must reach peers before they can start the driver's own collectives.
function _mpi_prepare_inputs(f, comm)
    comm === nothing && (comm = MPI.COMM_WORLD)
    _mpi_check_communicator(comm, 0; initialize=true)
    return _mpi_setup(f, comm)
end

# Run the count estimator only where the authoritative contour is registered.
# A failed factorization on root must reach the other ranks before any of them
# enter the eigensolver's collectives.
function _mpi_auto_sizing(initial_sizing, comm)
    # The real dense MPI entry point also initializes MPI on first use.
    comm === nothing && (comm = MPI.COMM_WORLD)
    _mpi_check_communicator(comm, 0; initialize=true)
    sizing = nothing
    if MPI.Comm_rank(comm) == 0
        sizing = try
            initial_sizing()
        catch err
            sprint(showerror, err)
        end
    end
    sizing = MPI.bcast(sizing, 0, comm)
    sizing isa String && throw(ArgumentError("MPI subspace sizing failed: $sizing"))
    return sizing
end

# The root owns contour configuration, including the process-local registry.
# Broadcast geometry explicitly; registry IDs are not meaningful on other ranks.
function _mpi_contour(::Type{T}, fpm, center, radius, root, comm; general=false) where T
    contour = nothing
    custom = false
    failure = nothing
    if MPI.Comm_rank(comm) == root
        try
            contour = feast_get_custom_contour(T, fpm)
            custom = contour !== nothing
            contour === nothing && (contour = general ? feast_gcontour(center,radius,fpm) :
                                                        feast_contour(center,radius,fpm))
            length(contour.Zne) == length(contour.Wne) ||
                throw(ArgumentError("Contour node and weight counts must match"))
        catch err
            failure = sprint(showerror,err)
        end
    end
    return _mpi_broadcast_contour(T, contour, custom, failure, root, comm)
end

# Inline the default eight or sixteen nodes in the metadata broadcast. Larger
# rules and boundary arrays travel directly in their existing vector storage.
const _MPI_INLINE_NODES = 16

function _mpi_contour_header(::Type{T}, contour, custom) where T
    n = contour === nothing ? -1 : length(contour.Zne)
    nv = contour === nothing || contour.vertices === nothing ? -1 : length(contour.vertices)
    e = contour === nothing ? nothing : contour.ellipse
    geometry = e === nothing ? ntuple(_ -> zero(T), Val(5)) :
                                (real(e.center), imag(e.center), e.a, e.b, e.rotation)
    # A fixed-size tuple gives MPI the same datatype on every rank,
    # including when the root reports an error with a negative count.
    k = n <= _MPI_INLINE_NODES ? n : 0
    z = ntuple(i -> i <= k ? contour.Zne[i] : zero(Complex{T}), Val(_MPI_INLINE_NODES))
    w = ntuple(i -> i <= k ? contour.Wne[i] : zero(Complex{T}), Val(_MPI_INLINE_NODES))
    return (n, nv, e !== nothing, custom, geometry, z, w)
end

function _mpi_broadcast_contour(::Type{T}, contour, custom, failure, root, comm) where T
    owned = MPI.Comm_rank(comm) == root
    header = _mpi_contour_header(T, owned && failure === nothing ? contour : nothing, custom)
    n, nv, has_ellipse, is_custom, geom, z, w = MPI.Bcast(header, root, comm)
    # All ranks must leave together before any payload collectives.
    n < 0 && throw(ArgumentError(MPI.bcast(failure, root, comm)))

    nodes = owned ? contour.Zne : Vector{Complex{T}}(undef, n)
    weights = owned ? contour.Wne : similar(nodes)
    if n > _MPI_INLINE_NODES
        MPI.Bcast!(nodes, root, comm)
        MPI.Bcast!(weights, root, comm)
    elseif !owned
        for i in eachindex(nodes)
            nodes[i] = z[i]
            weights[i] = w[i]
        end
    end
    vertices = nothing
    if nv >= 0
        vertices = owned ? contour.vertices : Vector{Complex{T}}(undef, nv)
        MPI.Bcast!(vertices, root, comm)
    end
    ellipse = if has_ellipse
        x, y, a, b, rotation = geom
        FeastKit._FeastEllipse{T}(complex(x, y), a, b, rotation)
    end
    result = owned ? contour : FeastKit.FeastContour{T}(nodes, weights, vertices, ellipse)
    return result, is_custom
end

_mpi_success_count(success::Bool, comm) = MPI.Allreduce(Int(success), MPI.SUM, comm)

# Setup may invoke user matrix methods on just one rank. Agree on success
# before any dependent collective. Only send error text if something failed.
function _mpi_setup(f, comm)
    failure = nothing
    value = try
        f()
    catch err
        failure = sprint(showerror, err)
        nothing
    end
    nranks = MPI.Comm_size(comm)
    first_failed = MPI.Allreduce(failure === nothing ? nranks : MPI.Comm_rank(comm), MPI.MIN, comm)
    if first_failed != nranks
        message = MPI.bcast(failure, first_failed, comm)
        throw(ArgumentError("MPI setup failed on rank $first_failed: $message"))
    end
    return value
end

function _mpi_check_inputs(A, B, left, right, M0, fpm; general=false)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("Matrix A must be square"))
    B === nothing || size(B) == (n, n) || throw(ArgumentError("Matrix B must match size of A"))
    if general
        check_feast_grci_input(n, M0, left, right, fpm)
    else
        if eltype(A) <: Real
            issymmetric(A) || throw(ArgumentError("Matrix A must be symmetric"))
            B === nothing || issymmetric(B) || throw(ArgumentError("Matrix B must be symmetric positive definite"))
        else
            ishermitian(A) || throw(ArgumentError("Matrix A must be Hermitian"))
            B === nothing || ishermitian(B) || throw(ArgumentError("Matrix B must be Hermitian positive definite"))
        end
        check_feast_srci_input(n, M0, left, right, fpm)
    end
    # Contour construction runs on the root alone. Resolve defaults here
    # so all ranks see the same node count and cache settings.
    feastdefault!(fpm)
    fpm[42] == 1 && throw(ArgumentError("mixed_precision requires the serial dense solver"))
    return n
end

function _mpi_collective_try(f, comm)
    success = try
        f()
        true
    catch err
        @debug "MPI local computation failed" exception=err
        false
    end
    return _mpi_success_count(success,comm) == MPI.Comm_size(comm)
end

# Generate one deterministic basis on the root. Check setup before entering
# the broadcast so a local failure cannot leave other ranks waiting there.
function _mpi_trial_subspace(::Type{T}, n, m, root, comm) where T
    Q = _mpi_setup(comm) do
        trial = Matrix{T}(undef, n, m)
        if MPI.Comm_rank(comm) == root
            T <: Real ? _feast_seeded_subspace!(trial) : _feast_seeded_subspace_complex!(trial)
        end
        trial
    end
    MPI.Bcast!(Q, root, comm)
    return Q
end

# Let the root take a decision and share it. Its failure has to reach the other
# ranks, which would otherwise wait for it in the next collective forever:
# every rank gets `Some(value)`, or `nothing` when `f` threw.
function _mpi_on_root(f, root, comm)
    value = nothing
    if MPI.Comm_rank(comm) == root
        value = try
            Some(f())
        catch err
            @debug "MPI root-only step failed" exception=err
            nothing
        end
    end
    return MPI.bcast(value, root, comm)
end

# Check the mass matrix and measure the residual scale in one collective
# error boundary. Even testing B == I can throw for an AbstractMatrix.
# A missing scale on any rank makes every rank leave the solve together.
function _mpi_residual_floor(A, B, Q, region, root, comm; work, rows=nothing, share_rows=true)
    σ = zero(float(real(eltype(Q))))
    identity_mass = false
    ok = _mpi_collective_try(comm) do
        identity_mass = B === nothing || B == I
        σ = _feast_spectral_scale!(work[1], work[2], A, identity_mass ? nothing : B, Q; rows)
    end
    ok || return (nothing, false)
    if share_rows && rows !== nothing && !isempty(rows)
        MPI.Bcast!(rows, root, comm)
    end
    return MPI.Bcast(_feast_residual_floor(σ, region), root, comm), identity_mass
end

function _mpi_factorize_contour(A, B, nodes, comm; store=true)
    # Share shift assembly with the lazy path. Its dense specialization
    # factors the fresh shifted matrix in place without modifying A or B.
    shifts = _PFeastUncachedFactors(A, B, nodes)
    store || return shifts
    factors = try
        [shifts[i] for i in eachindex(shifts)]
    catch err
        @debug "MPI local factorization failed" exception=err
        nothing
    end
    return _mpi_success_count(factors !== nothing,comm) == MPI.Comm_size(comm) ? factors : nothing
end

# MPI collectives remain on the calling thread. Worker tasks own separate solve
# and accumulation buffers; any local failure is reported collectively by callers.
function _mpi_local_projection!(dest, factors, rhs, weights, scratch;
                                scale=1, use_threads=false)
    fill!(dest, zero(eltype(dest)))
    try
        # With storage disabled only one local factor is live at a time.
        threaded = use_threads && !(factors isa _PFeastUncachedFactors)
        _pfeast_local_projection!(dest, factors, rhs, weights, scratch, scale, threaded)
        return true
    catch err
        @debug "MPI local shifted solve failed" exception=err
        return false
    end
end
