# Matrix materialization, scalar promotion, and shared public API preparation.

# All public storage/operator families translate named controls in one place.
# The returned NamedTuple keeps these implementation details out of the API.
function _feast_prepare_options(N=typemax(Int); M0, subspace_size, fpm, tol, maxiter,
                                quadrature_points, solver, solver_opts,
                                general::Bool=false, matrix_free::Bool=false,
                                initial_subspace=nothing, mixed_precision=nothing)
    params = _feast_named_parameters(fpm; tol=tol, maxiter=maxiter,
                                     quadrature_points=quadrature_points, general=general, mixed_precision=mixed_precision)
    matrix_free && params[42] == 1 && throw(ArgumentError("mixed_precision requires assembled dense matrices"))
    solver_options = _feast_solver_options(solver, solver_opts; matrix_free=matrix_free)
    if initial_subspace !== nothing && M0 === nothing && subspace_size === nothing
        initial_subspace isa AbstractMatrix || throw(ArgumentError("initial_subspace must be a matrix"))
        subspace_size = max(10, size(initial_subspace, 2) + 2)
    end
    M0 = _feast_subspace_size(M0, subspace_size, N)
    params = _feast_initial_parameters(params, initial_subspace)
    return (; params, solver_options, M0)
end

function _feast_prepare_assembled(A, B, region; parallel, backend, strict_backend, comm,
                                  general::Bool=false, initial_subspace=nothing, kwargs...)
    # Integer and rational matrices are promoted to floating point later.
    _feast_check_supported_eltype(_feast_float_eltype(eltype(A)))
    # Defer the cap on M0 until after collective input preparation. Even
    # size(A) can throw on one rank for a user-defined matrix.
    options = _feast_prepare_options(; general, initial_subspace, kwargs...)
    requested = _normalize_backend(parallel, backend)
    allow_backend_fallback = _allow_backend_fallback(parallel, backend, strict_backend)
    backend_choice = _select_parallel_backend(requested, comm;
                                              allow_fallback=allow_backend_fallback)
    if options.params[42] == 1
        options.solver_options.solver === :direct || throw(ArgumentError("mixed_precision requires solver=:direct"))
        materialized = _materialize_matrix(A; dense=true)
        materialized isa Matrix && eltype(materialized) in (Float64,ComplexF64) ||
            throw(ArgumentError("mixed_precision requires dense Float64 or ComplexF64 matrices"))
    end
    issue = _feast_backend_control_issue(backend_choice, options.solver_options, A,
                                         options.params, initial_subspace; general)
    backend_choice = _feast_backend_or_serial(backend_choice, issue, allow_backend_fallback)
    if initial_subspace !== nothing
        options = (; options..., solver_options=(; options.solver_options..., initial_subspace))
    end
    matrices = _feast_prepare_matrices(A, B, region, backend_choice, comm;
                                       general, dense=options.params[42] == 1)
    M0 = min(options.M0, size(matrices.A_exec, 1))
    return (; options..., M0, backend_choice, allow_backend_fallback, matrices...)
end

# Inspect the original matrices before converting them to kernel storage.
# On MPI ranks this also covers failures in custom matrix methods called by
# symmetry checks, spectral bounds and storage conversions.
function _feast_prepare_matrices(A, B, region, backend, comm; general=false, dense=false)
    function prepare()
        size(A, 1) == size(A, 2) || throw(ArgumentError("A must be square"))
        B === nothing || size(B) == size(A) || throw(ArgumentError("B must match the size of A"))
        if general
            return _feast_prepare_general_matrices(A, B, region...; dense)
        elseif eltype(A) <: Real
            issymmetric(A) || throw(ArgumentError("feast expects a symmetric real matrix A; use feast_general for non-symmetric problems"))
            B === nothing || issymmetric(B) || throw(ArgumentError("B must be symmetric positive definite for real generalized problems"))
        else
            ishermitian(A) || throw(ArgumentError("feast expects a Hermitian matrix A when using real intervals; call feast_general for non-Hermitian problems"))
            B === nothing || ishermitian(B) || throw(ArgumentError("B must be Hermitian positive definite for complex generalized problems"))
        end
        feast_validate_interval(_feast_matrix_args(A, B)..., region)
        A_exec, B_exec = _materialize_pencil(A, B; dense)
        return (; A_exec, B_exec)
    end
    # Only the real dense driver supports first-use initialization with a
    # fixed subspace. Other drivers retain their normal fallback/error policy.
    if backend === :mpi && (_mpi_initialized() || (!general && eltype(A) <: Real && !_feast_sparse_like(A)))
        return _mpi_prepare_inputs(prepare, comm)
    end
    return prepare()
end

# Use the same scalar promotion and contour validation for standard and
# generalized problems; B=nothing preserves the specialized standard driver.
function _feast_prepare_general_matrices(A, B, center, radius; dense::Bool=false)
    A, B = _materialize_pencil(A, B; dense)
    real_type = float(promote_type(_real_component_type(eltype(A)),
                                  B === nothing ? _real_component_type(eltype(A)) :
                                                  _real_component_type(eltype(B)),
                                  _real_component_type(typeof(center)), typeof(radius)))
    _feast_check_supported_eltype(real_type)
    complex_type = Complex{real_type}
    A_exec = _materialize_matrix_eltype(A, complex_type)
    B_exec = B === nothing ? nothing : _materialize_matrix_eltype(B, complex_type)
    center_exec, radius_exec = complex_type(center), real_type(radius)
    isfinite(center_exec) && isfinite(radius_exec) && radius_exec > zero(real_type) ||
        throw(ArgumentError("Contour center must be finite and radius must be finite and positive"))
    return (; A_exec, B_exec, center_exec, radius_exec)
end

# Avoid copying the CSC arrays a second time when sparse already produced
# the index type expected by the kernels.
_feast_csc(A::SparseMatrixCSC{<:Any,Int}) = A
_feast_csc(A::AbstractMatrix) = convert(SparseMatrixCSC{eltype(A),Int}, sparse(A))

function _materialize_matrix(A::AbstractMatrix; dense::Bool=false)
    # Kernels dispatch on Matrix and SparseMatrixCSC. `dense=true` is for the
    # paths that only exist for dense storage (mixed precision): banded
    # structured matrices are densified for them, while sparse storage stays
    # sparse so that those paths reject it.
    # The sparse kernels are written for `Int` column pointers and row indices.
    if A isa Matrix || A isa SparseMatrixCSC{<:Any,Int}
        return A
    elseif _feast_sparse_storage(A) || (!dense && _feast_banded_structured(A))
        # Banded structured matrices and wrappers of sparse storage keep their
        # O(N) storage: densifying a SymTridiagonal costs N² memory and a dense
        # LU at every contour point.
        return _feast_csc(A)
    else
        return Matrix(A)
    end
end

# Storage that is better kept sparse than densified.
_feast_sparse_like(A::AbstractMatrix) = _feast_sparse_storage(A) || _feast_banded_structured(A)
_feast_sparse_storage(::SparseMatrixCSC) = true
_feast_sparse_storage(A::Union{Symmetric,Hermitian,Adjoint,Transpose}) = _feast_sparse_storage(parent(A))
_feast_sparse_storage(A::AbstractMatrix) = issparse(A)
_feast_banded_structured(::Union{Diagonal,Bidiagonal,Tridiagonal,SymTridiagonal}) = true
_feast_banded_structured(A::Union{Symmetric,Hermitian,Adjoint,Transpose,
                                  UpperTriangular,LowerTriangular,UnitUpperTriangular,UnitLowerTriangular}) =
    _feast_banded_structured(parent(A))
_feast_banded_structured(::AbstractMatrix) = false

# The solvers take a pencil in one storage family. A structured or dense B
# next to a sparse A (`feast(A, Diagonal(b), ...)`), or the reverse, follows
# A's storage instead of being rejected.
_materialize_pencil(A::AbstractMatrix, ::Nothing; dense::Bool=false) =
    (_materialize_matrix(A; dense), nothing)

function _materialize_pencil(A::AbstractMatrix, B::AbstractMatrix; dense::Bool=false)
    A_exec = _materialize_matrix(A; dense)
    # Convert wrappers directly to the target storage. Materializing B
    # independently can produce a full dense copy on the way to sparse B.
    if A_exec isa SparseMatrixCSC
        return A_exec, _feast_csc(B)
    end
    return A_exec, B isa Matrix ? B : Matrix(B)
end

@inline _real_component_type(::Type{Complex{T}}) where T<:Real = T
@inline _real_component_type(::Type{T}) where T<:Real = T

# Search-interval endpoints should not have to match the matrix element type
# exactly. `feast(A, (0, 1))` and `feast(A, (0.0, 1))` are the natural things to
# write, and feast_general already promotes its center/radius the same way.
@inline _feast_interval_type(::Type{T}) where T<:AbstractFloat = T
@inline _feast_interval_type(::Type{<:Integer}) = Float64
@inline _feast_interval_type(::Type{T}) where T<:Real = float(T)

function _feast_promote_interval(A::AbstractMatrix, interval::Tuple{Real,Real})
    T = _feast_interval_type(_real_component_type(eltype(A)))
    return T(interval[1]), T(interval[2])
end

function _ensure_complex_matrix(A::AbstractMatrix)
    materialized = _materialize_matrix(A)
    return eltype(materialized) <: Complex ? materialized : Complex.(materialized)
end

function _materialize_matrix_eltype(A::AbstractMatrix, ::Type{T}; dense::Bool=false) where T
    materialized = _materialize_matrix(A; dense=dense)
    return eltype(materialized) === T ? materialized : T.(materialized)
end

# An integer-valued matrix has no typed method to fall through to, so promote
# its element type here as well -- forwarding only the interval would recurse
# straight back into this method.
@inline _feast_promote_eltype(A::AbstractMatrix) =
    _feast_promote_eltype(A, _feast_float_eltype(eltype(A)))
@inline _feast_promote_eltype(A::AbstractMatrix, ::Type{T}) where T =
    eltype(A) === T ? A : _materialize_matrix_eltype(A, T)

# The floating-point element type a matrix is solved in: integers, rationals
# and other exact reals have no solver of their own.
@inline _feast_float_eltype(::Type{T}) where T<:AbstractFloat = T
@inline _feast_float_eltype(::Type{T}) where T<:Real = float(T)
@inline _feast_float_eltype(::Type{Complex{T}}) where T<:Real = Complex{_feast_float_eltype(T)}
@inline _feast_float_eltype(::Type{T}) where T = T
