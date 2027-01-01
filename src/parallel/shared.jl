# Parallel FeastKit implementation
# Each contour point is solved independently using distributed computing

using Distributed
using LinearAlgebra

# Keep only the pencil and shifts when fpm[10] == 0. Each projection task
# consumes one factor at a time, and a new sweep recomputes every factor.
struct _PFeastUncachedFactors{TA,TB,TZ} <: AbstractVector{Any}
    A::TA
    B::TB
    nodes::TZ
end
Base.size(f::_PFeastUncachedFactors) = size(f.nodes)
Base.getindex(f::_PFeastUncachedFactors, i::Int) =
    lu(f.nodes[i] * (f.B === nothing ? I : f.B) - f.A)
Base.getindex(f::_PFeastUncachedFactors{<:Matrix,<:Matrix}, i::Int) =
    lu!(f.nodes[i] .* f.B .- f.A)
Base.getindex(f::_PFeastUncachedFactors{<:Matrix,Nothing}, i::Int) =
    lu!(_feast_shifted_complex(f.A, nothing, f.nodes[i]))
Base.getindex(f::_PFeastUncachedFactors{<:SparseMatrixCSC,Nothing}, i::Int) =
    lu(_feast_shifted_complex(f.A, nothing, f.nodes[i]))

function _pfeast_prepare_factors(A, B, nodes, use_threads, distributed, store)
    distributed && return _pfeast_factorize_contour_distributed(A, B, nodes; store)
    store || return _PFeastUncachedFactors(A, B, nodes)
    return _pfeast_factorize_contour(A, B, nodes, use_threads)
end

function _pfeast_project_chunk!(dest, factors, rhs, weights, scratch, scale, points)
    for e in points
        ldiv!(scratch, factors[e], rhs)
        @. dest += (scale * weights[e]) * scratch
    end
    return dest
end

# The threaded, worker and MPI paths all solve independent shifts of one
# read-only RHS. UMFPACK promotes single precision, so convert once per sweep
# and pass separate input and output blocks to its three-argument ldiv!.
function _pfeast_local_projection!(dest, factors, rhs, weights, scratch, scale, threaded)
    isempty(factors) && return dest
    src = eltype(rhs) === eltype(scratch) ? rhs : eltype(scratch).(rhs)
    points = eachindex(factors)
    if !threaded || Threads.nthreads() == 1 || length(points) == 1
        return _pfeast_project_chunk!(dest, factors, src, weights, scratch, scale, points)
    end

    # Each chunk owns its buffers regardless of task migration. The first
    # chunk can use the caller's pair directly. Merge the rest in order.
    chunks = collect(Iterators.partition(points, cld(length(points), Threads.nthreads())))
    partials = [zeros(eltype(dest), size(dest)) for _ in 2:length(chunks)]
    _with_single_blas_thread() do
        Threads.@threads for i in eachindex(chunks)
            local acc = i == 1 ? dest : partials[i-1]
            local work = i == 1 ? scratch : similar(scratch)
            _pfeast_project_chunk!(acc, factors, src, weights, work, scale, chunks[i])
        end
    end
    for acc in partials
        dest .+= acc
    end
    return dest
end

function _pfeast_dense_shifted_system!(dest::AbstractMatrix{Complex{T}},
                                       z::Complex{T},
                                       A::AbstractMatrix{T},
                                       B::AbstractMatrix{T}) where T<:Real
    @boundscheck size(dest) == size(A) == size(B) || throw(DimensionMismatch("matrix sizes must match"))
    @inbounds @simd for i in eachindex(dest, A, B)
        dest[i] = z * B[i] - A[i]
    end
    return dest
end

function _pfeast_store_complex_moments!(Aq::AbstractMatrix{Complex{T}},
                                        Sq::AbstractMatrix{Complex{T}},
                                        Q_proj::AbstractMatrix{Complex{T}},
                                        temp::AbstractMatrix{Complex{T}},
                                        workc::AbstractMatrix{Complex{T}},
                                        weight::Complex{T},
                                        z::Complex{T}) where T<:Real
    weighted_z = weight * z
    @inbounds for j in axes(temp, 2), i in axes(temp, 1)
        val = temp[i, j]
        Aq[i, j] = weight * val
        Sq[i, j] = weighted_z * val
    end
    @inbounds for j in axes(workc, 2), i in axes(workc, 1)
        Q_proj[i, j] = weight * workc[i, j]
    end
    return Aq, Sq, Q_proj
end

function _pfeast_store_real_moments!(Aq::AbstractMatrix{T},
                                     Sq::AbstractMatrix{T},
                                     Q_proj::AbstractMatrix{T},
                                     temp::AbstractMatrix{Complex{T}},
                                     workc::AbstractMatrix{Complex{T}},
                                     weight::Complex{T},
                                     z::Complex{T}) where T<:Real
    weighted_z = weight * z
    @inbounds for j in axes(temp, 2), i in axes(temp, 1)
        val = temp[i, j]
        Aq[i, j] = real(weight * val)
        Sq[i, j] = real(weighted_z * val)
    end
    @inbounds for j in axes(workc, 2), i in axes(workc, 1)
        Q_proj[i, j] = real(weight * workc[i, j])
    end
    return Aq, Sq, Q_proj
end

# Distribute contour points among workers
function distribute_contour_points(ne::Int, nw::Int)
    points_per_worker = div(ne, nw)
    remainder = ne % nw

    chunks = Vector{Vector{Int}}(undef, nw)
    start_idx = 1

    for i in 1:nw
        chunk_size = points_per_worker + (i <= remainder ? 1 : 0)
        chunks[i] = collect(start_idx:(start_idx + chunk_size - 1))
        start_idx += chunk_size
    end

    return chunks
end
