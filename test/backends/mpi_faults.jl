using Test, FeastKit, MPI, LinearAlgebra, SparseArrays
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

ext = Base.get_extension(FeastKit,:FeastKitMPIExt)

# The root alone judges the search. The other ranks have to
# hear of a failure there; otherwise they wait for the decision forever.
root_fails = Ref(:nowhere)
inject(place) = root_fails[] === place && error("injected root-only failure")
function FeastKit._feast_seeded_subspace!(trial::Matrix{Float64})
    inject(:seed)
    return invoke(FeastKit._feast_seeded_subspace!, Tuple{AbstractMatrix{Float64}}, trial)
end
function FeastKit._feast_start_search!(search::FeastKit._FeastSearch{Float64}, probes; kwargs...)
    inject(:_feast_start_search!)
    return invoke(FeastKit._feast_start_search!, Tuple{FeastKit._FeastSearch,Any},
                  search, probes; kwargs...)
end
for (decide, nargs) in ((:_feast_interval_converged, 13), (:_feast_general_converged, 10))
    @eval function FeastKit.$decide(res::Vector{Float64}, args::Vararg{Any,$(nargs - 1)}; kwargs...)
        inject($(QuoteNode(decide)))
        return invoke(FeastKit.$decide, NTuple{$nargs,Any}, res, args...; kwargs...)
    end
end
for (decide, nargs) in ((:_feast_follow_probes!, 7), (:_feast_probes_explained, 5), (:_feast_next_trial!, 7),
                        (:_feast_ritz_block, 9), (:_feast_sweep_block!, 6))
    @eval function FeastKit.$decide(search::FeastKit._FeastSearch{Float64}, args::Vararg{Any,$(nargs - 1)})
        inject($(QuoteNode(decide)))
        return invoke(FeastKit.$decide,
                      Tuple{FeastKit._FeastSearch{T},Vararg{Any,$(nargs - 1)}} where T<:Real, search, args...)
    end
end

@testset "MPI root-only failure" begin
    @test ext._mpi_on_root(() -> rank + 7, 0, comm) == Some(7)
    @test ext._mpi_on_root(() -> error("injected root-only failure"), 0, comm) === nothing
    root_fails[] = rank == 0 ? :seed : :nowhere
    @test_throws ArgumentError ext._mpi_trial_subspace(Float64, 10, 3, 0, comm)
    root_fails[] = rank == 0 ? :nowhere : :seed
    trial = ext._mpi_trial_subspace(Float64, 10, 3, 0, comm)
    @test trial == MPI.bcast(trial, 0, comm)
    root_fails[] = :nowhere
    function check(solve, place, M)
        root_fails[] = rank == 0 ? place : :nowhere
        result = solve()
        @test result.info == Int(Feast_ERROR_LAPACK) && result.M == 0
        root_fails[] = :nowhere
        result = solve()
        @test result.info == 0 && result.M == M
    end
    for T in (Float64, ComplexF64), storage in (Matrix, sparse)
        A, B = storage(T.(Diagonal(1.0:20))), storage(Matrix{T}(I, 20, 20))
        check(() -> mpi_feast(A, B, (0.5, 3.5); M0=5, comm=comm), :_feast_interval_converged, 3)
        T <: Real && continue
        disc() = mpi_feast_general(A, B, 2.0 + 0im, 1.5; M0=5, comm=comm)
        for place in (:_feast_start_search!, :_feast_follow_probes!, :_feast_ritz_block, :_feast_general_converged,
                      :_feast_next_trial!, :_feast_sweep_block!)
            check(disc, place, 3)
        end
        # An empty disc, with an eigenvalue close to it.
        empty() = mpi_feast_general(A, B, 0.0 + 0im, 0.95; M0=2, comm=comm)
        for place in (:_feast_follow_probes!, :_feast_probes_explained, :_feast_next_trial!)
            check(empty, place, 0)
        end
    end
end

# Inject only into the selected rank's QR, after a successful control solve.
# The real driver compresses its filtered subspace in real arithmetic.
A = Matrix(Diagonal(1.:20.)); B = Matrix{Float64}(I,20,20)
control = FeastKit.mpi_feast_sygv!(A,B,0.5,3.5,4,feastinit().fpm;comm=comm)
@test control.info == 0
if rank == 1
    @eval FeastKit function _feast_qr_compress!(dest::Matrix{Float64},src::AbstractMatrix{Float64},n::Int;kwargs...)
        error("injected rank-local projected QR failure")
    end
end
r = FeastKit.mpi_feast_sygv!(A,B,0.5,3.5,4,feastinit().fpm;comm=comm)
@test r.info == Int(Feast_ERROR_LAPACK)
@test r.M == 0
MPI.Barrier(comm)
# Complex drivers have a separate projected-QR path. Inject on one rank only,
# after the real-driver checks, and cover both public storage families.
if rank == 1
    @eval LinearAlgebra function qr!(A::Matrix{ComplexF64};kwargs...)
        error("injected rank-local complex QR failure")
    end
end
for storage in (Matrix,sparse), general in (false,true)
    Az = storage(complex.(A)); Bz = storage(complex.(B))
    local r = general ? mpi_feast_general(Az,Bz,2.0+0im,1.5;M0=4,comm=comm) :
        mpi_feast(Az,Bz,(0.5,3.5);M0=4,comm=comm)
    @test r.info == Int(Feast_ERROR_LAPACK)
    @test r.M == 0
    MPI.Barrier(comm)
end
# Residual work is distributed separately from the projected solve. A failure
# on a single rank must be reported before any rank enters its sum reduction.
struct FaultyResidualMatrix <: AbstractMatrix{ComplexF64}
    data::Matrix{ComplexF64}
    fail::Bool
end
Base.size(A::FaultyResidualMatrix) = size(A.data)
Base.getindex(A::FaultyResidualMatrix,i::Int,j::Int) = A.data[i,j]
function LinearAlgebra.mul!(y::AbstractVector,A::FaultyResidualMatrix,x::AbstractVector)
    A.fail && error("injected rank-local residual failure")
    return mul!(y,A.data,x)
end
q = Matrix{ComplexF64}(I,2,2)
res = zeros(2)
@test ext.mpi_compute_complex_residuals!(FaultyResidualMatrix(q,false),q,ones(2),q,res,2,comm)
@test res == zeros(2)
@test !ext.mpi_compute_complex_residuals!(FaultyResidualMatrix(q,rank==1),q,ones(2),q,res,2,comm)
MPI.Barrier(comm)
MPI.Finalize()
