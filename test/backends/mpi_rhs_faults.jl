using Test, FeastKit, MPI, Krylov, LinearAlgebra, SparseArrays

# A valid AbstractMatrix that fails locally during validation, B == I or B*Q. Its
# entries, dimensions and solver parameters are identical on every rank.
mutable struct FaultyMPIMass <: AbstractMatrix{Float64}
    data::Matrix{Float64}
    failure::Symbol
end
function Base.size(B::FaultyMPIMass)
    B.failure === :size && error("injected rank-local size failure")
    return size(B.data)
end
Base.getindex(B::FaultyMPIMass,i::Int,j::Int) = B.data[i,j]
function Base.Matrix(B::FaultyMPIMass)
    B.failure === :convert && error("injected rank-local conversion failure")
    return copy(B.data)
end
function LinearAlgebra.issymmetric(B::FaultyMPIMass)
    B.failure === :validate && error("injected rank-local symmetry failure")
    return issymmetric(B.data)
end
function Base.:(==)(B::FaultyMPIMass, J::UniformScaling)
    B.failure === :identity && error("injected rank-local identity check failure")
    return B.data == J
end
function LinearAlgebra.mul!(Y::AbstractMatrix,B::FaultyMPIMass,X::AbstractMatrix)
    B.failure === :rhs && error("injected rank-local RHS failure")
    return mul!(Y,B.data,X)
end

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
@testset "MPI public matrix preparation and recovery" begin
    A = diagm(2.0 .* (1:20))
    B = FaultyMPIMass(2Matrix{Float64}(I, 20, 20), :none)
    for subspace_size in (6, :auto)
        wrapped = FaultyMPIMass(A, rank == 1 ? :size : :none)
        @test_throws "injected rank-local size failure" feast(
            wrapped, (1.0, 7.0); backend=:mpi, comm, subspace_size)
        solve = () -> feast(A, B, (0.5, 3.5); backend=:mpi, comm, subspace_size)
        B.failure = rank == 1 ? :validate : :none
        @test_throws "injected rank-local symmetry failure" solve()
        B.failure = :none
        @test solve().values ≈ [1., 2., 3.]
    end
    B.failure = rank == 1 ? :convert : :none
    @test_throws "injected rank-local conversion failure" feast_general(
        A, B, 2.0 + 0im, 1.5; M0=6, backend=:mpi, comm)
    B.failure = :none
    control = feast_general(A, B, 2.0 + 0im, 1.5; M0=6, backend=:mpi, comm)
    @test control.converged && sort(real.(control.values)) ≈ [1., 2., 3.]
end

@testset "MPI mass matrix failure synchronization" begin
    A = Matrix(Diagonal(2.0 .* (1:20)))
    B = FaultyMPIMass(2Matrix{Float64}(I,20,20), :none)
    for store in (0, 1), mode in (:mpi, :hybrid, :threaded)
        fpm = feastinit().fpm
        fpm[10] = store
        solve = () -> mode === :mpi ? mpi_feast(A, B, (0.5, 3.5); M0=5, comm, fpm) :
            feast_hybrid(A, B, (0.5, 3.5); M0=5, comm, fpm, use_threads_per_rank=mode === :threaded)
        B.failure = rank == 1 ? :validate : :none
        @test_throws "injected rank-local symmetry failure" solve()
        for failure in (:identity, :rhs)
            B.failure = rank == 1 ? failure : :none
            result = solve()
            @test result.info == Int(Feast_ERROR_LAPACK)
            @test result.M == 0
            B.failure = :none
            control = solve()
            @test control.converged && control.values ≈ [1., 2., 3.]
        end
    end
end

# Concrete complex/sparse public entry points do not accept custom matrix
# wrappers. In this dedicated process, intercept only multiplication by the
# selected B instance; all other calls retain the ordinary five-argument mul!.
# The real drivers form B*Q in real arithmetic, the complex ones in complex.
const mpi_rhs_fault_target = Ref{Any}(nothing)
for (BT, ET) in ((Matrix{Float64}, Float64), (SparseMatrixCSC{Float64,Int}, Float64),
                 (Matrix{Float64}, ComplexF64), (SparseMatrixCSC{Float64,Int}, ComplexF64),
                 (Matrix{ComplexF64}, ComplexF64), (SparseMatrixCSC{ComplexF64,Int}, ComplexF64))
    @eval function LinearAlgebra.mul!(Y::StridedMatrix{$ET},B::$BT,X::StridedMatrix{$ET})
        B === mpi_rhs_fault_target[] && error("injected concrete-matrix RHS failure")
        return mul!(Y,B,X,true,false)
    end
end
@testset "MPI concrete RHS failure $storage $kind $solver" for storage in (Matrix,sparse), kind in (:real,:hermitian,:general), solver in (:direct,:gmres)
    kind == :real && solver == :gmres && continue
    T = kind == :real ? Float64 : ComplexF64
    A = storage(Matrix(Diagonal(T.(2 .* (1:20)))))
    B = storage(2Matrix{T}(I,20,20))
    solve = () -> kind == :real ? mpi_feast(A,B,(0.5,3.5);M0=5,comm=comm) :
        kind == :hermitian ? mpi_feast(A,B,(0.5,3.5);M0=5,comm=comm,solver=solver) :
        mpi_feast_general(A,B,2.0+0im,1.5;M0=5,comm=comm,solver=solver)
    mpi_rhs_fault_target[] = nothing
    control = solve()
    @test control.info == 0
    @test control.M == 3
    @test control.epsout <= 1e-12
    mpi_rhs_fault_target[] = rank == 1 ? B : nothing
    result = solve()
    @test result.info == Int(solver == :direct ? Feast_ERROR_LAPACK : Feast_ERROR_NO_CONVERGENCE)
    @test result.M == 0
    mpi_rhs_fault_target[] = nothing
    MPI.Barrier(comm)
end
MPI.Finalize()
