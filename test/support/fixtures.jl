# Shared deterministic fixtures for API and worker/MPI tests.
module FeastTestFixtures
using FeastKit, LinearAlgebra, SparseArrays

function backend_problem(n; storage=Matrix)
    A = storage(SymTridiagonal(fill(2.0, n), fill(-1.0, n - 1)))
    B = storage(Matrix{Float64}(I, n, n))
    fpm = feastinit().fpm
    fpm[1] = 0
    fpm[2] = 8
    fpm[4] = 20
    return A, B, fpm
end

# A matrix with eigenvalues λ in which the solver's own start block has the
# coordinates C. The first sweeps then do not depend on Julia's random stream.
function matrix_around_start_block(λ::Vector{T}, C; orthogonal=true) where T
    n, m = size(C)
    X = Matrix{T}(undef, n, m)
    T <: Real ? FeastKit._feast_seeded_subspace!(X) : FeastKit._feast_seeded_subspace_complex!(X)
    basis(Y) = (Q = qr(Y).Q * Matrix{T}(I, n, n); orthogonal ? Q : [Y Q[:, m+1:n]])
    V = basis(X) / basis(T.(C))
    A = V * Diagonal(λ) / V
    return orthogonal && T <: Real ? (A + A') / 2 : A
end
end
