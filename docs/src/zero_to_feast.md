# Zero to FeastKit: A Practical Guide

New to FeastKit or eigenvalue problems? This guide takes you from zero knowledge to running robust FeastKit computations — step by step.

Use [Problem Setup](problem_setup.md) as the checklist when adapting these
examples to your own matrices, callbacks, or polynomial model.

## What You’ll Learn

- What FeastKit does and when to use it
- How to install and verify FeastKit
- How to solve standard and generalized eigenvalue problems
- How to scale from dense to sparse to matrix-free
- How to target complex eigenvalues and custom contours
- How to tune performance and select parallel backends

---

## 1) Mental Model: What is FeastKit?

- FeastKit finds eigenvalues in a region you choose — not all eigenvalues at once.
- You provide a search interval `[Emin, Emax]` (real) or a circle `(center, radius)` (complex).
- FeastKit integrates resolvent operators along a contour to filter eigenvalues inside the region.
- It scales well for large problems and works with dense, sparse, and matrix-free operators.

When to use FeastKit:

- You know where the eigenvalues of interest live (e.g., “smallest 10”, “near 0”, or “inside this circle”).
- Your matrix is too large for full eigen-decomposition.
- You need a robust, parallel-friendly approach.

---

## 2) Installation and Verification

Install from the REPL (`]` enters package mode):

```julia-repl
pkg> add FeastKit
```

Then verify:

```@example zfverify
using FeastKit, LinearAlgebra

# Eigenvalues are 1 and 3; both lie in the interval. M0 is the size of the
# trial subspace and can never exceed the matrix dimension.
a = [2.0 -1.0; -1.0 2.0]
res = feast(a, (0.1, 5.0), M0=2)
@info "FeastKit OK" M=res.M info=res.info lambda=res.lambda[1:res.M]
@assert res.converged && res.M == 2
```

Expected: `info == 0` and two eigenvalues found near 1 and 3.

---

## 3) First Solve: Standard Symmetric Problem

Simple tridiagonal Laplacian (dense or sparse):

```@example zf
using FeastKit, LinearAlgebra, SparseArrays

# 1D Laplacian on n points
n = 200
A = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1))

# Target the low end of the spectrum. The eigenvalues are 2 - 2cos(kπ/(n+1));
# (0.0, 0.2) would hold 28 of them, more than M0, and FEAST would return
# saturation or non-convergence. Bracket the ten smallest instead.
Emin, Emax = 0.0, 0.02438
res = feast(A, (Emin, Emax), M0=16)

@assert res.info == 0
@info "Found" M=res.M vals=res.lambda[1:res.M]
@assert res.converged && res.M == 10
```

Tips:

- `M0` is the trial-subspace size; choose larger than the expected count,
  without exceeding the matrix dimension.
- If `res.M == 0`, broaden the interval or validate bounds (see Section 8).

---

## 4) Generalized Problem A x = λ B x

Common in structural dynamics and PDEs:

```@example zfgen
using FeastKit, LinearAlgebra, SparseArrays

n = 1000
K = spdiagm(-1 => -ones(n-1), 0 => 2*ones(n), 1 => -ones(n-1))  # stiffness
M = spdiagm(0 => ones(n))                                        # mass

# M = I here, so the spectrum is again 2 - 2cos(kπ/(n+1)): (0.0, 0.5) would
# contain 230 eigenvalues. Take the ten smallest.
res = feast(K, M, (0.0, 0.000985), M0=20)
@info "Generalized" info=res.info M=res.M
@assert res.converged && res.M == 10
```

---

## 5) Matrix-Free: No Matrix Stored

When storing A is infeasible, supply y = A*x as a function:

```@example zfmf
using FeastKit

function lap1d_matvec!(y, x)
    n = length(x)
    y[1] = 2x[1] - x[2]
    @inbounds for i in 2:n-1
        y[i] = -x[i-1] + 2x[i] - x[i+1]
    end
    y[n] = -x[n-1] + 2x[n]
end

n = 20_000
Aop = LinearOperator{Float64}(lap1d_matvec!, (n, n), issymmetric=true)

# Supply the shifted solve too. (z*I - A) is tridiagonal, so one O(n) Thomas
# sweep per right-hand side beats any Krylov method here -- and this is the
# real payoff of the matrix-free interface: FEAST never needs the matrix, only
# your fastest way to apply it and to invert z*B - A.
function tridiagonal_solve!(Y, z, X)
    d0 = ComplexF64(z) - 2          # diagonal of z*I - A
    c = Vector{ComplexF64}(undef, n - 1)
    d = Vector{ComplexF64}(undef, n)
    for j in axes(X, 2)
        c[1] = 1 / d0
        d[1] = X[1, j] / d0
        for i in 2:n
            m = d0 - c[i - 1]
            i < n && (c[i] = 1 / m)
            d[i] = (X[i, j] - d[i - 1]) / m
        end
        Y[n, j] = d[n]
        for i in (n - 1):-1:1
            Y[i, j] = d[i] - c[i] * Y[i + 1, j]
        end
    end
    return Y
end

# Ten smallest eigenvalues: lambda_10 = 2 - 2cos(10π/(n+1)) ≈ 2.5e-6.
res = feast(Aop, (0.0, 2.6e-6), M0=16, solver=tridiagonal_solve!)
@info "Matrix-free" info=res.info M=res.M
@assert res.converged && res.M == 10
```

Notes:

- Use efficient BLAS/threading inside `matvec!` for speed.
- Without a `solver=`, FEAST falls back to unpreconditioned GMRES. That struggles
  when the contour hugs a dense part of the spectrum, so supply a structured
  solve when you have one.

---

## 6) Complex Eigenvalues: Non-Hermitian Problems

Search in a circular region of the complex plane:

```@example zfgeneral
using FeastKit, LinearAlgebra

# Use a fresh name: `A` from section 3 is still the symmetric matrix the later
# sections use.
G = [2.0  5.0; -3.0  1.0]  # non-symmetric
I2 = Matrix{Float64}(I, 2, 2)
center, radius = 1.0 + 1.0im, 3.0

# Eigenvalues are 1.5 ± 3.8406i. Only 1.5 + 3.8406i lies inside this circle,
# and M0 can never exceed the matrix size.
res = feast_general(G, I2, center, radius, M0=2)
@info "Complex region" info=res.info M=res.M λ=res.lambda[1:res.M]
@assert res.converged && res.M == 1
```

---

## 7) From Defaults to Expert Parameters

Parameters live in `fpm::Vector{Int}` (length ≥ 64):

```@example zf
fpm = zeros(Int, 64)
feastinit!(fpm)
fpm[1] = 1     # print level (0=silent, 1=summary)
fpm[2] = 16    # integration points (8–32 typical)
fpm[3] = 12    # tolerance exponent (target ~ 1e-12)
fpm[4] = 30    # max refinement loops

res = feast(A, (Emin, Emax), M0=20, fpm=fpm)   # A and the interval from section 3
@assert res.converged && res.M == 10
```

Expert controls (see docs for details):

- Integration type: Gauss/Trapezoidal/Zolotarev via `fpm[16]`
- Ellipse aspect ratio via `fpm[18]`
- Full contours: `feast(A, feast_rectangle(...))` or `feast(A, feast_ellipse(...))`
- Half-contour customization: `feast_contour_expert` with registration

---

## 8) Validating and Troubleshooting

Check that the interval contains eigenvalues:

```@example zfvalidate
using FeastKit, LinearAlgebra

A = diagm(0 => [1.0, 2.0, 3.0, 4.0])
bounds = feast_validate_interval(A, (1.5, 3.5))
@info "Gershgorin bounds" bounds
```

Common issues and fixes:

- Found zero eigenvalues: widen the interval or increase M0.
- Slow/No convergence: increase `M0` or `fpm[2]`, adjust `fpm[3]`, or use different integration type.
- Generalized problem instability: ensure B is SPD for symmetric problems.
- Matrix-free solves: ensure matvec is correct and efficient; tune iterative solver options.

---

## 9) Parallel Backends

FeastKit supports threads, distributed workers, and MPI (if available):

```@example zf
using FeastKit
cap = feast_parallel_capabilities()
@info "Parallel capabilities" cap

# Automatic selection permits serial fallback. An explicit :threads
# request requires a session started with multiple Julia threads.
res_t = feast(A, (Emin, Emax); subspace_size=20, backend=:auto)

# Or use distributed workers (addprocs required)
# res_d = feast(A, (Emin, Emax), M0=20, parallel=:distributed)
@assert res_t.converged && res_t.M == 10
```

MPI paths require MPI.jl and a proper MPI environment.

---

## 10) Quick Checklist

- [ ] Install and verify FeastKit
- [ ] Choose search region and M0
- [ ] Start dense/sparse; switch to matrix-free if needed
- [ ] Tune parameters (fpm) for accuracy/performance
- [ ] Scale up with threads/distributed/MPI
- [ ] Validate results and residuals

---

## Where to Go Next

- Getting Started: basics and common workflows
- Matrix-Free Interface: large-scale problems without assembling matrices
- Custom Contours: Gauss/Zolotarev and user-defined nodes/weights
- Performance Guide: tuning and resource selection

Happy computing!
