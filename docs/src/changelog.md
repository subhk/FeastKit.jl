# Changelog

## Unreleased

### Correctness

- Both endpoints belong to a search interval. An eigenvalue on an endpoint is
  returned whichever side rounding puts it on, so `(0.0, Emax)` includes the
  zero eigenvalue of a singular matrix. It used to depend on the last digits,
  with `info = 0` either way. A local Rayleigh quotient now checks borderline
  values so a distant outlier alone cannot move a root onto an endpoint.
- General and sparse complex-symmetric solves project a full-width starting
  block before accepting an empty region. Nearly parallel seed columns could
  previously hide an enclosed eigenvalue.
- Dense and sparse companion solves and the assembled moment drivers scale
  equations of very different sizes and check roots against the polynomial.
  `feast_polynomial` also promotes complex integer inputs.
- `feast_estimate_count` and automatic sizing use a Gauss–Legendre sweep
  when the eigensolver uses Zolotarev quadrature. The nonzero filter
  response at infinity could dominate the count on large matrices.
- `feast_grationalx` uses the argument order `(nodes, weights, values)` for
  mixed precisions. `feast_customcontour` reduces Fourier phases before
  evaluation and sums in at least double precision.
- The threaded and Distributed real symmetric drivers and parallel RCI
  adapter honor `fpm[10] = 0` by recomputing shifts on demand.
- An eigenvalue very close to a contour node no longer hides the others. The
  filter amplifies it by many orders of magnitude, after which the rest of the
  region looked negligible. The general, complex-symmetric and polynomial moment
  solvers could then return too few eigenvalues with `info = 0`; the general
  solver did so in most tests with an eigenvalue `1e-9` from a node. With an
  eigenvalue exactly on a node, the solve ends as `info = 5` with a warning to
  move the contour, or as `info = 8`.
- `feast_srcipev!` and `feast_grcipev!` could miss enclosed roots of a polynomial of
  degree 2 or higher with `info = 0` when eigenvectors of its roots depend on
  each other. A decoupled cubic with the roots 0.6 and -0.9 in the unit disc and
  1.1 outside gave one root. The methods that take the coefficients now compare a
  result with the contour integral that counts the roots.
- The same two methods gave up with `info = 5` on most regions without roots, on
  discs that hold roots together with their negatives, and often when roots share
  an eigenvector. They now solve a companion pencil whenever the contour moments
  do not settle the answer.
- An interval whose only eigenvalues lie very close to its endpoints is no longer
  reported as empty while their Ritz values are still approaching from outside.
- Interval solves in single precision or with a loose tolerance could return too
  few eigenvalues with `info = 0` when a cluster about as narrow as the tolerance
  lies across an endpoint. It happened in 8% of such tests.
- Residuals are now measured against the spectral scale of the pencil,
  `‖Ax - λBx‖ / (‖Bx‖ max(|λ|, σ))`, instead of a fixed floor of 1. The old
  floor made the convergence test absolute for small-magnitude problems, so a
  change of units could turn a converged solve into one that accepted
  inaccurate or spurious eigenpairs with `info = 0`. `σ` is measured on random
  probes before the first contour sweep, which adds one `MULT_A`/`MULT_B`
  request at the start of every RCI loop; callers that answer those requests
  generically need no change.
- Spurious Ritz pairs — mixtures of out-of-region eigenvectors whose Rayleigh
  quotient falls inside the region — are recognized by their filter response
  and no longer counted. They used to block convergence for the whole loop
  budget (`info = 5`) or be returned as eigenvalues, including by
  `eigvals_feast` and `eigen_feast`.
- General and complex-symmetric solvers could miss enclosed eigenvalues with
  `info = 0` when many others lie close outside the contour, or when
  eigenvectors are nearly parallel. It happened in 1% of such tests with one to
  four spare columns in `M0`. These solvers now keep track of what the contour
  sweeps make of the random vectors they start from, and accept a result only
  once these leave no room for another enclosed eigenvector. That also
  recognizes the spurious pairs of an oblique Rayleigh-Ritz projection.
- Eigenvalues near the corners of a polygonal contour, such as one from
  `feast_rectangle`, could be missed with `info = 0`, also by the polynomial
  solvers. The filter is weakest there.
- Interval solves with one or two columns in `M0` could report an eigenvalue-free
  interval with `info = 0` when the start vectors happened to hold little of an
  enclosed eigenvector. GMRES can stop before it has noticed such an eigenvector,
  so its default tolerance is now tighter in the first sweep.
- General solves in a region of unit size around `1e13` ended as `info = 5` in 12%
  of tests, and in rare cases returned one pair too many.
- Polynomial eigenproblems no longer depend on units. The companion-based
  solvers (`feast_polynomial`, `feast_gepev!` and relatives, the sparse
  `*csrpev!` family) balance the coefficients before linearizing, and the
  moment-method kernel behind `feast_srcipev!`/`feast_grcipev!` measures
  residuals as backward errors `‖P(λ)x‖ / (Σ|λ|ᵏ‖Aₖ‖ ‖x‖)`. That kernel measures
  the coefficient sizes with extra `MULT_A` requests before its first
  factorization. `validate_companion_matrices` judges residuals relative to
  the size of their terms.
- A search region with no eigenvalues now returns `info = 0` with `M = 0`
  instead of `info = 5`. A caller-supplied starting subspace is first checked
  with independent probes.
- `eigvals_feast` and `eigen_feast` with `check=false` log a warning when the
  solve did not converge.
- The generalized interval check bounds the spectrum of the pencil `(A, B)`,
  not of `A`, so it no longer warns about intervals that contain eigenvalues.
- `feast_matvec` reaches the default tolerance (its shifted solves are
  warm-started, see below); its GMRES options are now keywords.
- The sparse complex-symmetric solver keeps a caller's `initial_subspace`
  instead of overwriting it.
- An empty Ritz set is taken as an empty search region only once an enclosed
  eigenvector would have shown, in every driver. This fixes
  `info = 0, M = 0` for intervals beside more eigenvalues than `M0` and for
  strongly non-normal pencils with `M0` below the eigenvalue count (none in
  1,200 such fuzz cases, against about 90 before). It also fixes generalized
  problems with a single column, which reported some regions with one or more
  eigenvalues as empty.
- Defective eigenvalues keep their algebraic multiplicity in the general and
  complex-symmetric solvers. The Ritz vectors of a Jordan block of size k
  converge to within about eps^(1/k) of each other, and the rank compression of
  the next sweep kept only one of them: the general solvers reported fewer
  eigenvalues than the region holds as a success (every block of size 3 or 4
  tested), and the complex-symmetric ones, whose Rayleigh quotient
  `xᵀAx / xᵀx` is 0/0 at such an eigenvector, stopped converging. A nearly
  dependent block of in-region Ritz vectors is now swept through an orthonormal
  basis of its span. GMRES solves combine this basis for their warm start; most
  of them ended as `info = 5` before. In single precision there could be one pair
  too many next to a defective eigenvalue. As with LAPACK, the k copies agree
  only to about eps^(1/k) and their eigenvectors are nearly parallel.
- The spurious-pair screen compares a pair's filter response with the filter's
  value at its own Ritz value, so rescaled weights, flat ellipses and few-node
  contours keep their eigenpairs. Pairs within `sqrt(tol)` of converging, and
  pairs whose residual bound places an eigenvalue inside the region, are never
  screened.
- Zolotarev quadrature (`fpm[16] = 2`) applies its constant term in every
  Hermitian driver, so the filter is the tabulated rational function. Without
  it the filter's worst response outside the interval was about twice as large
  relative to its response inside. The rules with 1 to 3 nodes are new: the old
  filters were so flat that a typical solve took about 30 loops with 3 nodes, 90
  with 2, and did not converge with one.
- The polynomial moment kernel (`feast_srcipev!`, `feast_grcipev!` and their
  `x` and iterative twins) now refines: each loop corrects every Ritz pair
  through its residual instead of reproducing the first sweep's quadrature
  error. An empty contour is recognized from the moments of every order up to
  `d - 1`; when `S0` alone cancels (roots inside together with their
  negatives), the kernel reports `info = 5` after the first sweep. When the
  moments cannot settle how many roots are enclosed, the methods that take the
  coefficients retry with a companion pencil.
- Iterative shifted solves (`difeast_*`, `solver=:gmres`, and matrix-free
  solvers made by `create_iterative_solver`) are warm-started from the trial
  vectors with a default inner tolerance of `1e-3`. They solve for a
  correction that shrinks with the eigen-residual, so they no longer stall
  short of the default outer tolerance. The matrix-free drivers take a
  `warm_start` keyword.
- The threaded and real MPI drivers run as many refinement loops as the serial
  drivers; they ran one fewer.
- Exhausting the loop budget before verifying a user seed reports `info = 5`.
  The result includes unresolved Ritz candidates and recovers saved converged
  pairs if the check found fewer directions.
- `feast_circle` and `feast_ellipse` select by the shape they describe.
  `FeastParameters()` means all defaults; it used to set the tolerance to 1.
  Threaded backends honour a registered custom contour. Closed contours are no
  longer doubled by Hermitian completion.
- `feast_customcontour` uses spectrally accurate trapezoidal weights. The
  central differences used before scaled the filter by 0.90 on an 8-node
  circle, and two nodes gave zero weights. Translating the nodes leaves the
  weights unchanged to working precision. It needs at least three nodes and
  records the count in both `fpm[2]` and `fpm[8]`. Registered contours use
  their supplied node counts.
- `feast_hbev!` returns `info = 2` when `M0` is too small, like the other
  drivers. An explicit Float32 tolerance such as `fpm[3] = 6` is honoured.
  `feastinit_driver(N)` always produces a node count that
  `feastdefault!` accepts, and `feast_scsrgv_iterative!` resolves defaults
  before reading the tolerance.

### Inputs

- Sparse matrices with `Int32` indices, mixed dense/sparse pencils such as
  `feast(sparse(A), Diagonal(b), interval)`, `Rational` and `Complex{Int}`
  matrices, a real centre in `feast_general`, integer storage in
  `feast_banded`, contour objects in `eigvals_feast` and `eigen_feast`, and
  custom contours with any node count in the `x` drivers now work.
  `feast_polynomial` with its default `M0` works on problems smaller than 10.
- `SymTridiagonal`, `Tridiagonal`, `Bidiagonal`, `Diagonal`, and `Symmetric`,
  `Hermitian`, adjoint and transpose wrappers of sparse matrices keep sparse
  storage instead of being densified. The interval check of a wrapped sparse
  matrix costs O(nnz) instead of O(N²).
- Unsupported element types such as `BigFloat` raise an `ArgumentError` that
  says what to convert to; they used to end in `info = 8`. NaN or infinite
  intervals are argument errors.
- Interval solvers accept one or two half-contour points.
- The mass matrix can be a multiple of `I`, as in `feast(A, 2I, interval)`.
  `feast_polynomial` takes real coefficients and coefficients of mixed types,
  and solves with a `LinearOperator` take interval endpoints of any real type.
  These calls threw a `MethodError`.
- `pfeast_sygv!`, `pfeast_scsrgv!`, `feast_parallel` and `mpi_feast` reject
  matrices that are not symmetric or Hermitian, and `mpi_feast` rejects sizes
  that do not match, as the serial drivers do. Such calls used to run and end in
  `info = 5` or `info = 8`.

### Parallel execution

- MPI and hybrid real solvers handle structured Float32 matrices with
  sparse mass matrices in both factor cache modes. A failure on one rank
  during input validation, probe setup or mass matrix checks now reaches
  all ranks before any dependent broadcast or reduction.
- MPI entry points reject finalized runtimes, null communicators and invalid
  roots. Automatic backend selection skips MPI after shutdown.
- MPI reductions use type-aware addition for Float16 and ComplexF16, which
  lack a native MPI sum operation.
- `backend=:distributed`, and `:auto` once workers exist, runs dense real
  symmetric problems on the workers instead of serially. `feast_parallel_comparison`
  skips backends that do not support the problem instead of throwing. The
  distributed RCI path keeps each worker's factorizations for the whole solve.
- Overlapping threaded solves no longer leave BLAS at one thread.
  `feast_with_backend(...; strict_backend=true)` throws when MPI is unavailable.

### Performance

- Standard parallel solves keep the identity implicit. Count estimation
  preserves sparse pencils with dense or structured mass matrices. Endpoint
  checks promote only the columns in the cluster being refined.
- Sparse shifts insert missing diagonal entries directly and omit stored
  zeros before factorization. Trial vectors are normalized in place, and
  the default starting block also supplies the spectral scale probes.
- Dense MPI solves factor each shifted matrix in place. Sparse direct solves
  reuse right-hand sides, and threaded contour sweeps bound temporary storage
  by the number of active chunks. MPI GMRES reuses projection buffers, and
  custom contours travel in typed MPI buffers.
- The parallel RCI adapter reuses its solution and moment matrices across
  sweeps. Pivoted QR uses the existing matrix-product workspace when
  compressing the filtered subspace.
- `create_iterative_solver` no longer makes a dynamic call per right-hand-side
  element, which halves the allocations of a small matrix-free GMRES solve. The
  matrix-free drivers form `B*Q` once per contour sweep instead of at every
  contour point.
- `feast_parallel` starts from the default subspace like the serial solvers.
  It used to treat that subspace as one supplied by the caller and check it
  with independent probes before accepting the answer, which took one or two
  extra refinement loops per solve: twice the serial loop count on easy
  problems. A subspace a caller passes to `pfeast_srci!` in `work` is still
  checked; set `state.user_subspace = false` to start from the default one.
- The threaded, distributed and MPI real symmetric solvers (`backend=:threads`,
  `:distributed` and `:mpi`, `pfeast_sygv!`, `pfeast_scsrgv!`, `mpi_feast` and
  `feast_hybrid`) keep the trial subspace and the reduced eigenproblem real, as
  the serial solvers do; only the shifted solves are complex. A product of a
  real dense matrix with a complex block does not use BLAS: at N = 2000 the
  three such products of a refinement loop took longer than all of its contour
  solves. The MPI solvers reduce half as much data per sweep, and the threaded
  and distributed solvers start from the serial solvers' subspace.

### Behaviour changes

- `fpm[1]` has an effect: 1 prints a summary of each solve and `-k` appends it to
  `feastk.log`. `feast_set_defaults!` now defaults to `print_level = 0`.
- Ctrl-C stops a solve. Drivers used to catch the interrupt and return
  `info = 8`.
- Solvers keep the state of their loop out of the caller's `fpm`, so concurrent
  solves can share one vector.
- Setting `fpm[13]`, `fpm[14]`, `fpm[40]` or `fpm[43]` logs a warning, because the
  Fortran FEAST features behind them are not implemented.
- General solvers need spare columns in `M0` to show that nothing is missing, and
  end as `info = 5` when these run out. Leave two or more, and about ten for a
  strongly non-normal matrix with many eigenvalues close outside the contour.
- General banded drivers (`feast_gbev!` and relatives) need `2ka+1` rows and
  reject upper-only storage.
- Zolotarev quadrature is restricted to its tabulated counts (1-8, 10, 12,
  16); other counts throw instead of using a broken fallback.
- An empty region beside more eigenvalues than `M0` columns can end as
  `info = 2` or `5` with `M = 0` instead of `info = 0`. This happens hard
  against a cluster on the real axis, or beside an eigenvalue just outside a
  complex contour near a node. The solver cannot tell such a region from one
  whose eigenvalues it has not reached; increase `M0`.
- `feast(A, sparse(B), interval; backend=:threads)` solves instead of throwing.
- `mixed_precision=true` densifies banded structured matrices and still
  rejects sparse storage.
- A failing matrix-free solver callback logs a warning instead of silently
  returning `info = 8`. A built-in iterative solver that does not converge ends
  the solve as `info = 5`; it used to log a warning and go on.
- Custom callbacks passed to the matrix-free drivers still receive `B*X`.
  Solvers made by `create_iterative_solver` receive warm-started right-hand
  sides; `warm_start=false` restores `B*X`.

### Other fixes

- MPI is detected automatically again when `FEASTKIT_ENABLE_MPI=true`, MPI is
  loaded and initialized; the check used to run before the extension loaded,
  so it never succeeded. Calling an MPI entry point without `using MPI` now
  says what to load.
- Added `FeastLinearOperator`, an unambiguous alias for `LinearOperator` when
  LinearOperators.jl is also loaded.
- `ParallelFeastState` accepts the unset contour count of `feastinit().fpm`.
- `pfeast_rci_benchmark` reports the number of integration points its runs
  use; it printed 0.
- `feast_inside_gcontour` treats an unset `fpm[19]` as no rotation; it rotated
  elliptic regions by -111 degrees.
- `feast_scsrgv_iterative!` honours `max_iter`, which it ignored.
- Fixed the README examples, which are now executed by the test suite together
  with the example scripts; documented the differences from Fortran FEAST.
- Removed the unused SharedArrays dependency.
- `feast_memory_estimate` no longer overflows for very large problems.
- `feast_contour` and `feast_gcontour` validate `fpm[16]` and `fpm[18]`;
  `feast_gcontour` rejects Zolotarev, which is defined for intervals only.
- `feast_inside_contourx` tests the polygon through the nodes; it accepted
  points in the notches of a concave contour (anywhere in the nodes' convex
  hull). It rejects a contour with no nodes.

### Earlier unreleased changes

- Reuse GMRES workspaces across contour nodes and sweeps; reuse matrix-free
  BiCGSTAB workspaces across right-hand sides and shifts.
- Default inner tolerances in general, complex-symmetric, banded,
  matrix-free, and complex MPI solves (now `1e-3` on warm-started solves, see
  above); explicit tolerances remain fixed.
- Add serial/matrix-free `initial_subspace` warm starts, opt-in
  `subspace_size=:auto` with `max_subspace_size`, and full-contour count estimation.
- Add opt-in dense serial mixed precision with Float64 residual checks and
  fallback. `fpm[42]` now defaults to 0; unsupported drivers reject 1.

- Added named high-level solver controls, direct full-contour overloads, and
  readable result aliases and status messages.
- Added optional `check=true` to `eigvals_feast` and `eigen_feast`.
- Corrected threaded projection, generalized residual scaling, rectangle
  membership near corners, and worker-local distributed factorizations.
- Updated the web documentation and executable examples to match these APIs.

## Release history

See [GitHub releases](https://github.com/subhk/FeastKit.jl/releases) and
[version tags](https://github.com/subhk/FeastKit.jl/tags) for published versions.
The package version is defined in `Project.toml`; this section does not imply
that the unreleased changes above are already in a registry release.
