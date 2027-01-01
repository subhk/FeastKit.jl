# FeastKit is organized as a small public facade over solver kernels that mirror
# FEAST's dense, sparse, banded, RCI, matrix-free, and parallel entry points.
module FeastKit

# Public exports are grouped by user-facing layer so new wrappers can be added
# next to the storage/backend family they belong to.
export feastinit, feastinit!, feastinit_driver, feastdefault!
export feast_srci!, feast_srcix!, feast_hrci!, feast_hrcix!, feast_grci!, feast_grcix!
export ifeast_srci!, ifeast_hrci!, ifeast_grci!
export feast_contour, feast_gcontour, feast_customcontour
export feast_circle, feast_ellipse, feast_rectangle
export feast, feast_general, feast_matvec, feast_banded, feast_set_defaults!, feast_clear_all_contours!
export feast_parallel, pfeast_srci!, ParallelFeastState
export pfeast_sygv!, pfeast_scsrgv!, pfeast_compute_all_contour_points!, pfeast_show_distribution
export mpi_feast, mpi_feast_general, feast_hybrid, MPIFeastState
export mpi_feast_heev!, mpi_feast_hegv!, mpi_feast_geev!, mpi_feast_gegv!
export mpi_feast_hcsrev!, mpi_feast_hcsrgv!, mpi_feast_gcsrev!, mpi_feast_gcsrgv!
export feast_summary, feast_validate_interval, feast_estimate_count
export check_feast_srci_input, feast_inside_contour, feast_inside_gcontour
export feast_name, feast_memory_estimate
export full_to_banded, full_to_general_banded, banded_to_full, feast_banded_info
export distribute_contour_points
# Dense matrix solver exports
export feast_sygv!, feast_sygvx!, feast_syev!, feast_syevx!,
       difeast_sygv!, difeast_syev!
export feast_heev!, feast_heevx!, feast_hegv!, feast_hegvx!,
       zifeast_heev!, zifeast_hegv!
export feast_gegv!, feast_gegvx!, feast_geev!, feast_geevx!,
       feast_geev_complex_sym!, feast_gegv_complex_sym!,
       zifeast_gegv!, zifeast_geev!
export feast_pep!, feast_gepev!, feast_gepevx!, feast_hepev!, feast_hepevx!,
       feast_sypev!, feast_sypevx!, feast_srcipev!, feast_srcipevx!,
       feast_grcipev!, feast_grcipevx!
export sifeast_sypev!, difeast_sypev!, sifeast_sypevx!, difeast_sypevx!,
       sifeast_srcipev!, difeast_srcipev!, sifeast_srcipevx!, difeast_srcipevx!
export cifeast_gepev!, zifeast_gepev!, cifeast_gepevx!, zifeast_gepevx!,
       cifeast_hepev!, zifeast_hepev!, cifeast_hepevx!, zifeast_hepevx!,
       cifeast_grcipev!, zifeast_grcipev!, cifeast_grcipevx!, zifeast_grcipevx!
# Sparse matrix solver exports
export feast_scsrgv!, feast_scsrgvx!, feast_scsrev!, feast_scsrevx!,
       feast_scsrgv_iterative!, difeast_scsrgv!, difeast_scsrgvx!
export feast_hcsrev!, feast_hcsrevx!, feast_hcsrgv!, feast_hcsrgvx!,
       zifeast_hcsrev!, zifeast_hcsrevx!, zifeast_hcsrgv!, zifeast_hcsrgvx!,
       feast_gcsrgv!, feast_gcsrgvx!, zifeast_gcsrgv!, zifeast_gcsrgvx!,
       feast_scsrgv_complex!, feast_scsrgvx_complex!, feast_scsrev_complex!, feast_scsrevx_complex!,
       zifeast_scsrgv_complex!, zifeast_scsrgvx_complex!, zifeast_scsrev_complex!, zifeast_scsrevx_complex!
export feast_gcsrev!, feast_gcsrevx!, zifeast_gcsrev!, zifeast_gcsrevx!
export feast_scsrpev!, feast_scsrpevx!, feast_hcsrpev!, feast_hcsrpevx!
export feast_gcsrpev!, feast_gcsrpevx!
export sifeast_scsrpev!, difeast_scsrpev!, sifeast_scsrpevx!, difeast_scsrpevx!,
       cifeast_hcsrpev!, zifeast_hcsrpev!, cifeast_hcsrpevx!, zifeast_hcsrpevx!,
       cifeast_gcsrpev!, zifeast_gcsrpev!, cifeast_gcsrpevx!, zifeast_gcsrpevx!
# Banded matrix solver exports
export feast_sbgv!, feast_sbgvx!, feast_sbev!, feast_sbevx!,
       difeast_sbgv!, difeast_sbev!
export feast_hbev!, feast_hbevx!, feast_hbgv!, feast_hbgvx!,
       zifeast_hbev!, zifeast_hbgv!
export feast_gbgv!, feast_gbgvx!, feast_gbev!, feast_gbevx!,
       feast_sbgv_complex!, feast_sbgvx_complex!, feast_sbev_complex!, feast_sbevx_complex!,
       zifeast_gbgv!, zifeast_gbev!, zifeast_sbgv_complex!, zifeast_sbev_complex!
# FEAST-compatible precision-prefixed aliases
export sfeast_syev!, dfeast_syev!, sfeast_sygv!, dfeast_sygv!,
       sfeast_syevx!, dfeast_syevx!, sfeast_sygvx!, dfeast_sygvx!,
       sfeast_sypev!, dfeast_sypev!, sfeast_sypevx!, dfeast_sypevx!,
       sfeast_srcipev!, dfeast_srcipev!, sfeast_srcipevx!, dfeast_srcipevx!,
       sfeast_scsrev!, dfeast_scsrev!, sfeast_scsrgv!, dfeast_scsrgv!,
       sfeast_scsrevx!, dfeast_scsrevx!, sfeast_scsrgvx!, dfeast_scsrgvx!,
       sfeast_scsrpev!, dfeast_scsrpev!, sfeast_scsrpevx!, dfeast_scsrpevx!,
       sfeast_sbev!, dfeast_sbev!, sfeast_sbgv!, dfeast_sbgv!,
       sfeast_sbevx!, dfeast_sbevx!, sfeast_sbgvx!, dfeast_sbgvx!
export cfeast_heev!, zfeast_heev!, cfeast_hegv!, zfeast_hegv!,
       cfeast_heevx!, zfeast_heevx!, cfeast_hegvx!, zfeast_hegvx!,
       cfeast_geev!, zfeast_geev!, cfeast_gegv!, zfeast_gegv!,
       cfeast_geevx!, zfeast_geevx!, cfeast_gegvx!, zfeast_gegvx!,
       cfeast_gepev!, zfeast_gepev!, cfeast_gepevx!, zfeast_gepevx!,
       cfeast_hepev!, zfeast_hepev!, cfeast_hepevx!, zfeast_hepevx!,
       cfeast_grcipev!, zfeast_grcipev!, cfeast_grcipevx!, zfeast_grcipevx!,
       cfeast_hcsrev!, zfeast_hcsrev!, cfeast_hcsrgv!, zfeast_hcsrgv!,
       cfeast_hcsrevx!, zfeast_hcsrevx!, cfeast_hcsrgvx!, zfeast_hcsrgvx!,
       cfeast_scsrev!, zfeast_scsrev!, cfeast_scsrgv!, zfeast_scsrgv!,
       cfeast_scsrevx!, zfeast_scsrevx!, cfeast_scsrgvx!, zfeast_scsrgvx!,
       cfeast_gcsrev!, zfeast_gcsrev!, cfeast_gcsrgv!, zfeast_gcsrgv!,
       cfeast_gcsrevx!, zfeast_gcsrevx!, cfeast_gcsrgvx!, zfeast_gcsrgvx!,
       cfeast_hcsrpev!, zfeast_hcsrpev!, cfeast_hcsrpevx!, zfeast_hcsrpevx!,
       cfeast_gcsrpev!, zfeast_gcsrpev!, cfeast_gcsrpevx!, zfeast_gcsrpevx!,
       cfeast_hbev!, zfeast_hbev!, cfeast_hbgv!, zfeast_hbgv!,
       cfeast_hbevx!, zfeast_hbevx!, cfeast_hbgvx!, zfeast_hbgvx!,
       cfeast_sbev!, zfeast_sbev!, cfeast_sbgv!, zfeast_sbgv!,
       cfeast_sbevx!, zfeast_sbevx!, cfeast_sbgvx!, zfeast_sbgvx!,
       cfeast_gbev!, zfeast_gbev!, cfeast_gbgv!, zfeast_gbgv!,
       cfeast_gbevx!, zfeast_gbevx!, cfeast_gbgvx!, zfeast_gbgvx!
export psfeast_syev!, pdfeast_syev!, psfeast_sygv!, pdfeast_sygv!,
       psfeast_scsrev!, pdfeast_scsrev!, psfeast_scsrgv!, pdfeast_scsrgv!,
       psfeast_srci!, pdfeast_srci!
export pcfeast_heev!, pzfeast_heev!, pcfeast_hegv!, pzfeast_hegv!,
       pcfeast_geev!, pzfeast_geev!, pcfeast_gegv!, pzfeast_gegv!,
       pcifeast_heev!, pzifeast_heev!, pcifeast_hegv!, pzifeast_hegv!,
       pcifeast_geev!, pzifeast_geev!, pcifeast_gegv!, pzifeast_gegv!
export pcfeast_hcsrev!, pzfeast_hcsrev!, pcfeast_hcsrgv!, pzfeast_hcsrgv!,
       pcfeast_gcsrev!, pzfeast_gcsrev!, pcfeast_gcsrgv!, pzfeast_gcsrgv!,
       pcifeast_hcsrev!, pzifeast_hcsrev!, pcifeast_hcsrgv!, pzifeast_hcsrgv!,
       pcifeast_gcsrev!, pzifeast_gcsrev!, pcifeast_gcsrgv!, pzifeast_gcsrgv!
export Feast_SUCCESS, Feast_ERROR_N, Feast_ERROR_M0, Feast_ERROR_EMIN_EMAX,
       Feast_ERROR_EMID_R, Feast_ERROR_NO_CONVERGENCE, Feast_ERROR_MEMORY,
       Feast_ERROR_INTERNAL, Feast_ERROR_LAPACK, Feast_ERROR_FPM
export Feast_RCI_INIT, Feast_RCI_DONE, Feast_RCI_FACTORIZE, Feast_RCI_SOLVE,
       Feast_RCI_FACTORIZE_T, Feast_RCI_SOLVE_T, Feast_RCI_SOLVE_TRANSPOSE,
       Feast_RCI_MULT_A, Feast_RCI_MULT_A_H, Feast_RCI_MULT_B, Feast_RCI_MULT_B_H,
       Feast_RCI_BIORTHOG, Feast_RCI_REDUCED_SYSTEM
export feast_sparse_info
export eigvals_feast, eigen_feast
export feast_parallel_info, feast_parallel_comparison
export determine_parallel_backend, mpi_available, feast_parallel_capabilities
export feast_with_backend, feast_serial
export FeastResult, FeastGeneralResult, FeastParameters, FeastWorkspaceReal, FeastWorkspaceComplex
export FeastSRCIState, FeastHRCIState, FeastGRCIState, FeastPolyRCIState
# Matrix-free interface exports
export MatrixFreeOperator, MatrixVecFunction, LinearOperator, FeastLinearOperator
export feast_matfree_srci!, feast_matfree_grci!
export feast_contour_expert, feast_contour_custom_weights!, feast_rational_expert,
       feast_rational, feast_rationalx, feast_grational, feast_grationalx,
       feast_distribution_type
export feast_polynomial, create_iterative_solver, allocate_matfree_workspace

using LinearAlgebra
using SparseArrays
using Distributed
using FastGaussQuadrature

# Krylov is an optional dependency, wired in by the FeastKitKrylovExt package
# extension. Direct FEAST paths work without it; iterative (IFEAST) variants
# check this flag before asking for a GMRES-based solve. The extension flips it
# in its own __init__.
const FEAST_KRYLOV_AVAILABLE = Ref(false)

# Internal seam the Krylov extension fills in. Keeping the parent module free of
# Krylov types means the iterative call sites do not have to know about the
# solver's stats objects: each of these returns whether the solve converged.
function _feast_gmres end
function _feast_gmres_workspace end
function _feast_gmres! end
function _feast_gmres_solution end
function _feast_bicgstab end
function _feast_bicgstab_workspace end
function _feast_bicgstab! end
function _feast_bicgstab_solution end

# MPI is likewise optional, provided by FeastKitMPIExt. Availability is decided
# at call time by `mpi_available`, so loading FeastKit never starts MPI.
# MPI_AVAILABLE[] = true opts into automatic selection of a live MPI runtime.
const MPI_AVAILABLE = Ref(false)
_mpi_extension_loaded() = Base.get_extension(@__MODULE__, :FeastKitMPIExt) !== nothing

# Include order follows the dependency graph: data types and parameter helpers
# first, kernel state machines next, storage-specific solvers after that, and
# high-level interfaces last once all implementation entry points are defined.
include("core/feast_types.jl")
include("core/feast_parameters.jl")
include("core/feast_tools.jl")
include("core/feast_contour_shapes.jl")
include("core/feast_aux.jl")
include("core/feast_initial_subspace.jl")
include("parallel/feast_mpi_stubs.jl")
include("core/feast_backend_policy.jl")
include("core/feast_backend_utils.jl")
include("kernel/feast_kernel.jl")
include("dense/feast_dense.jl")
include("sparse/feast_sparse.jl")
# Shared drivers over the RCI kernels for real symmetric and complex Hermitian
# problems. Included after both storage layers because they use the dense and
# sparse shifted-solve helpers.
include("core/feast_rci_drivers.jl")
include("core/feast_mixed_precision.jl")
include("banded/feast_banded.jl")
include("interfaces/feast_precision_aliases.jl")
include("parallel/feast_parallel.jl")
include("parallel/feast_parallel_rci.jl")
include("parallel/feast_parallel_comparison.jl")
include("interfaces/feast_options.jl")
include("interfaces/feast_preparation.jl")
include("interfaces/feast_auto_subspace.jl")
include("interfaces/feast_validation.jl")
include("parallel/feast_backend_execution.jl")
include("interfaces/feast_interfaces.jl")
include("interfaces/feast_banded_interface.jl")
include("interfaces/feast_polynomial_interface.jl")
include("matrixfree/operators.jl")
include("matrixfree/workspace.jl")
include("matrixfree/solvers.jl")
include("matrixfree/rci_drivers.jl")
include("interfaces/feast_matfree.jl")
include("matrixfree/polynomial.jl")
include("interfaces/feast_contour_interface.jl")
include("interfaces/feast_results.jl")
include("deprecations.jl")

# Entry points that exist without MPI but only gain methods from FeastKitMPIExt.
const _MPI_EXTENSION_FUNCTIONS = (:mpi_feast, :mpi_feast_general, :feast_hybrid,
    :mpi_feast_sygv!, :mpi_feast_scsrgv!, :mpi_feast_heev!, :mpi_feast_hegv!,
    :mpi_feast_geev!, :mpi_feast_gegv!, :mpi_feast_hcsrev!, :mpi_feast_hcsrgv!,
    :mpi_feast_gcsrev!, :mpi_feast_gcsrgv!, :mpi_feast_available, :mpi_feast_init,
    :mpi_feast_finalize, :mpi_feast_benchmark)

function __init__()
    # Calling an MPI driver before `using MPI` is a MethodError on a function
    # with no methods; say what to load instead of leaving a bare MethodError.
    if isdefined(Base.Experimental, :register_error_hint)
        Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
            f = exc.f
            # A keyword call records Core.kwcall and puts the function second.
            f === Core.kwcall && length(exc.args) >= 2 && (f = exc.args[2])
            f isa Function || return
            parentmodule(f) === FeastKit || return
            nameof(f) in _MPI_EXTENSION_FUNCTIONS || return
            _mpi_extension_loaded() && return
            print(io, "\n", nameof(f), " is provided by the MPI extension: run `using MPI` ",
                  "(and `MPI.Init()`) before calling it.")
        end
    end
    return nothing
end

end
