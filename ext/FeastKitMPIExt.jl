# MPI.jl package extension.
#
# The MPI drivers distribute contour points across ranks. They are only useful
# on a cluster, so MPI is a weak dependency: `using MPI` alongside FeastKit
# activates this extension and gives the `mpi_feast*` entry points their
# methods. Without it those names exist but have no methods, and every internal
# call site is gated by `_mpi_backend_ready`, which stays false.
module FeastKitMPIExt

using FeastKit
using MPI
using LinearAlgebra
using SparseArrays
using Printf

# Solver internals the MPI drivers build on. Imported explicitly so that a
# rename in the parent module fails loudly here rather than silently falling
# back to a different binding.
import FeastKit: MPIFeastState, FeastResult, FeastGeneralResult,
                 FeastWorkspaceReal, FeastParameters, _PFeastUncachedFactors, _pfeast_local_projection!,
                 Feast_SUCCESS, Feast_ERROR_LAPACK, Feast_ERROR_NO_CONVERGENCE,
                 feastinit!, feastdefault!, feast_tolerance,
                 feast_contour, feast_gcontour, feast_inside_contour,
                 feast_residual!, feast_sort!, feast_sort_general!,
                 check_feast_srci_input, check_feast_grci_input,
                 _feast_projection_basis!, _feast_symmetric_part!,
                 _feast_exit_info, _feast_report, _feast_scaled_residual, _feast_interval_quotient,
                 _feast_residual_scale, _feast_default_residual_scale,
                 _feast_spectral_scale!, _feast_residual_floor,
                 _feast_screen_spurious!, _feast_compact_pairs!, _feast_general_converged, _feast_interval_converged,
                 _FeastSearch, _feast_start_search!, _feast_follow_probes!, _feast_probes_explained,
                 _feast_mark_converged!, _feast_next_trial!,
                 _FeastRitzBlock, _feast_ritz_block, _feast_sweep_block!,
                 feast_inside_gcontour, _feast_inside_custom_contour,
                 _feast_region_looks_empty, _feast_max_filter_gain,
                 _feast_filter_offset, _feast_region_boundary,
                 _FEAST_SPURIOUS_MIN_LOOPS,
                 _feast_complete_hermitian_contour,
                 _feast_reorder_by_interval!, _feast_reorder_by_gcontour!,
                 _feast_seeded_subspace!, _feast_seeded_subspace_complex!,
                 _feast_krylov_workspace, _feast_inner_tol,
                 FEAST_KRYLOV_AVAILABLE,
                 feast_get_custom_contour,
                 _ensure_feast_parameters,
                 mpi_available, feast, feast_parallel_info

# Entry points this extension implements.
import FeastKit: _mpi_initialized, _mpi_finalized, _mpi_world_comm, _mpi_comm_rank, _mpi_comm_size,
                 _mpi_auto_sizing, _mpi_prepare_inputs,
                 mpi_feast, mpi_feast_general, feast_hybrid,
                 mpi_feast_sygv!, mpi_feast_scsrgv!,
                 mpi_feast_heev!, mpi_feast_hegv!, mpi_feast_geev!, mpi_feast_gegv!,
                 mpi_feast_hcsrev!, mpi_feast_hcsrgv!,
                 mpi_feast_gcsrev!, mpi_feast_gcsrgv!,
                 mpi_feast_available, mpi_feast_init, mpi_feast_finalize,
                 mpi_feast_benchmark

_mpi_initialized() = MPI.Initialized() && !MPI.Finalized()
_mpi_finalized() = MPI.Finalized()
_mpi_world_comm() = MPI.COMM_WORLD
_mpi_comm_rank(comm) = MPI.Comm_rank(comm)
_mpi_comm_size(comm) = MPI.Comm_size(comm)

include(joinpath(@__DIR__, "..", "src", "parallel", "feast_mpi.jl"))
include(joinpath(@__DIR__, "..", "src", "parallel", "feast_mpi_interface.jl"))

end # module
