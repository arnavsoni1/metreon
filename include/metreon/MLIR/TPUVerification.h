#pragma once

#include "metreon/GraphIR/Graph.h"
#include "metreon/MLIR/StaticArenaPlanner.h"
#include "metreon/Verification/TPUProfile.h"
#include "metreon/Verification/TPUVerification.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"

#include <vector>

namespace metreon {

// Phase TPU-2 / G7: Pre-erasure TPU verification and device-side drop/arena
// elaboration in Metreon MLIR:
//   1. Runs GraphIR Gates T1-T4 (`verifyTPUModule`) fail-closed; emits MLIR
//      diagnostics and returns failure on any violation.
//   2. Imports nominal `Tpu::*` contexts via `importGraphIRContexts` and lowers
//      all `Tpu::*` procedures and kernels into live pre-erasure MLIR CFG
//      `func::FuncOp` bodies using `metreon.tpu_intrinsic` ops carrying
//      ownership, scope, auto-await (`wait_kind = "tpu::wait_dma"`),
//      per-semaphore DMA loan, tile-shape, and dtype metadata.
//   3. Runs `elaborateMetreonDrops` to materialize deterministic `tpu::wait_dma`
//      auto-awaits (including on early returns and Class 2 abortive unwinds)
//      and early/scope-exit `tpu::free_vmem` / `tpu::free_smem` / `tpu::free_hbm`
//      drops, then certifies drop/loan safety via
//      `verifyElaboratedOwnershipAndDrops`.
//   4. When `enableArenaPlanning` is true, runs `planStaticSlabArenas` to pack
//      disjoint `(8, 128)`-aligned VMEM and 64B-aligned SMEM tiles into static
//      slabs (`tpu::vmem_slab_slice` / `tpu::smem_slab_slice`) and certifies
//      pairwise disjointness plus hard target VMEM/SMEM capacity ceilings via
//      `verifyStaticSlabDisjointness(..., profile.vmemBytes, profile.smemBytes)`.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> importAndVerifyTPUExecution(
    const graphir::Module &source,
    mlir::MLIRContext &context,
    const verification::TPUTargetProfile &profile = verification::tpuV5eProfile(),
    bool enableArenaPlanning = true,
    verification::TPUVerificationReport *outReport = nullptr,
    std::vector<SlabPlanSummary> *outArenaSummaries = nullptr);

} // namespace metreon
