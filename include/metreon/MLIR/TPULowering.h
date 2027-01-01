#pragma once

#include "metreon/GraphIR/Graph.h"
#include "metreon/MLIR/StaticArenaPlanner.h"
#include "metreon/Verification/TPUProfile.h"
#include "metreon/Verification/TPUVerification.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace metreon {

// Physical ND tiled MemRef SoA bank in `#tpu.memory_space<hbm|vmem|smem|semaphore_mem>`.
struct TPUSoAFieldBank {
  std::string fieldName;
  mlir::Type elementType;
  std::vector<std::int64_t> tileShape; // empty for scalar fields, [M, N] for 2D tiles
  std::string memorySpace;             // "hbm", "vmem", "smem", "cmem", "semaphore_mem"
  bool isDmaSemaphore = false;
  bool isBarrierSemaphore = false;
  bool isDynamicStateTag = false;
  mlir::MemRefType memrefType;
};

// Complete ND tiled SoA layout derived for one TPU `(resource, pool)` in Stage 3A-TPU.
struct TPUResourceSoALayout {
  std::string resourceName;
  std::string poolSymbol;
  std::string soaPolicy;
  std::string memorySpace; // "hbm", "vmem", "smem", "cmem", "semaphore_mem"
  std::int64_t capacity = 1;
  std::vector<std::int64_t> tileShape;
  std::string accumulatorScope; // "tpu::mxu", "tpu::vreg", "tpu::vmem", "tpu::smem", or ""
  std::string accumulatorOp;    // "add", "mul", "min", "max", or ""
  bool usesDynamicStateTag = false;
  std::vector<std::string> stateOrder;
  std::vector<TPUSoAFieldBank> banks;
};

struct TPUResourceSoALayoutTable {
  std::vector<TPUResourceSoALayout> layouts;

  const TPUResourceSoALayout *findByPool(llvm::StringRef poolSymbol) const;
  const TPUResourceSoALayout *findByResource(llvm::StringRef resourceName) const;
};

struct MosaicTPULoweringOptions {
  verification::TPUTargetProfile profile = verification::tpuV5eProfile();
  bool useWaitDma2 = false;        // emit `tpu.wait_dma2` instead of `tpu.wait_dma`
  bool enableArenaPlanning = true; // run 2D `(8, 128)` interval-colored VMEM slab packing
};

// Summary of a software-pipelined double-buffered TPU pipeline lowered in TPU-4.
struct TPUPipelineScheduleSummary {
  std::string pipelineName;
  std::string entryFuncName;
  std::int64_t bufferCapacity = 2;
  std::int64_t tripCount = 0;
  std::int64_t seededCredits = 0;
  bool usesMXUMatmul = false;
  bool usesCreditSemaphore = false;
  bool hasPrologue = false;
  bool hasSteadyStateLoop = false;
  bool hasEpilogue = false;
  std::vector<std::int64_t> tileShape;
};

// Stage 3A-TPU (`MetreonResourceToTPUMemRefPass`):
//   Lowers TPU `metreon.resource` + `metreon.resource_pool` declarations and
//   `!metreon.resource<@R::@S, ...>` handles into ND tiled Structure-of-Arrays
//   `memref` banks in `#tpu.memory_space<hbm|vmem|smem|semaphore_mem>` (with
//   `tpu.sem_alloc` for `own event<tpu::LocalDma|RemoteDma>` fields) and
//   attaches `metreon.tpu_soa_layouts` metadata for Stage 3B-TPU.
mlir::LogicalResult lowerMetreonResourcesToTPUMemRefSoA(
    mlir::ModuleOp module, TPUResourceSoALayoutTable *outLayout = nullptr);

std::unique_ptr<mlir::Pass> createMetreonResourceToTPUMemRefPass();

// Stage 3B-TPU (`MetreonToMosaicTPUPass`):
//   Consumes a verified pre-erasure TPU Metreon MLIR module (optionally after
//   Stage 3A-TPU `metreon.tpu_soa_layouts`) and lowers:
//     1. TPU resource constructs, field extracts/updates, drops, inline and
//        binding-backed transitions (`tpu_dma_issue`, `tpu_dma_wait`,
//        `tpu_matmul`, `accumulator_commit`), and TPU accumulators
//        (`tpu::mxu`, `tpu::vreg`, `tpu::vmem`, `tpu::smem`) to pure `scf` +
//        `vector` + `math` + `arith` + `memref` + `tpu.*` (zero GPU atomics).
//     2. `metreon.tpu_intrinsic` VMEM/SMEM static slabs (`memref.alloca` +
//        `memref.view`), DMAs (`tpu.sem_alloc`, `tpu.enqueue_dma`,
//        `tpu.wait_dma`/`tpu.wait_dma2`), semaphores (`tpu.sem_signal`/
//        `tpu.sem_wait`), slicing (`tpu.memref_slice`), VPU loads/stores/math
//        (`tpu.vector_load`/`store`, `vector.multi_reduction`, `math.exp`/
//        `rsqrt`/`tanh`/`fma`, `tpu.transpose`/`relayout`/`rotate`/`iota`/
//        `repeat`/`bitcast_vreg`), and MXU matmul (`tpu.matmul`).
//     3. Any residual `cf` branches into pure `scf`, attaches `mosaic_tpu_v1`
//        entry attributes (`tpu.core_type`, `tpu.iteration_bounds`,
//        `tpu.dimension_semantics`, `tpu.window_params`), and erases all
//        `MetreonDialect` ops and `metreon.*` attributes.
mlir::LogicalResult lowerMetreonToMosaicTPU(
    mlir::ModuleOp module, const MosaicTPULoweringOptions &options = {});

std::unique_ptr<mlir::Pass> createMetreonToMosaicTPUPass(
    const MosaicTPULoweringOptions &options = {});

// Phase TPU-4 Software-Pipelined Double-Buffering (`TPUPipelineLowering`):
//   Lowers verified credit-seeded `C >= 2` TPU ping-pong pipelines into fused
//   Mosaic TPU `func.func` kernels with explicit 3-phase software-pipelined
//   double-buffering (prologue `enqueue_dma` slot 0 -> steady-state `scf.for`
//   with guarded lookahead `enqueue_dma` `slot ^ 1` + `wait_dma`/`wait_dma2`
//   `slot` + `tpu.matmul`/VPU compute -> epilogue writeback + semaphore drain)
//   and complete Pallas/Mosaic `BlockSpec` `tpu.window_params`,
//   `tpu.iteration_bounds`, and `tpu.dimension_semantics` entry metadata.
mlir::LogicalResult lowerTPUPingPongPipelines(
    const graphir::Module &source,
    mlir::ModuleOp module,
    const MosaicTPULoweringOptions &options = {},
    std::vector<TPUPipelineScheduleSummary> *outSchedules = nullptr);

// Structural MLIR pass that normalizes and validates `mosaic_tpu_v1`
// `BlockSpec` entry attributes (`tpu.window_params`, `tpu.iteration_bounds`,
// `tpu.dimension_semantics`) on Mosaic TPU functions.
std::unique_ptr<mlir::Pass> createMetreonTPUPipelineLoweringPass(
    const MosaicTPULoweringOptions &options = {});

// End-to-End Mosaic TPU Pipeline (Verify-Before-Erase):
//   1. Runs TPU-2 verification gates `T1`-`T4` (`importAndVerifyTPUExecution`:
//      memory/context authority, DMA loans & unwind auto-await, `(8, 128)`
//      tiling & VMEM/SMEM capacity ceilings, ping-pong PACT & semaphores).
//      Fails closed before any semantic erasure or target lowering.
//   2. Imports live TPU MLIR bodies + TPU resource/pool contracts carrying
//      TPU-2's interval-colored slab offsets and auto-await boundaries.
//   3. Runs Stage 3A-TPU (`lowerMetreonResourcesToTPUMemRefSoA`).
//   4. Runs Stage 3B-TPU (`lowerMetreonToMosaicTPU`).
//   5. Runs Phase TPU-4 (`lowerTPUPingPongPipelines`) for credit-seeded `C >= 2`
//      TPU ping-pong pipelines and certifies `verifyMosaicTPUStructuralBaseline`
//      (zero `MetreonDialect`, zero `cf`, zero SIMT ops, zero direct HBM access).
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> compileGraphIRToMosaicTPU(
    const graphir::Module &source,
    mlir::MLIRContext &context,
    const MosaicTPULoweringOptions &options = {},
    verification::TPUVerificationReport *outReport = nullptr,
    TPUResourceSoALayoutTable *outResourceLayouts = nullptr,
    std::vector<SlabPlanSummary> *outArenaSummaries = nullptr,
    std::vector<TPUPipelineScheduleSummary> *outPipelineSchedules = nullptr);

} // namespace metreon
