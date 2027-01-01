#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <vector>

namespace metreon {

enum class UpstreamMosaicOptStatus {
  SkippedToolNotFound,
  Passed,
  Failed,
};

struct UpstreamMosaicOptResult {
  UpstreamMosaicOptStatus status = UpstreamMosaicOptStatus::SkippedToolNotFound;
  std::string toolPath;
  std::vector<std::string> passArgs;
  int exitCode = 0;
  std::string output;
  std::string diagnostics;
};

/// Loads the standard MLIR dialects required by the `mosaic_tpu_v1` handoff
/// contract (`tpu`, `func`, `scf`, `arith`, `math`, `memref`, `vector`).
void loadMosaicTPURequiredDialects(mlir::MLIRContext &context);

/// Verifies that an MLIR module satisfies the `mosaic_tpu_v1` structural
/// target-separation baseline: zero `metreon`, zero `cf` unstructured branches,
/// zero GPU SIMT (`gpu`, `nvvm`, `rocdl`) operations, and zero direct HBM /
/// semaphore_mem loads or stores.
mlir::LogicalResult verifyMosaicTPUStructuralBaseline(mlir::ModuleOp module);

/// Tier 2 optional external JAX/OpenXLA Mosaic compatibility harness:
/// invokes `METREON_MOSAIC_TPU_OPT` (or `optBinaryOverride`) with
/// `--canonicalize-mosaic --infer-memref-layout --apply-vector-layout` on
/// `mosaicMlir`. Returns `SkippedToolNotFound` honestly when no external
/// `mosaic-opt` binary is installed.
UpstreamMosaicOptResult runUpstreamMosaicOptVerification(
    llvm::StringRef mosaicMlir,
    llvm::StringRef optBinaryOverride = {});

} // namespace metreon
