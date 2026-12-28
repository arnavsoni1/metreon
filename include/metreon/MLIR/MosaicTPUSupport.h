#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"

namespace metreon {

/// Loads the standard MLIR dialects required by the `mosaic_tpu_v1` handoff
/// contract (`func`, `scf`, `arith`, `math`, `memref`, `vector`).
void loadMosaicTPURequiredDialects(mlir::MLIRContext &context);

/// Verifies that an MLIR module satisfies the `mosaic_tpu_v1` structural
/// target-separation baseline: zero `cf` unstructured branches and zero GPU
/// SIMT (`gpu`, `nvvm`, `rocdl`) operations.
mlir::LogicalResult verifyMosaicTPUStructuralBaseline(mlir::ModuleOp module);

} // namespace metreon
