#include "metreon/MLIR/MosaicTPUSupport.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Verifier.h"

namespace metreon {

void loadMosaicTPURequiredDialects(mlir::MLIRContext &context) {
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<mlir::math::MathDialect>();
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::vector::VectorDialect>();
}

mlir::LogicalResult verifyMosaicTPUStructuralBaseline(mlir::ModuleOp module) {
  if (mlir::failed(mlir::verify(module))) return mlir::failure();

  bool valid = true;
  module.walk([&](mlir::Operation *op) {
    const llvm::StringRef ns = op->getName().getDialectNamespace();
    if (ns == "cf") {
      op->emitError(
          "mosaic_tpu_v1 requires pure structured scf control flow; "
          "unstructured cf branch operations are forbidden");
      valid = false;
    } else if (ns == "gpu" || ns == "nvvm" || ns == "rocdl") {
      op->emitError("mosaic_tpu_v1 forbids GPU SIMT dialect operations (`")
          << ns << "`)";
      valid = false;
    }
  });
  return mlir::success(valid);
}

} // namespace metreon
