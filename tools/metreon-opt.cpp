#include "metreon/MLIR/Dialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#if defined(METREON_ENABLE_MOSAIC_TPU) && METREON_ENABLE_MOSAIC_TPU
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/MLIR/TPULowering.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/PassRegistry.h"
#endif
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<metreon::MetreonDialect>();
  registry.insert<mlir::LLVM::LLVMDialect>();
  registry.insert<mlir::NVVM::NVVMDialect, mlir::ROCDL::ROCDLDialect, mlir::memref::MemRefDialect, mlir::cf::ControlFlowDialect>();
  registry.insert<mlir::affine::AffineDialect, mlir::arith::ArithDialect,
      mlir::func::FuncDialect, mlir::gpu::GPUDialect, mlir::scf::SCFDialect, mlir::ub::UBDialect>();
#if defined(METREON_ENABLE_MOSAIC_TPU) && METREON_ENABLE_MOSAIC_TPU
  registry.insert<metreon::tpu::MosaicTPUDialect,
                  mlir::vector::VectorDialect, mlir::math::MathDialect>();
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return metreon::createMetreonResourceToTPUMemRefPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return metreon::createMetreonToMosaicTPUPass();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return metreon::createMetreonTPUPipelineLoweringPass();
  });
#endif
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Metreon semantic MLIR inspector\n", registry));
}
