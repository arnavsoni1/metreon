#include "metreon/MLIR/MosaicTPUSupport.h"
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/Verification/Toolchain.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

namespace metreon {

void loadMosaicTPURequiredDialects(mlir::MLIRContext &context) {
  context.getOrLoadDialect<metreon::tpu::MosaicTPUDialect>();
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
  auto checkNotHbmOrSem = [&](mlir::Operation *op, mlir::Type ty,
                              llvm::StringRef opLabel) {
    auto mr = mlir::dyn_cast<mlir::MemRefType>(ty);
    if (!mr) return;
    if (auto sp = mlir::dyn_cast_or_null<metreon::tpu::MemorySpaceAttr>(
            mr.getMemorySpace())) {
      if (sp.getValue() == metreon::tpu::MemorySpace::hbm ||
          sp.getValue() == metreon::tpu::MemorySpace::semaphore_mem) {
        op->emitError("mosaic_tpu_v1 forbids direct `")
            << opLabel << "` on `#tpu.memory_space<"
            << metreon::tpu::stringifyMemorySpace(sp.getValue()) << ">`";
        valid = false;
      }
    }
  };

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
    } else if (ns == "metreon") {
      op->emitError(
          "mosaic_tpu_v1 post-lowering module must have zero residual "
          "`metreon` dialect operations");
      valid = false;
    }
    if (auto ld = mlir::dyn_cast<mlir::memref::LoadOp>(op))
      checkNotHbmOrSem(op, ld.getMemRefType(), "memref.load");
    if (auto st = mlir::dyn_cast<mlir::memref::StoreOp>(op))
      checkNotHbmOrSem(op, st.getMemRefType(), "memref.store");
    if (auto vld = mlir::dyn_cast<mlir::vector::LoadOp>(op))
      checkNotHbmOrSem(op, vld.getMemRefType(), "vector.load");
    if (auto vst = mlir::dyn_cast<mlir::vector::StoreOp>(op))
      checkNotHbmOrSem(op, vst.getMemRefType(), "vector.store");
  });
  return mlir::success(valid);
}

UpstreamMosaicOptResult runUpstreamMosaicOptVerification(
    llvm::StringRef mosaicMlir, llvm::StringRef optBinaryOverride) {
  UpstreamMosaicOptResult result;
  result.passArgs = {"--canonicalize-mosaic", "--infer-memref-layout",
                     "--apply-vector-layout"};

  std::string toolPath = optBinaryOverride.str();
  if (toolPath.empty() && verification::toolchain::mosaicTpuOptPath != nullptr) {
    toolPath = verification::toolchain::mosaicTpuOptPath;
  }
  result.toolPath = toolPath;
  if (toolPath.empty() || !llvm::sys::fs::can_execute(toolPath)) {
    result.status = UpstreamMosaicOptStatus::SkippedToolNotFound;
    result.diagnostics =
        "external `mosaic-opt` not installed; Mosaic TPU handoff remains "
        "verified at the `mosaic_tpu_v1` boundary (contract-only downstream)";
    return result;
  }

  llvm::SmallString<256> inPath, outPath, errPath;
  int inFd = -1, outFd = -1, errFd = -1;
  if (auto ec = llvm::sys::fs::createTemporaryFile("metreon-mosaic-in", "mlir",
                                                   inFd, inPath)) {
    result.status = UpstreamMosaicOptStatus::Failed;
    result.exitCode = -1;
    result.diagnostics = "cannot create temp input file: " + ec.message();
    return result;
  }
  if (auto ec = llvm::sys::fs::createTemporaryFile("metreon-mosaic-out", "mlir",
                                                   outFd, outPath)) {
    llvm::sys::fs::remove(inPath);
    result.status = UpstreamMosaicOptStatus::Failed;
    result.exitCode = -1;
    result.diagnostics = "cannot create temp output file: " + ec.message();
    return result;
  }
  if (auto ec = llvm::sys::fs::createTemporaryFile("metreon-mosaic-err", "log",
                                                   errFd, errPath)) {
    llvm::sys::fs::remove(inPath);
    llvm::sys::fs::remove(outPath);
    result.status = UpstreamMosaicOptStatus::Failed;
    result.exitCode = -1;
    result.diagnostics = "cannot create temp stderr file: " + ec.message();
    return result;
  }

  {
    llvm::raw_fd_ostream inOs(inFd, /*shouldClose=*/true);
    inOs << mosaicMlir;
    inOs.flush();
  }
  {
    llvm::raw_fd_ostream outClose(outFd, /*shouldClose=*/true);
    llvm::raw_fd_ostream errClose(errFd, /*shouldClose=*/true);
  }

  llvm::SmallVector<llvm::StringRef> args;
  args.push_back(toolPath);
  for (const auto &flag : result.passArgs) args.push_back(flag);
  args.push_back(inPath);

  std::string execErr;
  std::optional<llvm::StringRef> redirects[] = {
      std::nullopt, llvm::StringRef(outPath), llvm::StringRef(errPath)};
  const int rc = llvm::sys::ExecuteAndWait(
      toolPath, args, /*Env=*/std::nullopt, redirects, /*SecondsToWait=*/60,
      /*MemoryLimit=*/0, &execErr);
  result.exitCode = rc;

  if (auto outBuf = llvm::MemoryBuffer::getFile(outPath)) {
    result.output = outBuf.get()->getBuffer().str();
  }
  if (auto errBuf = llvm::MemoryBuffer::getFile(errPath)) {
    result.diagnostics = errBuf.get()->getBuffer().str();
  }
  if (!execErr.empty()) {
    if (!result.diagnostics.empty()) result.diagnostics.push_back('\n');
    result.diagnostics += execErr;
  }

  llvm::sys::fs::remove(inPath);
  llvm::sys::fs::remove(outPath);
  llvm::sys::fs::remove(errPath);

  result.status = (rc == 0) ? UpstreamMosaicOptStatus::Passed
                            : UpstreamMosaicOptStatus::Failed;
  return result;
}

} // namespace metreon
