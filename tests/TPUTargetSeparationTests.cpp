#include "metreon/GraphIR/Lowering.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/GPULowering.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/HostLowering.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/Toolchain.h"

#if defined(METREON_ENABLE_MOSAIC_TPU) && METREON_ENABLE_MOSAIC_TPU
#include "metreon/MLIR/MosaicTPUSupport.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Parser/Parser.h"
#endif

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

graphir::Module lowerSource(const std::string &source, const char *name) {
  parser::Parser parser(source);
  return graphir::lowerModule(parser.parseModule(), name, false);
}

std::string runExpectingFailure(mlir::MLIRContext &ctx,
                                auto &&fn,
                                const std::string &label) {
  std::string captured;
  mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &diag) {
    if (!captured.empty()) captured += '\n';
    captured += diag.str();
    return mlir::success();
  });
  const bool failedResult = mlir::failed(fn());
  check(failedResult, label + " unexpectedly succeeded");
  check(!captured.empty(), label + " failed without emitting a diagnostic");
  return captured;
}

void testTargetSeparationRejections(const std::string &source,
                                    const char *name) {
  const auto graph = lowerSource(source, name);

  {
    mlir::MLIRContext ctx;
    const auto diag = runExpectingFailure(
        ctx, [&]() { return importDeviceExecution(graph, ctx); },
        std::string(name) + " -> importDeviceExecution");
    check(diag.find("Gpu") != std::string::npos,
          std::string(name) + " DeviceExecution diagnostic did not reject non-Gpu context: " + diag);
  }

  {
    mlir::MLIRContext ctx;
    const auto diag = runExpectingFailure(
        ctx, [&]() { return lowerGPUControlFlow(graph, ctx); },
        std::string(name) + " -> lowerGPUControlFlow");
    check(diag.find("Tpu") != std::string::npos ||
              diag.find("non-GPU") != std::string::npos,
          std::string(name) + " GPULowering diagnostic did not reject TPU context: " + diag);
  }

  {
    mlir::MLIRContext ctx;
    const auto diag = runExpectingFailure(
        ctx, [&]() { return importHostExecution(graph, ctx); },
        std::string(name) + " -> importHostExecution");
    check(diag.find("non-host") != std::string::npos,
          std::string(name) + " HostExecution diagnostic did not reject TPU domain: " + diag);
  }

  {
    mlir::MLIRContext ctx;
    const auto diag = runExpectingFailure(
        ctx, [&]() { return lowerHostToLLVM(graph, ctx); },
        std::string(name) + " -> lowerHostToLLVM");
    check(diag.find("host") != std::string::npos,
          std::string(name) + " HostLowering diagnostic did not reject TPU domain: " + diag);
  }
}

#if defined(METREON_ENABLE_MOSAIC_TPU) && METREON_ENABLE_MOSAIC_TPU
void testMosaicTPUDialectsAndStructuralBaseline() {
  check(verification::toolchain::mosaicTpuEnabled,
        "Toolchain::mosaicTpuEnabled must be true when METREON_ENABLE_MOSAIC_TPU=ON");

  // 1. Positive pure-SCF + vector + math MLIR module on LLVM 18.
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    const char *validIR = R"mlir(
module {
  func.func @vpu_tanh_tile(%buf: memref<8x128xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %zero = arith.constant 0.0 : f32
    scf.for %i = %c0 to %c8 step %c1 {
      %v = vector.load %buf[%i, %c0] : memref<8x128xf32>, vector<128xf32>
      %t = math.tanh %v : vector<128xf32>
      %s = vector.multi_reduction <add>, %t, %zero [0] : vector<128xf32> to f32
      %splat = vector.splat %s : vector<128xf32>
      vector.store %splat, %buf[%i, %c0] : memref<8x128xf32>, vector<128xf32>
    }
    return
  }
}
)mlir";
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(validIR, &ctx);
    check(static_cast<bool>(mod),
          "failed to parse pure-SCF vector/math MLIR module");
    check(mlir::succeeded(verifyMosaicTPUStructuralBaseline(*mod)),
          "pure-SCF vector/math MLIR module must pass mosaic_tpu_v1 baseline");
  }

  // 2. Negative: unstructured cf.br must be rejected.
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    ctx.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
    const char *cfIR = R"mlir(
module {
  func.func @bad_cf() {
    cf.br ^bb1
  ^bb1:
    return
  }
}
)mlir";
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(cfIR, &ctx);
    check(static_cast<bool>(mod), "failed to parse negative cf.br module");
    const auto diag = runExpectingFailure(
        ctx, [&]() { return verifyMosaicTPUStructuralBaseline(*mod); },
        "cf.br structural baseline rejection");
    check(diag.find("scf") != std::string::npos,
          "expected pure-scf diagnostic for cf.br: " + diag);
  }

  // 3. Negative: GPU SIMT gpu.barrier must be rejected.
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    ctx.getOrLoadDialect<mlir::gpu::GPUDialect>();
    const char *simtIR = R"mlir(
module {
  func.func @bad_simt() {
    gpu.barrier
    return
  }
}
)mlir";
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(simtIR, &ctx);
    check(static_cast<bool>(mod), "failed to parse negative gpu.barrier module");
    const auto diag = runExpectingFailure(
        ctx, [&]() { return verifyMosaicTPUStructuralBaseline(*mod); },
        "gpu.barrier structural baseline rejection");
    check(diag.find("SIMT") != std::string::npos,
          "expected SIMT rejection diagnostic for gpu.barrier: " + diag);
  }
}
#endif

} // namespace

int main() {
  try {
    const std::string tensorCoreSource = R"(
context Tpu::TensorCore grants {
  dma_copy<tpu::hbm, tpu::vmem>,
  await_completion<tpu::LocalDma>,
  tensor_compute<bf16>,
  semaphore_signal<tpu::core>
} tc;
procedure tpu_tc_kernel(@cx: tc; x: f32) -> f32 {
  return x + 1.0;
}
)";
    testTargetSeparationRejections(tensorCoreSource, "tpu_tensor_core.mtr");

    const std::string vectorUnitSource = R"(
context Tpu::VectorUnit grants {
  dma_copy<tpu::hbm, tpu::vmem>,
  vector_compute<f32>,
  tpu_vmem
} vpu;
procedure tpu_vpu_kernel(@cx: vpu; x: f32) -> f32 {
  return x * 2.0;
}
)";
    testTargetSeparationRejections(vectorUnitSource, "tpu_vector_unit.mtr");

#if defined(METREON_ENABLE_MOSAIC_TPU) && METREON_ENABLE_MOSAIC_TPU
    testMosaicTPUDialectsAndStructuralBaseline();
#else
    check(!verification::toolchain::mosaicTpuEnabled,
          "Toolchain::mosaicTpuEnabled must be false when METREON_ENABLE_MOSAIC_TPU=OFF");
#endif

    std::cout << "TPUTargetSeparationTests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "TPUTargetSeparationTests failed: " << error.what() << '\n';
    return 1;
  }
}
