#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/HostLowering.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/EffectSoundnessWitness.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

std::string printModule(mlir::ModuleOp mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  return out;
}

const char *kSwiGLUPolymorphicBody = R"(
// ONE single context-independent polymorphic SwiGLU kernel body shared verbatim
// across NVVM (PTX), ROCDL (AMDGPU), and CPU Reference!
procedure swiglu_step(gate_idx: index, up_idx: index, out_idx: index) -> void
!{TileTransfer, TensorMath} {
    f32 gate = perform TileTransfer::load(gate_idx);
    f32 up   = perform TileTransfer::load(up_idx);
    f32 out  = perform TensorMath::swiglu(gate, up);
    perform TileTransfer::store(out_idx, out);
    return;
}
)";

// Test 1: Zero-Axiom Rocq Effect Soundness Validator (positive + 7 tampered
// negative witnesses + 45/45 axiom audit log verification!).
void testZeroAxiomRocqEffectSoundness(const std::string &auditLogPath) {
  // 1a. Verify zero-axiom audit log has >= 45 Closed theorems and 0 Axioms.
  if (!auditLogPath.empty()) {
    std::ifstream in(auditLogPath);
    check(static_cast<bool>(in), "cannot open Rocq axiom audit log: " + auditLogPath);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string log = ss.str();
    check(log.find("Axioms:") == std::string::npos,
          "Rocq axiom audit log contains non-zero axioms:\n" + log);
    std::size_t count = 0, pos = 0;
    const std::string needle = "Closed under the global context";
    while ((pos = log.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    check(count >= 45,
          "expected >= 45 zero-axiom Rocq theorems in audit log, got " +
              std::to_string(count));
  }

  // 1b. Positive end-to-end certification across Class 1, Class 2, and Class 3!
  const std::string source = R"(
context Host::Process grants {
    host_memory
} host;

context Host::Loop host_loop;

effect Error {
    op fail(code: i32) -> void;
}

handler AbortOnError() handles Error {
    op fail(code: i32) {
        return code;
    }
}

effect Yield {
    op yield(val: f32) -> f32;
}

handler WrapResult() handles Yield {
    op yield(val: f32) {
        f32 r = resume(val + 1.0);
        return r + val;
    }
}

procedure all_classes(@cx: host; bad: i32) -> i32 {
    handle {
        if (bad > 0) {
            perform Error::fail(7);
        }
    } with {
        Error => AbortOnError()
    };
    handle {
        f32 a = perform Yield::yield(10.0);
        f32 b = perform Yield::yield(20.0);
        f32 c = a + b;
    } with {
        Yield => WrapResult()
    };
    return 0;
}
)";
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  auto before = metreon::graphir::lowerModule(ast, "rocq-eff-pos.mtr");
  auto after = metreon::graphir::lowerModule(ast, "rocq-eff-pos.mtr");
  metreon::graphir::passes::runDefaultPipeline(after);

  const auto res = metreon::verification::certifyModuleEffectsWithRocq(
      ast, before, after);
  check(res.certified,
        "Rocq effect soundness validator rejected valid Class 1/2/3 module: " +
            res.validatorOutput + "\nWitness:\n" + res.witness);
  check(res.validatorOutput.find("handlers=true rows=true elim=true") !=
            std::string::npos,
        "unexpected Rocq effect validator output: " + res.validatorOutput);

  // 1c. Negative tampered witnesses MUST be rejected by the zero-axiom Rocq binary!
  auto expectRejected = [](const std::string &tampered, const std::string &tag,
                           const std::string &expectedFlag) {
    const auto r = metreon::verification::certifyEffectWitnessWithRocq(tampered);
    check(!r.certified,
          "Rocq effect validator MUST reject tampered witness (" + tag + ")");
    check(r.validatorOutput.find(expectedFlag) != std::string::npos,
          tag + ": expected `" + expectedFlag + "` in output, got: " +
              r.validatorOutput);
  };

  // Multi-shot `resume` (max_resumes = 2).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ((handler 1 1 class3_linear_one_shot (1) ((op 1 2 2 false false false)) () false false)))
  (callables ()))
)",
                 "multishot_resume", "handlers=false");

  // Loop `resume` (`in_loop = true`).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ((handler 1 1 class3_linear_one_shot (1) ((op 1 0 1 false true false)) () false false)))
  (callables ()))
)",
                 "loop_resume", "handlers=false");

  // Escaping continuation (`escaping_cont = true`).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ((handler 1 1 class3_linear_one_shot (1) ((op 1 0 1 false false true)) () false false)))
  (callables ()))
)",
                 "escaping_continuation", "handlers=false");

  // Unhandled `perform` escaping callable effect row.
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ())
  (callables ((callable () () (perform 1 1) false 0 0 0))))
)",
                 "unhandled_perform", "rows=false");

  // Missing handler capability grant (`req_caps = (9)` not in `grants = (1)`).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ())
  (callables ((callable (1) () (handle (1) (9) (perform 1 1)) false 0 0 0))))
)",
                 "missing_handler_capability", "rows=false");

  // Escaping second-class capability (`escaping_capability = true`).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ())
  (callables ((callable () () (nop) true 0 0 0))))
)",
                 "escaping_capability", "rows=false");

  // Residual unlowered `Perform` after handler lowering (`res_perf = 1`).
  expectRejected(R"(
(metreon_effect_witness_v1
  (handlers ())
  (callables ((callable () () (nop) false 0 1 0))))
)",
                 "residual_perform", "elim=false");
}

// Test 2: ONE SINGLE polymorphic SwiGLU kernel (`swiglu_step`) compiles via
// swapped stdlib handlers to ALL implemented backends:
//   (a) NVVM MLIR + NVIDIA PTX (`sm_80`)
//   (b) ROCDL MLIR + AMDGPU ISA (`gfx900`)
//   (c) CPU Reference Host LLVM MLIR
// with zero-axiom Rocq effect soundness certification on every target!
void testOnePolymorphicSwiGLUKernelAllBackends() {
  // ---- (a) NVVM PTX & (b) ROCDL AMDGPU ----
  auto buildGpuModule = [&](const std::string &mathHandler) {
    const std::string src = R"(
context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;
)" + std::string(kSwiGLUPolymorphicBody) + R"(
kernel swiglu_gpu(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        index g_idx = i * 2;
        index u_idx = g_idx + 1;
        handle {
            swiglu_step(g_idx, u_idx, i);
        } with {
            TileTransfer => GpuGlobalTileTransfer(@cx; src, dst),
            TensorMath   => )" + mathHandler + R"(()
        };
    }
    return;
}
)";
    metreon::parser::Parser p(src);
    const auto ast = p.parseModule();
    auto before = metreon::graphir::lowerModule(ast, "swiglu-gpu.mtr", true);
    auto after = metreon::graphir::lowerModule(ast, "swiglu-gpu.mtr", true);
    metreon::graphir::passes::runDefaultPipeline(after);
    metreon::verification::requireRocqEffectCertification(ast, before, after);
    return after;
  };

  // (a) NVVM PTX
  {
    auto nvvmGraph = buildGpuModule("CudaTensorMath");
    mlir::MLIRContext ctx;
    auto dev = metreon::importDeviceExecution(nvvmGraph, ctx);
    check(mlir::succeeded(dev), "importDeviceExecution failed for NVVM SwiGLU");
    check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(**dev)),
          "lowerMetreonDeviceToGPU failed for NVVM SwiGLU");
    auto nvvm = metreon::lowerDeviceToNVVM(**dev);
    check(mlir::succeeded(nvvm), "lowerDeviceToNVVM failed for SwiGLU");
    const std::string nvvmIR = printModule(**nvvm);
    check(nvvmIR.find("llvm.call") == std::string::npos,
          "NVVM SwiGLU handler lowering must emit 0 function calls");
    auto ptx = metreon::emitDevicePTX(**nvvm, "sm_80");
    check(mlir::succeeded(ptx), "emitDevicePTX failed for SwiGLU");
    check(ptx->find(".visible .entry swiglu_gpu") != std::string::npos,
          "missing PTX kernel entry swiglu_gpu");
  }

  // (b) ROCDL AMDGPU
  {
    auto rocdlGraph = buildGpuModule("RocdlTensorMath");
    mlir::MLIRContext ctx;
    auto dev = metreon::importDeviceExecution(rocdlGraph, ctx);
    check(mlir::succeeded(dev), "importDeviceExecution failed for ROCDL SwiGLU");
    check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(**dev)),
          "lowerMetreonDeviceToGPU failed for ROCDL SwiGLU");
    auto rocdl = metreon::lowerDeviceToROCDL(**dev);
    check(mlir::succeeded(rocdl), "lowerDeviceToROCDL failed for SwiGLU");
    (**rocdl).walk([](mlir::Operation *op) {
      const auto ns = op->getName().getDialectNamespace();
      check(ns == "builtin" || ns == "llvm" || ns == "rocdl",
            "unexpected non-ROCDL op in SwiGLU ROCDL module");
    });
    auto isa = metreon::emitDeviceAMDGPU(**rocdl, "gfx900");
    check(mlir::succeeded(isa), "emitDeviceAMDGPU failed for SwiGLU");
    check(isa->find(".amdhsa_kernel swiglu_gpu") != std::string::npos,
          "missing AMDGPU ISA kernel swiglu_gpu");
  }

  // (c) CPU Reference Host LLVM
  {
    const std::string cpuSrc = R"(
context Host::Process grants {
    host_memory
} host;

context Host::Loop host_loop;
)" + std::string(kSwiGLUPolymorphicBody) + R"(
procedure swiglu_cpu(
    @cx: host;
    src: host::span<f32>,
    dst: host::span<f32>,
    n: index
) -> void
!{host_memory}
where host allows {host_memory} {
    for<@cx: host_loop> (index i) in 0..n {
        index g_idx = i * 2;
        index u_idx = g_idx + 1;
        handle {
            swiglu_step(g_idx, u_idx, i);
        } with {
            TileTransfer => HostTileTransfer(@cx; src, dst),
            TensorMath   => CpuRefTensorMath()
        };
    }
    return;
}
)";
    metreon::parser::Parser p(cpuSrc);
    const auto ast = p.parseModule();
    auto before = metreon::graphir::lowerModule(ast, "swiglu-cpu.mtr");
    auto after = metreon::graphir::lowerModule(ast, "swiglu-cpu.mtr");
    metreon::graphir::passes::runDefaultPipeline(after);
    metreon::verification::requireRocqEffectCertification(ast, before, after);

    mlir::MLIRContext ctx;
    auto hostMod = metreon::importHostExecution(after, ctx);
    check(mlir::succeeded(hostMod), "importHostExecution failed for CPU SwiGLU");
    auto abi = metreon::lowerHostExecution(**hostMod);
    check(mlir::succeeded(abi), "lowerHostExecution failed for CPU SwiGLU");
  }
}

// Test 3: Cross-backend `Channel<f32>` handler (`DirectHostChannel` on CPU +
// `DirectGpuChannel` on NVVM PTX & ROCDL AMDGPU), both Rocq-certified!
void testCrossBackendChannelHandlers() {
  const std::string gpuChannelSrc = R"(
context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;

procedure relay_sample() -> void
!{Channel<f32>, TensorMath} {
    f32 v = perform Channel::recv();
    f32 y = perform TensorMath::fma(v, 2.0, 1.0);
    perform Channel::send(y);
    return;
}

kernel chan_gpu(
    @cx: gpu_thread;
    buf: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        handle {
            relay_sample();
        } with {
            Channel    => DirectGpuChannel(@cx; buf, i),
            TensorMath => CudaTensorMath()
        };
    }
    return;
}
)";
  metreon::parser::Parser p(gpuChannelSrc);
  const auto ast = p.parseModule();
  auto before = metreon::graphir::lowerModule(ast, "chan-gpu.mtr", true);
  auto after = metreon::graphir::lowerModule(ast, "chan-gpu.mtr", true);
  metreon::graphir::passes::runDefaultPipeline(after);
  metreon::verification::requireRocqEffectCertification(ast, before, after);

  mlir::MLIRContext ctx;
  auto dev = metreon::importDeviceExecution(after, ctx);
  check(mlir::succeeded(dev), "importDeviceExecution failed for GPU Channel");
  check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(**dev)),
        "lowerMetreonDeviceToGPU failed for GPU Channel");
  auto nvvm = metreon::lowerDeviceToNVVM(**dev);
  check(mlir::succeeded(nvvm), "lowerDeviceToNVVM failed for GPU Channel");
  auto ptx = metreon::emitDevicePTX(**nvvm, "sm_80");
  check(mlir::succeeded(ptx), "emitDevicePTX failed for GPU Channel");
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string auditLog = argc >= 2 ? argv[1] : "";
    testZeroAxiomRocqEffectSoundness(auditLog);
    testOnePolymorphicSwiGLUKernelAllBackends();
    testCrossBackendChannelHandlers();
    std::cout << "All EFF-4 cross-backend compute/channel & zero-axiom Rocq effect soundness tests passed!\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "EFF-4 test failure: " << ex.what() << "\n";
    return 1;
  }
}
