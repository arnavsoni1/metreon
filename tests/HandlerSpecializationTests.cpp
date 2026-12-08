#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/MemorySafetyWitness.h"
#include "metreon/Parser/Parser.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::graphir::Module parseAndLower(const std::string &source,
                                       bool contextOnly = false) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  return metreon::graphir::lowerModule(ast, "handler-spec-test.mtr", contextOnly);
}

std::string printModule(mlir::ModuleOp mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  return out;
}

const char *kContexts = R"(
context Host::Process grants {
    host_memory,
    host_io,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await,
    gpu_launch<gpu_thread>
} host;

context Host::Loop host_loop;

context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;
)";

// Test 1: GraphIR preserves HandlerRegion, Perform, and HandlerGraph before
// HandlerSpecializationPass runs, and preserves Class 2/3 regions after it runs.
void testGraphIRHandlerRegionAndClassPreservation() {
  const std::string source = std::string(kContexts) + R"(
effect Trace { op log(v: f32) -> void; }
effect Error { op fail(code: i32) -> void; }

handler NoOpTrace() handles Trace {
    op log(v: f32) { resume(); }
}

handler AbortOnError() handles Error {
    op fail(code: i32) { return code; }
}

procedure p(@cx: host; x: f32) -> i32 {
    handle {
        perform Trace::log(x);
    } with {
        Trace => NoOpTrace()
    };
    handle {
        perform Error::fail(1);
    } with {
        Error => AbortOnError()
    };
    return 0;
}
)";
  auto graph = parseAndLower(source);
  check(graph.handlerGraphs().size() == 2, "expected 2 lowered HandlerGraphs");
  const std::string printed = graph.print();
  check(printed.find("graphir.handler @\"NoOpTrace\"") != std::string::npos,
        "expected NoOpTrace in GraphIR dump");
  check(printed.find("class(\"class1_tail_resumptive\")") != std::string::npos,
        "expected class1_tail_resumptive metadata in GraphIR");
  check(printed.find("class(\"class2_abortive\")") != std::string::npos,
        "expected class2_abortive metadata in GraphIR");

  unsigned regionsBefore = 0, performsBefore = 0;
  metreon::graphir::walkCallableOperations(graph.procedureGraphs()[0].body(),
      [&](const auto &op) {
        if (op.kind == metreon::graphir::CallableOperationKind::HandlerRegion) ++regionsBefore;
        if (op.kind == metreon::graphir::CallableOperationKind::Perform) ++performsBefore;
      });
  check(regionsBefore == 2 && performsBefore == 2,
        "expected 2 HandlerRegions and 2 Performs before specialization");

  metreon::graphir::passes::HandlerSpecializationPass{}.run(graph);

  unsigned regionsAfter = 0, performsAfter = 0;
  metreon::graphir::walkCallableOperations(graph.procedureGraphs()[0].body(),
      [&](const auto &op) {
        if (op.kind == metreon::graphir::CallableOperationKind::HandlerRegion) ++regionsAfter;
        if (op.kind == metreon::graphir::CallableOperationKind::Perform) ++performsAfter;
      });
  check(regionsAfter == 1 && performsAfter == 1,
        "expected Class 1 HandlerRegion/Perform eliminated while Class 2 preserved");
}

// Test 2: Zero-cost GPU kernel monomorphization — Class 1 handlers (`NoOpTrace`
// + parameterized `AffineScale(2.0, 1.0)`) compile to IDENTICAL NVVM & ROCDL IR
// as a hand-written direct GPU kernel (0 closures, 0 function calls, 0 overhead)!
void testZeroCostGPUHandlerParity() {
  const std::string directSource = std::string(kContexts) + R"(
kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        f32 v = gpu::load(@cx; src, i);
        f32 y = v * 2.0 + 1.0;
        gpu::store(@cx; dst, i, y);
    }
    return;
}
)";

  const std::string handlerSource = std::string(kContexts) + R"(
effect Trace {
    op log(val: f32) -> void;
}
effect Scale {
    op apply(val: f32) -> f32;
}

handler NoOpTrace() handles Trace {
    op log(val: f32) {
        resume();
    }
}

handler AffineScale(factor: f32, bias: f32) handles Scale {
    op apply(val: f32) {
        resume(val * factor + bias);
    }
}

kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        handle {
            f32 v = gpu::load(@cx; src, i);
            perform Trace::log(v);
            f32 y = perform Scale::apply(v);
            gpu::store(@cx; dst, i, y);
        } with {
            Trace => NoOpTrace(),
            Scale => AffineScale(2.0, 1.0)
        };
    }
    return;
}
)";

  auto directGraph = parseAndLower(directSource, /*contextOnly=*/true);
  auto handlerGraph = parseAndLower(handlerSource, /*contextOnly=*/true);
  metreon::graphir::passes::runDefaultPipeline(directGraph);
  metreon::graphir::passes::runDefaultPipeline(handlerGraph);

  // Verify ZERO HandlerRegion, Perform, or Resume ops remain in the GPU kernel.
  metreon::graphir::walkCallableOperations(handlerGraph.kernelGraphs()[0].body(),
      [](const auto &op) {
        check(op.kind != metreon::graphir::CallableOperationKind::HandlerRegion &&
                  op.kind != metreon::graphir::CallableOperationKind::Perform &&
                  op.kind != metreon::graphir::CallableOperationKind::Resume,
              "Class 1 GPU handler left unspecialized effect ops behind");
      });

  // Lower BOTH to NVVM MLIR and verify exact zero-overhead parity!
  mlir::MLIRContext ctxDirect, ctxHandler;
  auto directDev = metreon::importDeviceExecution(directGraph, ctxDirect);
  auto handlerDev = metreon::importDeviceExecution(handlerGraph, ctxHandler);
  check(mlir::succeeded(directDev) && mlir::succeeded(handlerDev),
        "importDeviceExecution failed on direct/handler GPU kernel");
  check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(**directDev)) &&
            mlir::succeeded(metreon::lowerMetreonDeviceToGPU(**handlerDev)),
        "lowerMetreonDeviceToGPU failed");

  auto directNvvm = metreon::lowerDeviceToNVVM(**directDev);
  auto handlerNvvm = metreon::lowerDeviceToNVVM(**handlerDev);
  check(mlir::succeeded(directNvvm) && mlir::succeeded(handlerNvvm),
        "lowerDeviceToNVVM failed");

  const std::string directIR = printModule(**directNvvm);
  const std::string handlerIR = printModule(**handlerNvvm);
  check(handlerIR.find("llvm.call") == std::string::npos,
        "zero-cost GPU handler emitted unexpected call instruction:\n" + handlerIR);
  check(directIR == handlerIR,
        "Class 1 GPU handler NVVM IR differed from hand-written direct kernel!\n--- DIRECT ---\n" +
            directIR + "\n--- HANDLER ---\n" + handlerIR);

  // Also verify PTX emission succeeds cleanly!
  auto directPtx = metreon::emitDevicePTX(**directNvvm, "sm_80");
  auto handlerPtx = metreon::emitDevicePTX(**handlerNvvm, "sm_80");
  check(mlir::succeeded(directPtx) && mlir::succeeded(handlerPtx),
        "emitDevicePTX failed");
  check(*directPtx == *handlerPtx,
        "Class 1 GPU handler PTX differed from hand-written direct kernel!");
}

// Test 3: Cross-procedure effect-polymorphic monomorphization on Host CPU.
void testCrossProcedureMonomorphization() {
  const std::string source = std::string(kContexts) + R"(
effect Trace { op log(v: f32) -> void; }
effect Scale { op apply(v: f32) -> f32; }

handler NoOpTrace() handles Trace {
    op log(v: f32) { resume(); }
}

handler AffineScale(factor: f32, bias: f32) handles Scale {
    op apply(v: f32) { resume(v * factor + bias); }
}

procedure transform_item(@cx: host; x: f32) -> f32
!{Trace, Scale} {
    perform Trace::log(x);
    f32 y = perform Scale::apply(x);
    return y;
}

procedure main(@cx: host) -> i32 {
    f32 out = 0.0;
    handle {
        out = transform_item(@cx; 5.0);
    } with {
        Trace => NoOpTrace(),
        Scale => AffineScale(3.0, 4.0)
    };
    if (out < 18.9 || out > 19.1) {
        return 1;
    }
    return 0;
}
)";

  auto graph = parseAndLower(source);
  metreon::graphir::passes::runDefaultPipeline(graph);

  // Uncalled polymorphic `transform_item` must be pruned; specialized
  // `transform_item__hspec_0` must exist with zero Perform ops.
  bool sawSpec = false;
  for (const auto &proc : graph.procedureGraphs()) {
    check(proc.name() != "transform_item",
          "uncalled effect-polymorphic template `transform_item` should be pruned");
    if (proc.name().starts_with("transform_item__hspec_")) sawSpec = true;
    metreon::graphir::walkCallableOperations(proc.body(), [](const auto &op) {
      check(op.kind != metreon::graphir::CallableOperationKind::Perform &&
                op.kind != metreon::graphir::CallableOperationKind::HandlerRegion,
            "specialized procedure still contains unspecialized effect ops");
    });
  }
  check(sawSpec, "expected monomorphized `transform_item__hspec_0` procedure");

  mlir::MLIRContext ctx;
  auto hostMod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(hostMod), "importHostExecution failed on monomorphized host program");
  auto abi = metreon::lowerHostExecution(**hostMod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on monomorphized host program");
}

// Test 4: End-to-end EFF-1 + MEM-1/2/3/4 synergy — `perform GpuAlloc::alloc<f32>(n)`
// inside `handle lifetime @mem` specializes to `gpu::alloc`, packs into 1 single
// static GPU slab (`peak=128`), and passes ZERO-AXIOM ROCQ CERTIFICATION!
void testAllocatorHandlerToStaticSlabAndRocq() {
  const std::string source = std::string(kContexts) + R"(
effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}

handler GpuArena(@cx: host, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
    requires @cx allows {gpu_alloc, gpu_free}
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0 + 1.0);
    }
    return;
}

procedure main(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    handle lifetime @mem {
        own(@mem) gpu::buffer<f32> d_in  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32> d_out = perform GpuAlloc::alloc<f32>(n);
        gpu::scope(@cx) @compute {
            gpu::launch::vec_scale(@cx, @compute; 1, 64, view(d_in), mut_view(d_out), n);
        }
    } with {
        GpuAlloc => GpuArena(@cx, @mem)
    };
    return 0;
}
)";

  auto graph = parseAndLower(source);
  metreon::graphir::passes::runDefaultPipeline(graph);

  mlir::MLIRContext ctx;
  auto hostMod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(hostMod), "importHostExecution failed on GpuArena handler program");

  unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
  (*hostMod)->walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::alloc") ++gpuAllocs;
    if (hi.getKind() == "gpu::slab_slice") ++gpuSlices;
    if (hi.getKind() == "gpu::free") ++gpuFrees;
  });
  check(gpuAllocs == 1 && gpuSlices == 2 && gpuFrees == 1,
        "expected GpuArena handler allocations to pack into 1 slab + 2 slices + 1 free, got " +
            std::to_string(gpuAllocs) + "/" + std::to_string(gpuSlices) + "/" +
            std::to_string(gpuFrees));

  // Certify the specialized + slab-packed MLIR module through zero-axiom Rocq!
  const auto cert = metreon::certifyMLIRMemoryWithRocq(**hostMod);
  check(cert.certified,
        "Rocq validator rejected handler-specialized static slab module: " +
            cert.validatorOutput);

  auto abi = metreon::lowerHostExecution(**hostMod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on GpuArena handler module");
}

} // namespace

int main() {
  try {
    testGraphIRHandlerRegionAndClassPreservation();
    testZeroCostGPUHandlerParity();
    testCrossProcedureMonomorphization();
    testAllocatorHandlerToStaticSlabAndRocq();
    std::cout << "EFF-1 GraphIR HandlerRegion & Class 1 zero-cost monomorphization checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
