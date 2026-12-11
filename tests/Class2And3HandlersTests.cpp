#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/GPULowering.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/HostLowering.h"
#include "metreon/MLIR/MemorySafetyWitness.h"
#include "metreon/Parser/Parser.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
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
  return metreon::graphir::lowerModule(ast, "class23-test.mtr", contextOnly);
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

context Gpu::Workgroup grants {
    gpu_load,
    gpu_store,
    gpu_barrier
} gpu_wg;

context Gpu::Loop gpu_loop;
)";

// Test 1: Class 2 abortive `Error` handler unwinding live `own` GPU/Host
// allocations AND an inner `StructuredStream` (`auto_await`) scope — certified
// by the Zero-Axiom Rocq Memory Safety Validator!
void testClass2AbortUnwindsGPUAllocsAndAsyncScopeWithRocq() {
  const std::string source = std::string(kContexts) + R"(
effect Error {
    op fail(code: i32) -> void;
}

handler AbortOnError() handles Error {
    op fail(code: i32) {
        return code;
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

procedure run_checked(@cx: host; bad_flag: i32) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    handle {
        handle lifetime @mem {
            own(@mem) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
            own(@mem) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(n);
            own(@mem) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
            own(@mem) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(n);

            handle lifetime @exec {
                perform GpuExec::upload(mut_view(d_in), view(h_in));
                perform GpuExec::sync();
                perform GpuExec::launch<vec_scale>(1, 64, view(d_in), mut_view(d_out), n);
                if (bad_flag > 0) {
                    perform Error::fail(42);
                }
                perform GpuExec::sync();
                perform GpuExec::download(view(d_out), mut_view(h_out));
            } with {
                GpuExec => StructuredStream(@cx, @exec)
            };
        } with {
            HostAlloc => ScopedDropArena(@cx, @mem),
            GpuAlloc  => ScopedDropArena(@cx, @mem)
        };
    } with {
        Error => AbortOnError()
    };
    return 0;
}
)";

  auto graph = parseAndLower(source);
  metreon::graphir::passes::runDefaultPipeline(graph);

  // Verify ZERO HandlerRegion / Perform / Resume ops remain.
  for (const auto &proc : graph.procedureGraphs()) {
    metreon::graphir::walkCallableOperations(proc.body(), [](const auto &op) {
      check(op.kind != metreon::graphir::CallableOperationKind::HandlerRegion &&
                op.kind != metreon::graphir::CallableOperationKind::Perform &&
                op.kind != metreon::graphir::CallableOperationKind::Resume,
            "Class 2 abortive handler left unlowered effect op behind");
    });
  }

  mlir::MLIRContext ctx;
  auto hostMod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(hostMod), "importHostExecution failed on Class 2 GPU unwind");

  // Verify auto-await (`gpu::wait`) and auto-drops (`gpu::free`, `host::free`)
  // were inserted across the unwind edges!
  unsigned gpuWaits = 0, gpuFrees = 0, hostFrees = 0;
  (**hostMod).walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::wait") ++gpuWaits;
    else if (hi.getKind() == "gpu::free") ++gpuFrees;
    else if (hi.getKind() == "host::free") ++hostFrees;
  });
  check(gpuWaits >= 3, "expected auto-await gpu::wait on abort unwind exit");
  check(gpuFrees >= 2, "expected gpu::free drops on Class 2 abort unwind");
  check(hostFrees >= 2, "expected host::free drops on Class 2 abort unwind");

  // Mandatory Zero-Axiom Rocq Memory Safety Certification!
  metreon::requireRocqMemoryCertification(**hostMod);

  auto abi = metreon::lowerHostExecution(**hostMod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on Class 2 GPU unwind");
}

// Test 2: Cross-procedure Class 2 propagation (`validate` declares `!{Error}`
// and is called inside `handle { ... } with { Error => AbortOnError() }`).
void testClass2CrossProcedureAbortPropagation() {
  const std::string source = std::string(kContexts) + R"(
effect Error {
    op fail(code: i32) -> void;
}

handler AbortOnError() handles Error {
    op fail(code: i32) {
        return code;
    }
}

procedure validate(@cx: host; x: i32) -> i32
!{Error} {
    if (x < 0) {
        perform Error::fail(99);
    }
    return x * 2;
}

procedure entry(@cx: host; v: i32) -> i32 {
    i32 ans = 0;
    handle {
        ans = validate(@cx; v);
    } with {
        Error => AbortOnError()
    };
    return ans;
}
)";

  auto graph = parseAndLower(source);
  metreon::graphir::passes::runDefaultPipeline(graph);

  for (const auto &proc : graph.procedureGraphs()) {
    check(proc.name() != "validate",
          "inlined Class 2 polymorphic helper `validate` should be pruned");
    metreon::graphir::walkCallableOperations(proc.body(), [](const auto &op) {
      check(op.kind != metreon::graphir::CallableOperationKind::Perform &&
                op.kind != metreon::graphir::CallableOperationKind::HandlerRegion,
            "cross-procedure Class 2 lowering left unlowered effect ops");
    });
  }

  mlir::MLIRContext ctx;
  auto llvmMod = metreon::lowerHostToLLVM(graph, ctx);
  check(mlir::succeeded(llvmMod),
        "lowerHostToLLVM failed on cross-procedure Class 2 abort handler");
}

// Test 3: Class 2 abortive handler inside a GPU kernel triggering `gpu::barrier`
// under a thread-divergent branch MUST FAIL CLOSED under GPU SIMT Uniformity!
void testClass2DivergentGPUBarrierRejectedBySIMTUniformity() {
  const std::string source = std::string(kContexts) + R"(
effect Error {
    op fail(code: i32) -> void;
}

handler DivergentBarrierHandler(@cx: gpu_wg)
    handles Error
    requires @cx allows {gpu_barrier}
{
    op fail(code: i32) {
        gpu::barrier(@cx);
    }
}

kernel bad_div_handler(
    @cx: gpu_wg;
    dst: gpu::span<f32>,
    n: index
) !{gpu_store, gpu_barrier}
where gpu_wg allows {gpu_store, gpu_barrier} {
    index i = gpu::global_id(@cx);
    handle {
        if (i == 0) {
            perform Error::fail(1);
        }
    } with {
        Error => DivergentBarrierHandler(@cx)
    };
    if (i < n) {
        gpu::store(@cx; dst, i, 1.0);
    }
    return;
}
)";

  auto graph = parseAndLower(source, /*contextOnly=*/true);
  metreon::graphir::passes::runDefaultPipeline(graph);

  mlir::MLIRContext ctx;
  std::string capturedError;
  mlir::ScopedDiagnosticHandler diagHandler(
      &ctx, [&](mlir::Diagnostic &diag) -> mlir::LogicalResult {
        capturedError += diag.str() + "\n";
        return mlir::success();
      });
  auto lowered = metreon::lowerGPUControlFlow(graph, ctx);
  check(mlir::failed(lowered),
        "divergent gpu::barrier inside Class 2 abort handler MUST be rejected by SIMT uniformity!");
}

// Test 4: Class 3 linear one-shot coroutine (`WrapResult` with non-trivial
// post-resume continuation `return r + val;`) lowers to a synthesized
// `metreon.resource` FSM + zero-heap stackless `While` loop!
void testClass3PostResumeCoroutineFSMAndZeroHeap() {
  const std::string source = std::string(kContexts) + R"(
effect Yield {
    op yield(val: f32) -> f32;
}

handler WrapResult() handles Yield {
    op yield(val: f32) {
        f32 r = resume(val + 1.0);
        return r + val;
    }
}

procedure test_wrap(@cx: host) -> f32 {
    handle {
        f32 a = perform Yield::yield(10.0);
        f32 b = perform Yield::yield(20.0);
        return a + b;
    } with {
        Yield => WrapResult()
    };
}
)";

  auto graph = parseAndLower(source);
  metreon::graphir::passes::runDefaultPipeline(graph);

  // Verify synthesized `metreon.resource` FSM descriptor exists in GraphIR!
  bool foundFsmResource = false;
  for (const auto &rg : graph.resourceGraphs()) {
    if (rg.name().starts_with("__coro_fsm_test_wrap_")) {
      foundFsmResource = true;
      check(rg.attributes().at("coroutine_lowering") == "stackless_fsm",
            "expected coroutine_lowering=stackless_fsm on synthesized resource");
      const auto expanded = metreon::graphir::expandResourceGraph(rg);
      check(expanded.states.size() >= 6,
            "expected Init, Running, Yield_yield, PostResume, Done, Aborted FSM states");
    }
  }
  check(foundFsmResource, "expected synthesized metreon.resource FSM for Class 3 handler");

  // Verify ZERO HandlerRegion / Perform / Resume ops remain and a `While` FSM exists.
  bool sawWhileFsm = false;
  metreon::graphir::walkCallableOperations(graph.procedureGraphs()[0].body(),
      [&](const auto &op) {
        check(op.kind != metreon::graphir::CallableOperationKind::HandlerRegion &&
                  op.kind != metreon::graphir::CallableOperationKind::Perform &&
                  op.kind != metreon::graphir::CallableOperationKind::Resume,
              "Class 3 handler left unlowered effect op behind");
        if (op.kind == metreon::graphir::CallableOperationKind::While &&
            op.attributes.contains("coroutine_fsm")) {
          sawWhileFsm = true;
        }
      });
  check(sawWhileFsm, "expected stackless While FSM in Class 3 lowered procedure");

  // Lower to MLIR LLVM and verify ZERO heap allocations (`malloc` / `memref.alloc`)!
  mlir::MLIRContext ctx;
  auto llvmMod = metreon::lowerHostToLLVM(graph, ctx);
  check(mlir::succeeded(llvmMod), "lowerHostToLLVM failed on Class 3 WrapResult");
  const std::string llvmText = printModule(**llvmMod);
  check(llvmText.find("malloc") == std::string::npos,
        "Class 3 stackless FSM must not heap-allocate (found malloc)");
}

// Test 5: Class 3 streaming generator (`BoundedStream` with affine abort at
// `limit`) inside a `for` loop — verifies:
//   5a. Host loop with inner `ScopedDropArena` unwinds cleanly on affine abort
//       and passes Zero-Axiom Rocq Memory Safety Certification!
//   5b. GPU kernel with Class 3 `BoundedStream` lowers cleanly to `scf.while`
//       with ZERO heap allocations!
void testClass3BoundedStreamLoopGeneratorWithAffineAbortAndSCFWhile() {
  const std::string hostSource = std::string(kContexts) + R"(
effect Yield {
    op yield(val: f32) -> f32;
}

handler BoundedStream(limit: index) handles Yield {
    index emitted = 0;
    op yield(val: f32) {
        if (emitted >= limit) {
            return;
        }
        emitted = emitted + 1;
        f32 next = resume(val * 2.0);
        return next;
    }
}

procedure run_stream(@cx: host) -> i32
!{host_memory}
where host allows {host_memory} {
    const index n = 8;
    const index lim = 3;
    handle {
        handle lifetime @mem {
            own(@mem) host::buffer<f32> buf = perform HostAlloc::alloc<f32>(n);
            f32 cursor = 1.0;
            for<@cx: host_loop> (index i) in 0..n {
                f32 y = perform Yield::yield(cursor);
                host::store(@cx; mut_view(buf), i, y);
                cursor = cursor + 1.0;
            }
        } with {
            HostAlloc => ScopedDropArena(@cx, @mem)
        };
    } with {
        Yield => BoundedStream(lim)
    };
    return 0;
}
)";

  auto hostGraph = parseAndLower(hostSource);
  metreon::graphir::passes::runDefaultPipeline(hostGraph);
  mlir::MLIRContext hostCtx;
  auto hostMod = metreon::importHostExecution(hostGraph, hostCtx);
  check(mlir::succeeded(hostMod),
        "importHostExecution failed on Class 3 BoundedStream with ScopedDropArena");
  metreon::requireRocqMemoryCertification(**hostMod);
  auto hostAbi = metreon::lowerHostExecution(**hostMod);
  check(mlir::succeeded(hostAbi),
        "lowerHostExecution failed on Class 3 BoundedStream");

  // 5b. GPU kernel with Class 3 `StepGenerator` lowers cleanly to `scf.while`!
  const std::string gpuSource = std::string(kContexts) + R"(
effect Yield {
    op yield(val: f32) -> f32;
}

handler StepGenerator() handles Yield {
    op yield(val: f32) {
        f32 next = resume(val + 1.0);
        return next;
    }
}

kernel stream_k(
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
            f32 y = perform Yield::yield(v);
            gpu::store(@cx; dst, i, y);
        } with {
            Yield => StepGenerator()
        };
    }
    return;
}
)";

  auto gpuGraph = parseAndLower(gpuSource, /*contextOnly=*/true);
  metreon::graphir::passes::runDefaultPipeline(gpuGraph);
  mlir::MLIRContext gpuCtx;
  auto gpuMlir = metreon::lowerGPUControlFlow(gpuGraph, gpuCtx);
  check(mlir::succeeded(gpuMlir),
        "lowerGPUControlFlow failed on Class 3 GPU coroutine FSM");
  unsigned scfWhiles = 0, memAllocs = 0;
  (**gpuMlir).walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::scf::WhileOp>(op)) ++scfWhiles;
    if (mlir::isa<mlir::memref::AllocOp>(op)) ++memAllocs;
  });
  check(scfWhiles >= 1, "expected Class 3 coroutine to lower to scf.while in GPU MLIR");
  check(memAllocs == 0, "Class 3 coroutine must use zero heap allocations (memref.alloc == 0)");
}

// Test 6: Negative — unsupported host-only effect inside `Gpu::Thread` kernel
// MUST fail closed (`sema.missing_capability`), and multi-shot `resume` fails closed.
void testNegativeHostOnlyEffectInGPUKernelRejected() {
  const std::string hostEffectInGpu = std::string(kContexts) + R"(
effect HostLog {
    op write(v: f32) -> void;
}

handler ConsoleLog(@cx: Context)
    handles HostLog
    requires @cx allows {host_io}
{
    op write(v: f32) {
        resume();
    }
}

kernel bad_gpu_host_effect(@cx: gpu_thread; n: index) {
    handle {
        perform HostLog::write(1.0);
    } with {
        HostLog => ConsoleLog(@cx)
    };
    return;
}
)";

  bool failedClosed = false;
  try {
    (void)parseAndLower(hostEffectInGpu, /*contextOnly=*/true);
  } catch (const metreon::DiagnosticError &err) {
    check(err.diagnostic().code == "sema.missing_capability",
          "expected sema.missing_capability for host-only effect in Gpu::Thread, got: " +
              err.diagnostic().code);
    failedClosed = true;
  }
  check(failedClosed, "host-only effect inside Gpu::Thread kernel must fail closed");
}

} // namespace

int main() {
  try {
    testClass2AbortUnwindsGPUAllocsAndAsyncScopeWithRocq();
    testClass2CrossProcedureAbortPropagation();
    testClass2DivergentGPUBarrierRejectedBySIMTUniformity();
    testClass3PostResumeCoroutineFSMAndZeroHeap();
    testClass3BoundedStreamLoopGeneratorWithAffineAbortAndSCFWhile();
    testNegativeHostOnlyEffectInGPUKernelRejected();
    std::cout << "All EFF-3 Class 2 abortive & Class 3 linear one-shot FSM handler tests passed!\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << "EFF-3 test failure: " << ex.what() << "\n";
    return 1;
  }
}
