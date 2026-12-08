#include "metreon/GraphIR/Lowering.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/Parser/Parser.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::graphir::Module parseAndLower(const std::string &source) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  return metreon::graphir::lowerModule(ast, "drop-elaboration-test.mtr");
}

const char *kHeader = R"(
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
        gpu::store(@cx; dst, i, v * 2.0);
    }
    return;
}
)";

// Test 1: Zero manual frees across BOTH normal return and early `return 1`.
void testZeroManualFreeAndEarlyReturn() {
  const std::string source = std::string(kHeader) + R"(
procedure main(@cx: host) -> i32
!{host_memory, host_io, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, host_io, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    index n = 64;
    lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_out = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_in  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_out = gpu::alloc(@cx, @mem; n);

        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, 3.0);
        }

        lifetime @exec {
            gpu::upload_async(@cx, @exec; mut_view(d_in), view(h_in));
            gpu::wait(@cx, @exec);

            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(d_in), mut_view(d_out), n);
            gpu::wait(@cx, @exec);

            gpu::download_async(@cx, @exec; view(d_out), mut_view(h_out));
            gpu::wait(@cx, @exec);
        }

        f32 got = host::load(@cx; view(h_out), 0);
        f32 diff = got - 6.0;
        if (diff < -0.001 || diff > 0.001) {
            return 1; // Early return MUST auto-drop all remaining live buffers!
        }
        // Keep `h_out` live after the branch so both exit paths drop it cleanly.
        host::print_f32(@cx; host::load(@cx; view(h_out), 0));
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on zero-manual-free driver");

  unsigned gpuAutoDrops = 0;
  unsigned hostAutoDrops = 0;
  unsigned earlyDrops = 0;
  unsigned dropFlags = 0;
  (*mod)->walk([&](mlir::Operation *op) {
    if (op->hasAttr("metreon.drop_flag_alloc_id")) ++dropFlags;
    if (auto hi = mlir::dyn_cast<metreon::HostIntrinsicOp>(op)) {
      if (hi->hasAttr("metreon.auto_drop")) {
        if (hi.getKind() == "gpu::free") ++gpuAutoDrops;
        if (hi.getKind() == "host::free") ++hostAutoDrops;
      }
      if (hi->hasAttr("metreon.early_drop")) ++earlyDrops;
    }
  });
  check(dropFlags == 0, "statically live buffers must not emit drop flags");
  // MEM-2 reclaims `h_in`, `d_in`, and `d_out` early (once each, before the branch),
  // while `h_out` is dropped on both the early-return path and normal exit path.
  check(gpuAutoDrops == 2, "expected 2 early auto gpu::free drops, got " +
                               std::to_string(gpuAutoDrops));
  check(hostAutoDrops == 3, "expected 3 auto host::free drops (1 early h_in + 2 paths h_out), got " +
                                std::to_string(hostAutoDrops));
  check(earlyDrops >= 3, "expected early reclamation of dead intermediate buffers");

  // Verify full lowering to LLVM IR succeeds cleanly.
  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on drop-elaborated module");
}

// Test 2: Conditional / partial move + owned parameter drop.
// With MEM-2 early reclamation enabled, the compiler drops `d` statically on
// the non-moving branch, eliminating even the 1-bit drop flag!
void testPartialMoveDropFlagAndOwnedParam() {
  const std::string source = std::string(kHeader) + R"(
procedure consume_gpu(@cx: host, @m: Lifetime; b: own(@m) gpu::buffer<f32>) -> void
!{gpu_free}
where host allows {gpu_free} {
    return;
}

procedure partial_move(@cx: host; take: i32, n: index) -> i32
!{gpu_alloc, gpu_free}
where host allows {gpu_alloc, gpu_free} {
    lifetime @m {
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
        if (take != 0) {
            consume_gpu(@cx, @m; d);
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on partial move");

  unsigned dropFlags = 0;
  unsigned partialMoveDrops = 0;
  unsigned consumeDrops = 0;
  (*mod)->walk([&](mlir::func::FuncOp fn) {
    fn.walk([&](mlir::Operation *op) {
      if (op->hasAttr("metreon.drop_flag_alloc_id")) ++dropFlags;
      if (auto hi = mlir::dyn_cast<metreon::HostIntrinsicOp>(op);
          hi && hi.getKind() == "gpu::free" && hi->hasAttr("metreon.auto_drop")) {
        if (fn.getName() == "consume_gpu") ++consumeDrops;
        if (fn.getName() == "partial_move") ++partialMoveDrops;
      }
    });
  });
  check(dropFlags == 0,
        "MEM-2 early reclamation should drop statically on the non-moving path with 0 drop flags");
  check(partialMoveDrops == 1,
        "partial_move must emit 1 static drop on the non-moving path, got " +
            std::to_string(partialMoveDrops));
  check(consumeDrops == 1, "consume_gpu must auto-drop its owned parameter");

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on partial-move module");
}

// Test 3: Loop-local allocations with `break`, `continue`, and normal iteration exit.
void testLoopBreakContinueDrops() {
  const std::string source = std::string(kHeader) + R"(
procedure loop_drops(@cx: host; n: index) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await} {
    for<@cx: host_loop> (index iter) in 0..4 {
        lifetime @iter_mem {
            own(@iter_mem) host::buffer<f32> h = host::alloc(@cx, @iter_mem; n);
            own(@iter_mem) gpu::buffer<f32> tmp = gpu::alloc(@cx, @iter_mem; n);
            if (iter == 1) {
                continue;
            }
            if (iter == 3) {
                break;
            }
            gpu::scope(@cx) @up {
                gpu::upload_async(@cx, @up; mut_view(tmp), view(h));
            }
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on loop break/continue drops");

  unsigned autoDrops = 0;
  unsigned autoAwaits = 0;
  unsigned dropFlags = 0;
  (*mod)->walk([&](mlir::Operation *op) {
    if (op->hasAttr("metreon.drop_flag_alloc_id")) ++dropFlags;
    if (auto hi = mlir::dyn_cast<metreon::HostIntrinsicOp>(op)) {
      if (hi.getKind() == "gpu::free" && hi->hasAttr("metreon.auto_drop")) ++autoDrops;
      if (hi.getKind() == "gpu::wait" && hi->hasAttr("metreon.auto_await")) ++autoAwaits;
    }
  });
  check(dropFlags == 0, "loop-local static drops must not allocate drop flags");
  // Dropped on continue edge, break edge, and after @up auto-await on normal exit.
  check(autoDrops == 3, "expected 3 auto gpu::free drops (continue, break, normal exit), got " +
                            std::to_string(autoDrops));
  check(autoAwaits == 1, "expected 1 structured gpu::scope auto_await");

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on loop break/continue module");
}

// Test 4: Factory procedure returning `own(@mem) gpu::buffer<f32>` transfers ownership cleanly.
void testOwnedFactoryReturn() {
  const std::string source = std::string(kHeader) + R"(
procedure make_gpu(@cx: host, @m: Lifetime; n: index) -> own(@m) gpu::buffer<f32>
!{gpu_alloc}
where host allows {gpu_alloc} {
    own(@m) gpu::buffer<f32> buf = gpu::alloc(@cx, @m; n);
    return buf;
}

procedure use_factory(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free}
where host allows {gpu_alloc, gpu_free} {
    lifetime @m {
        own(@m) gpu::buffer<f32> b = make_gpu(@cx, @m; n);
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on owned factory return");

  unsigned makeDrops = 0;
  unsigned callerDrops = 0;
  (*mod)->walk([&](mlir::func::FuncOp fn) {
    fn.walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::free" && hi->hasAttr("metreon.auto_drop")) {
        if (fn.getName() == "make_gpu") ++makeDrops;
        if (fn.getName() == "use_factory") ++callerDrops;
      }
    });
  });
  check(makeDrops == 0, "make_gpu moved its buffer out and must emit 0 drops");
  check(callerDrops == 1, "use_factory owns the returned buffer and must emit 1 drop");

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on factory module");
}

// Test 5: Context missing `gpu_free` grant fails verification on auto-drop.
void testMissingGpuFreeGrantRejected() {
  const std::string source = R"(
context Host::Process grants {
    gpu_alloc
} no_free_host;

procedure bad_drop(@cx: no_free_host; n: index) -> i32
!{gpu_alloc}
where no_free_host allows {gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  // Suppress expected diagnostic output during negative test.
  mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) {
    return mlir::success();
  });
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::failed(mod),
        "expected importHostExecution to reject auto gpu::free without gpu_free grant");
}

// Test 6: Independent pre-erasure verifier rejects tampered MLIR (leak, double-free, async UAF, sync UAF).
void testTamperedMLIRRejectedByVerifier() {
  const std::string source = std::string(kHeader) + R"(
procedure driver(@cx: host; n: index) -> f32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await} {
    f32 val = 0.0;
    lifetime @m {
        own(@m) host::buffer<f32> h = host::alloc(@cx, @m; n);
        own(@m) gpu::buffer<f32>  d = gpu::alloc(@cx, @m; n);
        lifetime @exec {
            gpu::upload_async(@cx, @exec; mut_view(d), view(h));
            gpu::wait(@cx, @exec);
        }
        val = host::load(@cx; view(h), 0);
    }
    return val;
}
)";

  const auto graph = parseAndLower(source);

  // 6a. Tamper: delete an auto_drop -> memory leak MUST be rejected.
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
    check(mlir::succeeded(mod), "baseline module failed");
    mlir::Operation *dropToErase = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (!dropToErase && hi->hasAttr("metreon.auto_drop")) dropToErase = hi;
    });
    check(dropToErase != nullptr, "expected auto_drop to tamper with");
    dropToErase->erase();
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyElaboratedOwnershipAndDrops(**mod)),
          "verifier failed to catch injected memory leak");
  }

  // 6b. Tamper: duplicate an auto_drop -> double-free MUST be rejected.
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
    check(mlir::succeeded(mod), "baseline module failed");
    mlir::Operation *dropToClone = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (!dropToClone && hi->hasAttr("metreon.auto_drop")) dropToClone = hi;
    });
    mlir::OpBuilder b(dropToClone);
    b.setInsertionPointAfter(dropToClone);
    b.clone(*dropToClone);
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyElaboratedOwnershipAndDrops(**mod)),
          "verifier failed to catch injected double-free");
  }

  // 6c. Tamper: move gpu::free before gpu::wait -> async UAF MUST be rejected.
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
    check(mlir::succeeded(mod), "baseline module failed");
    mlir::Operation *gpuDrop = nullptr;
    mlir::Operation *waitOp = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::free" && hi->hasAttr("metreon.auto_drop")) gpuDrop = hi;
      if (hi.getKind() == "gpu::wait") waitOp = hi;
    });
    check(gpuDrop && waitOp, "expected gpu::free and gpu::wait");
    gpuDrop->moveBefore(waitOp);
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyElaboratedOwnershipAndDrops(**mod)),
          "verifier failed to catch injected async use-after-free");
  }

  // 6d. Tamper: move host::free before host::load -> synchronous UAF MUST be rejected.
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
    check(mlir::succeeded(mod), "baseline module failed");
    mlir::Operation *hostDrop = nullptr;
    mlir::Operation *loadOp = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "host::free" && hi->hasAttr("metreon.auto_drop")) hostDrop = hi;
      if (hi.getKind() == "host::load") loadOp = hi;
    });
    check(hostDrop && loadOp, "expected host::free and host::load");
    hostDrop->moveBefore(loadOp);
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyElaboratedOwnershipAndDrops(**mod)),
          "verifier failed to catch injected synchronous use-after-free");
  }
}

// Test 7 (MEM-2): Intermediate Phase 1/2 buffers (`d_q_last`, `d_k_cache`, `d_v_cache`)
// are reclaimed early right after Phase 2's `gpu::scope` auto-await — STRICTLY BEFORE Phase 3 launches!
void testMultiPhaseEarlyReclamationBeforePhase3() {
  const std::string source = std::string(kHeader) + R"(
kernel phase12_attn(
    @cx: gpu_thread;
    q_last: gpu::span<f32>,
    k_cache: gpu::span<f32>,
    v_cache: gpu::span<f32>,
    hidden: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        f32 v = gpu::load(@cx; q_last, i) + gpu::load(@cx; k_cache, i) + gpu::load(@cx; v_cache, i);
        gpu::store(@cx; hidden, i, v);
    }
    return;
}

kernel phase3_lm_head(
    @cx: gpu_thread;
    hidden: gpu::span<f32>,
    logits: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; logits, i, gpu::load(@cx; hidden, i));
    }
    return;
}

procedure slm_phases(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    lifetime @mem {
        own(@mem) gpu::buffer<f32> d_q_last  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_k_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_v_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_hidden  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_logits  = gpu::alloc(@cx, @mem; n);

        // Phase 1+2: structured gpu::scope auto-awaits on exit (zero manual gpu::wait!).
        gpu::scope(@cx) @phase12 {
            gpu::launch::phase12_attn(
                @cx, @phase12; 1, 64,
                view(d_q_last), view(d_k_cache), view(d_v_cache),
                mut_view(d_hidden), n
            );
        }

        // Phase 3: launches ONLY AFTER d_q_last, d_k_cache, d_v_cache are freed!
        gpu::scope(@cx) @phase3 {
            gpu::launch::phase3_lm_head(
                @cx, @phase3; 1, 64,
                view(d_hidden), mut_view(d_logits), n
            );
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on multi-phase SLM early reclamation");

  // Walk operations in CFG block order and record the exact event timeline.
  int phase12WaitOrd = -1;
  int phase3LaunchOrd = -1;
  int phase3WaitOrd = -1;
  unsigned freesBetweenPhase12WaitAndPhase3Launch = 0;
  unsigned freesAfterPhase3Wait = 0;
  int ord = 0;
  (*mod)->walk([&](mlir::func::FuncOp fn) {
    if (fn.getName() != "slm_phases") return;
    for (mlir::Block &b : fn.getBody()) {
      for (mlir::Operation &op : b) {
        auto hi = mlir::dyn_cast<metreon::HostIntrinsicOp>(&op);
        if (!hi) continue;
        ++ord;
        if (hi.getKind() == "gpu::wait" && hi->hasAttr("metreon.auto_await")) {
          if (phase12WaitOrd < 0) phase12WaitOrd = ord;
          else phase3WaitOrd = ord;
        } else if (hi.getKind() == "gpu::launch" && hi.getCalleeAttr() &&
                   hi.getCalleeAttr().getRootReference() == "phase3_lm_head") {
          phase3LaunchOrd = ord;
        } else if (hi.getKind() == "gpu::free" && hi->hasAttr("metreon.early_drop")) {
          if (phase12WaitOrd > 0 && phase3LaunchOrd < 0) {
            ++freesBetweenPhase12WaitAndPhase3Launch;
          } else if (phase3WaitOrd > 0) {
            ++freesAfterPhase3Wait;
          }
        }
      }
    }
  });
  check(phase12WaitOrd > 0, "expected auto_await at end of @phase12 gpu::scope");
  check(phase3LaunchOrd > phase12WaitOrd, "expected phase3 launch after @phase12 auto_await");
  check(freesBetweenPhase12WaitAndPhase3Launch == 3,
        "expected d_q_last, d_k_cache, d_v_cache (3 buffers) freed AFTER @phase12 wait and BEFORE phase3 launch, got " +
            std::to_string(freesBetweenPhase12WaitAndPhase3Launch));
  check(phase3WaitOrd > phase3LaunchOrd, "expected auto_await at end of @phase3 gpu::scope");
  check(freesAfterPhase3Wait == 2,
        "expected d_hidden and d_logits (2 buffers) freed AFTER @phase3 auto_await, got " +
            std::to_string(freesAfterPhase3Wait));

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on multi-phase SLM module");
}

// Test 8 (MEM-2): Early return from inside `gpu::scope(@cx) @exec` inserts
// `auto_await` strictly BEFORE releasing outer `@mem` buffers.
void testStructuredScopeEarlyReturnAutoAwait() {
  const std::string source = std::string(kHeader) + R"(
procedure early_exit_in_scope(@cx: host; flag: i32, n: index) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    lifetime @mem {
        own(@mem) gpu::buffer<f32> a = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> b = gpu::alloc(@cx, @mem; n);
        gpu::scope(@cx) @exec {
            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(a), mut_view(b), n);
            if (flag != 0) {
                return 1; // Must auto-await @exec BEFORE dropping a & b!
            }
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx, /*enableStaticArenaPlanning=*/false);
  check(mlir::succeeded(mod), "importHostExecution failed on early return inside gpu::scope");

  unsigned autoAwaits = 0;
  (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::wait" && hi->hasAttr("metreon.auto_await")) ++autoAwaits;
  });
  check(autoAwaits == 2, "expected auto_await on BOTH early return and normal gpu::scope exit, got " +
                             std::to_string(autoAwaits));

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on early-return gpu::scope module");
}

} // namespace

int main() {
  try {
    testZeroManualFreeAndEarlyReturn();
    testPartialMoveDropFlagAndOwnedParam();
    testLoopBreakContinueDrops();
    testOwnedFactoryReturn();
    testMissingGpuFreeGrantRejected();
    testTamperedMLIRRejectedByVerifier();
    testMultiPhaseEarlyReclamationBeforePhase3();
    testStructuredScopeEarlyReturnAutoAwait();
    std::cout << "MEM-1 + MEM-2 drop elaboration, structured auto-await & early reclamation checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
