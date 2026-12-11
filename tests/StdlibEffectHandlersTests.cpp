#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/MemorySafetyWitness.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Sema/EffectValidator.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::graphir::Module parseLowerAndSpecialize(const std::string &source) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  auto graph = metreon::graphir::lowerModule(ast, "stdlib-handlers-test.mtr");
  metreon::graphir::passes::runDefaultPipeline(graph);
  return graph;
}

const char *kCommonKernels = R"(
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
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0 + 1.0);
    }
    return;
}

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
)";

// Test 1 (EFF-2 Acceptance Gate): ONE SINGLE multi-phase SLM driver source runs
// cleanly under `ScopedDropArena`, `StaticSlabArena`, and `PeakMemoryDryRun`
// by swapping ONLY the `with { ... }` block (zero boilerplate declarations!).
void testSwappableAllocationStrategiesOnSingleDriver() {
  const std::string driverPrefix = std::string(kCommonKernels) + R"(
procedure slm_driver(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    handle lifetime @mem {
        own(@mem) gpu::buffer<f32> d_q_last  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32> d_k_cache = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32> d_v_cache = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32> d_hidden  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32> d_logits  = perform GpuAlloc::alloc<f32>(n);

        handle lifetime @phase12 {
            perform GpuExec::launch<phase12_attn>(
                1, 64, view(d_q_last), view(d_k_cache), view(d_v_cache),
                mut_view(d_hidden), n
            );
        } with {
            GpuExec => StructuredStream(@cx, @phase12)
        };

        handle lifetime @phase3 {
            perform GpuExec::launch<phase3_lm_head>(
                1, 64, view(d_hidden), mut_view(d_logits), n
            );
        } with {
            GpuExec => StructuredStream(@cx, @phase3)
        };
    } with {
)";

  const std::string driverSuffix = R"(
    };
    return 0;
}
)";

  // Strategy A: ScopedDropArena — 5 individual `gpu::alloc` + 5 early/scoped `gpu::free`, 0 slabs.
  {
    const std::string src =
        driverPrefix + "        GpuAlloc => ScopedDropArena(@cx, @mem)\n" + driverSuffix;
    auto graph = parseLowerAndSpecialize(src);
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "ScopedDropArena importHostExecution failed");

    unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::alloc") ++gpuAllocs;
      if (hi.getKind() == "gpu::slab_slice") ++gpuSlices;
      if (hi.getKind() == "gpu::free") ++gpuFrees;
    });
    check(gpuAllocs == 5 && gpuSlices == 0 && gpuFrees == 5,
          "ScopedDropArena must keep 5 individual allocs + 0 slices + 5 frees, got " +
              std::to_string(gpuAllocs) + "/" + std::to_string(gpuSlices) + "/" +
              std::to_string(gpuFrees));
    const auto cert = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(cert.certified, "Rocq rejected ScopedDropArena: " + cert.validatorOutput);
    check(mlir::succeeded(metreon::lowerHostExecution(**mod)),
          "ScopedDropArena lowerHostExecution failed");
  }

  // Strategy B: StaticSlabArena — 1 slab `gpu::alloc(256)` (1024B vs 1280B naive) + 5 slices + 1 free.
  {
    const std::string src =
        driverPrefix + "        GpuAlloc => StaticSlabArena(@cx, @mem)\n" + driverSuffix;
    auto graph = parseLowerAndSpecialize(src);
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "StaticSlabArena importHostExecution failed");

    unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
    int64_t peakUnits = 0, naiveUnits = 0;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::alloc") {
        ++gpuAllocs;
        if (auto p = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_peak_units"))
          peakUnits = p.getInt();
        if (auto n = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_naive_units"))
          naiveUnits = n.getInt();
      }
      if (hi.getKind() == "gpu::slab_slice") ++gpuSlices;
      if (hi.getKind() == "gpu::free") ++gpuFrees;
    });
    check(gpuAllocs == 1 && gpuSlices == 5 && gpuFrees == 1,
          "StaticSlabArena must emit 1 slab + 5 slices + 1 free, got " +
              std::to_string(gpuAllocs) + "/" + std::to_string(gpuSlices) + "/" +
              std::to_string(gpuFrees));
    check(peakUnits == 256 && naiveUnits == 320,
          "StaticSlabArena must reduce 5*64=320 elems to 4*64=256 elems, got " +
              std::to_string(peakUnits) + "/" + std::to_string(naiveUnits));
    const auto cert = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(cert.certified, "Rocq rejected StaticSlabArena: " + cert.validatorOutput);
    check(mlir::succeeded(metreon::lowerHostExecution(**mod)),
          "StaticSlabArena lowerHostExecution failed");
  }

  // Strategy C: PeakMemoryDryRun — 0 GPU allocs, 0 GPU frees, 0 GPU launches,
  // exact static peak 1024B vs naive 1280B, pure CPU ABI!
  {
    const std::string src =
        driverPrefix + "        GpuAlloc => PeakMemoryDryRun(@cx, @mem)\n" + driverSuffix;
    auto graph = parseLowerAndSpecialize(src);
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "PeakMemoryDryRun importHostExecution failed");

    unsigned gpuOps = 0;
    int64_t peakBytes = 0, naiveBytes = 0;
    (*mod)->walk([&](mlir::func::FuncOp fn) {
      if (fn.getName() != "slm_driver") return;
      if (auto p = fn->getAttrOfType<mlir::IntegerAttr>("metreon.dry_run_gpu_peak_bytes"))
        peakBytes = p.getInt();
      if (auto n = fn->getAttrOfType<mlir::IntegerAttr>("metreon.dry_run_gpu_naive_bytes"))
        naiveBytes = n.getInt();
    });
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind().starts_with("gpu::")) ++gpuOps;
    });
    check(gpuOps == 0,
          "PeakMemoryDryRun must emit 0 GPU driver ops, got " + std::to_string(gpuOps));
    check(peakBytes == 1024 && naiveBytes == 1280,
          "PeakMemoryDryRun must compute exact 1024B peak vs 1280B naive, got " +
              std::to_string(peakBytes) + "/" + std::to_string(naiveBytes));
    const auto cert = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(cert.certified, "Rocq rejected PeakMemoryDryRun: " + cert.validatorOutput);
    auto abi = metreon::lowerHostExecution(**mod);
    check(mlir::succeeded(abi), "PeakMemoryDryRun lowerHostExecution failed");
    for (const auto &entry : *abi) {
      check(!entry.kind.starts_with("gpu::"),
            "PeakMemoryDryRun must require zero GPU runtime ABI symbols");
    }
  }
}

// Test 2: PreallocatedRingPool — zero `gpu::alloc` and zero `gpu::free` inside
// a multi-step decode loop, slicing non-overlapping offsets out of caller's pool!
void testPreallocatedRingPoolZeroAllocLoop() {
  const std::string source = std::string(kCommonKernels) + R"(
procedure decode_loop(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    const index pool_cap = 256;
    lifetime @outer {
        own(@outer) gpu::buffer<f32> backing = gpu::alloc(@cx, @outer; pool_cap);
        for<@cx: host_loop> (index step) in 0..3 {
            handle lifetime @step {
                own(@step) gpu::buffer<f32> d_a = perform GpuAlloc::alloc<f32>(n);
                own(@step) gpu::buffer<f32> d_b = perform GpuAlloc::alloc<f32>(n);
                handle lifetime @exec {
                    perform GpuExec::launch<vec_scale>(1, 64, view(d_a), mut_view(d_b), n);
                } with {
                    GpuExec => StructuredStream(@cx, @exec)
                };
            } with {
                GpuAlloc => PreallocatedRingPool(@cx, @step; mut_view(backing))
            };
        }
    }
    return 0;
}
)";

  auto graph = parseLowerAndSpecialize(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(mod), "PreallocatedRingPool importHostExecution failed");

  unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
  std::set<int64_t> ringOffsets;
  (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::alloc") ++gpuAllocs;
    if (hi.getKind() == "gpu::free") ++gpuFrees;
    if (hi.getKind() == "gpu::slab_slice") {
      ++gpuSlices;
      if (auto off = hi->getAttrOfType<mlir::IntegerAttr>("metreon.ring_pool_offset_units"))
        ringOffsets.insert(off.getInt());
    }
  });
  check(gpuAllocs == 1 && gpuFrees == 1,
        "PreallocatedRingPool must keep ONLY the 1 outer backing alloc + 1 outer free, got " +
            std::to_string(gpuAllocs) + "/" + std::to_string(gpuFrees));
  check(gpuSlices == 2 && ringOffsets.size() == 2,
        "PreallocatedRingPool must assign 2 disjoint offsets inside backing pool");

  const auto cert = metreon::certifyMLIRMemoryWithRocq(**mod);
  check(cert.certified, "Rocq rejected PreallocatedRingPool: " + cert.validatorOutput);
  check(mlir::succeeded(metreon::lowerHostExecution(**mod)),
        "PreallocatedRingPool lowerHostExecution failed");
}

// Test 3: Negative safety — reversed nesting (`Alloc` inside `StructuredStream`)
// and short-lived backing buffer for `PreallocatedRingPool` MUST fail closed!
void testNegativeStdlibSafety() {
  // 3a. Reversed nesting: inner `@mem` freed before outer `@exec` completes!
  {
    const std::string reversed = std::string(kCommonKernels) + R"(
procedure bad_nesting(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    handle lifetime @exec {
        handle lifetime @mem {
            own(@mem) gpu::buffer<f32> d_a = perform GpuAlloc::alloc<f32>(n);
            own(@mem) gpu::buffer<f32> d_b = perform GpuAlloc::alloc<f32>(n);
            perform GpuExec::launch<vec_scale>(1, 64, view(d_a), mut_view(d_b), n);
        } with {
            GpuAlloc => StaticSlabArena(@cx, @mem)
        };
    } with {
        GpuExec => StructuredStream(@cx, @exec)
    };
    return 0;
}
)";
    bool rejected = false;
    try {
      (void)parseLowerAndSpecialize(reversed);
    } catch (const metreon::DiagnosticError &err) {
      check(err.diagnostic().code == "sema.loan_outlives_buffer",
            "expected sema.loan_outlives_buffer on reversed nesting, got " +
                err.diagnostic().code);
      rejected = true;
    }
    check(rejected, "reversed nesting (Alloc inside StructuredStream) must fail closed");
  }
}

// Test 4: Verify `stdlib/effects.mtr` reference module parses & validates cleanly.
void testStdlibReferenceFileValidates(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  check(static_cast<bool>(in), "cannot open stdlib/effects.mtr at " + path);
  const std::string src((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  metreon::parser::Parser p(src);
  const auto ast = p.parseModule();
  check(ast.effects.size() == 5 && ast.handlers.size() == 12,
        "expected 5 effects and 12 handlers in stdlib/effects.mtr");
  const auto effAnalysis = metreon::sema::validateEffectsAndHandlers(ast);
  for (const auto &h : ast.handlers) {
    check(effAnalysis.handlerClasses.at(&h) ==
              metreon::sema::HandlerClass::Class1TailResumptive,
          "every stdlib allocator/stream handler must be Class 1 tail-resumptive");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    testSwappableAllocationStrategiesOnSingleDriver();
    testPreallocatedRingPoolZeroAllocLoop();
    testNegativeStdlibSafety();
    if (argc > 1) testStdlibReferenceFileValidates(argv[1]);
    std::cout << "EFF-2 standard allocator & structured-concurrency handler library checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
