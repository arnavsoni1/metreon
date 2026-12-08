#include "metreon/GraphIR/Lowering.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/StaticArenaPlanner.h"
#include "metreon/Parser/Parser.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::graphir::Module parseAndLower(const std::string &source) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  return metreon::graphir::lowerModule(ast, "static-arena-test.mtr");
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
        gpu::store(@cx; dst, i, v * 2.0 + 1.0);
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

// Test 1: Multi-phase SLM symbolic slab packing (`5*n -> 4*n`):
// 5 GPU buffers declared in one `lifetime @mem` pack into 1 single `gpu::alloc(4 * n)`,
// 5 zero-overhead `gpu::slab_slice` ops, and 1 single `gpu::free`, with `d_logits`
// reusing a dead Phase 1/2 buffer's offset!
void testMultiPhaseSymbolicSlabReuse() {
  const std::string source = std::string(kHeader) + R"(
procedure slm_phases(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    lifetime @mem {
        own(@mem) gpu::buffer<f32> d_q_last  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_k_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_v_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_hidden  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_logits  = gpu::alloc(@cx, @mem; n);

        gpu::scope(@cx) @phase12 {
            gpu::launch::phase12_attn(
                @cx, @phase12; 1, 64,
                view(d_q_last), view(d_k_cache), view(d_v_cache),
                mut_view(d_hidden), n
            );
        }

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
  check(mlir::succeeded(mod), "importHostExecution (pre-arena) failed on slm_phases");

  std::vector<metreon::SlabPlanSummary> summaries;
  check(mlir::succeeded(metreon::planStaticSlabArenas(**mod, &summaries)),
        "planStaticSlabArenas failed on slm_phases");
  check(summaries.size() == 1, "expected 1 GPU static slab, got " + std::to_string(summaries.size()));
  check(summaries[0].space == "gpu", "expected gpu slab space");
  check(summaries[0].isSymbolic, "expected symbolic slab for runtime `n`");
  check(summaries[0].memberCount == 5, "expected 5 packed GPU buffers");
  check(summaries[0].naiveUnits == 5, "expected naive size 5*n");
  check(summaries[0].peakUnits == 4,
        "expected interval-colored peak 4*n (d_logits reusing a Phase 1/2 slot), got " +
            std::to_string(summaries[0].peakUnits));

  unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
  std::set<int64_t> usedOffsets;
  (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::alloc") ++gpuAllocs;
    if (hi.getKind() == "gpu::slab_slice") {
      ++gpuSlices;
      if (auto off = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_offset_units"))
        usedOffsets.insert(off.getInt());
    }
    if (hi.getKind() == "gpu::free") ++gpuFrees;
  });
  check(gpuAllocs == 1, "expected exactly 1 gpu::alloc slab, got " + std::to_string(gpuAllocs));
  check(gpuSlices == 5, "expected 5 gpu::slab_slice ops, got " + std::to_string(gpuSlices));
  check(gpuFrees == 1, "expected exactly 1 gpu::free for the slab, got " + std::to_string(gpuFrees));
  check(usedOffsets.size() == 4,
        "expected 5 slices packed into 4 distinct offsets via reuse, got " +
            std::to_string(usedOffsets.size()));

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on slm_phases static slab module");
}

// Test 2: Constant-sized Host + GPU slab packing with reuse & early `return 1`:
//   - GPU buffers `d_in`, `d_out` pack into 1 `gpu::alloc(128)` + 2 `gpu::slab_slice` + 1 `gpu::free`.
//   - Host buffers `h_in`, `h_out` are disjoint in time (`@upload` ends before `@download` starts),
//     so they pack into 1 `host::alloc(64)` (50% host RAM savings, both at offset 0!) + 2 `host::slab_slice`
//     + auto `host::free` on BOTH early `return 1` and normal exit!
void testConstantHostAndGpuSlabPackingWithEarlyReturn() {
  const std::string source = std::string(kHeader) + R"(
procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_out = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_in  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_out = gpu::alloc(@cx, @mem; n);

        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, 3.0);
        }

        gpu::scope(@cx) @upload {
            gpu::upload_async(@cx, @upload; mut_view(d_in), view(h_in));
        }

        gpu::scope(@cx) @compute {
            gpu::launch::vec_scale(@cx, @compute; 1, 64, view(d_in), mut_view(d_out), n);
        }

        gpu::scope(@cx) @download {
            gpu::download_async(@cx, @download; view(d_out), mut_view(h_out));
        }

        for<@cx: host_loop> (index i) in 0..n {
            f32 got = host::load(@cx; view(h_out), i);
            f32 diff = got - 7.0;
            if (diff < -0.001 || diff > 0.001) {
                return 1;
            }
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  // Default `importHostExecution` runs MEM-3 automatically!
  auto mod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(mod), "importHostExecution (with static arena) failed on main");

  unsigned gpuAllocs = 0, gpuSlices = 0, gpuFrees = 0;
  unsigned hostAllocs = 0, hostSlices = 0, hostFrees = 0;
  int64_t gpuPeak = 0, hostPeak = 0, hostNaive = 0;
  (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::alloc") {
      ++gpuAllocs;
      if (auto p = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_peak_units"))
        gpuPeak = p.getInt();
    }
    if (hi.getKind() == "gpu::slab_slice") ++gpuSlices;
    if (hi.getKind() == "gpu::free") ++gpuFrees;
    if (hi.getKind() == "host::alloc") {
      ++hostAllocs;
      if (auto p = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_peak_units"))
        hostPeak = p.getInt();
      if (auto n = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_naive_units"))
        hostNaive = n.getInt();
    }
    if (hi.getKind() == "host::slab_slice") ++hostSlices;
    if (hi.getKind() == "host::free") ++hostFrees;
  });

  check(gpuAllocs == 1 && gpuSlices == 2 && gpuFrees == 1,
        "expected 1 gpu::alloc + 2 gpu::slab_slice + 1 gpu::free");
  check(gpuPeak == 128, "expected co-live GPU slab peak = 128 elems (512B), got " +
                            std::to_string(gpuPeak));
  check(hostAllocs == 1 && hostSlices == 2,
        "expected 1 host::alloc + 2 host::slab_slice");
  check(hostPeak == 64 && hostNaive == 128,
        "expected h_out to reuse h_in's offset 0 (hostPeak=64 vs hostNaive=128), got " +
            std::to_string(hostPeak) + "/" + std::to_string(hostNaive));
  check(hostFrees == 2,
        "expected host slab freed on BOTH early `return 1` and normal exit, got " +
            std::to_string(hostFrees));

  // Verify static byte-capacity ceiling checks (GPU VRAM / TPU VMEM unification):
  // GPU slab is 128 * 4 = 512 bytes; Host slab is 64 * 4 = 256 bytes.
  check(mlir::succeeded(metreon::verifyStaticSlabDisjointness(**mod, 512, 256)),
        "exact capacity budgets (512B GPU, 256B host) must pass");
  {
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyStaticSlabDisjointness(**mod, 256, 256)),
          "GPU capacity budget 256B must reject 512B GPU slab");
    check(mlir::failed(metreon::verifyStaticSlabDisjointness(**mod, 512, 128)),
          "host capacity budget 128B must reject 256B host slab");
  }

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on constant host+GPU slab module");
}

// Test 3: Escaping / moved buffers and loop-local allocations stay safe (never erroneously
// packed into a non-escaping outer slab) while sibling non-escaping buffers still pack.
void testEscapingAndLoopLocalStaySafe() {
  const std::string source = std::string(kHeader) + R"(
procedure make_gpu(@cx: host, @m: Lifetime; n: index) -> own(@m) gpu::buffer<f32>
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    own(@m) gpu::buffer<f32> out = gpu::alloc(@cx, @m; n);
    own(@m) gpu::buffer<f32> scratch1 = gpu::alloc(@cx, @m; n);
    own(@m) gpu::buffer<f32> scratch2 = gpu::alloc(@cx, @m; n);
    gpu::scope(@cx) @init {
        gpu::launch::vec_scale(@cx, @init; 1, 64, view(scratch1), mut_view(scratch2), n);
    }
    return out;
}

procedure loop_allocs(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    for<@cx: host_loop> (index it) in 0..3 {
        lifetime @iter {
            own(@iter) gpu::buffer<f32> a = gpu::alloc(@cx, @iter; n);
            own(@iter) gpu::buffer<f32> b = gpu::alloc(@cx, @iter; n);
            gpu::scope(@cx) @step {
                gpu::launch::vec_scale(@cx, @step; 1, 64, view(a), mut_view(b), n);
            }
        }
    }
    return 0;
}
)";

  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(mod), "importHostExecution failed on escaping + loop-local test");

  // In `make_gpu`: `out` escapes (must NOT be sliced from slab and must NOT be freed),
  // while `scratch1` + `scratch2` pack into 1 slab and auto-free!
  unsigned makeSlices = 0, makeSlabs = 0, makeFrees = 0, makeAllocs = 0;
  (*mod)->walk([&](mlir::func::FuncOp fn) {
    if (fn.getName() != "make_gpu") return;
    fn.walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::alloc") {
        ++makeAllocs;
        if (hi->hasAttr("metreon.is_static_slab")) ++makeSlabs;
      }
      if (hi.getKind() == "gpu::slab_slice") ++makeSlices;
      if (hi.getKind() == "gpu::free") ++makeFrees;
    });
  });
  check(makeAllocs == 2 && makeSlabs == 1 && makeSlices == 2 && makeFrees == 1,
        "make_gpu must keep escaping `out` separate while packing scratch1+scratch2 into 1 slab");

  auto abi = metreon::lowerHostExecution(**mod);
  check(mlir::succeeded(abi), "lowerHostExecution failed on escaping + loop-local module");
}

// Test 4: Independent CompCert-style pre-erasure negative verifier tests:
// Tampered slab MLIR (overlapping co-live slices, out-of-bounds slice,
// concurrent-async-loan overlap, premature slab free) MUST fail closed!
void testTamperedSlabMLIRRejected() {
  const std::string source = std::string(kHeader) + R"(
procedure two_bufs(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    lifetime @mem {
        own(@mem) gpu::buffer<f32> d_a = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_b = gpu::alloc(@cx, @mem; n);
        gpu::scope(@cx) @exec {
            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(d_a), mut_view(d_b), n);
        }
    }
    return 0;
}
)";
  const auto graph = parseAndLower(source);

  // 4a. Tamper: force second slice's offset to 0 (overlapping co-live first slice [0, 64)).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "baseline two_bufs failed");
    std::vector<metreon::HostIntrinsicOp> slices;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::slab_slice") slices.push_back(hi);
    });
    check(slices.size() == 2, "expected 2 gpu::slab_slice ops");
    mlir::OpBuilder b(&ctx);
    slices[1]->setAttr("metreon.slab_offset_units", b.getI64IntegerAttr(0));
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyStaticSlabDisjointness(**mod)),
          "verifier failed to reject overlapping co-live slab slices");
  }

  // 4b. Tamper: push slice out-of-bounds (`offset + size > peakUnits`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "baseline two_bufs failed");
    metreon::HostIntrinsicOp slice;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::slab_slice") slice = hi;
    });
    check(static_cast<bool>(slice), "expected gpu::slab_slice op");
    mlir::OpBuilder b(&ctx);
    slice->setAttr("metreon.slab_offset_units", b.getI64IntegerAttr(96));
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyStaticSlabDisjointness(**mod)),
          "verifier failed to reject out-of-bounds slab slice");
  }

  // 4c. Tamper: move parent slab `gpu::free` BEFORE `gpu::wait` -> async UAF MUST fail!
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "baseline two_bufs failed");
    mlir::Operation *slabFree = nullptr;
    mlir::Operation *waitOp = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::free") slabFree = hi;
      if (hi.getKind() == "gpu::wait") waitOp = hi;
    });
    check(slabFree && waitOp, "expected slab gpu::free and gpu::wait");
    slabFree->moveBefore(waitOp);
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyElaboratedOwnershipAndDrops(**mod)),
          "ownership verifier failed to reject premature slab gpu::free before gpu::wait");
  }

  // 4d. Tamper: async-loan overlap — `d_a` and `d_b` are asynchronously loaned during
  // `@exec` (with zero subsequent SSA uses), and a second concurrent launch on `d_c`
  // and `d_d` runs inside `@exec` before `gpu::wait`! Forcing `d_c` onto `d_a`'s
  // offset [0, 64) MUST be rejected by `verifyStaticSlabDisjointness`!
  {
    const std::string asyncLoanSource = std::string(kHeader) + R"(
procedure async_overlap(@cx: host) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    lifetime @mem {
        own(@mem) gpu::buffer<f32> d_a = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_b = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_c = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_d = gpu::alloc(@cx, @mem; n);
        gpu::scope(@cx) @exec {
            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(d_a), mut_view(d_b), n);
            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(d_c), mut_view(d_d), n);
        }
    }
    return 0;
}
)";
    const auto asyncGraph = parseAndLower(asyncLoanSource);
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(asyncGraph, ctx);
    check(mlir::succeeded(mod), "baseline async_overlap failed");

    // Verify planner kept all 4 slices at distinct offsets (peak = 256) because
    // `d_a` and `d_b`'s async loans `@exec` are still active when `d_c` & `d_d` launch!
    int64_t peak = 0;
    std::vector<metreon::HostIntrinsicOp> slices;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::alloc" && hi->hasAttr("metreon.is_static_slab")) {
        if (auto p = hi->getAttrOfType<mlir::IntegerAttr>("metreon.slab_peak_units"))
          peak = p.getInt();
      }
      if (hi.getKind() == "gpu::slab_slice") slices.push_back(hi);
    });
    check(peak == 256 && slices.size() == 4,
          "async loans on d_a/d_b must prevent d_c/d_d from reusing offsets before gpu::wait, got peak=" +
              std::to_string(peak));

    // Now tamper `slices[2]` (`d_c`) to reuse `slices[0]` (`d_a`)'s offset.
    mlir::OpBuilder b(&ctx);
    auto off0 = slices[0]->getAttrOfType<mlir::IntegerAttr>("metreon.slab_offset_units");
    slices[2]->setAttr("metreon.slab_offset_units", off0);
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(metreon::verifyStaticSlabDisjointness(**mod)),
          "verifier failed to reject slice overlapping a concurrently async-loaned slice");
  }
}

} // namespace

int main() {
  try {
    testMultiPhaseSymbolicSlabReuse();
    testConstantHostAndGpuSlabPackingWithEarlyReturn();
    testEscapingAndLoopLocalStaySafe();
    testTamperedSlabMLIRRejected();
    std::cout << "MEM-3 static slab arena planner & disjointness verifier checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
