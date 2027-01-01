#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/TPUProfile.h"
#include "metreon/Verification/TPUVerification.h"

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/StaticArenaPlanner.h"
#include "metreon/MLIR/TPUVerification.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#endif

#include <algorithm>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace metreon;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

graphir::Module lowerAndOptimize(const std::string &source, const char *name,
                                 bool optimize = true) {
  parser::Parser parser(source);
  auto module = graphir::lowerModule(parser.parseModule(), name, false);
  if (optimize) graphir::passes::runDefaultPipeline(module);
  return module;
}

bool hasViolationCode(const verification::TPUVerificationReport &report,
                      const std::string &code) {
  for (const auto &v : report.violations) {
    if (v.code == code) return true;
  }
  return false;
}

std::string summarizeViolations(const verification::TPUVerificationReport &report) {
  std::ostringstream os;
  for (const auto &v : report.violations) {
    os << "[" << v.gate << "/" << v.code << "] " << v.callableName << " ("
       << v.subject << "): " << v.message << "; ";
  }
  return os.str();
}

void walkMutableOps(
    std::vector<graphir::CallableOperation> &ops,
    const std::function<void(graphir::CallableOperation &)> &fn) {
  for (auto &op : ops) {
    fn(op);
    walkMutableOps(op.body, fn);
    walkMutableOps(op.condition, fn);
    walkMutableOps(op.alternative, fn);
    walkMutableOps(op.initialization, fn);
    walkMutableOps(op.step, fn);
    walkMutableOps(op.offerBranches, fn);
  }
}

// ============================================================================
// Positive Case 1: Tiled bf16 GEMM + Disjoint-Phase VMEM Arena Offset Reuse (G7)
// ============================================================================
void testValidTiledGemmAndVmemArenaReuse() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    dma_copy<tpu::vmem, tpu::hbm>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>,
    vector_compute<f32>,
    tpu_vmem,
    vmem_budget<16777216>
} tc;

procedure tpu_tiled_gemm_reuse(@cx: tc) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, dma_copy<tpu::vmem, tpu::hbm>,
      await_completion<tpu::LocalDma>, tensor_compute<bf16>,
      vector_compute<f32>, tpu_vmem}
{
    f32 z = 0.0;
    f32 out = 0.0;
    lifetime @scratch {
        own(@scratch) tpu::hbm_buffer<bf16, 128, 128> hbm_a = tpu::alloc_hbm<bf16, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) tpu::hbm_buffer<bf16, 128, 128> hbm_b = tpu::alloc_hbm<bf16, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) tpu::hbm_buffer<f32, 128, 128> hbm_out = tpu::alloc_hbm<f32, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) tpu::dma_semaphore sem0 = tpu::sem_alloc(@cx, @scratch);
        own(@scratch) tpu::dma_semaphore sem1 = tpu::sem_alloc(@cx, @scratch);

        // Phase 1: two co-live 128x128 bf16 tiles (32 KiB each = 64 KiB).
        own(@scratch) tpu::vmem_tile<bf16, 128, 128> tile_a = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) tpu::vmem_tile<bf16, 128, 128> tile_b = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        lifetime @dma1 {
            tpu::enqueue_dma(@cx, @dma1; view(hbm_a), mut_view(tile_a), sem0);
            tpu::enqueue_dma(@cx, @dma1; view(hbm_b), mut_view(tile_b), sem1);
            tpu::wait_dma(@cx, @dma1; sem0);
            tpu::wait_dma(@cx, @dma1; sem1);
            f32 acc = tpu::matmul<bf16>(@cx; view(tile_a), view(tile_b), z);
            out = acc;
        }

        // Phase 2: tile_a and tile_b are dead after @dma1; tile_c (128x128 f32 = 64 KiB)
        // must reuse offset 0 of the VMEM arena so peak == 64 KiB < naive 128 KiB!
        own(@scratch) tpu::vmem_tile<f32, 128, 128> tile_c = tpu::alloc_vmem<f32, 128, 128>(@cx, @scratch; 128, 128);
        tpu::vmem_store(@cx; mut_view(tile_c), 0, out);
        lifetime @dma2 {
            tpu::enqueue_dma(@cx, @dma2; view(tile_c), mut_view(hbm_out), sem0);
            tpu::wait_dma(@cx, @dma2; sem0);
        }
    }
    return out;
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_gemm_reuse.mtr", true);
  const auto report =
      verification::verifyTPUModule(mod, verification::tpuV5eProfile());
  check(report.accepted(),
        "valid tiled GEMM with VMEM reuse failed: " + summarizeViolations(report));
  check(report.checkedDMAs >= 3, "expected at least 3 checked DMAs");
  check(!report.arenaPlans.empty(), "expected VMEM arena plan");

  const auto &plan = report.arenaPlans.front();
  check(plan.dynamicNaiveVmemBytes == 131072,
        "expected naive VMEM = 32 KiB + 32 KiB + 64 KiB = 131072 bytes, got " +
            std::to_string(plan.dynamicNaiveVmemBytes));
  check(plan.dynamicPeakVmemBytes == 65536,
        "expected interval-colored peak VMEM = 65536 bytes (offset reuse!), got " +
            std::to_string(plan.dynamicPeakVmemBytes));
  check(plan.dynamicPeakVmemBytes < plan.dynamicNaiveVmemBytes,
        "expected VMEM offset reuse to reduce peak below naive sum");

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
  mlir::MLIRContext ctx;
  verification::TPUVerificationReport mlirReport;
  std::vector<SlabPlanSummary> summaries;
  auto mlirMod = importAndVerifyTPUExecution(
      mod, ctx, verification::tpuV5eProfile(), /*enableArenaPlanning=*/true,
      &mlirReport, &summaries);
  check(mlir::succeeded(mlirMod), "MLIR importAndVerifyTPUExecution must succeed");

  bool sawVmemSlab = false;
  for (const auto &s : summaries) {
    if (s.space == "tpu::vmem" && s.memberCount == 3) {
      sawVmemSlab = true;
      check(s.peakUnits == 65536 && s.naiveUnits == 131072,
            "MLIR VMEM static slab must pack 3 disjoint-phase tiles into 65536B (naive 131072B)");
    }
  }
  check(sawVmemSlab, "expected MLIR StaticArenaPlanner to emit a tpu::vmem static slab");

  std::size_t vmemSlabs = 0, vmemSlices = 0, vmemFrees = 0;
  (*mlirMod)->walk([&](TpuIntrinsicOp op) {
    if (op.getKind() == "tpu::alloc_vmem" && op->hasAttr("metreon.is_static_slab"))
      ++vmemSlabs;
    if (op.getKind() == "tpu::vmem_slab_slice") ++vmemSlices;
    if (op.getKind() == "tpu::free_vmem") ++vmemFrees;
  });
  check(vmemSlabs == 1 && vmemSlices == 3 && vmemFrees >= 1,
        "expected 1 VMEM static slab, 3 slab slices, and deterministic tpu::free_vmem");
#endif
}

// ============================================================================
// Positive Case 2: Ping-Pong Double Buffer + C=2 TPU Pipeline + Balanced Semaphores
// ============================================================================
void testValidPingPongSemaphoresAndTPUPipeline() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    semaphore_signal<tpu::core>,
    tpu_vmem
} tc;

resource TpuTileSlot<S: MemorySpace> {
    policy tpu_vmem_pool;
    droppable state Empty(slot: index);
    must_complete state InFlight(slot: index, ev: own event<tpu::LocalDma>);
    droppable state Ready(slot: index);

    transition start<C: Context>(@cx: C; self: own Empty) -> InFlight
        !{dma_copy<tpu::hbm, tpu::vmem>}
        where C allows {dma_copy<tpu::hbm, tpu::vmem>};

    await transition complete<C: Context>(@cx: C; self: own InFlight) -> Ready
        !{await_completion<tpu::LocalDma>}
        where C allows {await_completion<tpu::LocalDma>};
}

pool ping_pong_vmem : TpuTileSlot<tpu::vmem> {
    capacity 2;
    tile_shape [128, 128];
};

protocol TileFlow roles producer, consumer {
    state Open {
        producer -> consumer: tile(value: f32) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}

pipeline TpuPingPongPipe(
    input a: f32,
    output c: f32
) {
    edge tile_q: channel<TileFlow> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }

    stage dma_loader(
        @cx: tc;
        src: f32,
        out_ch: TileFlow::producer<Open>
    ) -> void {
        channel::send::tile(out_ch, src);
        channel::send::tile(out_ch, src + 1.0);
        channel::send::stop(out_ch);
        return;
    }

    stage mxu_consumer(
        @cx: tc;
        in_ch: TileFlow::consumer<Open>,
        dst: f32
    ) -> void {
        f32 v0 = channel::recv::tile(in_ch);
        f32 v1 = channel::recv::tile(in_ch);
        channel::recv::stop(in_ch);
        f32 sum = v0 + v1 + dst;
        return;
    }

    topology {
        a                 => dma_loader.src;
        dma_loader.out_ch =>[tile_q] mxu_consumer.in_ch;
        mxu_consumer.dst  => c;
    }

    schedule tpu_v5e {
        kernel worker = fuse(dma_loader, mxu_consumer) {
            blocks 1;
        }
        place dma_loader on worker.core[0];
        place mxu_consumer on worker.core[1];
    }
}

procedure tpu_sem_sync(@cx: tc) -> void
    !{semaphore_signal<tpu::core>, await_completion<tpu::LocalDma>}
{
    lifetime @s {
        own(@s) tpu::semaphore bsem = tpu::sem_alloc<sync>(@cx, @s);
        tpu::sem_signal(@cx; bsem, 1);
        tpu::sem_wait(@cx; bsem, 1);
    }
    return;
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_ping_pong_pipe.mtr", true);
  const auto report =
      verification::verifyTPUModule(mod, verification::tpuV5eProfile());
  check(report.accepted(),
        "valid ping-pong pool + TPU pipeline + balanced semaphores failed: " +
            summarizeViolations(report));
  check(report.checkedPipelines == 1, "expected 1 checked TPU pipeline");
  check(report.checkedSemaphores >= 1, "expected >= 1 checked semaphore");
  check(report.behavioralStatus == verification::VerificationStatus::UnboundedProved,
        "expected UnboundedProved behavioral status for C=2 TPU pipeline");
  check(!report.certificates.empty(),
        "expected CompatibilityCertificate for verified TPU pipeline");
}

// ============================================================================
// Positive Case 3: Class 2 Abortive Unwind Auto-Await on TpuDmaStream (G7)
// ============================================================================
void testClass2AbortUnwindAutoAwaitOnTpuDmaStream() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;

effect AbortTile {
    op fail_tile(code: f32) -> f32;
}

handler CatchAbortTile() handles AbortTile {
    op fail_tile(code: f32) {
        return code;
    }
}

procedure tpu_abort_auto_await(@cx: tc; should_abort: bool) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem}
{
    return handle {
        f32 val = 0.0;
        lifetime @vmem {
            own(@vmem) tpu::hbm_buffer<f32, 8, 128> hbm = tpu::alloc_hbm<f32, 8, 128>(@cx, @vmem; 8, 128);
            own(@vmem) tpu::vmem_tile<f32, 8, 128> tile = tpu::alloc_vmem<f32, 8, 128>(@cx, @vmem; 8, 128);
            own(@vmem) tpu::dma_semaphore sem = tpu::sem_alloc(@cx, @vmem);
            handle lifetime @exec {
                perform TpuDma::enqueue<f32>(view(hbm), mut_view(tile));
                if (should_abort) {
                    f32 err = perform AbortTile::fail_tile(-1.0);
                    return err;
                }
                perform TpuDma::wait();
            } with {
                TpuDma => TpuDmaStream(@cx, @exec)
            };
            val = tpu::vmem_load(@cx; view(tile), 0);
        }
        return val;
    } with {
        AbortTile => CatchAbortTile()
    };
}
)";
  auto mod = lowerAndOptimize(source, "tpu_abort_auto_await.mtr", true);
  const auto report =
      verification::verifyTPUModule(mod, verification::tpuV5eProfile());
  check(report.accepted(),
        "Class 2 abortive unwind inside TpuDmaStream must succeed via auto-await: " +
            summarizeViolations(report));
  check(!report.autoAwaitInsertions.empty(),
        "expected Gate T2 to record deterministic auto-await insertion on abort unwind");

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
  mlir::MLIRContext ctx;
  auto mlirMod = importAndVerifyTPUExecution(
      mod, ctx, verification::tpuV5eProfile(), /*enableArenaPlanning=*/true);
  check(mlir::succeeded(mlirMod),
        "MLIR drop elaboration + ownership verification must accept Class 2 abort auto-await");
  std::size_t autoAwaits = 0, freeVmem = 0;
  (*mlirMod)->walk([&](TpuIntrinsicOp op) {
    if (op.getKind() == "tpu::wait_dma" && op->hasAttr("metreon.auto_await"))
      ++autoAwaits;
    if (op.getKind() == "tpu::free_vmem") ++freeVmem;
  });
  check(autoAwaits >= 1,
        "expected DropElaboration to materialize at least one metreon.auto_await tpu::wait_dma");
  check(freeVmem >= 1,
        "expected DropElaboration to materialize deterministic tpu::free_vmem drops");
#endif

  const std::size_t materialized = verification::elaborateGraphIRTPUAutoAwaits(mod);
  check(materialized >= 1,
        "expected elaborateGraphIRTPUAutoAwaits to materialize >= 1 GraphIR LoanRelease op");
}

// ============================================================================
// Positive Case 4: Misaligned [4, 128] VMEM tile paired with tpu::relayout
// ============================================================================
void testMisalignedTileWithExplicitRelayoutPasses() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    tpu_vmem,
    vector_compute<f32>
} tc;

procedure tpu_relayout_ok(@cx: tc) -> void !{tpu_vmem, vector_compute<f32>} {
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 4, 128> narrow = tpu::alloc_vmem<f32, 4, 128>(@cx, @m; 4, 128);
        view(@m) tpu::vmem_span<f32, 4, 128> rl = tpu::relayout<f32>(@cx; view(narrow));
        f32 v = tpu::vmem_load(@cx; rl, 0);
        f32 keep = v;
    }
    return;
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_relayout_ok.mtr", true);
  const auto report =
      verification::verifyTPUModule(mod, verification::tpuV5eProfile());
  check(report.accepted(),
        "misaligned tile explicitly paired with tpu::relayout must pass T3: " +
            summarizeViolations(report));
}

// ============================================================================
// Negative Cases: Gate T1 (Memory Space & Context Authority)
// ============================================================================
void testGateT1NegativeRejections() {
  const std::string baseSource = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>,
    tpu_vmem
} tc;

context Tpu::VectorUnit grants {
    vector_compute<f32>,
    tpu_vmem
} vpu;

procedure t1_base(@cx: tc) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>,
      tensor_compute<bf16>, tpu_vmem}
{
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::hbm_buffer<f32, 8, 128> hbm = tpu::alloc_hbm<f32, 8, 128>(@cx, @m; 8, 128);
        own(@m) tpu::vmem_tile<f32, 8, 128> v = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
        own(@m) tpu::dma_semaphore sem = tpu::sem_alloc(@cx, @m);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(hbm), mut_view(v), sem);
            tpu::wait_dma(@cx, @dma; sem);
            r = tpu::vmem_load(@cx; view(v), 0);
        }
    }
    return r;
}

procedure t1_vpu(@cx: vpu) -> f32 !{vector_compute<f32>, tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 8, 128> v = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
        r = tpu::vmem_load(@cx; view(v), 0);
    }
    return r;
}
)";
  const auto cleanMod = lowerAndOptimize(baseSource, "t1_base.mtr", true);
  check(verification::verifyTPUModule(cleanMod).accepted(),
        "t1_base must be clean before mutation");

  // (a) Direct HBM load (mutating TileLoad operand to point at hbm allocation).
  {
    auto mod = lowerAndOptimize(baseSource, "t1_a.mtr", true);
    graphir::CallableValueId hbmId = 0;
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::Alloc &&
          op.name == "tpu::alloc_hbm") {
        hbmId = op.id;
      }
      if (op.kind == graphir::CallableOperationKind::TileLoad && hbmId != 0) {
        op.operands[0] = hbmId;
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t1.direct_hbm_access"),
          "expected tpu.t1.direct_hbm_access on direct HBM load, got: " +
              summarizeViolations(rep));
#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
    mlir::MLIRContext ctx;
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) {
      return mlir::success();
    });
    check(mlir::failed(importAndVerifyTPUExecution(mod, ctx)),
          "MLIR importAndVerifyTPUExecution must fail closed on T1 direct HBM load");
#endif
  }

  // (b) Reverse DMA (`tpu::vmem -> tpu::hbm`) without matching directional grant.
  {
    auto mod = lowerAndOptimize(baseSource, "t1_b.mtr", true);
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::LoanAcquire) {
        op.attributes["dma_src_space"] = "tpu::vmem";
        op.attributes["dma_dst_space"] = "tpu::hbm";
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t1.missing_directional_dma_grant"),
          "expected tpu.t1.missing_directional_dma_grant, got: " +
              summarizeViolations(rep));
  }

  // (c) TensorMatmul inside Tpu::VectorUnit (forbids MXU!).
  {
    auto mod = lowerAndOptimize(baseSource, "t1_c.mtr", true);
    walkMutableOps(mod.procedureGraphs()[1].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::TileLoad) {
        op.kind = graphir::CallableOperationKind::TensorMatmul;
        op.name = "tpu::matmul";
        op.attributes["dtype"] = "bf16";
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t1.vector_unit_forbids_mxu"),
          "expected tpu.t1.vector_unit_forbids_mxu, got: " +
              summarizeViolations(rep));
  }
}

// ============================================================================
// Negative Cases: Gate T2 (DMA Loans, Aliasing, Semaphores, Unwind Leaks)
// ============================================================================
void testGateT2NegativeRejections() {
  const std::string baseSource = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;

procedure t2_base(@cx: tc) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem}
{
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::hbm_buffer<f32, 8, 128> hbm = tpu::alloc_hbm<f32, 8, 128>(@cx, @m; 8, 128);
        own(@m) tpu::vmem_tile<f32, 8, 128> v0 = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
        own(@m) tpu::vmem_tile<f32, 8, 128> v1 = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
        own(@m) tpu::dma_semaphore sem0 = tpu::sem_alloc(@cx, @m);
        own(@m) tpu::dma_semaphore sem1 = tpu::sem_alloc(@cx, @m);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(hbm), mut_view(v0), sem0);
            tpu::wait_dma(@cx, @dma; sem0);
            r = tpu::vmem_load(@cx; view(v0), 0);
            tpu::vmem_store(@cx; mut_view(v1), 0, r);
        }
    }
    return r;
}
)";
  const auto cleanMod = lowerAndOptimize(baseSource, "t2_base.mtr", true);
  check(verification::verifyTPUModule(cleanMod).accepted(),
        "t2_base must be clean before mutation");

  // (a) Pre-wait read hazard + leaked DMA (remove wait_dma before vmem_load).
  {
    auto mod = lowerAndOptimize(baseSource, "t2_a.mtr", true);
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::LifetimeScope &&
          op.name == "dma") {
        std::erase_if(op.body, [](const graphir::CallableOperation &c) {
          return c.kind == graphir::CallableOperationKind::LoanRelease;
        });
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t2.pre_wait_read_hazard"),
          "expected tpu.t2.pre_wait_read_hazard, got: " + summarizeViolations(rep));
    check(hasViolationCode(rep, "tpu.t2.leaked_in_flight_dma"),
          "expected tpu.t2.leaked_in_flight_dma on unawaited raw @dma scope, got: " +
              summarizeViolations(rep));
  }

  // (b) Pre-wait write hazard (change vmem_store to target loaned v0 while DMA in flight).
  {
    auto mod = lowerAndOptimize(baseSource, "t2_b.mtr", true);
    graphir::CallableValueId v0Id = 0;
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::Variable && op.name == "v0") {
        v0Id = op.id;
      }
      if (op.kind == graphir::CallableOperationKind::LifetimeScope &&
          op.name == "dma") {
        std::erase_if(op.body, [](const graphir::CallableOperation &c) {
          return c.kind == graphir::CallableOperationKind::LoanRelease;
        });
        for (auto &c : op.body) {
          if (c.kind == graphir::CallableOperationKind::TileStore && v0Id != 0)
            c.operands[0] = v0Id;
        }
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t2.pre_wait_write_hazard"),
          "expected tpu.t2.pre_wait_write_hazard, got: " + summarizeViolations(rep));
  }

  // (c) Overlapping DMA alias hazard + in-flight semaphore reuse (duplicate enqueue_dma before wait).
  {
    auto mod = lowerAndOptimize(baseSource, "t2_c.mtr", true);
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::LifetimeScope &&
          op.name == "dma") {
        for (auto it = op.body.begin(); it != op.body.end(); ++it) {
          if (it->kind == graphir::CallableOperationKind::LoanAcquire) {
            auto dup = *it;
            dup.id = 99999;
            op.body.insert(std::next(it), dup);
            break;
          }
        }
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t2.overlapping_dma_alias_hazard") &&
              hasViolationCode(rep, "tpu.t2.in_flight_semaphore_reuse"),
          "expected overlapping_dma_alias_hazard & in_flight_semaphore_reuse, got: " +
              summarizeViolations(rep));
  }

  // (d) Stale / unissued DMA wait (duplicate wait_dma).
  {
    auto mod = lowerAndOptimize(baseSource, "t2_d.mtr", true);
    walkMutableOps(mod.procedureGraphs()[0].body(), [&](graphir::CallableOperation &op) {
      if (op.kind == graphir::CallableOperationKind::LifetimeScope &&
          op.name == "dma") {
        for (auto it = op.body.begin(); it != op.body.end(); ++it) {
          if (it->kind == graphir::CallableOperationKind::LoanRelease) {
            auto dup = *it;
            dup.id = 99998;
            op.body.insert(std::next(it), dup);
            break;
          }
        }
      }
    });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t2.unissued_or_stale_dma_wait"),
          "expected tpu.t2.unissued_or_stale_dma_wait, got: " +
              summarizeViolations(rep));
  }

  // (e) Leaked in-flight DMA on Class 2 abortive unwind from a NON-auto_await raw `@dma` scope.
  {
    const std::string rawAbortSource = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;

effect AbortNow {
    op boom(code: f32) -> f32;
}

handler CatchBoom() handles AbortNow {
    op boom(code: f32) { return code; }
}

procedure raw_dma_abort_leak(@cx: tc; flag: bool) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem}
{
    return handle {
        lifetime @m {
            own(@m) tpu::hbm_buffer<f32, 8, 128> hbm = tpu::alloc_hbm<f32, 8, 128>(@cx, @m; 8, 128);
            own(@m) tpu::vmem_tile<f32, 8, 128> tile = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
            own(@m) tpu::dma_semaphore sem = tpu::sem_alloc(@cx, @m);
            lifetime @dma {
                tpu::enqueue_dma(@cx, @dma; view(hbm), mut_view(tile), sem);
                if (flag) {
                    f32 e = perform AbortNow::boom(-1.0);
                    f32 keep = e;
                }
                tpu::wait_dma(@cx, @dma; sem);
            }
        }
        return 0.0;
    } with {
        AbortNow => CatchBoom()
    };
}
)";
    const auto mod = lowerAndOptimize(rawAbortSource, "raw_dma_abort_leak.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t2.leaked_in_flight_dma"),
          "expected Class 2 abort out of raw @dma scope to fail with leaked_in_flight_dma, got: " +
              summarizeViolations(rep));
  }

  // (f) Unawaited `must_complete` TPU DMA resource handle.
  {
    const std::string resSource = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>
} tc;

resource DmaTx<S: MemorySpace> {
    droppable state Idle(slot: index);
    must_complete state InFlight(slot: index, ev: own event<tpu::LocalDma>);
    droppable state Done(slot: index);

    transition start<C: Context>(@cx: C; self: own Idle) -> InFlight
        !{dma_copy<tpu::hbm, tpu::vmem>}
        where C allows {dma_copy<tpu::hbm, tpu::vmem>};

    await transition finish<C: Context>(@cx: C; self: own InFlight) -> Done
        !{await_completion<tpu::LocalDma>}
        where C allows {await_completion<tpu::LocalDma>};
}

procedure leak_dma_resource(@cx: tc; tx: own DmaTx::Idle<tpu::vmem>) -> void
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>}
{
    own DmaTx::InFlight<tpu::vmem> flying = DmaTx::start(@cx; tx);
    own DmaTx::Done<tpu::vmem> done = DmaTx::finish(@cx; flying);
    return;
}
)";
    auto mod = lowerAndOptimize(resSource, "leak_dma_res.mtr", false);
    // Remove `DmaTx::finish` so `flying` remains in `InFlight` (`must_complete`) at return.
    std::erase_if(mod.procedureGraphs()[0].body(),
                  [](const graphir::CallableOperation &op) {
                    return (op.kind == graphir::CallableOperationKind::Variable &&
                            op.name == "done") ||
                           (op.kind == graphir::CallableOperationKind::Call &&
                            op.name == "DmaTx::finish");
                  });
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t2.unawaited_must_complete_resource"),
          "expected tpu.t2.unawaited_must_complete_resource, got: " +
              summarizeViolations(rep));
  }
}

// ============================================================================
// Negative Cases: Gate T3 (Capacity, Alignment, Bounds, Dtypes, Loop Alloc)
// ============================================================================
void testGateT3NegativeRejections() {
  // (a) VMEM overflow (> 16 MiB on tpu-v5e) + context vmem_budget overflow.
  {
    const std::string vmemOom = R"(
context Tpu::TensorCore grants {
    tpu_vmem,
    vmem_budget<16777216>
} tc;

procedure vmem_overflow(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        // 2048 x 2048 f32 = 16 MiB, plus 128 x 128 f32 = 64 KiB co-live => > 16 MiB!
        own(@m) tpu::vmem_tile<f32, 2048, 2048> big = tpu::alloc_vmem<f32, 2048, 2048>(@cx, @m; 2048, 2048);
        own(@m) tpu::vmem_tile<f32, 128, 128> extra = tpu::alloc_vmem<f32, 128, 128>(@cx, @m; 128, 128);
        r = tpu::vmem_load(@cx; view(big), 0) + tpu::vmem_load(@cx; view(extra), 0);
    }
    return r;
}
)";
    const auto mod = lowerAndOptimize(vmemOom, "vmem_overflow.mtr", true);
    const auto rep =
        verification::verifyTPUModule(mod, verification::tpuV5eProfile());
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t3.vmem_budget_exceeded"),
          "expected tpu.t3.vmem_budget_exceeded on 16 MiB + 64 KiB co-live VMEM, got: " +
              summarizeViolations(rep));
    // Note: on tpu-v5p (96 MiB VMEM), if context budget wasn't capped at 16 MiB it would fit,
    // but context vmem_budget<16777216> STILL enforces the stricter 16 MiB cap!
    const auto repV5p =
        verification::verifyTPUModule(mod, verification::tpuV5pProfile());
    check(!repV5p.accepted() &&
              hasViolationCode(repV5p, "tpu.t3.vmem_budget_exceeded"),
          "expected context vmem_budget<16777216> to enforce cap even on tpu-v5p");
  }

  // (b) SMEM overflow (> 1 MiB on tpu-v5e).
  {
    const std::string smemOom = R"(
context Tpu::TensorCore grants {
    tpu_smem
} tc;

procedure smem_overflow(@cx: tc) -> f32 !{tpu_smem} {
    f32 r = 0.0;
    lifetime @m {
        // 300000 * 4 bytes = 1.2 MB > 1 MiB SMEM ceiling on tpu-v5e!
        own(@m) tpu::smem_tile<f32, 300000> s = tpu::alloc_smem<f32, 300000>(@cx, @m; 300000);
        r = tpu::smem_load(@cx; view(s), 0);
    }
    return r;
}
)";
    const auto mod = lowerAndOptimize(smemOom, "smem_overflow.mtr", true);
    const auto rep =
        verification::verifyTPUModule(mod, verification::tpuV5eProfile());
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t3.smem_budget_exceeded"),
          "expected tpu.t3.smem_budget_exceeded on 1.2 MB SMEM, got: " +
              summarizeViolations(rep));
  }

  // (c) Misaligned (8, 128) VREG tiles (`[12, 128]` and `[8, 64]`) without `tpu::relayout`.
  {
    const std::string badAlign = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
procedure bad_align(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 12, 128> a = tpu::alloc_vmem<f32, 12, 128>(@cx, @m; 12, 128);
        own(@m) tpu::vmem_tile<f32, 8, 64> b = tpu::alloc_vmem<f32, 8, 64>(@cx, @m; 8, 64);
        r = tpu::vmem_load(@cx; view(a), 0) + tpu::vmem_load(@cx; view(b), 0);
    }
    return r;
}
)";
    const auto mod = lowerAndOptimize(badAlign, "bad_align.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t3.misaligned_vreg_tile"),
          "expected tpu.t3.misaligned_vreg_tile, got: " + summarizeViolations(rep));
  }

  // (d) Dynamic scratchpad allocation inside loop.
  {
    const std::string loopAlloc = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
context Tpu::Loop tloop;
procedure loop_vmem_alloc(@cx: tc) -> f32 !{tpu_vmem} {
    f32 acc = 0.0;
    for<@cx: tloop> (i32 i) in 0..4 {
        lifetime @iter {
            own(@iter) tpu::vmem_tile<f32, 8, 128> tmp = tpu::alloc_vmem<f32, 8, 128>(@cx, @iter; 8, 128);
            acc = acc + tpu::vmem_load(@cx; view(tmp), 0);
        }
    }
    return acc;
}
)";
    const auto mod = lowerAndOptimize(loopAlloc, "loop_vmem_alloc.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t3.dynamic_scratchpad_alloc_in_loop"),
          "expected tpu.t3.dynamic_scratchpad_alloc_in_loop, got: " +
              summarizeViolations(rep));
  }

  // (e) Static slice & element index out-of-bounds checks.
  {
    const std::string oobSource = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
procedure oob_access(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 8, 128> tile = tpu::alloc_vmem<f32, 8, 128>(@cx, @m; 8, 128);
        view(@m) tpu::vmem_span<f32, 8, 128> s = tpu::slice(@cx; view(tile), 8, 0);
        r = tpu::vmem_load(@cx; s, 1024);
    }
    return r;
}
)";
    const auto mod = lowerAndOptimize(oobSource, "oob_access.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t3.slice_out_of_bounds"),
          "expected tpu.t3.slice_out_of_bounds, got: " + summarizeViolations(rep));
  }

  // (f) Unsupported MXU dtype (`f8e4m3fn` rejected on `tpu-v5e`, accepted on `tpu-v6e`!).
  {
    const std::string fp8Source = R"(
context Tpu::TensorCore grants {
    tensor_compute<f8e4m3fn>,
    tpu_vmem
} tc;
procedure fp8_gemm(@cx: tc) -> f32 !{tensor_compute<f8e4m3fn>, tpu_vmem} {
    f32 z = 0.0;
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f8e4m3fn, 128, 128> a = tpu::alloc_vmem<f8e4m3fn, 128, 128>(@cx, @m; 128, 128);
        own(@m) tpu::vmem_tile<f8e4m3fn, 128, 128> b = tpu::alloc_vmem<f8e4m3fn, 128, 128>(@cx, @m; 128, 128);
        r = tpu::matmul<f8e4m3fn>(@cx; view(a), view(b), z);
    }
    return r;
}
)";
    const auto mod = lowerAndOptimize(fp8Source, "fp8_gemm.mtr", true);
    const auto repV5e =
        verification::verifyTPUModule(mod, verification::tpuV5eProfile());
    check(!repV5e.accepted() &&
              hasViolationCode(repV5e, "tpu.t3.unsupported_mxu_dtype"),
          "expected f8e4m3fn MXU matmul rejected on tpu-v5e, got: " +
              summarizeViolations(repV5e));
    const auto repV6e =
        verification::verifyTPUModule(mod, verification::tpuV6eProfile());
    check(repV6e.accepted(),
          "expected f8e4m3fn MXU matmul ACCEPTED on tpu-v6e, got: " +
              summarizeViolations(repV6e));
  }

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
  // (g) MLIR `verifyStaticSlabDisjointness` rejects oversized TPU VMEM slab directly!
  {
    const std::string slab20MiB = R"(
context Tpu::TensorCore grants {
    tpu_vmem
} tc;
procedure slab_20mib(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        // 1024 x 3072 f32 (12 MiB) + 1024 x 2048 f32 (8 MiB) = 20 MiB co-live!
        // Fits on tpu-v5p (96 MiB), exceeds tpu-v5e (16 MiB).
        own(@m) tpu::vmem_tile<f32, 1024, 3072> a = tpu::alloc_vmem<f32, 1024, 3072>(@cx, @m; 1024, 3072);
        own(@m) tpu::vmem_tile<f32, 1024, 2048> b = tpu::alloc_vmem<f32, 1024, 2048>(@cx, @m; 1024, 2048);
        r = tpu::vmem_load(@cx; view(a), 0) + tpu::vmem_load(@cx; view(b), 0) + tpu::vmem_load(@cx; view(a), 1);
    }
    return r;
}
)";
    const auto gMod = lowerAndOptimize(slab20MiB, "slab_20mib.mtr", true);
    mlir::MLIRContext ctx;
    std::vector<SlabPlanSummary> summaries;
    auto mod = importAndVerifyTPUExecution(
        gMod, ctx, verification::tpuV5pProfile(), /*enableArenaPlanning=*/true,
        nullptr, &summaries);
    check(mlir::succeeded(mod),
          "20 MiB VMEM static slab must pack cleanly on tpu-v5p (96 MiB)");
    bool saw20MiBSlab = false;
    for (const auto &s : summaries) {
      if (s.space == "tpu::vmem" && s.peakUnits == 20971520) saw20MiBSlab = true;
    }
    check(saw20MiBSlab, "expected 20 MiB (20971520 B) packed TPU VMEM slab");
    mlir::ScopedDiagnosticHandler suppress(&ctx, [](mlir::Diagnostic &) {
      return mlir::success();
    });
    check(mlir::failed(verifyStaticSlabDisjointness(
              **mod, std::nullopt, std::nullopt,
              static_cast<int64_t>(verification::tpuV5eProfile().vmemBytes),
              static_cast<int64_t>(verification::tpuV5eProfile().smemBytes))),
          "verifyStaticSlabDisjointness must reject 20 MiB VMEM slab against 16 MiB tpu-v5e ceiling");
  }
#endif
}

// ============================================================================
// Negative Cases: Gate T4 (Ping-Pong Capacity, Deadlock, Semaphore Balance)
// ============================================================================
void testGateT4NegativeRejections() {
  // (a) Capacity-1 ping-pong resource pool and capacity-1 TPU pipeline channel.
  {
    const std::string cap1Source = R"(
context Tpu::TensorCore grants {
    tpu_vmem,
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>
} tc;

resource SlotRes<S: MemorySpace> {
    policy tpu_vmem_pool;
    droppable state Empty(slot: index);
    must_complete state InFlight(slot: index, ev: own event<tpu::LocalDma>);
    droppable state Ready(slot: index);
    transition start<C: Context>(@cx: C; self: own Empty) -> InFlight
        !{dma_copy<tpu::hbm, tpu::vmem>}
        where C allows {dma_copy<tpu::hbm, tpu::vmem>};
    await transition complete<C: Context>(@cx: C; self: own InFlight) -> Ready
        !{await_completion<tpu::LocalDma>}
        where C allows {await_completion<tpu::LocalDma>};
}

pool bad_ping_pong : SlotRes<tpu::vmem> {
    capacity 1;
    tile_shape [128, 128];
};

protocol OneSlotProto roles producer, consumer {
    state Open {
        producer -> consumer: tile(value: f32) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}

pipeline BadCap1Pipe(input x: f32, output y: f32) {
    edge q: channel<OneSlotProto> {
        initial Open;
        capacity 1;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage p(@cx: tc; src: f32, ch: OneSlotProto::producer<Open>) -> void {
        channel::send::tile(ch, src);
        channel::send::stop(ch);
        return;
    }
    stage c(@cx: tc; ch: OneSlotProto::consumer<Open>, dst: f32) -> void {
        f32 v = channel::recv::tile(ch);
        channel::recv::stop(ch);
        f32 out = v + dst;
        return;
    }
    topology {
        x    => p.src;
        p.ch =>[q] c.ch;
        c.dst => y;
    }
    schedule tpu_v5e {
        kernel worker = fuse(p, c) { blocks 1; }
        place p on worker.core[0];
        place c on worker.core[1];
    }
}
)";
    const auto mod = lowerAndOptimize(cap1Source, "bad_cap1.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t4.insufficient_ping_pong_capacity"),
          "expected tpu.t4.insufficient_ping_pong_capacity, got: " +
              summarizeViolations(rep));
  }

  // (b) Deadlocking TPU pipeline (producer sends 2 tiles + stop, consumer only receives 1 tile -> non-draining deadlock!).
  {
    const std::string deadlockPipe = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;

protocol DeadlockProto roles producer, consumer {
    state Open {
        producer -> consumer: tile(value: f32) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}

pipeline DeadlockTpuPipe(input x: f32, output y: f32) {
    edge q: channel<DeadlockProto> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage p(@cx: tc; src: f32, ch: DeadlockProto::producer<Open>) -> void {
        channel::send::tile(ch, src);
        channel::send::tile(ch, src);
        channel::send::stop(ch);
        return;
    }
    stage c(@cx: tc; ch: DeadlockProto::consumer<Open>, dst: f32) -> void {
        f32 v = channel::recv::tile(ch);
        f32 out = v + dst;
        return;
    }
    topology {
        x     => p.src;
        p.ch  =>[q] c.ch;
        c.dst => y;
    }
    schedule tpu_v5e {
        kernel worker = fuse(p, c) { blocks 1; }
        place p on worker.core[0];
        place c on worker.core[1];
    }
}
)";
    const auto mod = lowerAndOptimize(deadlockPipe, "deadlock_tpu_pipe.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t4.unclean_ping_pong_drain"),
          "expected tpu.t4.unclean_ping_pong_drain, got: " +
              summarizeViolations(rep));
  }

  // (b2) Hard queue-full deadlock (producer sends 3 messages on capacity 2 while consumer waits for stop/0 tiles).
  {
    const std::string hardDeadlock = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;

protocol FullDeadlockProto roles producer, consumer {
    state Open {
        producer -> consumer: tile(value: f32) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}

pipeline FullDeadlockPipe(input x: f32, output y: f32) {
    edge q: channel<FullDeadlockProto> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage p(@cx: tc; src: f32, ch: FullDeadlockProto::producer<Open>) -> void {
        channel::send::tile(ch, src);
        channel::send::tile(ch, src);
        channel::send::tile(ch, src);
        channel::send::stop(ch);
        return;
    }
    stage c(@cx: tc; ch: FullDeadlockProto::consumer<Open>, dst: f32) -> void {
        channel::recv::stop(ch);
        f32 out = dst;
        return;
    }
    topology {
        x     => p.src;
        p.ch  =>[q] c.ch;
        c.dst => y;
    }
    schedule tpu_v5e {
        kernel worker = fuse(p, c) { blocks 1; }
        place p on worker.core[0];
        place c on worker.core[1];
    }
}
)";
    const auto mod = lowerAndOptimize(hardDeadlock, "hard_deadlock_pipe.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() && hasViolationCode(rep, "tpu.t4.ping_pong_deadlock"),
          "expected tpu.t4.ping_pong_deadlock, got: " + summarizeViolations(rep));
  }

  // (c) Unsignaled semaphore wait deadlock (`sem_wait` before `sem_signal`).
  {
    const std::string unsignaledWait = R"(
context Tpu::TensorCore grants {
    semaphore_signal<tpu::core>,
    await_completion<tpu::LocalDma>
} tc;

procedure bad_sem_wait(@cx: tc) -> void
    !{semaphore_signal<tpu::core>, await_completion<tpu::LocalDma>}
{
    lifetime @s {
        own(@s) tpu::semaphore bsem = tpu::sem_alloc<sync>(@cx, @s);
        tpu::sem_wait(@cx; bsem, 1);
    }
    return;
}
)";
    const auto mod = lowerAndOptimize(unsignaledWait, "bad_sem_wait.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t4.unsignaled_semaphore_wait"),
          "expected tpu.t4.unsignaled_semaphore_wait, got: " +
              summarizeViolations(rep));
  }

  // (d) Unbalanced residual semaphore signal on exit.
  {
    const std::string unbalancedSem = R"(
context Tpu::TensorCore grants {
    semaphore_signal<tpu::core>,
    await_completion<tpu::LocalDma>
} tc;

procedure bad_sem_unbalanced(@cx: tc) -> void
    !{semaphore_signal<tpu::core>, await_completion<tpu::LocalDma>}
{
    lifetime @s {
        own(@s) tpu::semaphore bsem = tpu::sem_alloc<sync>(@cx, @s);
        tpu::sem_signal(@cx; bsem, 2);
        tpu::sem_wait(@cx; bsem, 1);
    }
    return;
}
)";
    const auto mod = lowerAndOptimize(unbalancedSem, "bad_sem_unbalanced.mtr", true);
    const auto rep = verification::verifyTPUModule(mod);
    check(!rep.accepted() &&
              hasViolationCode(rep, "tpu.t4.unbalanced_semaphore_exit"),
          "expected tpu.t4.unbalanced_semaphore_exit, got: " +
              summarizeViolations(rep));
  }
}

} // namespace

int main() {
  try {
    testValidTiledGemmAndVmemArenaReuse();
    testValidPingPongSemaphoresAndTPUPipeline();
    testClass2AbortUnwindAutoAwaitOnTpuDmaStream();
    testMisalignedTileWithExplicitRelayoutPasses();
    testGateT1NegativeRejections();
    testGateT2NegativeRejections();
    testGateT3NegativeRejections();
    testGateT4NegativeRejections();
    std::cout << "TPUVerificationTests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "TPUVerificationTests failed: " << error.what() << '\n';
    return 1;
  }
}
