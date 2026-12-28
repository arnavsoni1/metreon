#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/TPUProfile.h"

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/Import.h"
#include "mlir/IR/MLIRContext.h"
#endif

#include <iostream>
#include <set>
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

void expectFailure(const std::string &source, const std::string &expectedSubstr,
                   const std::string &label) {
  bool threw = false;
  std::string message;
  try {
    (void)lowerAndOptimize(source, label.c_str(), false);
  } catch (const DiagnosticError &err) {
    threw = true;
    message = err.diagnostic().code + ": " + err.diagnostic().message;
  } catch (const std::exception &err) {
    threw = true;
    message = err.what();
  }
  check(threw, label + " unexpectedly succeeded");
  check(message.find(expectedSubstr) != std::string::npos,
        label + " failed with unexpected diagnostic: " + message);
}

// G1 & G2: Shaped types, type aliases, TPU kernels, and grid/semantics/window metadata.
void testShapedTypesAliasesAndTPUKernels() {
  const std::string source = R"(
type TileBF16 = tpu::vmem_tile<bf16, 128, 128>;
type MatrixSpan<T> = tpu::hbm_span<T, shape<128, 128>>;
type VmemSpanBF16 = tpu::vmem_span<bf16, 128, 128>;

context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    dma_copy<tpu::vmem, tpu::hbm>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>,
    vector_compute<f32>,
    tpu_vmem,
    vmem_budget<16777216>
} tc;

context Tpu::VectorUnit grants {
    vector_compute<f32>,
    tpu_vmem
} vpu;

kernel tpu_gemm(@cx: tc;
                lhs: MatrixSpan<bf16>,
                rhs: MatrixSpan<bf16>,
                out: tpu::hbm_span<f32, 128, 128>)
    !{tensor_compute<bf16>, tpu_vmem}
    grid(8, 8)
    semantics(parallel, parallel)
    window(lhs: [128, 128], rhs: [128, 128])
{
    f32 z = 0.0;
    lifetime @scratch {
        own(@scratch) TileBF16 a = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) TileBF16 b = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        f32 acc = tpu::matmul<bf16>(@cx; view(a), view(b), z);
        f32 unused = acc;
    }
}

kernel tpu_vpu_bias(@cx: vpu; src: tpu::vmem_span<f32, 8, 128>, dst: tpu::vmem_span<f32, 8, 128>)
    !{tpu_vmem}
    grid(4)
    semantics(parallel)
{
    f32 v = tpu::vmem_load(@cx; src, 0);
    tpu::vmem_store(@cx; dst, 0, v + 1.0);
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_kernels.mtr", true);
  check(mod.kernelGraphs().size() == 2, "expected 2 TPU kernels");
  const auto &gemm = mod.kernelGraphs()[0];
  check(gemm.attributes().at("execution_domain") == "Tpu", "expected Tpu domain");
  check(gemm.attributes().at("tpu_core_type") == "tc", "expected tc core_type");
  check(gemm.attributes().at("tpu_iteration_bounds") == "8, 8",
        "expected grid(8, 8) iteration bounds");
  check(gemm.attributes().at("tpu_dimension_semantics") == "parallel, parallel",
        "expected parallel, parallel semantics");
  check(gemm.attributes().at("tpu_window_params") == "lhs:[128,128], rhs:[128,128]",
        "expected window_params metadata");
  const auto report =
      verification::validateTPUVerificationProfile(mod, verification::tpuV5eProfile());
  check(report.accepted(), "TPU kernel module must pass TPU-0 profile validation");

  // Negative G1: cyclic type alias rejected.
  expectFailure("type A = B;\ntype B = A;\n", "cyclic_type_alias",
                "cyclic type alias");
  // Negative G1: duplicate type alias rejected.
  expectFailure("type A = f32;\ntype A = bf16;\n", "duplicate_type_alias",
                "duplicate type alias");
  // Negative G1: zero dimension in shape rejected.
  expectFailure(R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
procedure p(@cx: tc; x: tpu::vmem_span<bf16, shape<0, 128>>) -> void { return; }
)", "invalid_shape", "zero shape dimension");
  // Negative G2: grid/semantics rank mismatch rejected.
  expectFailure(R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
kernel k(@cx: tc) grid(4, 4) semantics(parallel) { return; }
)", "invalid_tpu_schedule", "mismatched grid/semantics rank");
  // Negative G2: grid clause on GPU kernel rejected.
  expectFailure(R"(
context Gpu::Thread grants { gpu_load } gt;
kernel k(@cx: gt) grid(4) { return; }
)", "invalid_tpu_schedule", "grid clause on GPU kernel");
}

// G3: Bidirectional DMA (hbm <-> vmem, hbm <-> smem) & per-semaphore ping-pong loans.
void testBidirectionalDMAAndPerSemaphoreLoans() {
  const std::string pingPong = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    dma_copy<tpu::vmem, tpu::hbm>,
    dma_copy<tpu::hbm, tpu::smem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem,
    tpu_smem
} tc;

procedure ping_pong_dma(@cx: tc; n: index) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, dma_copy<tpu::vmem, tpu::hbm>,
      dma_copy<tpu::hbm, tpu::smem>, await_completion<tpu::LocalDma>,
      tpu_vmem, tpu_smem}
{
    f32 outVal = 0.0;
    lifetime @mem {
        own(@mem) tpu::hbm_buffer<f32> hbm_in = tpu::alloc_hbm<f32>(@cx, @mem; n);
        own(@mem) tpu::hbm_buffer<f32> hbm_out = tpu::alloc_hbm<f32>(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<f32> slot0 = tpu::alloc_vmem<f32>(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<f32> slot1 = tpu::alloc_vmem<f32>(@cx, @mem; n);
        own(@mem) tpu::smem_tile<f32> smem_buf = tpu::alloc_smem<f32>(@cx, @mem; n);
        own(@mem) tpu::dma_semaphore sem0 = tpu::sem_alloc(@cx, @mem);
        own(@mem) tpu::dma_semaphore sem1 = tpu::sem_alloc(@cx, @mem);
        own(@mem) tpu::dma_semaphore sem_s = tpu::sem_alloc(@cx, @mem);

        lifetime @dma {
            // Overlap 3 independent DMAs on distinct semaphores.
            tpu::enqueue_dma(@cx, @dma; view(hbm_in), mut_view(slot0), sem0);
            tpu::enqueue_dma(@cx, @dma; view(hbm_in), mut_view(slot1), sem1);
            tpu::enqueue_dma(@cx, @dma; view(hbm_in), mut_view(smem_buf), sem_s);

            // Wait ONLY sem0: slot0 is free to read, while slot1 remains loaned!
            tpu::wait_dma(@cx, @dma; sem0);
            outVal = tpu::vmem_load(@cx; view(slot0), 0);

            // Now wait sem1 and smem, and write slot1 back to HBM.
            tpu::wait_dma(@cx, @dma; sem1);
            tpu::wait_dma(@cx, @dma; sem_s);
            f32 sVal = tpu::smem_load(@cx; view(smem_buf), 0);
            outVal = outVal + sVal;

            tpu::enqueue_dma(@cx, @dma; view(slot1), mut_view(hbm_out), sem1);
            tpu::wait_dma(@cx, @dma; sem1);
        }
    }
    return outVal;
}
)";
  const auto mod = lowerAndOptimize(pingPong, "tpu_ping_pong.mtr", true);
  bool sawHbmToVmem = false, sawVmemToHbm = false, sawHbmToSmem = false;
  graphir::walkCallableOperations(mod.procedureGraphs().front().body(),
                                  [&](const graphir::CallableOperation &op) {
    if (op.kind == graphir::CallableOperationKind::LoanAcquire) {
      const auto s = op.attributes.find("dma_src_space");
      const auto d = op.attributes.find("dma_dst_space");
      if (s != op.attributes.end() && d != op.attributes.end()) {
        if (s->second == "tpu::hbm" && d->second == "tpu::vmem") sawHbmToVmem = true;
        if (s->second == "tpu::vmem" && d->second == "tpu::hbm") sawVmemToHbm = true;
        if (s->second == "tpu::hbm" && d->second == "tpu::smem") sawHbmToSmem = true;
      }
    }
  });
  check(sawHbmToVmem && sawVmemToHbm && sawHbmToSmem,
        "bidirectional TPU DMA attributes were not preserved in GraphIR");

  // Negative G3: touching slot1 after waiting ONLY sem0 must fail!
  expectFailure(R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;
procedure bad_ping_pong(@cx: tc; n: index) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem}
{
    f32 r = 0.0;
    lifetime @mem {
        own(@mem) tpu::hbm_buffer<f32> hbm = tpu::alloc_hbm<f32>(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<f32> slot0 = tpu::alloc_vmem<f32>(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<f32> slot1 = tpu::alloc_vmem<f32>(@cx, @mem; n);
        own(@mem) tpu::dma_semaphore sem0 = tpu::sem_alloc(@cx, @mem);
        own(@mem) tpu::dma_semaphore sem1 = tpu::sem_alloc(@cx, @mem);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(hbm), mut_view(slot0), sem0);
            tpu::enqueue_dma(@cx, @dma; view(hbm), mut_view(slot1), sem1);
            tpu::wait_dma(@cx, @dma; sem0);
            r = tpu::vmem_load(@cx; view(slot1), 0);
            tpu::wait_dma(@cx, @dma; sem1);
        }
    }
    return r;
}
)", "mutable_borrow_conflict", "per-semaphore loan conflict on unawaited slot1");

  // Negative G3: reverse VMEM -> HBM DMA without matching directional grant fails!
  expectFailure(R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>
} tc;
procedure bad_dir(@cx: tc; n: index) -> void
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>}
{
    lifetime @mem {
        own(@mem) tpu::hbm_buffer<f32> hbm = tpu::alloc_hbm<f32>(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<f32> vmem = tpu::alloc_vmem<f32>(@cx, @mem; n);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(vmem), mut_view(hbm));
            tpu::wait_dma(@cx, @dma);
        }
    }
}
)", "missing_capability", "reverse DMA without directional grant");

  // Negative G3: HBM -> HBM DMA rejected.
  expectFailure(R"(
context Tpu::TensorCore grants { dma_copy<tpu::hbm, tpu::vmem> } tc;
procedure bad_h2h(@cx: tc; n: index) -> void !{dma_copy<tpu::hbm, tpu::vmem>} {
    lifetime @mem {
        own(@mem) tpu::hbm_buffer<f32> a = tpu::alloc_hbm<f32>(@cx, @mem; n);
        own(@mem) tpu::hbm_buffer<f32> b = tpu::alloc_hbm<f32>(@cx, @mem; n);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(a), mut_view(b));
        }
    }
}
)", "invalid_tpu_dma_direction", "HBM-to-HBM DMA");
}

// G4: Resource, Pool & ContextValidator TPU extensions + named MLIR memory_space.
void testTPUResourcesPoolsAndContextValidator() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>
} tc;

resource TpuTileSlot<S: MemorySpace> {
    policy tpu_vmem_pool;
    droppable state Empty(slot: index);
    must_complete state InFlight(slot: index, ev: own event<tpu::LocalDma>);
    droppable state Ready(slot: index);
    state Acc(val: f32);
    accumulator Acc(tpu::mxu, add);

    transition start<C: Context>(@cx: C, self: own Empty) -> InFlight
        !{dma_copy<tpu::hbm, tpu::vmem>}
        where C allows {dma_copy<tpu::hbm, tpu::vmem>}
        impl tpu_dma_issue;

    await transition complete<C: Context>(@cx: C, self: own InFlight) -> Ready
        !{await_completion<tpu::LocalDma>}
        where C allows {await_completion<tpu::LocalDma>}
        impl tpu_dma_wait;

    transition to_acc<C: Context>(@cx: C, self: own Ready) -> Acc
        !{tensor_compute<bf16>}
        where C allows {tensor_compute<bf16>}
        impl tpu_matmul;
}

pool ping_pong_vmem : TpuTileSlot<tpu::vmem> {
    capacity 2;
    tile_shape [128, 128];
};
)";
  const auto mod = lowerAndOptimize(source, "tpu_resources.mtr", true);
  check(mod.resourcePools().size() == 1, "expected 1 TPU resource pool");
  const auto &pool = mod.resourcePools().front();
  check(pool.memorySpace == "tpu::vmem",
        "expected TPU resource pool memorySpace == `tpu::vmem`, got `" + pool.memorySpace + "`");
  check(pool.tileShape.size() == 2 && pool.tileShape[0] == 128 &&
            pool.tileShape[1] == 128,
        "expected TPU resource pool tileShape == [128, 128]");

#if defined(METREON_ENABLE_MLIR) && METREON_ENABLE_MLIR
  {
    mlir::MLIRContext ctx;
    auto imported = importGraphIR(mod, ctx);
    check(mlir::succeeded(imported), "importGraphIR failed on TPU resource pool module");
    bool sawNamedPool = false;
    (*imported)->walk([&](ResourcePoolOp poolOp) {
      if (poolOp.getSymName() == "ping_pong_vmem") {
        check(poolOp.getMemorySpace() && *poolOp.getMemorySpace() == "tpu::vmem",
              "MLIR ResourcePoolOp lost named `tpu::vmem` memory_space");
        check(poolOp.getTileShape() && poolOp.getTileShape()->size() == 2 &&
                  (*poolOp.getTileShape())[0] == 128 &&
                  (*poolOp.getTileShape())[1] == 128,
              "MLIR ResourcePoolOp lost `tile_shape` [128, 128]");
        sawNamedPool = true;
      }
    });
    check(sawNamedPool, "expected imported ping_pong_vmem ResourcePoolOp");
  }
#endif

  // Negative G4: invalid pool tile_shape dimension rejected.
  expectFailure(R"(
resource R<S: MemorySpace> { state S0(x: index); }
pool p : R<tpu::vmem> { capacity 2; tile_shape [0, 128]; };
)", "invalid_resource_pool_property", "zero tile_shape dimension");
}

// G5: TPU compute, slice, layout & semaphore ops + 7-pass preservation.
void testTPUComputeOpsAndSevenPassPreservation() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    tpu_vmem,
    tpu_smem,
    tensor_compute<bf16>,
    vector_compute<f32>,
    semaphore_signal<tpu::core>
} tc;

kernel tpu_all_ops(@cx: tc;
                   v_a: tpu::vmem_span<bf16, 128, 128>,
                   v_b: tpu::vmem_span<bf16, 128, 128>,
                   v_f: tpu::vmem_span<f32, 8, 128>,
                   s_buf: tpu::smem_span<f32, 8>)
    !{tpu_vmem, tpu_smem, tensor_compute<bf16>, vector_compute<f32>,
      semaphore_signal<tpu::core>}
{
    tpu::vmem_span<bf16, 128, 128> sub_a = tpu::slice(@cx; v_a, 0, 0);
    f32 x = tpu::vmem_load(@cx; v_f, 0);
    f32 acc = tpu::matmul<bf16>(@cx; sub_a, v_b, x);
    tpu::vmem_span<f32, 8, 128> tr = tpu::transpose<f32>(@cx; v_f);
    tpu::vmem_span<f32, 8, 128> rl = tpu::relayout<f32>(@cx; tr);
    f32 red = tpu::reduce<f32>(@cx; rl);
    tpu::vmem_store(@cx; v_f, 0, acc + red);
    f32 sv = tpu::smem_load(@cx; s_buf, 0);
    tpu::smem_store(@cx; s_buf, 0, sv + 1.0);
    lifetime @sync {
        own(@sync) tpu::semaphore sem = tpu::sem_alloc<sync>(@cx, @sync);
        tpu::sem_signal(@cx; sem, 1);
        tpu::sem_wait(@cx; sem, 1);
    }
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_all_ops.mtr", true);
  std::set<graphir::CallableOperationKind> kinds;
  bool sawContextRegion = false;
  graphir::walkCallableOperations(mod.kernelGraphs().front().body(),
                                  [&](const graphir::CallableOperation &op) {
    kinds.insert(op.kind);
    if (op.kind == graphir::CallableOperationKind::ContextRegion)
      sawContextRegion = true;
  });
  check(kinds.contains(graphir::CallableOperationKind::TileSlice) &&
            kinds.contains(graphir::CallableOperationKind::TileLoad) &&
            kinds.contains(graphir::CallableOperationKind::TileStore) &&
            kinds.contains(graphir::CallableOperationKind::TensorMatmul) &&
            kinds.contains(graphir::CallableOperationKind::TileTranspose) &&
            kinds.contains(graphir::CallableOperationKind::TileRelayout) &&
            kinds.contains(graphir::CallableOperationKind::VectorReduce) &&
            kinds.contains(graphir::CallableOperationKind::SemaphoreSignal) &&
            kinds.contains(graphir::CallableOperationKind::SemaphoreWait),
        "all 9 TPU GraphIR op kinds must survive the 7-pass optimization pipeline");
  check(sawContextRegion,
        "ContextHoistingPass must hoist TPU ops into a ContextRegion");

  // Negative G5: Direct HBM load rejected.
  expectFailure(R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
kernel bad_hbm(@cx: tc; h: tpu::hbm_span<f32, 8, 128>) !{tpu_vmem} {
    f32 x = tpu::vmem_load(@cx; h, 0);
    f32 y = x;
}
)", "tpu_direct_hbm_access", "direct HBM load");

  // Negative G5: tpu::matmul in Tpu::VectorUnit rejected.
  expectFailure(R"(
context Tpu::VectorUnit grants { vector_compute<f32> } vpu;
kernel bad_vpu_mxu(@cx: vpu; a: tpu::vmem_span<bf16>, b: tpu::vmem_span<bf16>) {
    f32 acc = tpu::matmul<bf16>(@cx; a, b, 0.0);
    f32 y = acc;
}
)", "tpu_vector_unit_forbids_mxu", "matmul in Tpu::VectorUnit");
}

// G6: TPU stdlib algebraic handlers (TpuVmemArena, TpuSmemArena, TpuDmaStream,
//     MosaicTpuTileTransfer, MosaicTpuTensorMath) + Class 2 & Class 3 on Tpu::*.
void testTPUStdlibHandlersAndClass23() {
  const std::string source = R"(
context Tpu::VectorUnit grants {
    tpu_vmem,
    vector_compute<f32>
} vpu;

context Tpu::TensorCore grants {
    tpu_vmem,
    tpu_smem,
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    vector_compute<f32>
} tc;

procedure swiglu_poly(idx: index) -> void !{TileTransfer, TensorMath} {
    f32 g = perform TileTransfer::load(idx);
    f32 u = perform TileTransfer::load(idx + 1);
    f32 y = perform TensorMath::swiglu(g, u);
    perform TileTransfer::store(idx, y);
}

kernel tpu_swiglu(@cx: vpu;
                  src: tpu::vmem_span<f32>,
                  dst: tpu::vmem_span<f32>)
    !{tpu_vmem}
{
    handle {
        swiglu_poly(0);
    } with {
        TileTransfer => MosaicTpuTileTransfer(@cx; src, dst),
        TensorMath => MosaicTpuTensorMath()
    };
}

procedure tpu_arenas_and_dma(@cx: tc; n: index) -> f32
    !{tpu_vmem, tpu_smem, dma_copy<tpu::hbm, tpu::vmem>,
      await_completion<tpu::LocalDma>}
{
    f32 out = 0.0;
    lifetime @hbm {
        own(@hbm) tpu::hbm_buffer<f32> hb = tpu::alloc_hbm<f32>(@cx, @hbm; n);
        handle lifetime @vmem {
            own(@vmem) tpu::vmem_tile<f32> vt = perform Alloc::alloc<f32>(n);
            handle lifetime @smem {
                own(@smem) tpu::smem_tile<f32> st = perform SmemAlloc::alloc<f32>(n);
                handle lifetime @dma {
                    perform TpuDma::enqueue<f32>(view(hb), mut_view(vt));
                    perform TpuDma::wait();
                } with {
                    TpuDma => TpuDmaStream(@cx, @dma)
                };
                out = tpu::vmem_load(@cx; view(vt), 0) + tpu::smem_load(@cx; view(st), 0);
            } with {
                SmemAlloc => TpuSmemArena(@cx, @smem)
            };
        } with {
            Alloc => TpuVmemArena(@cx, @vmem)
        };
    }
    return out;
}

effect AbortTile {
    op fail_tile(code: f32) -> f32;
}

handler CatchAbortTile() handles AbortTile {
    op fail_tile(code: f32) {
        return code;
    }
}

effect StepYield {
    op yield_val(v: f32) -> f32;
}

handler DoubleYield() handles StepYield {
    op yield_val(v: f32) {
        f32 r = resume(v * 2.0);
        return r + 1.0;
    }
}

procedure tpu_class2_abort(@cx: tc; flag: bool) -> f32 {
    return handle {
        if (flag) {
            f32 bad = perform AbortTile::fail_tile(-1.0);
            return bad;
        }
        return 4.0;
    } with {
        AbortTile => CatchAbortTile()
    };
}

procedure tpu_class3_coro(@cx: tc) -> f32 {
    return handle {
        f32 v = perform StepYield::yield_val(3.0);
        return v;
    } with {
        StepYield => DoubleYield()
    };
}
)";
  const auto mod = lowerAndOptimize(source, "tpu_handlers.mtr", true);

  // Check MosaicTpuTileTransfer & MosaicTpuTensorMath zero-cost specialization.
  bool sawTileLoad = false, sawTileStore = false, sawMosaicMath = false;
  bool sawResidualPerform = false, sawResidualHandlerRegion = false;
  graphir::walkCallableOperations(mod.kernelGraphs().front().body(),
                                  [&](const graphir::CallableOperation &op) {
    if (op.kind == graphir::CallableOperationKind::TileLoad &&
        op.name == "tpu::vmem_load" &&
        op.attributes.contains("callee_kind") &&
        op.attributes.at("callee_kind") == "tpu_builtin") {
      sawTileLoad = true;
    }
    if (op.kind == graphir::CallableOperationKind::TileStore &&
        op.name == "tpu::vmem_store") {
      sawTileStore = true;
    }
    if (op.kind == graphir::CallableOperationKind::Binary &&
        op.attributes.contains("tensor_math_target") &&
        op.attributes.at("tensor_math_target") == "mosaic_tpu") {
      sawMosaicMath = true;
    }
    if (op.kind == graphir::CallableOperationKind::Perform) sawResidualPerform = true;
    if (op.kind == graphir::CallableOperationKind::HandlerRegion)
      sawResidualHandlerRegion = true;
  });
  check(sawTileLoad && sawTileStore && sawMosaicMath,
        "MosaicTpuTileTransfer & MosaicTpuTensorMath did not specialize cleanly");
  check(!sawResidualPerform && !sawResidualHandlerRegion,
        "specialized TPU kernel must have zero residual Perform/HandlerRegion ops");

  // Check TpuVmemArena, TpuSmemArena, TpuDmaStream specialization & space routing.
  bool sawVmemAlloc = false, sawSmemAlloc = false, sawDmaAcquire = false,
       sawDmaRelease = false, sawAutoAwait = false;
  for (const auto &proc : mod.procedureGraphs()) {
    if (proc.name() == "tpu_arenas_and_dma") {
      graphir::walkCallableOperations(proc.body(),
                                      [&](const graphir::CallableOperation &op) {
        if (op.kind == graphir::CallableOperationKind::Alloc) {
          if (op.name == "tpu::alloc_vmem" &&
              op.attributes.at("memory_space") == "tpu::vmem") {
            sawVmemAlloc = true;
          }
          if (op.name == "tpu::alloc_smem" &&
              op.attributes.at("memory_space") == "tpu::smem") {
            sawSmemAlloc = true;
          }
        }
        if (op.kind == graphir::CallableOperationKind::LoanAcquire &&
            op.name == "tpu::enqueue_dma") {
          sawDmaAcquire = true;
        }
        if (op.kind == graphir::CallableOperationKind::LoanRelease &&
            op.name == "tpu::wait_dma") {
          sawDmaRelease = true;
        }
        if (op.kind == graphir::CallableOperationKind::LifetimeScope &&
            op.attributes.contains("auto_await") &&
            op.attributes.at("auto_await") == "true") {
          sawAutoAwait = true;
        }
      });
    } else if (proc.name() == "tpu_class2_abort" ||
               proc.name() == "tpu_class3_coro") {
      bool residual = false;
      graphir::walkCallableOperations(proc.body(),
                                      [&](const graphir::CallableOperation &op) {
        if (op.kind == graphir::CallableOperationKind::Perform ||
            op.kind == graphir::CallableOperationKind::HandlerRegion) {
          residual = true;
        }
      });
      check(!residual,
            "Class 2 & Class 3 handlers inside Tpu::TensorCore must lower with zero residual Perform/HandlerRegion");
    }
  }
  check(sawVmemAlloc && sawSmemAlloc,
        "TpuVmemArena / TpuSmemArena must specialize to tpu::alloc_vmem / tpu::alloc_smem (never gpu::alloc)");
  check(sawDmaAcquire && sawDmaRelease && sawAutoAwait,
        "TpuDmaStream must specialize to tpu::enqueue_dma / tpu::wait_dma with auto_await");
}

} // namespace

int main() {
  try {
    testShapedTypesAliasesAndTPUKernels();
    testBidirectionalDMAAndPerSemaphoreLoans();
    testTPUResourcesPoolsAndContextValidator();
    testTPUComputeOpsAndSevenPassPreservation();
    testTPUStdlibHandlersAndClass23();
    std::cout << "TPUGraphIRTests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "TPUGraphIRTests failed: " << error.what() << '\n';
    return 1;
  }
}
