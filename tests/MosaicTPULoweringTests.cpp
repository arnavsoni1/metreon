#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/MLIR/MosaicTPUSupport.h"
#include "metreon/MLIR/TPULowering.h"
#include "metreon/Parser/Parser.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace metreon;

void check(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

graphir::Module lowerAndOptimize(const std::string &source, const char *name) {
  parser::Parser parser(source);
  auto mod = graphir::lowerModule(parser.parseModule(), name, false);
  graphir::passes::runDefaultPipeline(mod);
  return mod;
}

std::string printModule(mlir::ModuleOp mod) {
  std::string text;
  llvm::raw_string_ostream os(text);
  mod.print(os);
  return text;
}

void verifyPureMosaicAndRoundTrip(mlir::ModuleOp mod, const std::string &label) {
  check(mlir::succeeded(verifyMosaicTPUStructuralBaseline(mod)),
        label + ": failed verifyMosaicTPUStructuralBaseline");

  bool sawMetreonOp = false, sawCfOp = false, sawGpuOp = false,
       sawMetreonAttr = false, sawResourceType = false;
  mod.walk([&](mlir::Operation *op) {
    const llvm::StringRef ns = op->getName().getDialectNamespace();
    if (ns == "metreon") sawMetreonOp = true;
    if (ns == "cf") sawCfOp = true;
    if (ns == "gpu" || ns == "nvvm" || ns == "rocdl") sawGpuOp = true;
    for (auto attr : op->getAttrs()) {
      if (attr.getName().getValue().starts_with("metreon."))
        sawMetreonAttr = true;
    }
    for (mlir::Type t : op->getOperandTypes())
      if (mlir::isa<ResourceType, OwnedType, ViewType>(t))
        sawResourceType = true;
    for (mlir::Type t : op->getResultTypes())
      if (mlir::isa<ResourceType, OwnedType, ViewType>(t))
        sawResourceType = true;
  });
  check(!sawMetreonOp, label + ": residual MetreonDialect op found");
  check(!sawCfOp, label + ": residual cf branch op found");
  check(!sawGpuOp, label + ": residual GPU/SIMT op found");
  check(!sawMetreonAttr, label + ": residual metreon.* attribute found");
  check(!sawResourceType, label + ": residual !metreon.* type found");

  // Round-trip printed `.mosaic.mlir` through MLIR's parser with ONLY standard
  // + Mosaic `tpu` dialects loaded (MetreonDialect NOT even loaded!).
  const std::string printed = printModule(mod);
  mlir::MLIRContext cleanCtx;
  loadMosaicTPURequiredDialects(cleanCtx);
  auto reparsed = mlir::parseSourceString<mlir::ModuleOp>(printed, &cleanCtx);
  check(static_cast<bool>(reparsed),
        label + ": printed .mosaic.mlir failed clean round-trip parse:\n" +
            printed);
  check(mlir::succeeded(verifyMosaicTPUStructuralBaseline(*reparsed)),
        label + ": reparsed .mosaic.mlir failed structural baseline check");
}

// ============================================================================
// Test 1: Mosaic `tpu` Dialect Positive + Fail-Closed Verifier Checks
// ============================================================================
void testMosaicTPUDialectVerifier() {
  const char *validIr = R"(
module attributes {tpu.schema_version = "mosaic_tpu_v1"} {
  func.func @dialect_probe(%hbm: memref<128x128xbf16, #tpu.memory_space<hbm>>)
      attributes {tpu.core_type = #tpu.core_type<tc>} {
    %vmem = memref.alloca() : memref<128x128xbf16, #tpu.memory_space<vmem>>
    %sem = tpu.sem_alloc : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.enqueue_dma %hbm : memref<128x128xbf16, #tpu.memory_space<hbm>>
        to %vmem : memref<128x128xbf16, #tpu.memory_space<vmem>>
        sem %sem : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.wait_dma %sem : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>,
                 %vmem : memref<128x128xbf16, #tpu.memory_space<vmem>>
    %c0 = arith.constant 0 : index
    %v = tpu.vector_load %vmem[%c0, %c0] : memref<128x128xbf16, #tpu.memory_space<vmem>>, vector<128x128xbf16>
    %z = arith.constant 0.0 : f32
    %acc = vector.broadcast %z : f32 to vector<128x128xf32>
    %out = tpu.matmul %v, %v, %acc {
      dimension_numbers = #tpu.dot_dimension_numbers<
        lhs_contracting_dims = [1], rhs_contracting_dims = [0],
        lhs_batch_dims = [], rhs_batch_dims = [], output_dim_order = [0, 0, 1, 1]>
    } : (vector<128x128xbf16>, vector<128x128xbf16>, vector<128x128xf32>) -> vector<128x128xf32>
    return
  }
}
)";
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(validIr, &ctx);
    check(static_cast<bool>(mod), "failed to parse valid Mosaic TPU IR");
    check(mlir::succeeded(verifyMosaicTPUStructuralBaseline(*mod)),
          "valid Mosaic TPU IR failed baseline verifier");
  }

  // Negative: direct `tpu.vector_load` on `#tpu.memory_space<hbm>` must fail verifier!
  const char *badHbmLoad = R"(
module {
  func.func @illegal_hbm_load(%hbm: memref<8x128xf32, #tpu.memory_space<hbm>>) {
    %c0 = arith.constant 0 : index
    %v = tpu.vector_load %hbm[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<hbm>>, vector<8x128xf32>
    return
  }
}
)";
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(badHbmLoad, &ctx);
    check(!static_cast<bool>(mod),
          "tpu.vector_load on #tpu.memory_space<hbm> must fail dialect verifier");
  }

  // Negative: local HBM -> HBM `tpu.enqueue_dma` must fail verifier!
  const char *badHbmToHbm = R"(
module {
  func.func @illegal_hbm_dma(%a: memref<8x128xf32, #tpu.memory_space<hbm>>,
                             %b: memref<8x128xf32, #tpu.memory_space<hbm>>) {
    %sem = tpu.sem_alloc : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.enqueue_dma %a : memref<8x128xf32, #tpu.memory_space<hbm>>
        to %b : memref<8x128xf32, #tpu.memory_space<hbm>>
        sem %sem : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    return
  }
}
)";
  {
    mlir::MLIRContext ctx;
    loadMosaicTPURequiredDialects(ctx);
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    auto mod = mlir::parseSourceString<mlir::ModuleOp>(badHbmToHbm, &ctx);
    check(!static_cast<bool>(mod),
          "local HBM-to-HBM tpu.enqueue_dma must fail dialect verifier");
  }
}

// ============================================================================
// Test 2: End-to-End Tiled bf16 GEMM + VMEM Slab Reuse + wait_dma / wait_dma2
// ============================================================================
void testTiledBf16GemmToMosaicTPU() {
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

kernel tpu_tiled_gemm(
    @cx: tc, @lin: Lifetime, @lout: Lifetime;
    lhs: view(@lin) tpu::hbm_span<bf16, 128, 128>,
    rhs: view(@lin) tpu::hbm_span<bf16, 128, 128>,
    out: mut_view(@lout) tpu::hbm_span<f32, 128, 128>
)
    !{dma_copy<tpu::hbm, tpu::vmem>, dma_copy<tpu::vmem, tpu::hbm>,
      await_completion<tpu::LocalDma>, tensor_compute<bf16>,
      vector_compute<f32>, tpu_vmem}
    grid(8, 8)
    semantics(parallel, parallel)
    window(lhs: [128, 128], rhs: [128, 128], out: [128, 128])
{
    f32 z = 0.0;
    f32 acc_out = 0.0;
    lifetime @scratch {
        own(@scratch) tpu::dma_semaphore sem0 = tpu::sem_alloc(@cx, @scratch);
        own(@scratch) tpu::dma_semaphore sem1 = tpu::sem_alloc(@cx, @scratch);

        // Phase 1: 128x128 bf16 tile_a (32 KiB) + tile_b (32 KiB) = 64 KiB peak.
        own(@scratch) tpu::vmem_tile<bf16, 128, 128> tile_a = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        own(@scratch) tpu::vmem_tile<bf16, 128, 128> tile_b = tpu::alloc_vmem<bf16, 128, 128>(@cx, @scratch; 128, 128);
        lifetime @dma1 {
            tpu::enqueue_dma(@cx, @dma1; lhs, mut_view(tile_a), sem0);
            tpu::enqueue_dma(@cx, @dma1; rhs, mut_view(tile_b), sem1);
            tpu::wait_dma(@cx, @dma1; sem0);
            tpu::wait_dma(@cx, @dma1; sem1);
            acc_out = tpu::matmul<bf16>(@cx; view(tile_a), view(tile_b), z);
        }

        // Phase 2: tile_c (128x128 f32 = 64 KiB) reuses VMEM slab offset 0!
        own(@scratch) tpu::vmem_tile<f32, 128, 128> tile_c = tpu::alloc_vmem<f32, 128, 128>(@cx, @scratch; 128, 128);
        tpu::vmem_store(@cx; mut_view(tile_c), 0, acc_out);
        lifetime @dma2 {
            tpu::enqueue_dma(@cx, @dma2; view(tile_c), out, sem0);
            tpu::wait_dma(@cx, @dma2; sem0);
        }
    }
    return;
}
)";
  const auto gMod = lowerAndOptimize(source, "tpu_tiled_gemm.mtr");

  // Run with default `tpu.wait_dma` schema.
  {
    mlir::MLIRContext ctx;
    MosaicTPULoweringOptions opts;
    opts.profile = verification::tpuV5eProfile();
    opts.useWaitDma2 = false;
    verification::TPUVerificationReport rep;
    auto mod = compileGraphIRToMosaicTPU(gMod, ctx, opts, &rep);
    check(mlir::succeeded(mod), "tiled bf16 GEMM Mosaic TPU lowering failed");
    verifyPureMosaicAndRoundTrip(**mod, "tiled_bf16_gemm");

    auto fn = (*mod)->lookupSymbol<mlir::func::FuncOp>("tpu_tiled_gemm");
    check(static_cast<bool>(fn), "missing lowered func @tpu_tiled_gemm");
    check(fn->hasAttr("tpu.core_type") && fn->hasAttr("tpu.iteration_bounds") &&
              fn->hasAttr("tpu.dimension_semantics") &&
              fn->hasAttr("tpu.window_params"),
          "missing mosaic_tpu_v1 entry contract attributes on @tpu_tiled_gemm");

    std::size_t semAllocs = 0, enqueues = 0, waits = 0, matmuls = 0,
                vmemSlabs = 0, memrefViews = 0, vLoads = 0, vStores = 0;
    fn.walk([&](mlir::Operation *op) {
      if (mlir::isa<tpu::SemAllocOp>(op)) ++semAllocs;
      if (mlir::isa<tpu::EnqueueDMAOp>(op)) ++enqueues;
      if (mlir::isa<tpu::WaitDMAOp>(op)) ++waits;
      if (mlir::isa<tpu::MatmulOp>(op)) ++matmuls;
      if (mlir::isa<tpu::VectorLoadOp>(op)) ++vLoads;
      if (mlir::isa<tpu::VectorStoreOp>(op)) ++vStores;
      if (auto a = mlir::dyn_cast<mlir::memref::AllocaOp>(op)) {
        if (a.getType().getRank() == 1 && a.getType().getDimSize(0) == 65536)
          ++vmemSlabs;
      }
      if (mlir::isa<mlir::memref::ViewOp>(op)) ++memrefViews;
    });
    check(semAllocs == 2, "expected 2 tpu.sem_alloc ops");
    check(enqueues == 3 && waits == 3, "expected 3 enqueue_dma & 3 wait_dma ops");
    check(matmuls == 1, "expected 1 tpu.matmul op");
    check(vLoads >= 2 && vStores >= 1, "expected tpu.vector_load and tpu.vector_store ops");
    check(vmemSlabs == 1 && memrefViews == 3,
          "expected 1 packed 65536B VMEM slab with 3 memref.view slices (offset reuse)");
  }

  // Run with `tpu.wait_dma2` schema selection (`G9`).
  {
    mlir::MLIRContext ctx;
    MosaicTPULoweringOptions opts;
    opts.useWaitDma2 = true;
    auto mod = compileGraphIRToMosaicTPU(gMod, ctx, opts);
    check(mlir::succeeded(mod), "tiled bf16 GEMM wait_dma2 lowering failed");
    verifyPureMosaicAndRoundTrip(**mod, "tiled_bf16_gemm_wait_dma2");
    std::size_t wait2s = 0;
    (*mod)->walk([&](tpu::WaitDMA2Op) { ++wait2s; });
    check(wait2s == 3, "expected 3 tpu.wait_dma2 ops when useWaitDma2=true");
  }
}

// ============================================================================
// Test 3: FlashAttention-Style KVCache Micro-Kernel (Stage 3A-TPU ND Tiled SoA
//         + TPU Accumulator + Transitions + scf.for + math.exp + multi_reduction)
// ============================================================================
void testFlashAttentionKVCacheMicroKernel() {
  const std::string source = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>,
    vector_compute<f32>,
    tpu_vmem
} tc;

context Tpu::Loop tloop;

resource KVCacheTile<S: MemorySpace> {
    policy tpu_vmem_pool;
    droppable state Vacant(tile: tpu::vmem_tile<bf16, 8, 128>);
    must_complete state Loading(tile: tpu::vmem_tile<bf16, 8, 128>, ev: own event<tpu::LocalDma>);
    droppable state Ready(tile: tpu::vmem_tile<bf16, 8, 128>);

    transition issue_kv<C: Context>(@cx: C; self: own Vacant, src: tpu::hbm_span<bf16, 8, 128>) -> Loading
        !{dma_copy<tpu::hbm, tpu::vmem>}
        where C allows {dma_copy<tpu::hbm, tpu::vmem>}
        impl tpu_dma_issue;

    await transition await_kv<C: Context>(@cx: C; self: own Loading) -> Ready
        !{await_completion<tpu::LocalDma>}
        where C allows {await_completion<tpu::LocalDma>}
        impl tpu_dma_wait;
}

pool kv_pool : KVCacheTile<tpu::vmem> {
    capacity 2;
    tile_shape [8, 128];
};

resource AttnScoreAccum<S: MemorySpace> {
    policy tpu_vmem_pool;
    droppable state Accum(scores: tpu::vmem_tile<f32, 8, 128>);
    accumulator Accum(tpu::mxu, add);
    droppable state Final(scores: tpu::vmem_tile<f32, 8, 128>);

    transition commit<C: Context>(@cx: C; self: own Accum) -> Final
        impl accumulator_commit;
}

pool score_pool : AttnScoreAccum<tpu::vmem> {
    capacity 1;
    tile_shape [8, 128];
};

kernel flash_attn_kv_step(
    @cx: tc, @lo: Lifetime;
    q_vmem: tpu::vmem_span<bf16, 8, 128>,
    k_hbm: tpu::hbm_span<bf16, 8, 128>,
    out_vmem: mut_view(@lo) tpu::vmem_span<f32, 8, 128>
)
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>,
      tensor_compute<bf16>, vector_compute<f32>, tpu_vmem}
    grid(4)
    semantics(parallel)
{
    own AttnScoreAccum::Accum<tpu::vmem> acc0 =
        resource::construct(@cx; score_pool, 0, 0.0);
    own AttnScoreAccum::Accum<tpu::vmem> acc1 =
        accumulator::init(@cx; acc0);

    for<@cx: tloop> (index step) in 0..2 {
        own KVCacheTile::Vacant<tpu::vmem> slot =
            resource::construct(@cx; kv_pool, 0, 0.0);
        own KVCacheTile::Loading<tpu::vmem> flying =
            KVCacheTile::issue_kv(@cx; slot, k_hbm);
        own KVCacheTile::Ready<tpu::vmem> ready =
            KVCacheTile::await_kv(@cx; flying);
        f32 raw_score = tpu::matmul<bf16>(@cx; q_vmem, q_vmem, 0.0);
        f32 weight = tpu::exp(@cx; raw_score);
        f32 norm = tpu::rsqrt(@cx; weight + 1.0);
        tpu::vmem_store(@cx; out_vmem, 0, norm);
        resource::drop(@cx; ready);
    }

    own AttnScoreAccum::Accum<tpu::vmem> acc2 =
        accumulator::update(@cx; acc1, 1.0);
    own AttnScoreAccum::Final<tpu::vmem> done =
        accumulator::finalize::Final(@cx; acc2);
    f32 fin = resource::extract::scores(@cx; done, 0);
    tpu::vmem_store(@cx; out_vmem, 0, fin);
    resource::drop(@cx; done);
    return;
}
)";
  const auto gMod = lowerAndOptimize(source, "flash_attn_kv.mtr");
  mlir::MLIRContext ctx;
  TPUResourceSoALayoutTable layouts;
  auto mod = compileGraphIRToMosaicTPU(
      gMod, ctx, MosaicTPULoweringOptions{}, nullptr, &layouts);
  check(mlir::succeeded(mod),
        "FlashAttention-style KVCache micro-kernel Mosaic TPU lowering failed");
  verifyPureMosaicAndRoundTrip(**mod, "flash_attn_kv");

  // Verify Stage 3A-TPU produced ND tiled SoA banks (preserving [2, 8, 128]!).
  const auto *kvLay = layouts.findByPool("kv_pool");
  check(kvLay != nullptr && kvLay->memorySpace == "vmem" && kvLay->capacity == 2,
        "expected Stage 3A-TPU ND layout for kv_pool");
  bool saw2DNDTileBank = false, sawDmaSemBank = false;
  for (const auto &bank : kvLay->banks) {
    if (bank.fieldName == "tile" && bank.memrefType.getRank() == 3 &&
        bank.memrefType.getDimSize(0) == 2 &&
        bank.memrefType.getDimSize(1) == 8 &&
        bank.memrefType.getDimSize(2) == 128) {
      saw2DNDTileBank = true;
    }
    if (bank.isDmaSemaphore && bank.memorySpace == "semaphore_mem") {
      sawDmaSemBank = true;
    }
  }
  check(saw2DNDTileBank && sawDmaSemBank,
        "Stage 3A-TPU must emit ND tiled memref<2x8x128xbf16, #tpu.memory_space<vmem>> and semaphore_mem bank");

  std::size_t scfFors = 0, matmuls = 0, exps = 0, rsqrts = 0,
              enqueues = 0, waits = 0, reductions = 0, atomics = 0;
  (*mod)->walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::scf::ForOp>(op)) ++scfFors;
    if (mlir::isa<tpu::MatmulOp>(op)) ++matmuls;
    if (mlir::isa<mlir::math::ExpOp>(op)) ++exps;
    if (mlir::isa<mlir::math::RsqrtOp>(op)) ++rsqrts;
    if (mlir::isa<tpu::EnqueueDMAOp>(op)) ++enqueues;
    if (mlir::isa<tpu::WaitDMAOp>(op)) ++waits;
    if (mlir::isa<mlir::vector::MultiDimReductionOp>(op)) ++reductions;
    if (mlir::isa<mlir::memref::AtomicRMWOp>(op)) ++atomics;
  });
  check(scfFors >= 1, "expected pure scf.for over KV blocks");
  check(matmuls >= 1 && exps >= 1 && rsqrts >= 1,
        "expected tpu.matmul, math.exp, and math.rsqrt ops");
  check(enqueues >= 1 && waits >= 1,
        "expected tpu.enqueue_dma and tpu.wait_dma from tpu_dma_issue/wait transitions");
  check(reductions >= 1 && atomics == 0,
        "TPU MXU accumulator finalize must use vector.multi_reduction with zero memref.atomic_rmw");
}

// ============================================================================
// Test 4: Polymorphic SwiGLU on Tpu::VectorUnit (MosaicTpuTileTransfer +
//         MosaicTpuTensorMath + pure scf.for + zero MXU ops)
// ============================================================================
void testPolymorphicSwiGLUOnVectorUnit() {
  const std::string source = R"(
context Tpu::VectorUnit grants {
    tpu_vmem,
    vector_compute<f32>
} tpu_vcore;

context Tpu::Loop tpu_loop;

procedure swiglu_step(gate_idx: index, up_idx: index, out_idx: index) -> void
    !{TileTransfer, TensorMath}
{
    f32 gate = perform TileTransfer::load(gate_idx);
    f32 up   = perform TileTransfer::load(up_idx);
    f32 out  = perform TensorMath::swiglu(gate, up);
    perform TileTransfer::store(out_idx, out);
    return;
}

kernel swiglu_tpu(
    @cx: tpu_vcore;
    src: tpu::vmem_span<f32>,
    dst: tpu::vmem_span<f32>,
    n: index
)
    !{tpu_vmem, vector_compute<f32>}
    grid(1)
    semantics(parallel)
{
    for<@cx: tpu_loop> (index i) in 0..n {
        index g_idx = i * 2;
        index u_idx = g_idx + 1;
        handle {
            swiglu_step(g_idx, u_idx, i);
        } with {
            TileTransfer => MosaicTpuTileTransfer(@cx; src, dst),
            TensorMath   => MosaicTpuTensorMath()
        };
    }
    return;
}
)";
  const auto gMod = lowerAndOptimize(source, "swiglu_tpu.mtr");
  mlir::MLIRContext ctx;
  auto mod = compileGraphIRToMosaicTPU(gMod, ctx);
  check(mlir::succeeded(mod), "polymorphic SwiGLU Mosaic TPU lowering failed");
  verifyPureMosaicAndRoundTrip(**mod, "swiglu_tpu");

  std::size_t scfFors = 0, vLoads = 0, vStores = 0, matmuls = 0, fmas = 0;
  (*mod)->walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::scf::ForOp>(op)) ++scfFors;
    if (mlir::isa<tpu::VectorLoadOp>(op)) ++vLoads;
    if (mlir::isa<tpu::VectorStoreOp>(op)) ++vStores;
    if (mlir::isa<tpu::MatmulOp>(op)) ++matmuls;
    if (mlir::isa<mlir::math::FmaOp>(op)) ++fmas;
  });
  check(scfFors == 1, "expected scf.for in lowered @swiglu_tpu");
  check(vLoads >= 2 && vStores >= 1,
        "expected MosaicTpuTileTransfer to lower to tpu.vector_load & tpu.vector_store");
  check(matmuls == 0, "Tpu::VectorUnit SwiGLU must emit zero MXU tpu.matmul ops");
  (void)fmas;
}

// ============================================================================
// Test 5: Class 2 Abortive Unwind inside TpuDmaStream -> Pure SCF + Auto-Await
// ============================================================================
void testClass2AbortAutoAwaitPureSCF() {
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
    op fail_tile(code: f32) { return code; }
}

procedure tpu_abort_mosaic(@cx: tc, @lh: Lifetime;
                           hbm: view(@lh) tpu::hbm_span<f32, 8, 128>,
                           should_abort: bool) -> f32
    !{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem}
{
    return handle {
        f32 val = 0.0;
        lifetime @vmem {
            own(@vmem) tpu::vmem_tile<f32, 8, 128> tile = tpu::alloc_vmem<f32, 8, 128>(@cx, @vmem; 8, 128);
            handle lifetime @exec {
                perform TpuDma::enqueue<f32>(hbm, mut_view(tile));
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
  const auto gMod = lowerAndOptimize(source, "tpu_abort_mosaic.mtr");
  mlir::MLIRContext ctx;
  auto mod = compileGraphIRToMosaicTPU(gMod, ctx);
  check(mlir::succeeded(mod), "Class 2 abortive unwind Mosaic lowering failed");
  verifyPureMosaicAndRoundTrip(**mod, "tpu_abort_mosaic");

  std::size_t scfIfs = 0, waits = 0, enqueues = 0;
  (*mod)->walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::scf::IfOp>(op)) ++scfIfs;
    if (mlir::isa<tpu::WaitDMAOp>(op)) ++waits;
    if (mlir::isa<tpu::EnqueueDMAOp>(op)) ++enqueues;
  });
  check(scfIfs >= 1 && enqueues == 1 && waits >= 2,
        "expected pure scf.if with deterministic tpu.wait_dma on BOTH normal and abort paths");
}

// ============================================================================
// Test 6: Verify-Before-Erase Fail-Closed Negative Gates
// ============================================================================
void testVerifyBeforeEraseRejections() {
  // (a) VMEM overflow (> 16 MiB on tpu-v5e) must fail BEFORE Mosaic lowering.
  {
    const std::string vmemOom = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
procedure oom_tpu(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 2048, 2048> a = tpu::alloc_vmem<f32, 2048, 2048>(@cx, @m; 2048, 2048);
        own(@m) tpu::vmem_tile<f32, 128, 128> b = tpu::alloc_vmem<f32, 128, 128>(@cx, @m; 128, 128);
        r = tpu::vmem_load(@cx; view(a), 0) + tpu::vmem_load(@cx; view(b), 0) + tpu::vmem_load(@cx; view(a), 1);
    }
    return r;
}
)";
    const auto gMod = lowerAndOptimize(vmemOom, "oom_tpu.mtr");
    mlir::MLIRContext ctx;
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    MosaicTPULoweringOptions opts;
    opts.profile = verification::tpuV5eProfile();
    check(mlir::failed(compileGraphIRToMosaicTPU(gMod, ctx, opts)),
          "compileGraphIRToMosaicTPU must fail closed on VMEM overflow");
  }

  // (b) Misaligned VMEM tile [12, 128] without tpu::relayout must fail BEFORE lowering.
  {
    const std::string badTile = R"(
context Tpu::TensorCore grants { tpu_vmem } tc;
procedure bad_tile_tpu(@cx: tc) -> f32 !{tpu_vmem} {
    f32 r = 0.0;
    lifetime @m {
        own(@m) tpu::vmem_tile<f32, 12, 128> a = tpu::alloc_vmem<f32, 12, 128>(@cx, @m; 12, 128);
        r = tpu::vmem_load(@cx; view(a), 0);
    }
    return r;
}
)";
    const auto gMod = lowerAndOptimize(badTile, "bad_tile_tpu.mtr");
    mlir::MLIRContext ctx;
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(compileGraphIRToMosaicTPU(gMod, ctx)),
          "compileGraphIRToMosaicTPU must fail closed on misaligned VREG tile");
  }
}

} // namespace

int main() {
  try {
    testMosaicTPUDialectVerifier();
    testTiledBf16GemmToMosaicTPU();
    testFlashAttentionKVCacheMicroKernel();
    testPolymorphicSwiGLUOnVectorUnit();
    testClass2AbortAutoAwaitPureSCF();
    testVerifyBeforeEraseRejections();
    std::cout << "MosaicTPULoweringTests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "MosaicTPULoweringTests failed: " << err.what() << '\n';
    return 1;
  }
}
