#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/MLIR/MosaicTPUSupport.h"
#include "metreon/MLIR/TPULowering.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/Toolchain.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>

namespace {

using namespace metreon;

void check(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

std::string readFileText(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open file: " + path);
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

graphir::Module lowerAndOptimize(const std::string &source, const char *name,
                                 bool optimize = true) {
  parser::Parser parser(source);
  auto mod = graphir::lowerModule(parser.parseModule(), name, false);
  if (optimize) {
    graphir::passes::runDefaultPipeline(mod);
  } else {
    graphir::passes::HandlerSpecializationPass{}.run(mod);
    graphir::passes::AbortiveHandlerLoweringPass{}.run(mod);
    graphir::passes::OneShotCoroutineLoweringPass{}.run(mod);
  }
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
       sawMetreonAttr = false;
  mod.walk([&](mlir::Operation *op) {
    const llvm::StringRef ns = op->getName().getDialectNamespace();
    if (ns == "metreon") sawMetreonOp = true;
    if (ns == "cf") sawCfOp = true;
    if (ns == "gpu" || ns == "nvvm" || ns == "rocdl") sawGpuOp = true;
    for (auto attr : op->getAttrs()) {
      if (attr.getName().getValue().starts_with("metreon."))
        sawMetreonAttr = true;
    }
  });
  check(!sawMetreonOp, label + ": residual MetreonDialect op found");
  check(!sawCfOp, label + ": residual cf branch op found");
  check(!sawGpuOp, label + ": residual GPU/SIMT op found");
  check(!sawMetreonAttr, label + ": residual metreon.* attribute found");

  // Round-trip without MetreonDialect loaded!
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

void verifyBlockSpecAttrs(mlir::func::FuncOp fn, std::size_t expectedWindows,
                          const std::string &label) {
  check(fn->hasAttr("tpu.schema_version"), label + ": missing tpu.schema_version");
  check(fn->hasAttr("tpu.target"), label + ": missing tpu.target");
  check(fn->hasAttr("tpu.core_type"), label + ": missing tpu.core_type");
  check(fn->hasAttr("tpu.iteration_bounds"),
        label + ": missing tpu.iteration_bounds");
  check(fn->hasAttr("tpu.dimension_semantics"),
        label + ": missing tpu.dimension_semantics");

  auto winAttr = fn->getAttrOfType<mlir::ArrayAttr>("tpu.window_params");
  check(static_cast<bool>(winAttr) && winAttr.size() == expectedWindows,
        label + ": unexpected tpu.window_params count");
  for (mlir::Attribute item : winAttr) {
    auto d = mlir::dyn_cast<mlir::DictionaryAttr>(item);
    check(static_cast<bool>(d), label + ": window_params entry must be dictionary");
    check(d.contains("arg") && d.contains("arg_index") &&
              d.contains("direction") && d.contains("window_bounds") &&
              d.contains("transform_indices"),
          label + ": BlockSpec window entry missing required fields");
    check(mlir::isa<mlir::AffineMapAttr>(d.get("transform_indices")),
          label + ": transform_indices must be an MLIR AffineMapAttr");
  }
}

// ============================================================================
// Test 1: Double-Buffered C=2 Credit-Seeded bf16 GEMM Pipeline (wait_dma & wait_dma2)
// ============================================================================
void testDoubleBufferedBf16GemmPipeline(const std::string &examplePath) {
  const std::string source = readFileText(examplePath);

  for (bool optimize : {true, false}) {
    const auto gMod =
        lowerAndOptimize(source, "tpu_double_buffer_gemm.mtr", optimize);

    // (a) Standard `tpu.wait_dma` schema on `tpu-v5e`.
    {
      mlir::MLIRContext ctx;
      MosaicTPULoweringOptions opts;
      opts.profile = verification::tpuV5eProfile();
      opts.useWaitDma2 = false;
      verification::TPUVerificationReport rep;
      std::vector<TPUPipelineScheduleSummary> schedules;
      auto mod = compileGraphIRToMosaicTPU(gMod, ctx, opts, &rep, nullptr,
                                           nullptr, &schedules);
      check(mlir::succeeded(mod),
            "double-buffered bf16 GEMM pipeline lowering failed");
      check(rep.accepted() && rep.checkedPipelines == 1 &&
                rep.behavioralStatus ==
                    verification::VerificationStatus::UnboundedProved,
            "expected Gate T4 UnboundedProved verification for C=2 GEMM pipeline");
      check(schedules.size() == 1 && schedules[0].bufferCapacity == 2 &&
                schedules[0].tripCount == 4 && schedules[0].seededCredits == 2 &&
                schedules[0].usesMXUMatmul && schedules[0].usesCreditSemaphore &&
                schedules[0].hasPrologue && schedules[0].hasSteadyStateLoop &&
                schedules[0].hasEpilogue,
            "unexpected TPUPipelineScheduleSummary for DoubleBufferedGemm");

      verifyPureMosaicAndRoundTrip(**mod, "double_buffer_gemm_v5e");
      auto fn = (*mod)->lookupSymbol<mlir::func::FuncOp>(
          "DoubleBufferedGemm_worker");
      check(static_cast<bool>(fn), "missing @DoubleBufferedGemm_worker");
      verifyBlockSpecAttrs(fn, /*expectedWindows=*/3, "DoubleBufferedGemm");

      std::size_t prologueEnqueues = 0, steadyForCount = 0,
                  guardedPrefetchIfs = 0, loopEnqueues = 0, loopWaits = 0,
                  matmuls = 0, epilogueStores = 0, semSignals = 0, semWaits = 0;
      for (mlir::Operation &op : fn.getBody().front()) {
        if (mlir::isa<tpu::EnqueueDMAOp>(&op)) ++prologueEnqueues;
        if (mlir::isa<tpu::VectorStoreOp>(&op)) ++epilogueStores;
        if (auto f = mlir::dyn_cast<mlir::scf::ForOp>(&op)) {
          ++steadyForCount;
          f.walk([&](mlir::Operation *inner) {
            if (mlir::isa<mlir::scf::IfOp>(inner)) ++guardedPrefetchIfs;
            if (mlir::isa<tpu::EnqueueDMAOp>(inner)) ++loopEnqueues;
            if (mlir::isa<tpu::WaitDMAOp>(inner)) ++loopWaits;
            if (mlir::isa<tpu::MatmulOp>(inner)) ++matmuls;
          });
        }
      }
      fn.walk([&](mlir::Operation *op) {
        if (mlir::isa<tpu::SemSignalOp>(op)) ++semSignals;
        if (mlir::isa<tpu::SemWaitOp>(op)) ++semWaits;
      });
      // Prologue issues 2 input DMAs + Epilogue issues 1 output DMA = 3 top-level enqueues.
      check(prologueEnqueues == 3,
            "expected 2 prologue + 1 epilogue top-level tpu.enqueue_dma ops");
      check(steadyForCount == 1 && guardedPrefetchIfs == 1,
            "expected 1 steady-state scf.for with 1 guarded lookahead scf.if");
      check(loopEnqueues == 2 && loopWaits == 2 && matmuls == 1,
            "expected 2 overlapped lookahead enqueues, 2 wait_dma, and 1 tpu.matmul in steady-state");
      check(epilogueStores == 1 && semSignals == 2 && semWaits == 3,
            "expected epilogue vector_store and balanced credit semaphore ops");
    }

    // (b) `tpu.wait_dma2` schema variant on `tpu-v6e`.
    if (optimize) {
      mlir::MLIRContext ctx;
      MosaicTPULoweringOptions opts;
      opts.profile = verification::tpuV6eProfile();
      opts.useWaitDma2 = true;
      auto mod = compileGraphIRToMosaicTPU(gMod, ctx, opts);
      check(mlir::succeeded(mod),
            "double-buffered bf16 GEMM wait_dma2 lowering failed");
      verifyPureMosaicAndRoundTrip(**mod, "double_buffer_gemm_wait_dma2");
      std::size_t wait2s = 0, wait1s = 0;
      (*mod)->walk([&](tpu::WaitDMA2Op) { ++wait2s; });
      (*mod)->walk([&](tpu::WaitDMAOp) { ++wait1s; });
      check(wait2s == 3 && wait1s == 0,
            "expected 3 tpu.wait_dma2 and 0 tpu.wait_dma when useWaitDma2=true");
    }
  }
}

// ============================================================================
// Test 2: Double-Buffered SLM-Tile VPU-Only Pipeline (Tpu::VectorUnit, 0 MXU)
// ============================================================================
void testDoubleBufferedSLMVpuPipeline() {
  const std::string source = R"(
context Tpu::VectorUnit grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    dma_copy<tpu::vmem, tpu::hbm>,
    await_completion<tpu::LocalDma>,
    vector_compute<f32>,
    tpu_vmem
} vpu;

context Tpu::Loop tloop;

protocol SlmChunk roles producer, consumer {
    state Open {
        producer -> consumer: chunk(idx: index) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}

pipeline SlmTileVpuPipe(
    input kv_tiles: tpu::hbm_span<f32, 3, 8, 128>,
    output reduced_tile: tpu::hbm_span<f32, 8, 128>
) {
    edge chunk_q: channel<SlmChunk> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }

    stage fetch_stage(
        @cx: vpu;
        in_hbm: tpu::hbm_span<f32, 3, 8, 128>,
        ch: SlmChunk::producer<Open>
    ) -> void !{dma_copy<tpu::hbm, tpu::vmem>, tpu_vmem} {
        for<@cx: tloop> (index k) in 0..3 {
            channel::send::chunk(ch, k);
        }
        channel::send::stop(ch);
        return;
    }

    stage vpu_reduce_stage(
        @cx: vpu;
        ch: SlmChunk::consumer<Open>,
        out_hbm: tpu::hbm_span<f32, 8, 128>
    ) -> void !{await_completion<tpu::LocalDma>, dma_copy<tpu::vmem, tpu::hbm>,
                vector_compute<f32>, tpu_vmem} {
        for<@cx: tloop> (index k) in 0..3 {
            index c = channel::recv::chunk(ch);
        }
        channel::recv::stop(ch);
        return;
    }

    topology {
        kv_tiles             => fetch_stage.in_hbm;
        fetch_stage.ch       =>[chunk_q] vpu_reduce_stage.ch;
        vpu_reduce_stage.out_hbm => reduced_tile;
    }

    schedule tpu_v5p {
        kernel slm_worker = fuse(fetch_stage, vpu_reduce_stage) {
            blocks 4;
        }
        place fetch_stage on slm_worker.slot[0];
        place vpu_reduce_stage on slm_worker.slot[1];
    }
}
)";
  const auto gMod = lowerAndOptimize(source, "slm_vpu_pipe.mtr", true);
  mlir::MLIRContext ctx;
  MosaicTPULoweringOptions opts;
  opts.profile = verification::tpuV5pProfile();
  std::vector<TPUPipelineScheduleSummary> schedules;
  auto mod = compileGraphIRToMosaicTPU(gMod, ctx, opts, nullptr, nullptr,
                                       nullptr, &schedules);
  check(mlir::succeeded(mod), "SLM VPU double-buffered pipeline lowering failed");
  verifyPureMosaicAndRoundTrip(**mod, "slm_vpu_pipe");

  check(schedules.size() == 1 && !schedules[0].usesMXUMatmul &&
            schedules[0].tripCount == 3 && schedules[0].bufferCapacity == 2,
        "expected VPU-only double-buffered schedule (tripCount=3, C=2, no MXU)");
  auto fn = (*mod)->lookupSymbol<mlir::func::FuncOp>("SlmTileVpuPipe_slm_worker");
  check(static_cast<bool>(fn), "missing @SlmTileVpuPipe_slm_worker");
  verifyBlockSpecAttrs(fn, /*expectedWindows=*/2, "SlmTileVpuPipe");

  auto ib = fn->getAttrOfType<mlir::DenseI64ArrayAttr>("tpu.iteration_bounds");
  check(ib && ib.size() == 1 && ib[0] == 4,
        "expected tpu.iteration_bounds = array<i64: 4> from schedule blocks 4");

  std::size_t matmuls = 0, addfs = 0;
  fn.walk([&](mlir::Operation *op) {
    if (mlir::isa<tpu::MatmulOp>(op)) ++matmuls;
    if (mlir::isa<mlir::arith::AddFOp>(op)) ++addfs;
  });
  check(matmuls == 0 && addfs >= 1,
        "Tpu::VectorUnit double-buffered pipeline must use VPU arith.addf with zero tpu.matmul");

  // Run `createMetreonTPUPipelineLoweringPass` via PassManager as well.
  mlir::PassManager pm(&ctx);
  pm.addPass(createMetreonTPUPipelineLoweringPass(opts));
  check(mlir::succeeded(pm.run(**mod)),
        "MetreonTPUPipelineLoweringPass failed on verified Mosaic TPU module");
}

// ============================================================================
// Test 3: Fail-Closed Negative Gates (Cap-1, Trip Mismatch, VMEM Overflow)
// ============================================================================
void testNegativePipelineRejections() {
  // (a) Capacity-1 ping-pong channel must fail BEFORE lowering.
  {
    const std::string cap1Src = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;
context Tpu::Loop tloop;
protocol P roles producer, consumer {
    state Open {
        producer -> consumer: tile(k: index) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}
pipeline BadCap1(input x: tpu::hbm_span<f32, 2, 8, 128>,
                 output y: tpu::hbm_span<f32, 8, 128>) {
    edge q: channel<P> {
        initial Open;
        capacity 1;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage prod(@cx: tc; src: tpu::hbm_span<f32, 2, 8, 128>,
               ch: P::producer<Open>) -> void {
        for<@cx: tloop> (index k) in 0..2 { channel::send::tile(ch, k); }
        channel::send::stop(ch);
        return;
    }
    stage cons(@cx: tc; ch: P::consumer<Open>,
               dst: tpu::hbm_span<f32, 8, 128>) -> void {
        for<@cx: tloop> (index k) in 0..2 { index v = channel::recv::tile(ch); }
        channel::recv::stop(ch);
        return;
    }
    topology {
        x => prod.src;
        prod.ch =>[q] cons.ch;
        cons.dst => y;
    }
    schedule s {
        kernel w = fuse(prod, cons) { blocks 1; }
    }
}
)";
    const auto gMod = lowerAndOptimize(cap1Src, "bad_cap1.mtr", true);
    mlir::MLIRContext ctx;
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    verification::TPUVerificationReport rep;
    check(mlir::failed(compileGraphIRToMosaicTPU(gMod, ctx, {}, &rep)),
          "capacity-1 TPU pipeline must fail closed before Mosaic lowering");
    bool sawCapErr = false;
    for (const auto &v : rep.violations)
      if (v.code == "tpu.t4.insufficient_ping_pong_capacity") sawCapErr = true;
    check(sawCapErr, "expected tpu.t4.insufficient_ping_pong_capacity");
  }

  // (b) Counted-loop trip-count mismatch (producer 0..4 vs consumer 0..3) must fail T4!
  {
    const std::string mismatchSrc = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tpu_vmem
} tc;
context Tpu::Loop tloop;
protocol P roles producer, consumer {
    state Open {
        producer -> consumer: tile(k: index) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}
pipeline TripMismatch(input x: tpu::hbm_span<f32, 4, 8, 128>,
                      output y: tpu::hbm_span<f32, 8, 128>) {
    edge q: channel<P> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage prod(@cx: tc; src: tpu::hbm_span<f32, 4, 8, 128>,
               ch: P::producer<Open>) -> void {
        for<@cx: tloop> (index k) in 0..4 { channel::send::tile(ch, k); }
        channel::send::stop(ch);
        return;
    }
    stage cons(@cx: tc; ch: P::consumer<Open>,
               dst: tpu::hbm_span<f32, 8, 128>) -> void {
        for<@cx: tloop> (index k) in 0..3 { index v = channel::recv::tile(ch); }
        channel::recv::stop(ch);
        return;
    }
    topology {
        x => prod.src;
        prod.ch =>[q] cons.ch;
        cons.dst => y;
    }
    schedule s {
        kernel w = fuse(prod, cons) { blocks 1; }
    }
}
)";
    const auto gMod = lowerAndOptimize(mismatchSrc, "trip_mismatch.mtr", true);
    mlir::MLIRContext ctx;
    mlir::ScopedDiagnosticHandler suppress(
        &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
    verification::TPUVerificationReport rep;
    check(mlir::failed(compileGraphIRToMosaicTPU(gMod, ctx, {}, &rep)),
          "mismatched producer/consumer trip count must fail closed");
    bool sawT4Err = false;
    for (const auto &v : rep.violations)
      if (v.gate == "T4") sawT4Err = true;
    check(sawT4Err, "expected Gate T4 violation on mismatched trip count");
  }

  // (c) Double-buffered VMEM staging overflow: 2 inputs x C=2 x (1024x1024 f32 = 4 MiB)
  //     + 1 output (4 MiB) = 20 MiB > 16 MiB on tpu-v5e (FAIL), <= 32 MiB on tpu-v5p (PASS)!
  {
    const std::string bigVmemSrc = R"(
context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    dma_copy<tpu::vmem, tpu::hbm>,
    await_completion<tpu::LocalDma>,
    tensor_compute<f32>,
    tpu_vmem
} tc;
context Tpu::Loop tloop;
protocol P roles producer, consumer {
    state Open {
        producer -> consumer: tile(k: index) => Open;
        producer -> consumer: stop => End;
    }
    state End final;
}
pipeline LargeTilePipe(input a: tpu::hbm_span<f32, 2, 1024, 1024>,
                       input b: tpu::hbm_span<f32, 2, 1024, 1024>,
                       output c: tpu::hbm_span<f32, 1024, 1024>) {
    edge q: channel<P> {
        initial Open;
        capacity 2;
        storage tpu::vmem;
        scope tpu::core;
        delivery uniform<Block>;
        backpressure cooperative;
    }
    stage prod(@cx: tc; la: tpu::hbm_span<f32, 2, 1024, 1024>,
               lb: tpu::hbm_span<f32, 2, 1024, 1024>,
               ch: P::producer<Open>) -> void {
        for<@cx: tloop> (index k) in 0..2 { channel::send::tile(ch, k); }
        channel::send::stop(ch);
        return;
    }
    stage cons(@cx: tc; ch: P::consumer<Open>,
               out: tpu::hbm_span<f32, 1024, 1024>) -> void {
        for<@cx: tloop> (index k) in 0..2 { index v = channel::recv::tile(ch); }
        channel::recv::stop(ch);
        return;
    }
    topology {
        a => prod.la;
        b => prod.lb;
        prod.ch =>[q] cons.ch;
        cons.out => c;
    }
    schedule s {
        kernel w = fuse(prod, cons) { blocks 1; }
    }
}
)";
    const auto gMod = lowerAndOptimize(bigVmemSrc, "large_tile_pipe.mtr", true);
    {
      mlir::MLIRContext ctx;
      mlir::ScopedDiagnosticHandler suppress(
          &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
      MosaicTPULoweringOptions v5eOpts;
      v5eOpts.profile = verification::tpuV5eProfile();
      verification::TPUVerificationReport rep;
      check(mlir::failed(compileGraphIRToMosaicTPU(gMod, ctx, v5eOpts, &rep)),
            "20 MiB double-buffered VMEM pipeline must fail on 16 MiB tpu-v5e");
      bool sawOom = false;
      for (const auto &v : rep.violations)
        if (v.code == "tpu.t3.vmem_budget_exceeded") sawOom = true;
      check(sawOom, "expected tpu.t3.vmem_budget_exceeded on tpu-v5e");
    }
    {
      mlir::MLIRContext ctx;
      MosaicTPULoweringOptions v5pOpts;
      v5pOpts.profile = verification::tpuV5pProfile();
      auto mod = compileGraphIRToMosaicTPU(gMod, ctx, v5pOpts);
      check(mlir::succeeded(mod),
            "20 MiB double-buffered VMEM pipeline must succeed on 32 MiB tpu-v5p");
      verifyPureMosaicAndRoundTrip(**mod, "large_tile_pipe_v5p");
    }
  }
}

// ============================================================================
// Test 4: Tier 2 Optional Upstream Mosaic Bridge Harness (`mosaic-opt`)
// ============================================================================
void testUpstreamMosaicOptBridge(const std::string &examplePath,
                                 const std::string &metreonOptPath) {
  const auto gMod =
      lowerAndOptimize(readFileText(examplePath), "bridge_gemm.mtr", true);
  mlir::MLIRContext ctx;
  auto mod = compileGraphIRToMosaicTPU(gMod, ctx);
  check(mlir::succeeded(mod), "bridge test lowering failed");
  const std::string mlirText = printModule(**mod);

  // (a) Missing binary must honestly report SkippedToolNotFound (contract-only).
  {
    auto res = runUpstreamMosaicOptVerification(
        mlirText, "/nonexistent/metreon-missing-mosaic-opt");
    check(res.status == UpstreamMosaicOptStatus::SkippedToolNotFound,
          "missing mosaic-opt must return SkippedToolNotFound");
    check(res.passArgs.size() == 3 &&
              res.passArgs[0] == "--canonicalize-mosaic" &&
              res.passArgs[1] == "--infer-memref-layout" &&
              res.passArgs[2] == "--apply-vector-layout",
          "unexpected upstream Mosaic pass pipeline flags");
  }

  // (b) Local probe harness validating exact pass-flag forwarding, real MLIR
  //     round-trip via `metreon-opt`, and fail-closed exit-code propagation.
  {
    llvm::SmallString<256> tmpDir;
    check(!llvm::sys::fs::createUniqueDirectory("metreon-mosaic-bridge", tmpDir),
          "failed to create temp bridge directory");
    const std::filesystem::path dir(tmpDir.str().str());
    const auto passProbe = dir / "mock-mosaic-opt-pass.sh";
    const auto failProbe = dir / "mock-mosaic-opt-fail.sh";
    {
      std::ofstream out(passProbe);
      out << "#!/usr/bin/env bash\n"
             "set -euo pipefail\n"
             "test \"$1\" = \"--canonicalize-mosaic\"\n"
             "test \"$2\" = \"--infer-memref-layout\"\n"
             "test \"$3\" = \"--apply-vector-layout\"\n"
             "exec \"" << metreonOptPath << "\" \"$4\"\n";
    }
    {
      std::ofstream out(failProbe);
      out << "#!/usr/bin/env bash\n"
             "echo 'simulated mosaic-opt layout failure' >&2\n"
             "exit 7\n";
    }
    ::chmod(passProbe.c_str(), 0755);
    ::chmod(failProbe.c_str(), 0755);

    auto okRes = runUpstreamMosaicOptVerification(mlirText, passProbe.string());
    check(okRes.status == UpstreamMosaicOptStatus::Passed &&
              okRes.exitCode == 0 &&
              okRes.output.find("DoubleBufferedGemm_worker") != std::string::npos,
          "upstream Mosaic bridge probe failed: " + okRes.diagnostics);

    auto badRes = runUpstreamMosaicOptVerification(mlirText, failProbe.string());
    check(badRes.status == UpstreamMosaicOptStatus::Failed &&
              badRes.exitCode == 7 &&
              badRes.diagnostics.find("simulated mosaic-opt layout failure") !=
                  std::string::npos,
          "upstream Mosaic bridge must propagate non-zero failure status");

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  // (c) If real `METREON_MOSAIC_TPU_OPT` is installed on the host, run it too!
  if (verification::toolchain::mosaicTpuOptPath != nullptr &&
      std::string(verification::toolchain::mosaicTpuOptPath).size() > 0) {
    auto realRes = runUpstreamMosaicOptVerification(mlirText);
    check(realRes.status == UpstreamMosaicOptStatus::Passed,
          "installed upstream mosaic-opt rejected emitted .mosaic.mlir: " +
              realRes.diagnostics);
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc >= 3,
          "usage: metreon_mosaic_tpu_pipeline_tests <tpu_double_buffer_gemm.mtr> <metreon-opt>");
    const std::string examplePath = argv[1];
    const std::string metreonOptPath = argv[2];
    testDoubleBufferedBf16GemmPipeline(examplePath);
    testDoubleBufferedSLMVpuPipeline();
    testNegativePipelineRejections();
    testUpstreamMosaicOptBridge(examplePath, metreonOptPath);
    std::cout << "MosaicTPUPipelineTests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "MosaicTPUPipelineTests failed: " << err.what() << '\n';
    return 1;
  }
}
