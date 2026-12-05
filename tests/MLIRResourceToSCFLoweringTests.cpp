#include "metreon/GraphIR/Graph.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/ResourceDialectLowering.h"
#include "metreon/MLIR/ResourceLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;

void require(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

mlir::OwningOpRef<mlir::ModuleOp> parseMLIR(mlir::MLIRContext &ctx,
                                            llvm::StringRef ir) {
  ctx.getOrLoadDialect<MetreonDialect>();
  ctx.getOrLoadDialect<mlir::func::FuncDialect>();
  ctx.getOrLoadDialect<mlir::memref::MemRefDialect>();
  ctx.getOrLoadDialect<mlir::arith::ArithDialect>();
  ctx.getOrLoadDialect<mlir::scf::SCFDialect>();
  ctx.getOrLoadDialect<mlir::gpu::GPUDialect>();
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
  require(static_cast<bool>(mod), "failed to parse test MLIR module");
  require(mlir::succeeded(mlir::verify(*mod)), "parsed test MLIR failed verify");
  return mod;
}

void assertNoResidualResourceOpsOrCF(mlir::ModuleOp mod) {
  mod.walk([&](mlir::Operation *op) {
    require(!mlir::isa<StateConstructOp, StateExtractOp, StateUpdateOp,
                       ResourceDropOp, AccumulatorInitOp, AccumulatorUpdateOp,
                       AccumulatorFinalizeOp, TransitionOp, TransitionReturnOp,
                       ResourcePoolOp, mlir::UnrealizedConversionCastOp>(op),
            std::string("residual unlowered resource/cast op after Stage 3B: ") +
                op->getName().getStringRef().str());
    require(op->getName().getDialectNamespace() != "cf",
            "Stage 3B must not emit unstructured cf branches");
    for (mlir::Type t : op->getResultTypes()) {
      require(!mlir::isa<ResourceType>(t),
              "residual !metreon.resource type after Stage 3B");
    }
  });
}

} // namespace

int main() {
  try {
    mlir::MLIRContext ctx;

    // 1. Positive: Stage 1 -> Stage 3A -> Stage 3B on AS-3 shared pool with
    //    inline warp accumulator transition (`commit_accum`) + extract/update/drop.
    {
      graphir::Module gMod("stage3b_warp_accum.mtr");
      const SourceLocation loc{1, 1};
      auto warpCtx = gMod.addContextMetadata(
          "Gpu::Warp", "warp_ctx", 0, graphir::ContextResolution::Declared, loc);
      auto &res = gMod.addResourceGraph(
          "KVCacheSlot",
          {{"generic_parameters", ""},
           {"generic_arity", "0"},
           {"soa_policy", "shared_pool"}},
          loc);
      auto stV = res.addState("Vacant",
                              {{"field_count", "1"},
                               {"field.0.name", "sum"},
                               {"field.0.type", "f32"},
                               {"accumulator", "warp"},
                               {"accumulator_op", "add"},
                               {"lifecycle", "droppable"}},
                              loc);
      auto stR = res.addState("Ready",
                              {{"field_count", "1"},
                               {"field.0.name", "sum"},
                               {"field.0.type", "f32"},
                               {"lifecycle", "terminal"}},
                              loc);
      res.addEntryState(stV);
      res.addTransition(stV, stR,
                        {{"name", "commit_accum"},
                         {"generic_parameters", ""},
                         {"parameters", "self: own Vacant, delta: f32"},
                         {"context_evidence", ""},
                         {"source_type", "own Vacant"},
                         {"target_type", "Ready"},
                         {"where", ""},
                         {"effects", ""},
                         {"await", "false"}},
                        loc);
      {
        auto &edge = res.transitions().back();
        edge.bodyParameters = {
            {std::nullopt, "cx", "warp_ctx", warpCtx, loc},
            {0u, "self", "own Vacant", {}, loc},
            {1u, "delta", "f32", {}, loc},
        };
        graphir::CallableOperation opInit{
            2, graphir::CallableOperationKind::AccumulatorInit, "",
            {{"scope", "warp"}, {"op", "add"}, {"type", "own KVCacheSlot::Vacant"}},
            {0u}, {}, warpCtx, loc};
        graphir::CallableOperation opUpd{
            3, graphir::CallableOperationKind::AccumulatorUpdate, "",
            {{"type", "own KVCacheSlot::Vacant"}},
            {2u, 1u}, {}, warpCtx, loc};
        graphir::CallableOperation opFin{
            4, graphir::CallableOperationKind::AccumulatorFinalize, "",
            {{"scope", "warp"}, {"op", "add"}, {"type", "own KVCacheSlot::Ready"}},
            {3u}, {}, warpCtx, loc};
        graphir::CallableOperation opRet{
            5, graphir::CallableOperationKind::Return, "",
            {{"type", "void"}}, {4u}, {}, {}, loc};
        edge.body = {opInit, opUpd, opFin, opRet};
      }
      gMod.addResourcePool(
          {"kv_pool", "", "KVCacheSlot", 3, 2, std::nullopt, loc});

      auto &kern = gMod.addKernelGraph("use_slot", loc);
      kern.setSignature({{"return_type", "void"},
                         {"execution_domain", "Gpu"},
                         {"effects", ""},
                         {"where", ""}},
                        warpCtx);
      kern.addParameter("cx", "warp_ctx", warpCtx, loc);
      auto slotArg = kern.addParameter("slot", "index", {}, loc).value();
      auto xArg = kern.addParameter("x", "f32", {}, loc).value();

      auto opC = kern.makeOperation(
          graphir::CallableOperationKind::ResourceConstruct,
          "KVCacheSlot::Vacant", loc);
      opC.operands = {slotArg, xArg};
      opC.attributes = {{"type", "own KVCacheSlot::Vacant"},
                        {"pool", "kv_pool"},
                        {"has_slot_index", "true"}};
      opC.context = warpCtx;

      auto opE = kern.makeOperation(
          graphir::CallableOperationKind::ResourceFieldRead, "sum", loc);
      opE.operands = {opC.id};
      opE.attributes = {{"type", "f32"}, {"field_name", "sum"}};
      opE.context = warpCtx;

      auto opU = kern.makeOperation(
          graphir::CallableOperationKind::ResourceFieldWrite, "sum", loc);
      opU.operands = {opC.id, opE.id};
      opU.attributes = {{"type", "own KVCacheSlot::Vacant"},
                        {"field_name", "sum"}};
      opU.context = warpCtx;

      auto opT = kern.makeOperation(graphir::CallableOperationKind::Call,
                                    "KVCacheSlot::commit_accum", loc);
      opT.operands = {opU.id, xArg};
      opT.attributes = {{"callee_kind", "transition"},
                        {"effects", ""},
                        {"type", "own KVCacheSlot::Ready"}};
      opT.context = warpCtx;

      auto opD = kern.makeOperation(
          graphir::CallableOperationKind::ResourceDrop, "KVCacheSlot::Ready",
          loc);
      opD.operands = {opT.id};
      opD.attributes = {{"type", "void"}};
      opD.context = warpCtx;

      auto opRet =
          kern.makeOperation(graphir::CallableOperationKind::Return, "", loc);
      opRet.attributes = {{"type", "void"}};
      kern.setBody({opC, opE, opU, opT, opD, opRet});

      auto lowered1 = lowerGraphIRResourcesToMetreonDialect(gMod, ctx);
      require(mlir::succeeded(lowered1), "Stage 1 failed");
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(**lowered1)),
              "Stage 3A failed");
      require(
          mlir::succeeded(lowerMetreonTransitionsAndAccumulatorsToSCF(**lowered1)),
          "Stage 3B failed");

      assertNoResidualResourceOpsOrCF(**lowered1);
      unsigned scfFor = 0, scfIf = 0, shuffles = 0, addf = 0, getGlob = 0;
      (**lowered1).walk([&](mlir::Operation *op) {
        if (mlir::isa<mlir::scf::ForOp>(op)) ++scfFor;
        if (mlir::isa<mlir::scf::IfOp>(op)) ++scfIf;
        if (mlir::isa<mlir::gpu::ShuffleOp>(op)) ++shuffles;
        if (mlir::isa<mlir::arith::AddFOp>(op)) ++addf;
        if (mlir::isa<mlir::memref::GetGlobalOp>(op)) ++getGlob;
      });
      require(scfFor >= 1 && shuffles >= 1 && scfIf >= 1 && addf >= 1 &&
                  getGlob >= 1,
              "expected scf.for warp butterfly + gpu.shuffle + scf.if + memref.get_global");
    }

    // 2. Positive: Block-scoped `max` accumulator via `accumulator_commit` binding
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.context"() <{
            sym_name = "blk_ctx",
            nominal_type = {name = "Gpu::Block", arguments = []},
            generic_parameters = [],
            grants = [{name = "gpu_barrier", arguments = []}],
            resolution = "declared",
            identifier = "blk_ctx"
          }> : () -> ()

          "metreon.resource"() <{
            sym_name = "BlockMax",
            generic_parameters = [],
            entry_states = [@Running],
            soa_policy = "shared_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Running",
              fields = [{name = "score", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              accumulator_scope = {name = "block", arguments = [], op = "max"},
              lifecycle = "droppable"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "Done",
              fields = [{name = "score", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              lifecycle = "terminal"
            }> : () -> ()
            "metreon.transition_decl"() <{
              sym_name = "finish",
              source_state = @Running,
              target_state = @Done,
              function_type = (!metreon.resource<@BlockMax::@Running, []>) -> !metreon.resource<@BlockMax::@Done, []>,
              self_index = 0 : i64,
              parameter_attrs = [{name = "self", type = !metreon.resource<@BlockMax::@Running, []>, ownership = "own", source_type = {name = "Running", arguments = []}}],
              result_attrs = [{type = !metreon.resource<@BlockMax::@Done, []>, ownership = "own", source_type = {name = "Done", arguments = []}}],
              generic_parameters = [],
              context_requirements = [],
              effects = [],
              is_await = false,
              implementation = {kind = "accumulator_commit"}
            }> ({}) : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "acc_pool",
            resource = @BlockMax,
            capacity = 4 : i64,
            address_space = 3 : i64
          }> : () -> ()

          func.func @reduce_block(%s: !metreon.resource<@BlockMax::@Running, []>, %v: f32) -> f32 {
            %s1 = "metreon.accumulator_update"(%s, %v) <{context = @blk_ctx}>
                : (!metreon.resource<@BlockMax::@Running, []>, f32) -> !metreon.resource<@BlockMax::@Running, []>
            %d = "metreon.transition"(%s1) <{callee = @BlockMax::@finish, type_arguments = [], context = @blk_ctx}>
                : (!metreon.resource<@BlockMax::@Running, []>) -> !metreon.resource<@BlockMax::@Done, []>
            %out = "metreon.state_extract"(%d) <{field_name = "score", context = @blk_ctx}>
                : (!metreon.resource<@BlockMax::@Done, []>) -> f32
            "metreon.resource_drop"(%d) <{context = @blk_ctx}> : (!metreon.resource<@BlockMax::@Done, []>) -> ()
            return %out : f32
          }
        }
      )mlir");

      mlir::PassManager pm(&ctx);
      pm.addPass(createMetreonResourceSoALayoutPass());
      pm.addPass(createMetreonTransitionAndAccumulatorToSCFPass());
      require(mlir::succeeded(pm.run(*mod)),
              "chained Stage 3A + Stage 3B failed on block max accumulator");
      assertNoResidualResourceOpsOrCF(*mod);

      unsigned barriers = 0, maxf = 0, scratchGets = 0;
      mod->walk([&](mlir::Operation *op) {
        if (mlir::isa<mlir::gpu::BarrierOp>(op)) ++barriers;
        if (mlir::isa<mlir::arith::MaximumFOp>(op)) ++maxf;
        if (auto gg = mlir::dyn_cast<mlir::memref::GetGlobalOp>(op)) {
          if (gg.getName() == "__soa_acc_pool_score_wg_scratch") ++scratchGets;
        }
      });
      require(barriers == 2, "block accumulator must emit 2 uniform gpu.barriers");
      require(maxf >= 2, "expected arith.maximumf for two-stage max reduction");
      require(scratchGets >= 1, "expected workgroup scratch bank access");
    }

    // 3. Positive: Device-scoped `add` accumulator on AS-1 global_pool -> `memref.atomic_rmw addf`
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.context"() <{
            sym_name = "dev_ctx",
            nominal_type = {name = "Gpu::Block", arguments = []},
            generic_parameters = [],
            grants = [{name = "gpu_barrier", arguments = []}],
            resolution = "declared",
            identifier = "dev_ctx"
          }> : () -> ()

          "metreon.resource"() <{
            sym_name = "DevAccum",
            generic_parameters = [],
            entry_states = [@Acc],
            soa_policy = "global_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Acc",
              fields = [{name = "total", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              accumulator_scope = {name = "device", arguments = [], op = "add"},
              lifecycle = "terminal"
            }> : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "dev_pool",
            resource = @DevAccum,
            address_space = 1 : i64
          }> : () -> ()

          func.func @commit_dev(%s: !metreon.resource<@DevAccum::@Acc, []>, %d: f32) {
            %s1 = "metreon.accumulator_update"(%s, %d) <{context = @dev_ctx}>
                : (!metreon.resource<@DevAccum::@Acc, []>, f32) -> !metreon.resource<@DevAccum::@Acc, []>
            %s2 = "metreon.accumulator_finalize"(%s1) <{scope = "device", op = "add", context = @dev_ctx}>
                : (!metreon.resource<@DevAccum::@Acc, []>) -> !metreon.resource<@DevAccum::@Acc, []>
            "metreon.resource_drop"(%s2) <{context = @dev_ctx}> : (!metreon.resource<@DevAccum::@Acc, []>) -> ()
            return
          }
        }
      )mlir");

      mlir::PassManager pm(&ctx);
      pm.addPass(createMetreonResourceSoALayoutPass());
      pm.addPass(createMetreonTransitionAndAccumulatorToSCFPass());
      require(mlir::succeeded(pm.run(*mod)),
              "Stage 3A + 3B failed on device-scoped AS-1 accumulator");
      assertNoResidualResourceOpsOrCF(*mod);

      unsigned atomics = 0;
      mod->walk([&](mlir::memref::AtomicRMWOp a) {
        if (a.getKind() == mlir::arith::AtomicRMWKind::addf) ++atomics;
      });
      require(atomics == 1, "device accumulator must emit memref.atomic_rmw addf");
    }

    // 4. Positive: Async DMA bindings (`async_copy_issue` + `async_copy_wait`)
    //    + tiled `state_construct` (`scf.for`) + `state_extract` element load
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.context"() <{
            sym_name = "dma_ctx",
            nominal_type = {name = "Gpu::Block", arguments = []},
            generic_parameters = [],
            grants = [{name = "gpu_async_copy", arguments = []}, {name = "gpu_await", arguments = []}],
            resolution = "declared",
            identifier = "dma_ctx"
          }> : () -> ()

          "metreon.resource"() <{
            sym_name = "CopySlot",
            generic_parameters = [],
            entry_states = [@Vacant],
            soa_policy = "shared_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Vacant",
              fields = [{name = "storage", type = !metreon.unresolved<{name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}>, ownership = "none", source_type = {name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}}],
              lifecycle = "droppable"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "InFlight",
              fields = [
                {name = "storage", type = !metreon.unresolved<{name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}>, ownership = "none", source_type = {name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}},
                {name = "ticket", type = !metreon.unresolved<{name = "event", arguments = [{name = "Copy", arguments = []}]}>, ownership = "none", source_type = {name = "event", arguments = [{name = "Copy", arguments = []}]}}
              ],
              lifecycle = "must_complete"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "Ready",
              fields = [{name = "storage", type = !metreon.unresolved<{name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}>, ownership = "none", source_type = {name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}}],
              lifecycle = "terminal"
            }> : () -> ()
            "metreon.transition_decl"() <{
              sym_name = "prefetch",
              source_state = @Vacant,
              target_state = @InFlight,
              function_type = (!metreon.resource<@CopySlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@CopySlot::@InFlight, []>,
              self_index = 0 : i64,
              parameter_attrs = [
                {name = "self", type = !metreon.resource<@CopySlot::@Vacant, []>, ownership = "own", source_type = {name = "Vacant", arguments = []}},
                {name = "src", type = memref<?xf32, 1>, ownership = "none", source_type = {name = "gpu::span", arguments = [{name = "f32", arguments = []}]}}
              ],
              result_attrs = [{type = !metreon.resource<@CopySlot::@InFlight, []>, ownership = "own", source_type = {name = "InFlight", arguments = []}}],
              generic_parameters = [],
              context_requirements = [],
              effects = [{name = "gpu_async_copy", arguments = []}],
              is_await = false,
              implementation = {kind = "async_copy_issue"}
            }> ({}) : () -> ()
            "metreon.transition_decl"() <{
              sym_name = "complete",
              source_state = @InFlight,
              target_state = @Ready,
              function_type = (!metreon.resource<@CopySlot::@InFlight, []>) -> !metreon.resource<@CopySlot::@Ready, []>,
              self_index = 0 : i64,
              parameter_attrs = [{name = "self", type = !metreon.resource<@CopySlot::@InFlight, []>, ownership = "own", source_type = {name = "InFlight", arguments = []}}],
              result_attrs = [{type = !metreon.resource<@CopySlot::@Ready, []>, ownership = "own", source_type = {name = "Ready", arguments = []}}],
              generic_parameters = [],
              context_requirements = [],
              effects = [{name = "gpu_await", arguments = []}],
              is_await = true,
              implementation = {kind = "async_copy_wait"}
            }> ({}) : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "dma_pool",
            resource = @CopySlot,
            capacity = 2 : i64,
            address_space = 3 : i64,
            tile_extent = 16 : i64
          }> : () -> ()

          func.func @run_dma(%slot: index, %elem: index, %src: memref<?xf32, 1>, %zero: f32) -> f32 {
            %v = "metreon.state_construct"(%slot, %zero) <{
              pool = @dma_pool,
              execution_context = @dma_ctx,
              operandSegmentSizes = array<i32: 1, 1>
            }> : (index, f32) -> !metreon.resource<@CopySlot::@Vacant, []>
            %inf = "metreon.transition"(%v, %src) <{callee = @CopySlot::@prefetch, type_arguments = [], context = @dma_ctx}>
                : (!metreon.resource<@CopySlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@CopySlot::@InFlight, []>
            %rdy = "metreon.transition"(%inf) <{callee = @CopySlot::@complete, type_arguments = [], context = @dma_ctx}>
                : (!metreon.resource<@CopySlot::@InFlight, []>) -> !metreon.resource<@CopySlot::@Ready, []>
            %val = "metreon.state_extract"(%rdy, %elem) <{field_name = "storage", context = @dma_ctx}>
                : (!metreon.resource<@CopySlot::@Ready, []>, index) -> f32
            "metreon.resource_drop"(%rdy) <{context = @dma_ctx}> : (!metreon.resource<@CopySlot::@Ready, []>) -> ()
            return %val : f32
          }
        }
      )mlir");

      mlir::PassManager pm(&ctx);
      pm.addPass(createMetreonResourceSoALayoutPass());
      pm.addPass(createMetreonTransitionAndAccumulatorToSCFPass());
      require(mlir::succeeded(pm.run(*mod)),
              "Stage 3A + 3B failed on async DMA bindings");
      assertNoResidualResourceOpsOrCF(*mod);

      unsigned asyncCopies = 0, asyncWaits = 0, subviews = 0, tileFor = 0;
      mod->walk([&](mlir::Operation *op) {
        if (mlir::isa<AsyncCopyOp>(op)) ++asyncCopies;
        if (mlir::isa<AsyncWaitOp>(op)) ++asyncWaits;
        if (mlir::isa<mlir::memref::SubViewOp>(op)) ++subviews;
        if (mlir::isa<mlir::scf::ForOp>(op)) ++tileFor;
      });
      require(asyncCopies == 1 && asyncWaits == 1 && subviews == 1 && tileFor == 1,
              "expected scf.for tile init + memref.subview + metreon.async_copy + metreon.async_wait");
    }

    // 5. Positive: Dynamic `state_tag` bank updated on `state_construct` & `repack`
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "DynRes",
            generic_parameters = [],
            entry_states = [@A],
            soa_policy = "shared_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "A",
              fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              lifecycle = "droppable"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "B",
              fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              lifecycle = "terminal"
            }> : () -> ()
            "metreon.transition_decl"() <{
              sym_name = "to_b",
              source_state = @A,
              target_state = @B,
              function_type = (!metreon.resource<@DynRes::@A, []>) -> !metreon.resource<@DynRes::@B, []>,
              self_index = 0 : i64,
              parameter_attrs = [{name = "self", type = !metreon.resource<@DynRes::@A, []>, ownership = "own", source_type = {name = "A", arguments = []}}],
              result_attrs = [{type = !metreon.resource<@DynRes::@B, []>, ownership = "own", source_type = {name = "B", arguments = []}}],
              generic_parameters = [],
              context_requirements = [],
              effects = [],
              is_await = false,
              implementation = {kind = "repack"}
            }> ({}) : () -> ()
          }) {metreon.dynamic_state_tag = true} : () -> ()

          "metreon.resource_pool"() <{sym_name = "dp", resource = @DynRes, capacity = 2 : i64, address_space = 3 : i64}> : () -> ()

          func.func @step(%slot: index, %x: f32) -> !metreon.resource<@DynRes::@B, []> {
            %a = "metreon.state_construct"(%slot, %x) <{pool = @dp, operandSegmentSizes = array<i32: 1, 1>}>
                : (index, f32) -> !metreon.resource<@DynRes::@A, []>
            %b = "metreon.transition"(%a) <{callee = @DynRes::@to_b, type_arguments = []}>
                : (!metreon.resource<@DynRes::@A, []>) -> !metreon.resource<@DynRes::@B, []>
            return %b : !metreon.resource<@DynRes::@B, []>
          }
        }
      )mlir");

      mlir::PassManager pm(&ctx);
      pm.addPass(createMetreonResourceSoALayoutPass());
      pm.addPass(createMetreonTransitionAndAccumulatorToSCFPass());
      require(mlir::succeeded(pm.run(*mod)),
              "Stage 3A + 3B failed on dynamic state_tag repack");
      assertNoResidualResourceOpsOrCF(*mod);

      unsigned tagGets = 0;
      mod->walk([&](mlir::memref::GetGlobalOp gg) {
        if (gg.getName() == "__soa_dp_state_tag") ++tagGets;
      });
      require(tagGets == 2,
              "expected 2 dynamic state_tag writes (construct A -> 0, repack B -> 1)");
    }

    // 6. Negative 1: Signature-only transition fails closed in Stage 3B
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{sym_name = "SigOnly", generic_parameters = [], entry_states = [@A], soa_policy = "shared_pool"}> ({
            "metreon.state"() <{sym_name = "A", fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}], lifecycle = "droppable"}> : () -> ()
            "metreon.state"() <{sym_name = "B", fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}], lifecycle = "terminal"}> : () -> ()
            "metreon.transition_decl"() <{
              sym_name = "unimplemented",
              source_state = @A, target_state = @B,
              function_type = (!metreon.resource<@SigOnly::@A, []>) -> !metreon.resource<@SigOnly::@B, []>,
              self_index = 0 : i64,
              parameter_attrs = [{name = "self", type = !metreon.resource<@SigOnly::@A, []>, ownership = "own", source_type = {name = "A", arguments = []}}],
              result_attrs = [{type = !metreon.resource<@SigOnly::@B, []>, ownership = "own", source_type = {name = "B", arguments = []}}],
              generic_parameters = [], context_requirements = [], effects = [], is_await = false
            }> ({}) : () -> ()
          }) : () -> ()
          "metreon.resource_pool"() <{sym_name = "sp", resource = @SigOnly, capacity = 2 : i64, address_space = 3 : i64}> : () -> ()
          func.func @bad(%s: !metreon.resource<@SigOnly::@A, []>) -> !metreon.resource<@SigOnly::@B, []> {
            %b = "metreon.transition"(%s) <{callee = @SigOnly::@unimplemented, type_arguments = []}>
                : (!metreon.resource<@SigOnly::@A, []>) -> !metreon.resource<@SigOnly::@B, []>
            return %b : !metreon.resource<@SigOnly::@B, []>
          }
        }
      )mlir");
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(*mod)), "Stage 3A setup failed");
      mlir::ScopedDiagnosticHandler suppress(
          &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
      require(mlir::failed(lowerMetreonTransitionsAndAccumulatorsToSCF(*mod)),
              "Stage 3B must reject signature-only transition_decl");
    }

    // 7. Negative 2: Running Stage 3B without Stage 3A metadata fails closed
    {
      auto mod = parseMLIR(ctx, "module {}");
      mlir::ScopedDiagnosticHandler suppress(
          &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
      require(mlir::failed(lowerMetreonTransitionsAndAccumulatorsToSCF(*mod)),
              "Stage 3B must reject module missing Stage 3A metreon.soa_layouts");
    }

    std::cout << "MLIR resource Stage 3B SCF lowering tests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "MLIRResourceToSCFLoweringTests failed: " << err.what() << '\n';
    return 1;
  }
}
