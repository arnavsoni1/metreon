#include "metreon/GraphIR/Graph.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/ResourceDialectLowering.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;

void require(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

// Builds a GraphIR module containing:
//  - Gpu::Warp context `warp_ctx`
//  - Resource `KVCacheSlot` (soa_policy = "shared_pool") with:
//      * state `Vacant` (field `sum: f32`, accumulator `warp`, accumulator_op `add`, lifecycle `droppable`)
//      * state `InFlight` (field `sum: f32`, lifecycle `must_complete`)
//      * state `Ready` (field `sum: f32`, lifecycle `terminal`)
//      * transition `begin_copy` (Vacant -> InFlight, implementation.kind = "async_copy_issue")
//      * await transition `complete_copy` (InFlight -> Ready, implementation.kind = "async_copy_wait")
//      * transition `commit_accum` (Vacant -> Ready, inline GraphIR body using
//          AccumulatorInit -> AccumulatorUpdate -> AccumulatorFinalize -> Return)
//  - Module-level ResourcePool `kv_pool` (address_space = 3, capacity = 2, tile_extent = 64)
//  - Pipeline `HeadPipe` with pipeline-scoped ResourcePool `stage_pool`
//  - Kernel `use_slot` constructing Vacant in `kv_pool`, extracting `sum`,
//    updating `sum`, invoking `KVCacheSlot::commit_accum`, and dropping `Ready`.
graphir::Module buildPositiveModule() {
  graphir::Module mod("resource_dialect_positive.mtr");
  const SourceLocation loc{1, 1};

  auto warpCtx = mod.addContextMetadata("Gpu::Warp", "warp_ctx", 0,
                                        graphir::ContextResolution::Declared,
                                        loc);
  mod.addNode(graphir::NodeKind::Grant, "gpu_load",
              {{"capability", "gpu_load"}, {"arity", "0"}}, warpCtx, loc);
  mod.addNode(graphir::NodeKind::Grant, "gpu_store",
              {{"capability", "gpu_store"}, {"arity", "0"}}, warpCtx, loc);
  mod.addNode(graphir::NodeKind::Grant, "gpu_async_copy",
              {{"capability", "gpu_async_copy"}, {"arity", "0"}}, warpCtx, loc);
  mod.addNode(graphir::NodeKind::Grant, "gpu_await",
              {{"capability", "gpu_await"}, {"arity", "0"}}, warpCtx, loc);

  auto &res = mod.addResourceGraph(
      "KVCacheSlot",
      {{"generic_parameters", ""},
       {"generic_arity", "0"},
       {"soa_policy", "shared_pool"}},
      loc);
  auto stVacant = res.addState(
      "Vacant",
      {{"field_count", "1"},
       {"field.0.name", "sum"},
       {"field.0.type", "f32"},
       {"accumulator", "warp"},
       {"accumulator_op", "add"},
       {"lifecycle", "droppable"}},
      loc);
  auto stInFlight = res.addState(
      "InFlight",
      {{"field_count", "1"},
       {"field.0.name", "sum"},
       {"field.0.type", "f32"},
       {"lifecycle", "must_complete"}},
      loc);
  auto stReady = res.addState(
      "Ready",
      {{"field_count", "1"},
       {"field.0.name", "sum"},
       {"field.0.type", "f32"},
       {"lifecycle", "terminal"}},
      loc);
  res.addEntryState(stVacant);

  // Binding-backed transitions (`implementation.kind`)
  res.addTransition(
      stVacant, stInFlight,
      {{"name", "begin_copy"},
       {"generic_parameters", ""},
       {"parameters", "self: own Vacant"},
       {"context_evidence", ""},
       {"source_type", "own Vacant"},
       {"target_type", "InFlight"},
       {"where", ""},
       {"effects", "gpu_async_copy"},
       {"await", "false"},
       {"implementation.kind", "async_copy_issue"}},
      loc);
  res.addTransition(
      stInFlight, stReady,
      {{"name", "complete_copy"},
       {"generic_parameters", ""},
       {"parameters", "self: own InFlight"},
       {"context_evidence", ""},
       {"source_type", "own InFlight"},
       {"target_type", "Ready"},
       {"where", ""},
       {"effects", "gpu_await"},
       {"await", "true"},
       {"implementation.kind", "async_copy_wait"},
       {"completion.kind", "async_group"}},
      loc);

  // Inline GraphIR transition body (`commit_accum`: Vacant -> Ready)
  res.addTransition(
      stVacant, stReady,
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
    edge.bodyParameters.push_back(
        graphir::CallableParameter{std::nullopt, "cx", "warp_ctx", warpCtx, loc});
    edge.bodyParameters.push_back(
        graphir::CallableParameter{0u, "self", "own Vacant", {}, loc});
    edge.bodyParameters.push_back(
        graphir::CallableParameter{1u, "delta", "f32", {}, loc});

    graphir::CallableOperation opInit;
    opInit.id = 2;
    opInit.kind = graphir::CallableOperationKind::AccumulatorInit;
    opInit.operands = {0u};
    opInit.attributes = {{"scope", "warp"},
                         {"op", "add"},
                         {"type", "own KVCacheSlot::Vacant"}};
    opInit.context = warpCtx;
    opInit.location = loc;

    graphir::CallableOperation opUpd;
    opUpd.id = 3;
    opUpd.kind = graphir::CallableOperationKind::AccumulatorUpdate;
    opUpd.operands = {2u, 1u};
    opUpd.attributes = {{"type", "own KVCacheSlot::Vacant"}};
    opUpd.context = warpCtx;
    opUpd.location = loc;

    graphir::CallableOperation opFin;
    opFin.id = 4;
    opFin.kind = graphir::CallableOperationKind::AccumulatorFinalize;
    opFin.operands = {3u};
    opFin.attributes = {{"scope", "warp"},
                        {"op", "add"},
                        {"type", "own KVCacheSlot::Ready"}};
    opFin.context = warpCtx;
    opFin.location = loc;

    graphir::CallableOperation opRet;
    opRet.id = 5;
    opRet.kind = graphir::CallableOperationKind::Return;
    opRet.operands = {4u};
    opRet.attributes = {{"type", "void"}};
    opRet.location = loc;

    edge.body = {opInit, opUpd, opFin, opRet};
  }

  // Module-level & pipeline-scoped ResourcePool declarations
  mod.addResourcePool(
      graphir::ResourcePoolDefinition{"kv_pool", "", "KVCacheSlot", 3, 2, 64, loc});

  graphir::PipelineGraph pipe;
  pipe.name = "HeadPipe";
  pipe.location = loc;
  mod.addPipelineGraph(std::move(pipe));
  mod.addResourcePool(graphir::ResourcePoolDefinition{
      "stage_pool", "HeadPipe", "KVCacheSlot", 3, 2, std::nullopt, loc});

  // Kernel exercising state_construct -> state_extract -> state_update ->
  // transition -> resource_drop
  auto &kern = mod.addKernelGraph("use_slot", loc);
  kern.setSignature({{"return_type", "void"},
                     {"execution_domain", "Gpu"},
                     {"effects", ""},
                     {"where", ""}},
                    warpCtx);
  kern.addParameter("cx", "warp_ctx", warpCtx, loc);
  auto slotParam = kern.addParameter("slot", "index", {}, loc).value();
  auto xParam = kern.addParameter("x", "f32", {}, loc).value();

  auto opConstruct = kern.makeOperation(
      graphir::CallableOperationKind::ResourceConstruct, "KVCacheSlot::Vacant",
      loc);
  opConstruct.operands = {slotParam, xParam};
  opConstruct.attributes = {{"type", "own KVCacheSlot::Vacant"},
                            {"pool", "kv_pool"},
                            {"has_slot_index", "true"}};
  opConstruct.context = warpCtx;

  auto opExtract = kern.makeOperation(
      graphir::CallableOperationKind::ResourceFieldRead, "sum", loc);
  opExtract.operands = {opConstruct.id};
  opExtract.attributes = {{"type", "f32"}, {"field_name", "sum"}};
  opExtract.context = warpCtx;

  auto opUpdate = kern.makeOperation(
      graphir::CallableOperationKind::ResourceFieldWrite, "sum", loc);
  opUpdate.operands = {opConstruct.id, opExtract.id};
  opUpdate.attributes = {{"type", "own KVCacheSlot::Vacant"},
                         {"field_name", "sum"}};
  opUpdate.context = warpCtx;

  auto opTrans = kern.makeOperation(graphir::CallableOperationKind::Call,
                                    "KVCacheSlot::commit_accum", loc);
  opTrans.operands = {opUpdate.id, xParam};
  opTrans.attributes = {{"callee_kind", "transition"},
                        {"effects", ""},
                        {"type", "own KVCacheSlot::Ready"}};
  opTrans.context = warpCtx;

  auto opDrop = kern.makeOperation(
      graphir::CallableOperationKind::ResourceDrop, "KVCacheSlot::Ready", loc);
  opDrop.operands = {opTrans.id};
  opDrop.attributes = {{"type", "void"}};
  opDrop.context = warpCtx;

  auto opRet =
      kern.makeOperation(graphir::CallableOperationKind::Return, "", loc);
  opRet.attributes = {{"type", "void"}};

  kern.setBody({opConstruct, opExtract, opUpdate, opTrans, opDrop, opRet});
  return mod;
}

bool lowersSuccessfully(const graphir::Module &mod, mlir::MLIRContext &ctx) {
  mlir::ScopedDiagnosticHandler suppress(
      &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
  auto lowered = lowerGraphIRResourcesToMetreonDialect(mod, ctx);
  return mlir::succeeded(lowered);
}

} // namespace

int main() {
  try {
    mlir::MLIRContext ctx;

    // 1. Positive end-to-end GraphIR -> Metreon MLIR dialect lowering
    {
      auto mod = buildPositiveModule();
      auto lowered = lowerGraphIRResourcesToMetreonDialect(mod, ctx);
      require(mlir::succeeded(lowered),
              "positive GraphIR-to-Metreon resource dialect lowering failed");
      mlir::ModuleOp mlirMod = **lowered;

      require(mlirMod->getAttrOfType<mlir::StringAttr>(
                  "metreon.resource_lowering")
                      .getValue() == "metreon_dialect",
              "missing metreon.resource_lowering marker");

      unsigned resCount = 0, poolCount = 0, constructCount = 0, extractCount = 0,
               updateCount = 0, dropCount = 0, transOpCount = 0,
               transRetCount = 0, accInitCount = 0, accUpdCount = 0,
               accFinCount = 0, nonMetreonLoweringOps = 0;

      mlirMod.walk([&](mlir::Operation *op) {
        if (auto r = mlir::dyn_cast<ResourceOp>(op)) {
          ++resCount;
          require(r.getSoaPolicy() && *r.getSoaPolicy() == "shared_pool",
                  "ResourceOp lost soa_policy");
        } else if (mlir::isa<ResourcePoolOp>(op)) {
          ++poolCount;
        } else if (mlir::isa<StateConstructOp>(op)) {
          ++constructCount;
        } else if (mlir::isa<StateExtractOp>(op)) {
          ++extractCount;
        } else if (mlir::isa<StateUpdateOp>(op)) {
          ++updateCount;
        } else if (mlir::isa<ResourceDropOp>(op)) {
          ++dropCount;
        } else if (mlir::isa<TransitionOp>(op)) {
          ++transOpCount;
        } else if (mlir::isa<TransitionReturnOp>(op)) {
          ++transRetCount;
        } else if (mlir::isa<AccumulatorInitOp>(op)) {
          ++accInitCount;
        } else if (mlir::isa<AccumulatorUpdateOp>(op)) {
          ++accUpdCount;
        } else if (mlir::isa<AccumulatorFinalizeOp>(op)) {
          ++accFinCount;
        } else {
          const auto ns = op->getName().getDialectNamespace();
          if (ns == "scf" || ns == "linalg" || ns == "gpu" || ns == "nvvm" ||
              ns == "rocdl" || ns == "llvm") {
            ++nonMetreonLoweringOps;
          }
        }
      });

      require(resCount == 1, "expected 1 metreon.resource");
      require(poolCount == 2,
              "expected 2 metreon.resource_pool ops (module + pipeline)");
      require(constructCount == 1, "expected 1 metreon.state_construct");
      require(extractCount == 1, "expected 1 metreon.state_extract");
      require(updateCount == 1, "expected 1 metreon.state_update");
      require(dropCount == 1, "expected 1 metreon.resource_drop");
      require(transOpCount == 1, "expected 1 metreon.transition");
      require(transRetCount == 1, "expected 1 metreon.transition_return");
      require(accInitCount == 1, "expected 1 metreon.accumulator_init");
      require(accUpdCount == 1, "expected 1 metreon.accumulator_update");
      require(accFinCount == 1, "expected 1 metreon.accumulator_finalize");
      require(nonMetreonLoweringOps == 0,
              "lowering pass must stay strictly in metreon dialect (no scf/gpu/linalg/llvm)");
    }

    // 2. Positive: Collapsed GraphIR resource chain preserves all logical states/transitions
    {
      auto mod = buildPositiveModule();
      graphir::passes::runDefaultPipeline(mod);
      auto lowered = lowerGraphIRResourcesToMetreonDialect(mod, ctx);
      require(mlir::succeeded(lowered),
              "collapsed GraphIR resource lowering failed");
      unsigned states = 0, decls = 0;
      (**lowered).walk([&](mlir::Operation *op) {
        if (mlir::isa<StateOp>(op)) ++states;
        if (mlir::isa<TransitionDeclOp>(op)) ++decls;
      });
      require(states == 3 && decls == 3,
              "collapsed resource expansion lost logical states or transitions");
    }

    // 3. Negative: Transition with both `implementation.kind` AND inline body rejected
    {
      auto mod = buildPositiveModule();
      mod.resourceGraphs()[0].transitions()[2].attributes["implementation.kind"] =
          "accumulator_commit";
      require(!lowersSuccessfully(mod, ctx),
              "expected failure when transition has both binding and inline body");
    }

    // 4. Negative: Dropping a `must_complete` state (`InFlight`) rejected by verifier
    {
      auto mod = buildPositiveModule();
      auto &kern = mod.kernelGraphs()[0];
      auto body = kern.body();
      // Replace transition call + drop with transition to InFlight + drop InFlight
      auto warpCtx = mod.contexts()[0];
      auto &res = mod.resourceGraphs()[0];
      res.transitions()[0].attributes["effects"] = "";
      body[3].name = "KVCacheSlot::begin_copy";
      body[3].operands = {body[2].id};
      body[3].attributes["type"] = "own KVCacheSlot::InFlight";
      body[4].name = "KVCacheSlot::InFlight";
      body[4].operands = {body[3].id};
      body[4].context = warpCtx;
      kern.setBody(std::move(body));
      require(!lowersSuccessfully(mod, ctx),
              "expected failure when dropping must_complete resource state");
    }

    // 5. Negative: Accumulator op on non-accumulator state (`Ready`) rejected
    {
      auto mod = buildPositiveModule();
      auto &edge = mod.resourceGraphs()[0].transitions()[2];
      // Make AccumulatorInit act on a state without accumulator_scope by removing it
      mod.resourceGraphs()[0].states()[0].attributes.erase("accumulator");
      mod.resourceGraphs()[0].states()[0].attributes.erase("accumulator_op");
      (void)edge;
      require(!lowersSuccessfully(mod, ctx),
              "expected failure for accumulator ops on non-accumulator state");
    }

    // 6. Negative: `state_extract` referencing nonexistent field rejected
    {
      auto mod = buildPositiveModule();
      auto body = mod.kernelGraphs()[0].body();
      body[1].attributes["field_name"] = "nonexistent_field";
      mod.kernelGraphs()[0].setBody(std::move(body));
      require(!lowersSuccessfully(mod, ctx),
              "expected failure for state_extract with unknown field_name");
    }

    // 7. Negative: `state_construct` targeting non-entry state (`Ready`) rejected
    {
      auto mod = buildPositiveModule();
      auto body = mod.kernelGraphs()[0].body();
      body[0].attributes["type"] = "own KVCacheSlot::Ready";
      mod.kernelGraphs()[0].setBody(std::move(body));
      require(!lowersSuccessfully(mod, ctx),
              "expected failure for state_construct on non-entry state");
    }

    std::cout << "MLIR resource dialect lowering tests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "MLIRResourceDialectLoweringTests failed: " << err.what()
              << '\n';
    return 1;
  }
}
