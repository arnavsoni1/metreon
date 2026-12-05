#include "metreon/GraphIR/Graph.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/ResourceDialectLowering.h"
#include "metreon/MLIR/ResourceLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
  require(static_cast<bool>(mod), "failed to parse test MLIR module");
  require(mlir::succeeded(mlir::verify(*mod)), "parsed test MLIR failed verify");
  return mod;
}

bool runSoAExpectingFailure(mlir::MLIRContext &ctx, llvm::StringRef ir) {
  auto mod = parseMLIR(ctx, ir);
  mlir::ScopedDiagnosticHandler suppress(
      &ctx, [](mlir::Diagnostic &) { return mlir::success(); });
  return mlir::failed(lowerMetreonResourcesToMemRefSoA(*mod));
}

} // namespace

int main() {
  try {
    mlir::MLIRContext ctx;

    // 1. Positive: AS-3 shared pool (`KVCacheSlot`, capacity=2, tile_extent=64)
    //    - Unifies `storage` across Vacant/InFlight/Ready (zero duplicate banks)
    //    - Lowers `event<Copy>` to i32 `ticket` bank (`memref<2xi32, 3>`)
    //    - Omits `state_tag` bank (zero-cost static typestate)
    //    - Converts pure handle forwarding + `memref.alloca` handle slot cleanly
    //      to `index` with ZERO residual `!metreon.resource` or casts!
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "KVCacheSlot",
            generic_parameters = [],
            entry_states = [@Vacant],
            soa_policy = "shared_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Vacant",
              fields = [{name = "storage", type = !metreon.owned<!metreon.unresolved<{name = "Buffer", arguments = [{name = "S", arguments = []}]}>>, ownership = "own", source_type = {name = "Buffer", arguments = [{name = "S", arguments = []}]}}],
              lifecycle = "droppable"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "InFlight",
              fields = [
                {name = "storage", type = !metreon.owned<!metreon.unresolved<{name = "Buffer", arguments = [{name = "S", arguments = []}]}>>, ownership = "own", source_type = {name = "Buffer", arguments = [{name = "S", arguments = []}]}},
                {name = "ticket", type = !metreon.owned<!metreon.unresolved<{name = "event", arguments = [{name = "Copy", arguments = []}]}>>, ownership = "own", source_type = {name = "event", arguments = [{name = "Copy", arguments = []}]}}
              ],
              lifecycle = "must_complete"
            }> : () -> ()
            "metreon.state"() <{
              sym_name = "Ready",
              fields = [{name = "storage", type = !metreon.owned<!metreon.unresolved<{name = "Buffer", arguments = [{name = "S", arguments = []}]}>>, ownership = "own", source_type = {name = "Buffer", arguments = [{name = "S", arguments = []}]}}],
              lifecycle = "terminal"
            }> : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "kv_pool",
            resource = @KVCacheSlot,
            capacity = 2 : i64,
            address_space = 3 : i64,
            tile_extent = 64 : i64
          }> : () -> ()

          func.func @id_slot(%s: !metreon.resource<@KVCacheSlot::@Vacant, []>) -> !metreon.resource<@KVCacheSlot::@Vacant, []> {
            return %s : !metreon.resource<@KVCacheSlot::@Vacant, []>
          }

          func.func @forward_slot(%s: !metreon.resource<@KVCacheSlot::@Vacant, []>) -> !metreon.resource<@KVCacheSlot::@Vacant, []> {
            %r = func.call @id_slot(%s) : (!metreon.resource<@KVCacheSlot::@Vacant, []>) -> !metreon.resource<@KVCacheSlot::@Vacant, []>
            return %r : !metreon.resource<@KVCacheSlot::@Vacant, []>
          }
        }
      )mlir");

      ResourceSoALayoutTable table;
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(*mod, &table)),
              "AS-3 shared_pool SoA lowering failed");

      const auto *lay = table.findByPool("kv_pool");
      require(lay != nullptr, "missing kv_pool layout");
      require(lay->banks.size() == 2, "expected 2 unified banks (storage + ticket)");
      require(!lay->usesDynamicStateTag, "static typestate must omit state_tag bank");
      require(lay->banks[0].fieldName == "storage" &&
                  lay->banks[0].tileExtent == 64 &&
                  lay->banks[0].memrefType.getShape().size() == 1 &&
                  lay->banks[0].memrefType.getShape()[0] == 128 &&
                  lay->banks[0].memrefType.getElementType().isF32() &&
                  lay->banks[0].memrefType.getMemorySpaceAsInt() == 3,
              "storage bank must be memref<128xf32, 3>");
      require(lay->banks[1].fieldName == "ticket" &&
                  lay->banks[1].isEventTicket &&
                  lay->banks[1].memrefType.getShape()[0] == 2 &&
                  lay->banks[1].memrefType.getElementType().isInteger(32) &&
                  lay->banks[1].memrefType.getMemorySpaceAsInt() == 3,
              "ticket bank must be memref<2xi32, 3>");

      auto gStorage = mlir::SymbolTable::lookupSymbolIn(*mod, "__soa_kv_pool_storage");
      auto gTicket = mlir::SymbolTable::lookupSymbolIn(*mod, "__soa_kv_pool_ticket");
      require(mlir::isa_and_nonnull<mlir::memref::GlobalOp>(gStorage) &&
                  mlir::isa_and_nonnull<mlir::memref::GlobalOp>(gTicket),
              "missing emitted AS-3 memref.global SoA banks");

      auto fn = mlir::cast<mlir::func::FuncOp>(
          mlir::SymbolTable::lookupSymbolIn(*mod, "forward_slot"));
      require(fn.getNumArguments() == 1 && fn.getArgumentTypes()[0].isIndex() &&
                  fn.getNumResults() == 1 && fn.getResultTypes()[0].isIndex(),
              "AS-3 shared_pool handle must convert to index -> index");

      unsigned residualResTypes = 0, residualCasts = 0;
      fn.walk([&](mlir::Operation *op) {
        if (mlir::isa<mlir::UnrealizedConversionCastOp>(op)) ++residualCasts;
        for (mlir::Type t : op->getResultTypes())
          if (mlir::isa<ResourceType>(t)) ++residualResTypes;
      });
      require(residualResTypes == 0 && residualCasts == 0,
              "pure handle forwarding + alloca must have zero residual !metreon.resource or casts");
    }

    // 2. Positive: Block-scoped accumulator adds `memref<32xf32, 3>` wg scratch bank
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "BlockAccum",
            generic_parameters = [],
            entry_states = [@Running],
            soa_policy = "shared_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Running",
              fields = [{name = "sum", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              accumulator_scope = {name = "block", arguments = [], op = "add"},
              lifecycle = "droppable"
            }> : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "acc_pool",
            resource = @BlockAccum,
            capacity = 4 : i64,
            address_space = 3 : i64
          }> : () -> ()
        }
      )mlir");

      ResourceSoALayoutTable table;
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(*mod, &table)),
              "block accumulator SoA lowering failed");
      const auto *lay = table.findByPool("acc_pool");
      require(lay && lay->auxScratchBanks.size() == 1,
              "expected 1 workgroup scratch bank for block accumulator");
      require(lay->auxScratchBanks[0].memrefType.getShape()[0] == 32 &&
                  lay->auxScratchBanks[0].memrefType.getElementType().isF32() &&
                  lay->auxScratchBanks[0].memrefType.getMemorySpaceAsInt() == 3,
              "workgroup scratch bank must be memref<32xf32, 3>");
      auto gScratch =
          mlir::SymbolTable::lookupSymbolIn(*mod, "__soa_acc_pool_sum_wg_scratch");
      require(mlir::isa_and_nonnull<mlir::memref::GlobalOp>(gScratch),
              "missing emitted workgroup scratch memref.global");
    }

    // 3. Positive: AS-1 global_pool 1-to-N handle expansion (`tile<f32, 16>` + `event<Copy>`)
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "GlobalSlot",
            generic_parameters = [],
            entry_states = [@Vacant],
            soa_policy = "global_pool"
          }> ({
            "metreon.state"() <{
              sym_name = "Vacant",
              fields = [
                {name = "tile_buf", type = !metreon.unresolved<{name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}>, ownership = "none", source_type = {name = "tile", arguments = [{name = "f32", arguments = []}, {name = "16", arguments = []}]}},
                {name = "ticket", type = !metreon.unresolved<{name = "event", arguments = [{name = "Copy", arguments = []}]}>, ownership = "none", source_type = {name = "event", arguments = [{name = "Copy", arguments = []}]}}
              ],
              lifecycle = "droppable"
            }> : () -> ()
          }) : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "g_pool",
            resource = @GlobalSlot,
            address_space = 1 : i64
          }> : () -> ()

          func.func @callee(%s: !metreon.resource<@GlobalSlot::@Vacant, []>) -> !metreon.resource<@GlobalSlot::@Vacant, []> {
            return %s : !metreon.resource<@GlobalSlot::@Vacant, []>
          }

          func.func @caller(%s: !metreon.resource<@GlobalSlot::@Vacant, []>) -> !metreon.resource<@GlobalSlot::@Vacant, []> {
            %r = func.call @callee(%s) : (!metreon.resource<@GlobalSlot::@Vacant, []>) -> !metreon.resource<@GlobalSlot::@Vacant, []>
            return %r : !metreon.resource<@GlobalSlot::@Vacant, []>
          }
        }
      )mlir");

      // Also test via PassManager using createMetreonResourceSoALayoutPass()!
      mlir::PassManager pm(&ctx);
      pm.addPass(createMetreonResourceSoALayoutPass());
      require(mlir::succeeded(pm.run(*mod)),
              "PassManager MetreonResourceSoALayoutPass failed on global_pool");

      unsigned globals = 0;
      mod->walk([&](mlir::memref::GlobalOp) { ++globals; });
      require(globals == 0, "AS-1 global_pool must not emit memref.global");

      auto caller = mlir::cast<mlir::func::FuncOp>(
          mlir::SymbolTable::lookupSymbolIn(*mod, "caller"));
      require(caller.getNumArguments() == 3 && caller.getNumResults() == 3,
              "AS-1 global_pool handle must expand 1-to-3 (2 banks + index)");
      auto b0 = mlir::dyn_cast<mlir::MemRefType>(caller.getArgumentTypes()[0]);
      auto b1 = mlir::dyn_cast<mlir::MemRefType>(caller.getArgumentTypes()[1]);
      require(b0 && b0.isDynamicDim(0) && b0.getElementType().isF32() &&
                  b0.getMemorySpaceAsInt() == 1,
              "bank 0 must be memref<?xf32, 1>");
      require(b1 && b1.isDynamicDim(0) && b1.getElementType().isInteger(32) &&
                  b1.getMemorySpaceAsInt() == 1,
              "bank 1 must be memref<?xi32, 1>");
      require(caller.getArgumentTypes()[2].isIndex(),
              "last expanded argument must be slot_idx : index");
      unsigned casts = 0;
      caller.walk([&](mlir::UnrealizedConversionCastOp) { ++casts; });
      require(casts == 0, "caller/callee 1-to-N expansion must fold all casts");
    }

    // 4. Positive: AS-5 thread-private `local_slot` materializes AS-5 memref.alloca
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "LocalScratch",
            generic_parameters = [],
            entry_states = [@Init],
            soa_policy = "local_slot"
          }> ({
            "metreon.state"() <{
              sym_name = "Init",
              fields = [{name = "acc", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
              lifecycle = "droppable"
            }> : () -> ()
          }) : () -> ()

          func.func @make_local(%x: f32) {
            %s = "metreon.state_construct"(%x) <{operandSegmentSizes = array<i32: 0, 1>}>
                : (f32) -> !metreon.resource<@LocalScratch::@Init, []>
            "metreon.resource_drop"(%s) : (!metreon.resource<@LocalScratch::@Init, []>) -> ()
            return
          }
        }
      )mlir");

      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(*mod)),
              "AS-5 local_slot SoA lowering failed");
      bool sawAS5Alloca = false;
      mod->walk([&](mlir::memref::AllocaOp a) {
        auto mt = a.getType();
        if (mt.getRank() == 1 && mt.getShape()[0] == 1 &&
            mt.getElementType().isF32() && mt.getMemorySpaceAsInt() == 5) {
          sawAS5Alloca = true;
        }
      });
      require(sawAS5Alloca,
              "local_slot resource must materialize AS-5 private memref.alloca");
    }

    // 5. Positive: Dynamic `state_tag` bank emitted only when requested
    {
      auto mod = parseMLIR(ctx, R"mlir(
        module {
          "metreon.resource"() <{
            sym_name = "DynSlot",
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
          }) {metreon.dynamic_state_tag = true} : () -> ()

          "metreon.resource_pool"() <{
            sym_name = "dyn_pool",
            resource = @DynSlot,
            capacity = 2 : i64,
            address_space = 3 : i64
          }> : () -> ()
        }
      )mlir");

      ResourceSoALayoutTable table;
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(*mod, &table)),
              "dynamic state_tag SoA lowering failed");
      const auto *lay = table.findByPool("dyn_pool");
      require(lay && lay->usesDynamicStateTag && lay->banks.size() == 2 &&
                  lay->banks[1].isDynamicStateTag,
              "dynamic resource must include __state_tag i32 bank");
      require(mlir::isa_and_nonnull<mlir::memref::GlobalOp>(
                  mlir::SymbolTable::lookupSymbolIn(*mod, "__soa_dyn_pool_state_tag")),
              "missing emitted __soa_dyn_pool_state_tag memref.global");
    }

    // 6. Positive: End-to-end Stage 1 -> Stage 3A (no Stage 3B scf/gpu/linalg ops!)
    {
      graphir::Module gMod("stage1_to_stage3a.mtr");
      const SourceLocation loc{1, 1};
      auto warpCtx = gMod.addContextMetadata(
          "Gpu::Warp", "warp_ctx", 0, graphir::ContextResolution::Declared, loc);
      auto &res = gMod.addResourceGraph(
          "Slot",
          {{"generic_parameters", ""},
           {"generic_arity", "0"},
           {"soa_policy", "shared_pool"}},
          loc);
      auto stV = res.addState("Vacant",
                              {{"field_count", "1"},
                               {"field.0.name", "sum"},
                               {"field.0.type", "f32"},
                               {"accumulator", "block"},
                               {"accumulator_op", "add"},
                               {"lifecycle", "droppable"}},
                              loc);
      res.addEntryState(stV);
      gMod.addResourcePool(
          graphir::ResourcePoolDefinition{"p0", "", "Slot", 3, 2, std::nullopt, loc});
      auto &kern = gMod.addKernelGraph("k0", loc);
      kern.setSignature({{"return_type", "void"},
                         {"execution_domain", "Gpu"},
                         {"effects", ""},
                         {"where", ""}},
                        warpCtx);
      kern.addParameter("cx", "warp_ctx", warpCtx, loc);
      auto slotArg = kern.addParameter("slot", "index", {}, loc).value();
      auto xArg = kern.addParameter("x", "f32", {}, loc).value();
      auto opC = kern.makeOperation(
          graphir::CallableOperationKind::ResourceConstruct, "Slot::Vacant", loc);
      opC.operands = {slotArg, xArg};
      opC.attributes = {{"type", "own Slot::Vacant"},
                        {"pool", "p0"},
                        {"has_slot_index", "true"}};
      opC.context = warpCtx;
      auto opD = kern.makeOperation(
          graphir::CallableOperationKind::ResourceDrop, "Slot::Vacant", loc);
      opD.operands = {opC.id};
      opD.attributes = {{"type", "void"}};
      opD.context = warpCtx;
      auto opR = kern.makeOperation(graphir::CallableOperationKind::Return, "", loc);
      opR.attributes = {{"type", "void"}};
      kern.setBody({opC, opD, opR});

      auto lowered1 = lowerGraphIRResourcesToMetreonDialect(gMod, ctx);
      require(mlir::succeeded(lowered1), "Stage 1 lowering failed");
      require(mlir::succeeded(lowerMetreonResourcesToMemRefSoA(**lowered1)),
              "Stage 3A lowering on Stage 1 output failed");

      require((**lowered1)
                      ->getAttrOfType<mlir::StringAttr>("metreon.resource_lowering")
                      .getValue() == "memref_soa",
              "missing metreon.resource_lowering = memref_soa marker");
      require((**lowered1)->hasAttr("metreon.soa_layouts"),
              "missing serialized metreon.soa_layouts attribute");

      unsigned stage3BOps = 0;
      (**lowered1).walk([&](mlir::Operation *op) {
        const auto ns = op->getName().getDialectNamespace();
        if (ns == "scf" || ns == "linalg" || ns == "gpu" || ns == "nvvm" ||
            ns == "rocdl" || ns == "llvm")
          ++stage3BOps;
      });
      require(stage3BOps == 0,
              "Stage 3A must not emit Stage 3B scf/linalg/gpu/llvm ops");
    }

    // 7. Negative 1: Conflicting field type across sibling states rejected
    require(runSoAExpectingFailure(ctx, R"mlir(
      module {
        "metreon.resource"() <{
          sym_name = "BadConflict",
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
            fields = [{name = "v", type = i32, ownership = "none", source_type = {name = "i32", arguments = []}}],
            lifecycle = "terminal"
          }> : () -> ()
        }) : () -> ()
        "metreon.resource_pool"() <{sym_name = "p", resource = @BadConflict, capacity = 2 : i64, address_space = 3 : i64}> : () -> ()
      }
    )mlir"),
            "expected failure on conflicting field types across sibling states");

    // 8. Negative 2: Abstract Buffer<S> without pool tile_extent rejected
    require(runSoAExpectingFailure(ctx, R"mlir(
      module {
        "metreon.resource"() <{
          sym_name = "BadUnsized",
          generic_parameters = [],
          entry_states = [@A],
          soa_policy = "shared_pool"
        }> ({
          "metreon.state"() <{
            sym_name = "A",
            fields = [{name = "buf", type = !metreon.unresolved<{name = "Buffer", arguments = [{name = "S", arguments = []}]}>, ownership = "none", source_type = {name = "Buffer", arguments = [{name = "S", arguments = []}]}}],
            lifecycle = "droppable"
          }> : () -> ()
        }) : () -> ()
        "metreon.resource_pool"() <{sym_name = "p", resource = @BadUnsized, capacity = 2 : i64, address_space = 3 : i64}> : () -> ()
      }
    )mlir"),
            "expected failure on unsized Buffer<S> without tile_extent");

    // 9. Negative 3: Policy / address_space mismatch (`shared_pool` with AS-1) rejected
    require(runSoAExpectingFailure(ctx, R"mlir(
      module {
        "metreon.resource"() <{
          sym_name = "BadPolicy",
          generic_parameters = [],
          entry_states = [@A],
          soa_policy = "shared_pool"
        }> ({
          "metreon.state"() <{
            sym_name = "A",
            fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
            lifecycle = "droppable"
          }> : () -> ()
        }) : () -> ()
        "metreon.resource_pool"() <{sym_name = "p", resource = @BadPolicy, capacity = 2 : i64, address_space = 1 : i64}> : () -> ()
      }
    )mlir"),
            "expected failure on shared_pool with address_space=1");

    // 10. Negative 4: AS-3 shared pool without static capacity rejected
    require(runSoAExpectingFailure(ctx, R"mlir(
      module {
        "metreon.resource"() <{
          sym_name = "BadCap",
          generic_parameters = [],
          entry_states = [@A],
          soa_policy = "shared_pool"
        }> ({
          "metreon.state"() <{
            sym_name = "A",
            fields = [{name = "v", type = f32, ownership = "none", source_type = {name = "f32", arguments = []}}],
            lifecycle = "droppable"
          }> : () -> ()
        }) : () -> ()
        "metreon.resource_pool"() <{sym_name = "p", resource = @BadCap, address_space = 3 : i64}> : () -> ()
      }
    )mlir"),
            "expected failure on AS-3 shared pool missing static capacity");

    std::cout << "MLIR resource MemRef SoA lowering tests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "MLIRResourceSoALoweringTests failed: " << err.what() << '\n';
    return 1;
  }
}
