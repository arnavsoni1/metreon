#include "metreon/MLIR/ResourceLowering.h"

#include "metreon/MLIR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"

#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

constexpr std::int64_t kWarpWidth = 32;
constexpr std::int64_t kWarpButterflySteps = 5; // 16, 8, 4, 2, 1

struct ParsedBank {
  std::string fieldName;
  Type elementType;
  std::int64_t tileExtent = 1;
  MemRefType memrefType;
  std::int64_t addressSpace = 0;
  bool isEventTicket = false;
  bool isDynamicStateTag = false;
  bool isWorkgroupScratch = false;
  std::string globalSymbol;
};

struct ParsedLayout {
  std::string resourceName;
  std::string poolSymbol;
  std::string soaPolicy;
  std::int64_t addressSpace = 0;
  std::optional<std::int64_t> capacity;
  std::int64_t tileExtent = 1;
  bool usesDynamicStateTag = false;
  std::map<std::string, std::int32_t> stateIdByName;
  std::vector<ParsedBank> banks;
  std::vector<ParsedBank> auxScratchBanks;

  std::optional<std::size_t> findBankIndex(StringRef field) const {
    for (std::size_t i = 0; i < banks.size(); ++i)
      if (banks[i].fieldName == field) return i;
    return std::nullopt;
  }
  const ParsedBank *findTicketBank() const {
    for (const auto &b : banks)
      if (b.isEventTicket) return &b;
    return nullptr;
  }
  const ParsedBank *findStateTagBank() const {
    for (const auto &b : banks)
      if (b.isDynamicStateTag) return &b;
    return nullptr;
  }
  const ParsedBank *findPrimaryNumericBank() const {
    for (const auto &b : banks) {
      if (!b.isEventTicket && !b.isDynamicStateTag &&
          isa<IntegerType, FloatType>(b.elementType))
        return &b;
    }
    return nullptr;
  }
  const ParsedBank *findScratchBankFor(StringRef field) const {
    const std::string target = (field + "_wg_scratch").str();
    for (const auto &s : auxScratchBanks)
      if (s.fieldName == target) return &s;
    return auxScratchBanks.empty() ? nullptr : &auxScratchBanks.front();
  }
};

struct ParsedLayoutTable {
  std::vector<ParsedLayout> layouts;

  const ParsedLayout *findByPool(StringRef pool) const {
    for (const auto &l : layouts)
      if (l.poolSymbol == pool) return &l;
    return nullptr;
  }
  const ParsedLayout *findByResource(StringRef res) const {
    for (const auto &l : layouts)
      if (l.resourceName == res) return &l;
    return nullptr;
  }
};

FailureOr<ParsedLayoutTable> parseSoALayoutsAttr(ModuleOp module) {
  auto arr = module->getAttrOfType<ArrayAttr>("metreon.soa_layouts");
  if (!arr) {
    return module.emitError(
               "Stage 3B requires Stage 3A `metreon.soa_layouts` metadata"),
           failure();
  }
  auto parseBank = [](DictionaryAttr d) -> ParsedBank {
    ParsedBank b;
    b.fieldName = d.getAs<StringAttr>("field").str();
    b.elementType = d.getAs<TypeAttr>("element_type").getValue();
    b.tileExtent = d.getAs<IntegerAttr>("tile_extent").getInt();
    b.memrefType = cast<MemRefType>(d.getAs<TypeAttr>("memref_type").getValue());
    b.addressSpace = d.getAs<IntegerAttr>("address_space").getInt();
    b.isEventTicket = d.getAs<BoolAttr>("is_event_ticket").getValue();
    b.isDynamicStateTag = d.getAs<BoolAttr>("is_dynamic_state_tag").getValue();
    b.isWorkgroupScratch = d.getAs<BoolAttr>("is_workgroup_scratch").getValue();
    if (auto g = d.getAs<FlatSymbolRefAttr>("global_symbol"))
      b.globalSymbol = g.getValue().str();
    return b;
  };

  ParsedLayoutTable table;
  for (Attribute item : arr) {
    auto d = cast<DictionaryAttr>(item);
    ParsedLayout l;
    l.resourceName = d.getAs<StringAttr>("resource").str();
    l.poolSymbol = d.getAs<StringAttr>("pool").str();
    l.soaPolicy = d.getAs<StringAttr>("soa_policy").str();
    l.addressSpace = d.getAs<IntegerAttr>("address_space").getInt();
    l.tileExtent = d.getAs<IntegerAttr>("tile_extent").getInt();
    l.usesDynamicStateTag =
        d.getAs<BoolAttr>("uses_dynamic_state_tag").getValue();
    if (auto cap = d.getAs<IntegerAttr>("capacity")) l.capacity = cap.getInt();
    std::int32_t sid = 0;
    for (Attribute st : d.getAs<ArrayAttr>("states"))
      l.stateIdByName[cast<StringAttr>(st).str()] = sid++;
    for (Attribute bk : d.getAs<ArrayAttr>("banks"))
      l.banks.push_back(parseBank(cast<DictionaryAttr>(bk)));
    for (Attribute sk : d.getAs<ArrayAttr>("aux_scratch_banks"))
      l.auxScratchBanks.push_back(parseBank(cast<DictionaryAttr>(sk)));
    table.layouts.push_back(std::move(l));
  }
  return table;
}

// Lowered SoA handle representation for one `!metreon.resource<@R::@S, ...>`.
struct SoAHandle {
  const ParsedLayout *layout = nullptr;
  std::string stateName;
  SmallVector<Value> bankMemrefs; // populated for AS-1/AS-0/AS-5; lazy get_global for AS-3
  Value slotIndex;                // `index`
  Value localAccumSlot;           // optional thread-local `memref<T>` from accumulator_init/update
};

Value emitIdentityConstant(OpBuilder &b, Location loc, Type ty, StringRef op) {
  if (auto fltTy = dyn_cast<FloatType>(ty)) {
    const auto &sem = fltTy.getFloatSemantics();
    llvm::APFloat val(sem);
    if (op == "add")
      val = llvm::APFloat::getZero(sem);
    else if (op == "mul")
      val = llvm::APFloat(sem, 1);
    else if (op == "max")
      val = llvm::APFloat::getInf(sem, /*Negative=*/true);
    else
      val = llvm::APFloat::getInf(sem, /*Negative=*/false);
    return b.create<arith::ConstantOp>(loc, fltTy, FloatAttr::get(fltTy, val));
  }
  auto intTy = cast<IntegerType>(ty);
  const unsigned w = intTy.getWidth();
  llvm::APInt val(w, 0);
  if (op == "add")
    val = llvm::APInt::getZero(w);
  else if (op == "mul")
    val = llvm::APInt(w, 1);
  else if (op == "max")
    val = llvm::APInt::getSignedMinValue(w);
  else
    val = llvm::APInt::getSignedMaxValue(w);
  return b.create<arith::ConstantOp>(loc, intTy, IntegerAttr::get(intTy, val));
}

Value emitCombine(OpBuilder &b, Location loc, StringRef op, Value lhs,
                  Value rhs) {
  if (isa<FloatType>(lhs.getType())) {
    if (op == "add") return b.create<arith::AddFOp>(loc, lhs, rhs);
    if (op == "mul") return b.create<arith::MulFOp>(loc, lhs, rhs);
    if (op == "max") return b.create<arith::MaximumFOp>(loc, lhs, rhs);
    return b.create<arith::MinimumFOp>(loc, lhs, rhs);
  }
  if (op == "add") return b.create<arith::AddIOp>(loc, lhs, rhs);
  if (op == "mul") return b.create<arith::MulIOp>(loc, lhs, rhs);
  if (op == "max") return b.create<arith::MaxSIOp>(loc, lhs, rhs);
  return b.create<arith::MinSIOp>(loc, lhs, rhs);
}

arith::AtomicRMWKind atomicKindFor(Type ty, StringRef op) {
  if (isa<FloatType>(ty)) {
    if (op == "add") return arith::AtomicRMWKind::addf;
    if (op == "mul") return arith::AtomicRMWKind::mulf;
    if (op == "max") return arith::AtomicRMWKind::maximumf;
    return arith::AtomicRMWKind::minimumf;
  }
  if (op == "add") return arith::AtomicRMWKind::addi;
  if (op == "mul") return arith::AtomicRMWKind::muli;
  if (op == "max") return arith::AtomicRMWKind::maxs;
  return arith::AtomicRMWKind::mins;
}

// Emits a structured `scf.for` 5-step warp-butterfly XOR reduction (offsets
// 16, 8, 4, 2, 1) across 32 lanes with zero unstructured CFG branches.
Value emitWarpButterflyReduction(OpBuilder &b, Location loc, Value laneVal,
                                 StringRef op) {
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
  Value cSteps = b.create<arith::ConstantIndexOp>(loc, kWarpButterflySteps);
  Value c16 = b.create<arith::ConstantIntOp>(loc, 16, 32);
  Value c1i32 = b.create<arith::ConstantIntOp>(loc, 1, 32);
  Value cWidth = b.create<arith::ConstantIntOp>(loc, kWarpWidth, 32);

  auto loop = b.create<scf::ForOp>(
      loc, c0, cSteps, c1, ValueRange{laneVal, c16},
      [&](OpBuilder &lb, Location lloc, Value /*iv*/, ValueRange iterArgs) {
        Value acc = iterArgs[0];
        Value off = iterArgs[1];
        auto shfl = lb.create<gpu::ShuffleOp>(lloc, acc, off, cWidth,
                                              gpu::ShuffleMode::XOR);
        Value combined = emitCombine(lb, lloc, op, acc, shfl.getShuffleResult());
        Value nextOff = lb.create<arith::ShRUIOp>(lloc, off, c1i32);
        lb.create<scf::YieldOp>(lloc, ValueRange{combined, nextOff});
      });
  return loop.getResult(0);
}

class Stage3BLowerer {
  ModuleOp module;
  MLIRContext *ctx;
  const ParsedLayoutTable &table;
  std::map<std::string, ResourceOp> resourceOps;
  std::map<std::string, StateOp> stateOps;
  std::map<std::string, TransitionDeclOp> transitionDecls;
  std::size_t asyncGenCounter = 0;

  void indexDecls() {
    for (ResourceOp r : module.getOps<ResourceOp>()) {
      const std::string rName = r.getSymName().str();
      resourceOps[rName] = r;
      for (Operation &child : r.getBody().front()) {
        if (auto st = dyn_cast<StateOp>(child))
          stateOps[rName + "::" + st.getSymName().str()] = st;
        else if (auto tr = dyn_cast<TransitionDeclOp>(child))
          transitionDecls[rName + "::" + tr.getSymName().str()] = tr;
      }
    }
  }

  // Ensures a Stage 3A AS-3 `memref.global` bank is visible in `fn`'s nearest
  // enclosing `SymbolTable` (e.g., nested `module @__metreon_resource_bodies`
  // or `gpu.module` in addition to top-level `module`).
  void ensureGlobalInEnclosingSymbolTable(OpBuilder &b, func::FuncOp fn,
                                          Location loc,
                                          const ParsedBank &bank) {
    if (bank.globalSymbol.empty()) return;
    Operation *symTable = SymbolTable::getNearestSymbolTable(fn);
    if (!symTable) symTable = module.getOperation();
    if (SymbolTable::lookupSymbolIn(symTable, bank.globalSymbol)) return;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&symTable->getRegion(0).front());
    b.create<memref::GlobalOp>(loc, bank.globalSymbol,
                               b.getStringAttr("private"), bank.memrefType,
                               b.getUnitAttr(), /*constant=*/false,
                               IntegerAttr{});
  }

  // Resolves a concrete MemRef Value for `bank` inside `fn`.
  Value getBankMemRef(OpBuilder &b, Location loc, func::FuncOp fn,
                      const SoAHandle &handle, std::size_t bankIdx) {
    const ParsedBank &bank = handle.layout->banks[bankIdx];
    if (bank.addressSpace == 3 && !bank.globalSymbol.empty()) {
      ensureGlobalInEnclosingSymbolTable(b, fn, loc, bank);
      return b.create<memref::GetGlobalOp>(loc, bank.memrefType,
                                           bank.globalSymbol);
    }
    if (bankIdx < handle.bankMemrefs.size() && handle.bankMemrefs[bankIdx])
      return handle.bankMemrefs[bankIdx];
    // For AS-5 `local_slot`, locate the function-entry `memref.alloca` tagged
    // with `metreon.soa_resource` and `metreon.soa_field`.
    if (bank.addressSpace == 5) {
      Value found;
      fn.walk([&](memref::AllocaOp alloca) {
        if (found) return;
        auto rAttr = alloca->getAttrOfType<StringAttr>("metreon.soa_resource");
        auto fAttr = alloca->getAttrOfType<StringAttr>("metreon.soa_field");
        if (rAttr && fAttr && rAttr.getValue() == handle.layout->resourceName &&
            fAttr.getValue() == bank.fieldName) {
          found = alloca.getResult();
        }
      });
      if (found) return found;
    }
    return {};
  }

  Value computeLinearIndex(OpBuilder &b, Location loc, Value slotIdx,
                           std::int64_t tileExtent, Value elemIdx) {
    if (tileExtent == 1 && !elemIdx) return slotIdx;
    Value cExtent = b.create<arith::ConstantIndexOp>(loc, tileExtent);
    Value base = b.create<arith::MulIOp>(loc, slotIdx, cExtent);
    return elemIdx ? b.create<arith::AddIOp>(loc, base, elemIdx).getResult()
                   : base;
  }

  bool fnAllowsWorkgroupBarrier(func::FuncOp fn) {
    auto ctxRef = fn->getAttrOfType<SymbolRefAttr>("metreon.context");
    if (!ctxRef) return false;
    ContextOp ctxOp;
    for (Operation *scope = fn; scope != nullptr; scope = scope->getParentOp()) {
      if (scope->hasTrait<OpTrait::SymbolTable>()) {
        if (auto found = dyn_cast_or_null<ContextOp>(
                SymbolTable::lookupSymbolIn(scope, ctxRef))) {
          ctxOp = found;
          break;
        }
      }
    }
    if (!ctxOp) return false;
    for (Attribute g : ctxOp.getGrants()) {
      if (auto d = dyn_cast<DictionaryAttr>(g)) {
        if (auto n = d.getAs<StringAttr>("name");
            n && n.getValue() == "gpu_barrier")
          return true;
      }
    }
    return false;
  }

  void emitSharedLeaderGuarded(OpBuilder &b, Location loc,
                               std::int64_t addressSpace,
                               function_ref<void(OpBuilder &, Location)> body) {
    if (addressSpace != 3) {
      body(b, loc);
      return;
    }
    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
    Value isT0 =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, tid, c0);
    b.create<scf::IfOp>(loc, isT0, [&](OpBuilder &tb, Location tloc) {
      body(tb, tloc);
      tb.create<scf::YieldOp>(tloc);
    });
  }

  void writeDynamicStateTagIfNeeded(OpBuilder &b, Location loc, func::FuncOp fn,
                                    const SoAHandle &handle,
                                    StringRef targetState) {
    if (!handle.layout->usesDynamicStateTag) return;
    auto tagIdx = handle.layout->findBankIndex("__state_tag");
    if (!tagIdx) return;
    auto it = handle.layout->stateIdByName.find(targetState.str());
    if (it == handle.layout->stateIdByName.end()) return;
    Value tagBank = getBankMemRef(b, loc, fn, handle, *tagIdx);
    if (!tagBank) return;
    Value tagVal = b.create<arith::ConstantIntOp>(loc, it->second, 32);
    emitSharedLeaderGuarded(
        b, loc, handle.layout->banks[*tagIdx].addressSpace,
        [&](OpBuilder &wb, Location wloc) {
          wb.create<memref::StoreOp>(wloc, tagVal, tagBank,
                                     ValueRange{handle.slotIndex});
        });
  }

  // Reconstructs a `SoAHandle` from any `!metreon.resource` SSA value (either
  // from our live handle map or by unpacking a Stage-3A
  // `builtin.unrealized_conversion_cast` bridge).
  FailureOr<SoAHandle> resolveHandle(
      Operation *diagOp, Value resVal,
      llvm::DenseMap<Value, SoAHandle> &handleMap) {
    if (auto it = handleMap.find(resVal); it != handleMap.end())
      return it->second;
    auto resTy = dyn_cast<ResourceType>(resVal.getType());
    if (!resTy) {
      return diagOp->emitOpError("expected !metreon.resource operand"),
             failure();
    }
    const std::string rName = resTy.getState().getRootReference().str();
    const std::string sName =
        resTy.getState().getLeafReference().str();
    const ParsedLayout *lay = table.findByResource(rName);
    if (!lay) {
      return diagOp->emitOpError("missing Stage 3A SoA layout for resource `")
                 << rName << "`",
             failure();
    }
    SoAHandle h;
    h.layout = lay;
    h.stateName = sName;
    if (auto castOp = resVal.getDefiningOp<UnrealizedConversionCastOp>()) {
      const auto opnds = castOp.getOperands();
      if (lay->addressSpace == 3) {
        if (opnds.size() != 1 || !opnds[0].getType().isIndex()) {
          return diagOp->emitOpError(
                     "expected single index slot handle for AS-3 shared_pool"),
                 failure();
        }
        h.slotIndex = opnds[0];
      } else {
        if (opnds.size() != lay->banks.size() + 1 ||
            !opnds.back().getType().isIndex()) {
          return diagOp->emitOpError(
                     "expected expanded (banks..., slot_idx) handle"),
                 failure();
        }
        h.bankMemrefs.clear();
        for (std::size_t i = 0; i + 1 < opnds.size(); ++i)
          h.bankMemrefs.push_back(opnds[i]);
        h.slotIndex = opnds.back();
      }
      handleMap[resVal] = h;
      return h;
    }
    return diagOp->emitOpError(
               "cannot resolve Stage 3A SoA handle for resource operand"),
           failure();
  }

  // Bridges a lowered `SoAHandle` back to an SSA value of `resTy` via an
  // `unrealized_conversion_cast` (which gets folded away when all users are
  // lowered before the end of Stage 3B).
  Value packHandleBridge(OpBuilder &b, Location loc, Type resTy,
                         const SoAHandle &h,
                         llvm::DenseMap<Value, SoAHandle> &handleMap) {
    SmallVector<Value> packed;
    if (h.layout->addressSpace != 3) {
      packed.append(h.bankMemrefs.begin(), h.bankMemrefs.end());
    }
    packed.push_back(h.slotIndex);
    auto bridge =
        b.create<UnrealizedConversionCastOp>(loc, TypeRange{resTy}, packed);
    Value v = bridge.getResult(0);
    handleMap[v] = h;
    return v;
  }

  LogicalResult emitScopedAccumulatorFinalize(
      OpBuilder &b, Location loc, Operation *diagOp, func::FuncOp fn,
      const SoAHandle &inHandle, StringRef scope, StringRef op,
      StringRef targetState, SoAHandle &outHandle) {
    const ParsedBank *numBank = inHandle.layout->findPrimaryNumericBank();
    if (!numBank) {
      return diagOp->emitOpError(
                 "accumulator finalize requires a numeric SoA field bank"),
             failure();
    }
    const std::size_t bankIdx =
        *inHandle.layout->findBankIndex(numBank->fieldName);
    Value bankMem = getBankMemRef(b, loc, fn, inHandle, bankIdx);
    if (!bankMem) {
      return diagOp->emitOpError("failed to resolve accumulator SoA bank"),
             failure();
    }

    Value laneVal;
    if (inHandle.localAccumSlot) {
      laneVal = b.create<memref::LoadOp>(loc, inHandle.localAccumSlot,
                                         ValueRange{});
    } else {
      Value lin = computeLinearIndex(b, loc, inHandle.slotIndex,
                                     numBank->tileExtent, {});
      laneVal = b.create<memref::LoadOp>(loc, bankMem, ValueRange{lin});
    }

    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    Value c32 = b.create<arith::ConstantIndexOp>(loc, kWarpWidth);
    Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
    Value laneId = b.create<arith::RemUIOp>(loc, tid, c32);
    Value warpId = b.create<arith::DivUIOp>(loc, tid, c32);
    Value linSlot = computeLinearIndex(b, loc, inHandle.slotIndex,
                                       numBank->tileExtent, {});

    if (scope == "warp") {
      Value warpSum = emitWarpButterflyReduction(b, loc, laneVal, op);
      Value isLane0 =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, laneId, c0);
      b.create<scf::IfOp>(
          loc, isLane0,
          [&](OpBuilder &tb, Location tloc) {
            tb.create<memref::StoreOp>(tloc, warpSum, bankMem,
                                       ValueRange{linSlot});
            tb.create<scf::YieldOp>(tloc);
          });
    } else if (scope == "block" || scope == "device" || scope == "cluster") {
      const ParsedBank *scratchBank =
          inHandle.layout->findScratchBankFor(numBank->fieldName);
      if (!scratchBank || scratchBank->globalSymbol.empty()) {
        return diagOp->emitOpError(
                   "block/device accumulator finalize requires Stage 3A "
                   "workgroup scratch bank"),
               failure();
      }
      ensureGlobalInEnclosingSymbolTable(b, fn, loc, *scratchBank);
      Value scratchMem = b.create<memref::GetGlobalOp>(
          loc, scratchBank->memrefType, scratchBank->globalSymbol);

      // Stage 1: per-warp butterfly reduction -> disjoint scratch[warpId]
      Value warpSum = emitWarpButterflyReduction(b, loc, laneVal, op);
      Value isLane0 =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, laneId, c0);
      b.create<scf::IfOp>(
          loc, isLane0,
          [&](OpBuilder &tb, Location tloc) {
            tb.create<memref::StoreOp>(tloc, warpSum, scratchMem,
                                       ValueRange{warpId});
            tb.create<scf::YieldOp>(tloc);
          });

      // Uniform workgroup barrier (WorkgroupUniform PC)
      b.create<gpu::BarrierOp>(loc);

      // Stage 2: warp 0 reduces partial warp sums across active warps
      Value isWarp0 =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, warpId, c0);
      b.create<scf::IfOp>(
          loc, isWarp0,
          [&](OpBuilder &wb, Location wloc) {
            Value bdim = wb.create<gpu::BlockDimOp>(wloc, gpu::Dimension::x);
            Value c31 = wb.create<arith::ConstantIndexOp>(wloc, kWarpWidth - 1);
            Value bdimPlus = wb.create<arith::AddIOp>(wloc, bdim, c31);
            Value numWarps = wb.create<arith::DivUIOp>(wloc, bdimPlus, c32);
            Value inRange = wb.create<arith::CmpIOp>(
                wloc, arith::CmpIPredicate::ult, laneId, numWarps);
            Value ident =
                emitIdentityConstant(wb, wloc, numBank->elementType, op);
            auto loadIf = wb.create<scf::IfOp>(
                wloc, inRange,
                [&](OpBuilder &ib, Location iloc) {
                  Value v = ib.create<memref::LoadOp>(iloc, scratchMem,
                                                      ValueRange{laneId});
                  ib.create<scf::YieldOp>(iloc, v);
                },
                [&](OpBuilder &eb, Location eloc) {
                  eb.create<scf::YieldOp>(eloc, ident);
                });
            Value blockSum =
                emitWarpButterflyReduction(wb, wloc, loadIf.getResult(0), op);
            wb.create<scf::IfOp>(
                wloc, isLane0,
                [&](OpBuilder &lb, Location lloc) {
                  if (scope == "block") {
                    lb.create<memref::StoreOp>(lloc, blockSum, bankMem,
                                               ValueRange{linSlot});
                  } else {
                    lb.create<memref::AtomicRMWOp>(
                        lloc, atomicKindFor(numBank->elementType, op), blockSum,
                        bankMem, ValueRange{linSlot});
                  }
                  lb.create<scf::YieldOp>(lloc);
                });
            wb.create<scf::YieldOp>(wloc);
          });

      // Final uniform workgroup barrier so all lanes see committed result
      b.create<gpu::BarrierOp>(loc);
    } else {
      return diagOp->emitOpError("unsupported accumulator scope `")
                 << scope << "`",
             failure();
    }

    outHandle = inHandle;
    outHandle.stateName = targetState.str();
    outHandle.localAccumSlot = Value{};
    writeDynamicStateTagIfNeeded(b, loc, fn, outHandle, targetState);
    return success();
  }

  LogicalResult lowerFunctionBody(func::FuncOp fn) {
    if (fn.isExternal() || fn.getBody().empty()) return success();
    llvm::DenseMap<Value, SoAHandle> handleMap;
    OpBuilder b(ctx);

    // Repeat until fixed point so inline-cloned transition bodies are lowered
    // cleanly in the exact same structured pass!
    bool progress = true;
    while (progress) {
      progress = false;
      SmallVector<Operation *> opsToLower;
      fn.walk([&](Operation *op) {
        if (isa<StateConstructOp, StateExtractOp, StateUpdateOp, ResourceDropOp,
                AccumulatorInitOp, AccumulatorUpdateOp, AccumulatorFinalizeOp,
                TransitionOp>(op)) {
          opsToLower.push_back(op);
        }
      });

      for (Operation *op : opsToLower) {
        if (auto sc = dyn_cast<StateConstructOp>(op)) {
          b.setInsertionPoint(sc);
          const Location loc = sc.getLoc();
          auto resTy = cast<ResourceType>(sc.getResult().getType());
          const std::string rName = resTy.getState().getRootReference().str();
          const std::string sName = resTy.getState().getLeafReference().str();

          const ParsedLayout *lay = nullptr;
          if (auto pRef = sc.getPoolAttr()) {
            const std::string pKey =
                pRef.getNestedReferences().empty()
                    ? pRef.getRootReference().str()
                    : (pRef.getRootReference().str() + "::" +
                       pRef.getLeafReference().str());
            lay = table.findByPool(pKey);
          }
          if (!lay) lay = table.findByResource(rName);
          if (!lay) {
            return sc.emitOpError("missing Stage 3A SoA layout for resource `")
                       << rName << "`",
                   failure();
          }

          SoAHandle h;
          h.layout = lay;
          h.stateName = sName;
          h.slotIndex = sc.getSlotIndex()
                            ? sc.getSlotIndex()
                            : b.create<arith::ConstantIndexOp>(loc, 0).getResult();
          if (lay->addressSpace == 5) {
            for (std::size_t bi = 0; bi < lay->banks.size(); ++bi) {
              Value bm = getBankMemRef(b, loc, fn, h, bi);
              if (!bm) {
                return sc.emitOpError("missing local AS-5 SoA bank alloca"),
                       failure();
              }
              h.bankMemrefs.push_back(bm);
            }
          } else if (lay->addressSpace != 3) {
            // Allocate host/global banks if constructing locally without an
            // incoming expanded parameter bank.
            for (const auto &bk : lay->banks) {
              if (bk.memrefType.hasStaticShape()) {
                h.bankMemrefs.push_back(
                    b.create<memref::AllocOp>(loc, bk.memrefType));
              } else {
                Value cap = b.create<arith::ConstantIndexOp>(
                    loc, lay->capacity.value_or(1) * bk.tileExtent);
                h.bankMemrefs.push_back(
                    b.create<memref::AllocOp>(loc, bk.memrefType, ValueRange{cap}));
              }
            }
          }

          StateOp stateOp = stateOps.at(rName + "::" + sName);
          const auto fieldVals = sc.getFieldValues();
          SmallVector<std::pair<const ParsedBank *, Value>> initBanks;
          for (auto [idx, fAttr] : llvm::enumerate(stateOp.getFields())) {
            auto fDict = cast<DictionaryAttr>(fAttr);
            const StringRef fName = fDict.getAs<StringAttr>("name").getValue();
            auto bankIdxOpt = lay->findBankIndex(fName);
            if (!bankIdxOpt) {
              return sc.emitOpError("missing SoA bank for field `")
                         << fName << "`",
                     failure();
            }
            const ParsedBank &bank = lay->banks[*bankIdxOpt];
            Value bankMem = getBankMemRef(b, loc, fn, h, *bankIdxOpt);
            initBanks.push_back({&bank, bankMem});
          }

          emitSharedLeaderGuarded(
              b, loc, lay->addressSpace, [&](OpBuilder &wb, Location wloc) {
                for (auto [idx, entry] : llvm::enumerate(initBanks)) {
                  const ParsedBank &bank = *entry.first;
                  Value bankMem = entry.second;
                  Value initVal = fieldVals[idx];
                  if (bank.tileExtent == 1) {
                    wb.create<memref::StoreOp>(wloc, initVal, bankMem,
                                               ValueRange{h.slotIndex});
                  } else {
                    // Counted `scf.for` tile initialization (`[slot * L + e]`).
                    Value c0 = wb.create<arith::ConstantIndexOp>(wloc, 0);
                    Value c1 = wb.create<arith::ConstantIndexOp>(wloc, 1);
                    Value cL =
                        wb.create<arith::ConstantIndexOp>(wloc, bank.tileExtent);
                    Value base = wb.create<arith::MulIOp>(wloc, h.slotIndex, cL);
                    wb.create<scf::ForOp>(
                        wloc, c0, cL, c1, ValueRange{},
                        [&](OpBuilder &lb, Location lloc, Value iv, ValueRange) {
                          Value dstIdx = lb.create<arith::AddIOp>(lloc, base, iv);
                          Value elem = initVal;
                          if (isa<MemRefType>(initVal.getType())) {
                            elem = lb.create<memref::LoadOp>(lloc, initVal,
                                                             ValueRange{iv});
                          }
                          lb.create<memref::StoreOp>(lloc, elem, bankMem,
                                                     ValueRange{dstIdx});
                          lb.create<scf::YieldOp>(lloc);
                        });
                  }
                }
              });

          writeDynamicStateTagIfNeeded(b, loc, fn, h, sName);
          if (lay->addressSpace == 3 && fnAllowsWorkgroupBarrier(fn)) {
            b.create<gpu::BarrierOp>(loc);
          }
          Value bridged = packHandleBridge(b, loc, resTy, h, handleMap);
          sc.replaceAllUsesWith(bridged);
          sc.erase();
          progress = true;
          break;
        }

        if (auto se = dyn_cast<StateExtractOp>(op)) {
          b.setInsertionPoint(se);
          const Location loc = se.getLoc();
          auto hOrErr = resolveHandle(se, se.getHandle(), handleMap);
          if (failed(hOrErr)) return failure();
          const SoAHandle &h = *hOrErr;
          auto bankIdxOpt = h.layout->findBankIndex(se.getFieldName());
          if (!bankIdxOpt) {
            return se.emitOpError("missing SoA bank for extracted field `")
                       << se.getFieldName() << "`",
                   failure();
          }
          const ParsedBank &bank = h.layout->banks[*bankIdxOpt];
          Value bankMem = getBankMemRef(b, loc, fn, h, *bankIdxOpt);
          Value resultVal;
          if (isa<MemRefType>(se.getValue().getType()) && !se.getElementIndex()) {
            Value base = computeLinearIndex(b, loc, h.slotIndex,
                                            bank.tileExtent, {});
            SmallVector<OpFoldResult> offsets{base};
            SmallVector<OpFoldResult> sizes{b.getIndexAttr(bank.tileExtent)};
            SmallVector<OpFoldResult> strides{b.getIndexAttr(1)};
            resultVal = b.create<memref::SubViewOp>(loc, bankMem, offsets, sizes,
                                                    strides);
          } else {
            Value lin = computeLinearIndex(b, loc, h.slotIndex, bank.tileExtent,
                                           se.getElementIndex());
            resultVal = b.create<memref::LoadOp>(loc, bankMem, ValueRange{lin});
          }
          se.replaceAllUsesWith(resultVal);
          se.erase();
          progress = true;
          break;
        }

        if (auto su = dyn_cast<StateUpdateOp>(op)) {
          b.setInsertionPoint(su);
          const Location loc = su.getLoc();
          auto hOrErr = resolveHandle(su, su.getHandle(), handleMap);
          if (failed(hOrErr)) return failure();
          SoAHandle h = *hOrErr;
          auto bankIdxOpt = h.layout->findBankIndex(su.getFieldName());
          if (!bankIdxOpt) {
            return su.emitOpError("missing SoA bank for updated field `")
                       << su.getFieldName() << "`",
                   failure();
          }
          const ParsedBank &bank = h.layout->banks[*bankIdxOpt];
          Value bankMem = getBankMemRef(b, loc, fn, h, *bankIdxOpt);
          Value lin = computeLinearIndex(b, loc, h.slotIndex, bank.tileExtent,
                                         su.getElementIndex());
          emitSharedLeaderGuarded(
              b, loc, su.getElementIndex() ? 0 : bank.addressSpace,
              [&](OpBuilder &wb, Location wloc) {
                wb.create<memref::StoreOp>(wloc, su.getValue(), bankMem,
                                           ValueRange{lin});
              });
          Value bridged =
              packHandleBridge(b, loc, su.getUpdated().getType(), h, handleMap);
          su.replaceAllUsesWith(bridged);
          su.erase();
          progress = true;
          break;
        }

        if (auto rd = dyn_cast<ResourceDropOp>(op)) {
          // Verified droppable/terminal in Stage 2; zero-cost erasure.
          rd.erase();
          progress = true;
          break;
        }

        if (auto ai = dyn_cast<AccumulatorInitOp>(op)) {
          b.setInsertionPoint(ai);
          const Location loc = ai.getLoc();
          auto hOrErr = resolveHandle(ai, ai.getHandle(), handleMap);
          if (failed(hOrErr)) return failure();
          SoAHandle h = *hOrErr;
          const ParsedBank *numBank = h.layout->findPrimaryNumericBank();
          if (!numBank) {
            return ai.emitOpError(
                       "accumulator_init requires a numeric SoA field bank"),
                   failure();
          }
          // Thread-local scalar slot for contention-free per-lane updates.
          auto localTy = MemRefType::get({}, numBank->elementType);
          Value localSlot = b.create<memref::AllocaOp>(loc, localTy);
          Value ident = emitIdentityConstant(b, loc, numBank->elementType,
                                             ai.getOp());
          b.create<memref::StoreOp>(loc, ident, localSlot, ValueRange{});
          h.localAccumSlot = localSlot;
          Value bridged =
              packHandleBridge(b, loc, ai.getUpdated().getType(), h, handleMap);
          ai.replaceAllUsesWith(bridged);
          ai.erase();
          progress = true;
          break;
        }

        if (auto au = dyn_cast<AccumulatorUpdateOp>(op)) {
          b.setInsertionPoint(au);
          const Location loc = au.getLoc();
          auto hOrErr = resolveHandle(au, au.getHandle(), handleMap);
          if (failed(hOrErr)) return failure();
          SoAHandle h = *hOrErr;
          // Resolve reduction operator from the state's accumulator_scope.
          StringRef redOp = "add";
          if (auto stIt = stateOps.find(h.layout->resourceName + "::" +
                                        h.stateName);
              stIt != stateOps.end()) {
            if (auto sc = stIt->second.getAccumulatorScopeAttr()) {
              if (auto opAttr = sc.getAs<StringAttr>("op"))
                redOp = opAttr.getValue();
            }
          }
          if (!h.localAccumSlot) {
            auto localTy = MemRefType::get({}, au.getDelta().getType());
            h.localAccumSlot = b.create<memref::AllocaOp>(loc, localTy);
            Value ident =
                emitIdentityConstant(b, loc, au.getDelta().getType(), redOp);
            b.create<memref::StoreOp>(loc, ident, h.localAccumSlot,
                                      ValueRange{});
          }
          Value cur =
              b.create<memref::LoadOp>(loc, h.localAccumSlot, ValueRange{});
          Value next = emitCombine(b, loc, redOp, cur, au.getDelta());
          b.create<memref::StoreOp>(loc, next, h.localAccumSlot, ValueRange{});
          Value bridged =
              packHandleBridge(b, loc, au.getUpdated().getType(), h, handleMap);
          au.replaceAllUsesWith(bridged);
          au.erase();
          progress = true;
          break;
        }

        if (auto af = dyn_cast<AccumulatorFinalizeOp>(op)) {
          b.setInsertionPoint(af);
          const Location loc = af.getLoc();
          auto hOrErr = resolveHandle(af, af.getHandle(), handleMap);
          if (failed(hOrErr)) return failure();
          auto dstTy = cast<ResourceType>(af.getFinalized().getType());
          const StringRef dstState = dstTy.getState().getLeafReference();
          SoAHandle outH;
          if (failed(emitScopedAccumulatorFinalize(
                  b, loc, af, fn, *hOrErr, af.getScope(), af.getOp(), dstState,
                  outH))) {
            return failure();
          }
          Value bridged =
              packHandleBridge(b, loc, dstTy, outH, handleMap);
          af.replaceAllUsesWith(bridged);
          af.erase();
          progress = true;
          break;
        }

        if (auto tr = dyn_cast<TransitionOp>(op)) {
          b.setInsertionPoint(tr);
          const Location loc = tr.getLoc();
          const std::string calleeKey =
              tr.getCallee().getRootReference().str() + "::" +
              tr.getCallee().getLeafReference().str();
          auto declIt = transitionDecls.find(calleeKey);
          if (declIt == transitionDecls.end()) {
            return tr.emitOpError("unresolved transition_decl `")
                       << calleeKey << "`",
                   failure();
          }
          TransitionDeclOp decl = declIt->second;
          auto dstTy = cast<ResourceType>(tr.getSuccessor().getType());
          const StringRef dstState = dstTy.getState().getLeafReference();

          // Case 1: Inline `$body` region -> clone & splice at call site.
          if (!decl.getBody().empty()) {
            if (!decl.getBody().hasOneBlock()) {
              return decl.emitOpError(
                         "Stage 3B inline transition body must have a single "
                         "structured entry block"),
                     failure();
            }
            Block &bodyBlk = decl.getBody().front();
            IRMapping mapping;
            for (auto [arg, val] :
                 llvm::zip(bodyBlk.getArguments(), tr.getArguments())) {
              mapping.map(arg, val);
              if (auto it = handleMap.find(val); it != handleMap.end())
                handleMap[arg] = it->second;
            }
            Value returnedVal;
            for (Operation &inner : bodyBlk) {
              if (auto retOp = dyn_cast<TransitionReturnOp>(inner)) {
                returnedVal = mapping.lookup(retOp.getSuccessor());
                break;
              }
              b.clone(inner, mapping);
            }
            if (!returnedVal) {
              return decl.emitOpError(
                         "inline transition body missing metreon.transition_return"),
                     failure();
            }
            tr.replaceAllUsesWith(returnedVal);
            tr.erase();
            progress = true;
            break;
          }

          // Case 2: Versioned `$implementation` binding.
          auto implAttr = decl.getImplementationAttr();
          if (!implAttr) {
            return tr.emitOpError(
                       "cannot lower signature-only transition_decl `")
                       << calleeKey
                       << "` without inline body or implementation binding",
                   failure();
          }
          const StringRef implKind =
              implAttr.getAs<StringAttr>("kind").getValue();
          Value selfVal = tr.getArguments()[decl.getSelfIndex()];
          auto hOrErr = resolveHandle(tr, selfVal, handleMap);
          if (failed(hOrErr)) return failure();
          SoAHandle h = *hOrErr;

          if (implKind == "async_copy_issue") {
            const ParsedBank *ticketBank = h.layout->findTicketBank();
            if (ticketBank) {
              const std::size_t tIdx =
                  *h.layout->findBankIndex(ticketBank->fieldName);
              Value tMem = getBankMemRef(b, loc, fn, h, tIdx);
              emitSharedLeaderGuarded(
                  b, loc, ticketBank->addressSpace,
                  [&](OpBuilder &wb, Location wloc) {
                    Value oldGen = wb.create<memref::LoadOp>(
                        wloc, tMem, ValueRange{h.slotIndex});
                    Value c1i32 = wb.create<arith::ConstantIntOp>(wloc, 1, 32);
                    Value nextGen =
                        wb.create<arith::AddIOp>(wloc, oldGen, c1i32);
                    wb.create<memref::StoreOp>(wloc, nextGen, tMem,
                                               ValueRange{h.slotIndex});
                  });
            }
            // If a source `memref` argument and context are present, emit
            // `metreon.async_copy` targeting the slot's storage subview.
            Value srcMem;
            for (std::size_t ai = 0; ai < tr.getArguments().size(); ++ai) {
              if (ai == decl.getSelfIndex()) continue;
              if (isa<MemRefType>(tr.getArguments()[ai].getType())) {
                srcMem = tr.getArguments()[ai];
                break;
              }
            }
            if (srcMem && tr.getContextAttr()) {
              if (const ParsedBank *stBank = h.layout->findPrimaryNumericBank()) {
                const std::size_t sIdx =
                    *h.layout->findBankIndex(stBank->fieldName);
                Value dstMem = getBankMemRef(b, loc, fn, h, sIdx);
                Value base = computeLinearIndex(b, loc, h.slotIndex,
                                                stBank->tileExtent, {});
                SmallVector<OpFoldResult> offs{base};
                SmallVector<OpFoldResult> szs{b.getIndexAttr(stBank->tileExtent)};
                SmallVector<OpFoldResult> strs{b.getIndexAttr(1)};
                Value sub =
                    b.create<memref::SubViewOp>(loc, dstMem, offs, szs, strs);
                const std::string slotTag = h.layout->resourceName + "_slot";
                const std::string genTag =
                    "g" + std::to_string(asyncGenCounter++);
                b.create<AsyncCopyOp>(loc, b.getStringAttr(slotTag),
                                      b.getStringAttr(genTag),
                                      tr.getContextAttr(), srcMem, sub);
              }
            }
            h.stateName = dstState.str();
            writeDynamicStateTagIfNeeded(b, loc, fn, h, dstState);
            Value bridged = packHandleBridge(b, loc, dstTy, h, handleMap);
            tr.replaceAllUsesWith(bridged);
            tr.erase();
            progress = true;
            break;
          }

          if (implKind == "async_copy_wait") {
            if (tr.getContextAttr()) {
              const std::string slotTag = h.layout->resourceName + "_slot";
              const std::string genTag =
                  "g" + std::to_string(asyncGenCounter > 0 ? asyncGenCounter - 1
                                                           : 0);
              b.create<AsyncWaitOp>(loc, b.getStringAttr(slotTag),
                                    b.getStringAttr(genTag),
                                    tr.getContextAttr());
            }
            h.stateName = dstState.str();
            writeDynamicStateTagIfNeeded(b, loc, fn, h, dstState);
            Value bridged = packHandleBridge(b, loc, dstTy, h, handleMap);
            tr.replaceAllUsesWith(bridged);
            tr.erase();
            progress = true;
            break;
          }

          if (implKind == "repack") {
            h.stateName = dstState.str();
            writeDynamicStateTagIfNeeded(b, loc, fn, h, dstState);
            Value bridged = packHandleBridge(b, loc, dstTy, h, handleMap);
            tr.replaceAllUsesWith(bridged);
            tr.erase();
            progress = true;
            break;
          }

          if (implKind == "accumulator_commit") {
            StringRef scope = "warp";
            StringRef redOp = "add";
            const std::string srcKey =
                h.layout->resourceName + "::" + decl.getSourceState().str();
            if (auto stIt = stateOps.find(srcKey); stIt != stateOps.end()) {
              if (auto sc = stIt->second.getAccumulatorScopeAttr()) {
                if (auto n = sc.getAs<StringAttr>("name")) scope = n.getValue();
                if (auto o = sc.getAs<StringAttr>("op")) redOp = o.getValue();
              }
            }
            SoAHandle outH;
            if (failed(emitScopedAccumulatorFinalize(
                    b, loc, tr, fn, h, scope, redOp, dstState, outH))) {
              return failure();
            }
            Value bridged = packHandleBridge(b, loc, dstTy, outH, handleMap);
            tr.replaceAllUsesWith(bridged);
            tr.erase();
            progress = true;
            break;
          }

          return tr.emitOpError("unsupported transition implementation kind `")
                     << implKind << "`",
                 failure();
        }
      }
    }

    // Eliminate all now-redundant `builtin.unrealized_conversion_cast` bridges.
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<UnrealizedConversionCastOp> casts;
      fn.walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
      for (UnrealizedConversionCastOp c : casts) {
        if (c.use_empty()) {
          c.erase();
          changed = true;
          continue;
        }
        if (c.getNumOperands() == 1) {
          if (auto prod =
                  c.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>()) {
            if (prod.getOperandTypes() == c.getResultTypes()) {
              c.replaceAllUsesWith(prod.getOperands());
              c.erase();
              changed = true;
            }
          }
        }
      }
    }

    // Verify ZERO residual `unrealized_conversion_cast` or `!metreon.resource`
    // values remain inside `fn`.
    bool clean = true;
    fn.walk([&](Operation *op) {
      if (isa<UnrealizedConversionCastOp>(op)) {
        op->emitOpError(
            "Stage 3B left an unresolved unrealized_conversion_cast");
        clean = false;
      }
      for (Type t : op->getResultTypes()) {
        if (isa<ResourceType>(t)) {
          op->emitOpError("Stage 3B left a residual !metreon.resource type");
          clean = false;
        }
      }
    });
    return success(clean);
  }

public:
  Stage3BLowerer(ModuleOp module, const ParsedLayoutTable &table)
      : module(module), ctx(module.getContext()), table(table) {}

  LogicalResult run() {
    indexDecls();

    SmallVector<func::FuncOp> funcs;
    module.walk([&](func::FuncOp fn) { funcs.push_back(fn); });
    for (func::FuncOp fn : funcs) {
      if (failed(lowerFunctionBody(fn))) return failure();
    }

    // Erase now-lowered `metreon.resource_pool` and `metreon.resource`
    // declarations once no symbolic or type references remain in live bodies!
    // Also clean any `metreon.kernel`/`procedure`/`stage` contract attributes
    // that still reference erased resource types if they have a live `body_ref`.
    SmallVector<ResourcePoolOp> pools;
    module.walk([&](ResourcePoolOp p) { pools.push_back(p); });
    for (ResourcePoolOp p : pools) p.erase();

    // Only erase `metreon.resource` declarations if no remaining op in the
    // module (e.g., deferred callable contracts without live bodies) references
    // them via `!metreon.resource` type attributes.
    SmallVector<ResourceOp> resources;
    for (ResourceOp r : module.getOps<ResourceOp>()) resources.push_back(r);
    for (ResourceOp r : resources) {
      const StringRef rName = r.getSymName();
      bool stillReferenced = false;
      module.walk([&](Operation *op) {
        if (stillReferenced || op == r || r->isAncestor(op)) return;
        std::function<void(Attribute)> checkAttr;
        std::function<void(Type)> checkType = [&](Type t) {
          if (auto rt = dyn_cast<ResourceType>(t);
              rt && rt.getState().getRootReference() == rName)
            stillReferenced = true;
          else if (auto ft = dyn_cast<FunctionType>(t)) {
            for (Type x : ft.getInputs()) checkType(x);
            for (Type x : ft.getResults()) checkType(x);
          } else if (auto ot = dyn_cast<OwnedType>(t))
            checkType(ot.getValueType());
        };
        checkAttr = [&](Attribute a) {
          if (auto ref = dyn_cast<SymbolRefAttr>(a);
              ref && ref.getRootReference() == rName)
            stillReferenced = true;
          else if (auto ta = dyn_cast<TypeAttr>(a))
            checkType(ta.getValue());
          else if (auto arr = dyn_cast<ArrayAttr>(a))
            for (Attribute e : arr) checkAttr(e);
          else if (auto dict = dyn_cast<DictionaryAttr>(a))
            for (NamedAttribute na : dict) checkAttr(na.getValue());
        };
        for (NamedAttribute na : op->getAttrs()) {
          if (na.getName() == "metreon.soa_layouts") continue;
          checkAttr(na.getValue());
        }
      });
      if (!stillReferenced) {
        r.erase();
      } else {
        // Any retained `metreon.resource` declaration exists solely to satisfy
        // static contract metadata references; strip now-inlined transition
        // bodies so zero executable state/transition/accumulator ops remain.
        for (Operation &child : r.getBody().front()) {
          if (auto decl = dyn_cast<TransitionDeclOp>(child)) {
            if (!decl.getBody().empty()) decl.getBody().getBlocks().clear();
          }
        }
      }
    }

    OpBuilder b(ctx);
    module->setAttr("metreon.resource_lowering", b.getStringAttr("scf_memref"));
    return verify(module);
  }
};

struct MetreonTransitionAndAccumulatorToSCFPass
    : public PassWrapper<MetreonTransitionAndAccumulatorToSCFPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      MetreonTransitionAndAccumulatorToSCFPass)

  StringRef getArgument() const final {
    return "metreon-resource-transitions-to-scf";
  }
  StringRef getDescription() const final {
    return "Lower Metreon state ops, transitions, and accumulators over Stage "
           "3A MemRef SoA banks into structured scf/arith/memref/gpu ops "
           "(Stage 3B)";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<MetreonDialect, scf::SCFDialect, arith::ArithDialect,
                    memref::MemRefDialect, gpu::GPUDialect,
                    func::FuncDialect>();
  }

  void runOnOperation() final {
    if (failed(lowerMetreonTransitionsAndAccumulatorsToSCF(getOperation())))
      signalPassFailure();
  }
};

} // namespace

LogicalResult lowerMetreonTransitionsAndAccumulatorsToSCF(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  ctx->getOrLoadDialect<MetreonDialect>();
  ctx->getOrLoadDialect<scf::SCFDialect>();
  ctx->getOrLoadDialect<arith::ArithDialect>();
  ctx->getOrLoadDialect<memref::MemRefDialect>();
  ctx->getOrLoadDialect<gpu::GPUDialect>();
  ctx->getOrLoadDialect<func::FuncDialect>();

  if (failed(verify(module))) return failure();
  auto tableOrErr = parseSoALayoutsAttr(module);
  if (failed(tableOrErr)) return failure();
  return Stage3BLowerer(module, *tableOrErr).run();
}

std::unique_ptr<Pass> createMetreonTransitionAndAccumulatorToSCFPass() {
  return std::make_unique<MetreonTransitionAndAccumulatorToSCFPass>();
}

} // namespace metreon
