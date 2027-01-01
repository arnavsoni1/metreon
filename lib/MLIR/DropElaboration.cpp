#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

enum class OwnState : uint8_t {
  Unborn = 0,
  Live = 1,
  Moved = 2,
  Freed = 3,
  MaybeLive = 4,
};

OwnState joinOwnState(OwnState a, OwnState b) {
  if (a == b) return a;
  if (a == OwnState::Unborn) return b;
  if (b == OwnState::Unborn) return a;
  if (a == OwnState::MaybeLive || b == OwnState::MaybeLive)
    return OwnState::MaybeLive;
  // Mixing Live with Moved/Freed produces MaybeLive.
  if (a == OwnState::Live || b == OwnState::Live) return OwnState::MaybeLive;
  // Mixing Moved with Freed: neither is live (safe, already consumed/dropped).
  return OwnState::Freed;
}

struct AllocDescriptor {
  int64_t allocId = -1;
  std::string space; // "gpu", "host", "tpu::vmem", "tpu::smem", or "tpu::hbm"
  std::string lifetime;
  int64_t scopeId = 0; // 0 = function-level scope
  Value handle;        // SSA memref value representing the owned allocation
  Operation *defOp = nullptr; // nullptr for owned function parameter
  Location loc;
  SymbolRefAttr context;
};

bool loanMatchesRelease(StringRef loanKey, StringRef releaseKey) {
  if (releaseKey.empty()) return true;
  if (loanKey == releaseKey) return true;
  if (loanKey.size() > releaseKey.size() + 2 &&
      loanKey.starts_with(releaseKey) &&
      loanKey.substr(releaseKey.size(), 2) == "::") {
    return true;
  }
  return false;
}

void eraseMatchingLoans(std::set<std::string> &loans, StringRef releaseKey) {
  if (releaseKey.empty()) {
    loans.clear();
    return;
  }
  for (auto it = loans.begin(); it != loans.end();) {
    if (loanMatchesRelease(*it, releaseKey)) it = loans.erase(it);
    else ++it;
  }
}

bool hasMatchingLoan(const std::set<std::string> &loans, StringRef scopeLife) {
  for (const auto &k : loans) {
    if (loanMatchesRelease(k, scopeLife)) return true;
  }
  return false;
}

SmallVector<int64_t> getIntArrayAttr(Operation *op, StringRef attrName) {
  SmallVector<int64_t> result;
  if (auto arr = op->getAttrOfType<ArrayAttr>(attrName)) {
    for (Attribute item : arr) {
      if (auto ia = dyn_cast<IntegerAttr>(item)) result.push_back(ia.getInt());
    }
  }
  return result;
}

SmallVector<int64_t> getBlockScopes(Block *block) {
  if (!block || block->empty()) return {};
  return getIntArrayAttr(block->getTerminator(), "metreon.block_scopes");
}

void setBlockScopes(Block *block, ArrayRef<int64_t> scopes, OpBuilder &b) {
  if (!block || block->empty()) return;
  SmallVector<Attribute> attrs;
  for (int64_t id : scopes) attrs.push_back(b.getI64IntegerAttr(id));
  block->getTerminator()->setAttr("metreon.block_scopes",
                                  b.getArrayAttr(attrs));
}

bool containsScope(ArrayRef<int64_t> scopes, int64_t id) {
  return std::find(scopes.begin(), scopes.end(), id) != scopes.end();
}

// Collect all owned allocations (both `metreon.alloc_id` intrinsics and
// `metreon.owned_param_allocs` function arguments) in deterministic order.
bool collectAllocations(func::FuncOp fn,
                        std::vector<AllocDescriptor> &allocs,
                        std::map<int64_t, std::size_t> &allocIndex,
                        llvm::DenseMap<Value, int64_t> &valueToAlloc) {
  auto fnCtx = fn->getAttrOfType<SymbolRefAttr>("metreon.context");
  if (auto paramArr = fn->getAttrOfType<ArrayAttr>("metreon.owned_param_allocs")) {
    Block &entry = fn.getBody().front();
    for (Attribute attr : paramArr) {
      auto dict = dyn_cast<DictionaryAttr>(attr);
      if (!dict) {
        fn.emitOpError("malformed metreon.owned_param_allocs entry");
        return false;
      }
      auto idAttr = dict.getAs<IntegerAttr>("alloc_id");
      auto argIdxAttr = dict.getAs<IntegerAttr>("arg_index");
      auto spaceAttr = dict.getAs<StringAttr>("space");
      auto lifeAttr = dict.getAs<StringAttr>("lifetime");
      if (!idAttr || !argIdxAttr || !spaceAttr ||
          argIdxAttr.getInt() < 0 ||
          static_cast<unsigned>(argIdxAttr.getInt()) >= entry.getNumArguments()) {
        fn.emitOpError("invalid owned parameter allocation descriptor");
        return false;
      }
      const int64_t id = idAttr.getInt();
      if (allocIndex.contains(id)) {
        fn.emitOpError("duplicate owned alloc_id");
        return false;
      }
      Value argVal = entry.getArgument(static_cast<unsigned>(argIdxAttr.getInt()));
      allocIndex.emplace(id, allocs.size());
      valueToAlloc[argVal] = id;
      allocs.push_back(AllocDescriptor{
          id,
          spaceAttr.getValue().str(),
          lifeAttr ? lifeAttr.getValue().str() : "",
          /*scopeId=*/0,
          argVal,
          nullptr,
          fn.getLoc(),
          fnCtx});
    }
  }

  bool ok = true;
  fn.walk([&](Operation *op) {
    auto idAttr = op->getAttrOfType<IntegerAttr>("metreon.alloc_id");
    if (!idAttr) return;
    const int64_t id = idAttr.getInt();
    if (allocIndex.contains(id)) {
      op->emitOpError("duplicate metreon.alloc_id");
      ok = false;
      return;
    }
    auto spaceAttr = op->getAttrOfType<StringAttr>("metreon.alloc_space");
    auto lifeAttr = op->getAttrOfType<StringAttr>("metreon.lifetime");
    auto scopeAttr = op->getAttrOfType<IntegerAttr>("metreon.scope_id");
    if (!spaceAttr || op->getNumResults() != 1) {
      op->emitOpError("owned allocation op missing space or result");
      ok = false;
      return;
    }
    SymbolRefAttr opCtx = fnCtx;
    if (auto hi = dyn_cast<HostIntrinsicOp>(op)) {
      opCtx = hi.getContextAttr();
    } else if (auto ti = dyn_cast<TpuIntrinsicOp>(op)) {
      opCtx = ti.getContextAttr();
    } else if (auto c = op->getAttrOfType<SymbolRefAttr>("metreon.context")) {
      opCtx = c;
    }
    allocIndex.emplace(id, allocs.size());
    valueToAlloc[op->getResult(0)] = id;
    allocs.push_back(AllocDescriptor{
        id,
        spaceAttr.getValue().str(),
        lifeAttr ? lifeAttr.getValue().str() : "",
        scopeAttr ? scopeAttr.getInt() : 0,
        op->getResult(0),
        op,
        op->getLoc(),
        opCtx});
  });
  // Map every static slab slice result back to its parent slab's `alloc_id`
  // so early reclamation and ownership verification treat slice uses as live
  // uses of the parent slab.
  fn.walk([&](Operation *op) {
    if (auto parentAttr =
            op->getAttrOfType<IntegerAttr>("metreon.slab_parent_alloc_id")) {
      if (op->getNumResults() == 1 && allocIndex.contains(parentAttr.getInt())) {
        valueToAlloc[op->getResult(0)] = parentAttr.getInt();
      }
    }
  });
  return ok;
}

using StateVec = SmallVector<OwnState>;

void stepOperationOwnState(Operation &op, StateVec &state,
                           const std::map<int64_t, std::size_t> &allocIndex) {
  if (auto idAttr = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
    if (auto it = allocIndex.find(idAttr.getInt()); it != allocIndex.end()) {
      state[it->second] = OwnState::Live;
    }
  }
  for (int64_t movedId : getIntArrayAttr(&op, "metreon.moved_alloc_ids")) {
    if (auto it = allocIndex.find(movedId); it != allocIndex.end()) {
      state[it->second] = OwnState::Moved;
    }
  }
  if (auto droppedAttr = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
    if (auto it = allocIndex.find(droppedAttr.getInt()); it != allocIndex.end()) {
      state[it->second] = OwnState::Freed;
    }
  }
}

void computeOwnDataflow(func::FuncOp fn,
                        const std::vector<AllocDescriptor> &allocs,
                        const std::map<int64_t, std::size_t> &allocIndex,
                        llvm::DenseMap<Block *, StateVec> &blockIn,
                        llvm::DenseMap<Block *, StateVec> &blockOut) {
  Block *entry = &fn.getBody().front();
  StateVec entryInit(allocs.size(), OwnState::Unborn);
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    if (allocs[i].defOp == nullptr) {
      entryInit[i] = OwnState::Live;
    }
  }
  for (Block &b : fn.getBody()) {
    blockIn[&b] = StateVec(allocs.size(), OwnState::Unborn);
    blockOut[&b] = StateVec(allocs.size(), OwnState::Unborn);
  }

  // Collect any existing drop-guard edges so re-running `elaborateMetreonDrops`
  // (e.g. after `StaticArenaPlanner` creates a new slab) is 100% idempotent.
  std::map<std::pair<Block *, Block *>, std::pair<std::size_t, OwnState>> guardRefinements;
  for (Block &b : fn.getBody()) {
    if (b.empty()) continue;
    if (auto cbr = dyn_cast<cf::CondBranchOp>(b.getTerminator())) {
      if (auto guardId = cbr->getAttrOfType<IntegerAttr>("metreon.drop_guard_alloc_id")) {
        if (auto it = allocIndex.find(guardId.getInt()); it != allocIndex.end()) {
          guardRefinements[{&b, cbr.getTrueDest()}] = {it->second, OwnState::Live};
          guardRefinements[{&b, cbr.getFalseDest()}] = {it->second, OwnState::Freed};
        }
      }
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &b : fn.getBody()) {
      StateVec inState(allocs.size(), OwnState::Unborn);
      if (&b == entry) {
        inState = entryInit;
      } else {
        const SmallVector<int64_t> dstScopes = getBlockScopes(&b);
        for (Block *pred : b.getPredecessors()) {
          const SmallVector<int64_t> srcScopes = getBlockScopes(pred);
          StateVec pOut = blockOut[pred];
          if (auto gIt = guardRefinements.find({pred, &b});
              gIt != guardRefinements.end()) {
            pOut[gIt->second.first] = gIt->second.second;
          }
          for (std::size_t i = 0; i < allocs.size(); ++i) {
            OwnState edgeSt = pOut[i];
            const int64_t sc = allocs[i].scopeId;
            if (sc != 0 && containsScope(srcScopes, sc) &&
                !containsScope(dstScopes, sc) &&
                (edgeSt == OwnState::Live || edgeSt == OwnState::MaybeLive)) {
              edgeSt = OwnState::Freed;
            }
            inState[i] = joinOwnState(inState[i], edgeSt);
          }
        }
      }
      StateVec outState = inState;
      for (Operation &op : b) {
        stepOperationOwnState(op, outState, allocIndex);
      }
      if (inState != blockIn[&b] || outState != blockOut[&b]) {
        blockIn[&b] = std::move(inState);
        blockOut[&b] = std::move(outState);
        changed = true;
      }
    }
  }
}

Operation *emitFreeOp(OpBuilder &b, const AllocDescriptor &alloc) {
  if (StringRef(alloc.space).starts_with("tpu::")) {
    StringRef freeKind = "tpu::free_vmem";
    if (alloc.space == "tpu::smem") freeKind = "tpu::free_smem";
    else if (alloc.space == "tpu::hbm") freeKind = "tpu::free_hbm";
    OperationState st(alloc.loc, TpuIntrinsicOp::getOperationName());
    st.addAttribute("kind", b.getStringAttr(freeKind));
    st.addAttribute("context", alloc.context);
    st.addOperands(alloc.handle);
    Operation *freeOp = b.create(st);
    freeOp->setAttr("metreon.dropped_alloc_id",
                    b.getI64IntegerAttr(alloc.allocId));
    freeOp->setAttr("metreon.auto_drop", b.getUnitAttr());
    return freeOp;
  }
  const StringRef freeKind =
      alloc.space == "gpu" ? StringRef("gpu::free") : StringRef("host::free");
  OperationState st(alloc.loc, HostIntrinsicOp::getOperationName());
  st.addAttribute("kind", b.getStringAttr(freeKind));
  st.addAttribute("context", alloc.context);
  st.addOperands(alloc.handle);
  Operation *freeOp = b.create(st);
  freeOp->setAttr("metreon.dropped_alloc_id", b.getI64IntegerAttr(alloc.allocId));
  freeOp->setAttr("metreon.auto_drop", b.getUnitAttr());
  return freeOp;
}

// Emits drops for `dropIndices` (in order) right before `insertBefore` in
// `*curBlock`, splitting `*curBlock` when a `MaybeLive` drop flag is needed.
void emitDropSequence(Block *&curBlock, Operation *insertBefore,
                      ArrayRef<std::pair<std::size_t, OwnState>> drops,
                      const std::vector<AllocDescriptor> &allocs,
                      const std::map<std::size_t, Value> &dropFlags,
                      ArrayRef<int64_t> blockScopes,
                      OpBuilder &b) {
  for (const auto &[idx, state] : drops) {
    const AllocDescriptor &alloc = allocs[idx];
    if (state == OwnState::Live) {
      b.setInsertionPoint(insertBefore);
      emitFreeOp(b, alloc);
      if (auto fIt = dropFlags.find(idx); fIt != dropFlags.end()) {
        Value cFalse = b.create<arith::ConstantOp>(
            alloc.loc, b.getI1Type(), b.getBoolAttr(false));
        b.create<memref::StoreOp>(alloc.loc, cFalse, fIt->second, ValueRange{});
      }
      continue;
    }
    if (state == OwnState::MaybeLive) {
      Value flagSlot = dropFlags.at(idx);
      // Split curBlock right before `insertBefore` into `contBlock`, and
      // insert a guarded `dropBlock` that executes iff flag == true.
      Block *contBlock = curBlock->splitBlock(insertBefore);
      Block *dropBlock = new Block();
      curBlock->getParent()->getBlocks().insert(contBlock->getIterator(),
                                                dropBlock);

      b.setInsertionPointToEnd(curBlock);
      Value isLive =
          b.create<memref::LoadOp>(alloc.loc, flagSlot, ValueRange{});
      auto condBr = b.create<cf::CondBranchOp>(
          alloc.loc, isLive, dropBlock, ValueRange{}, contBlock, ValueRange{});
      condBr->setAttr("metreon.drop_guard_alloc_id",
                      b.getI64IntegerAttr(alloc.allocId));
      setBlockScopes(curBlock, blockScopes, b);

      b.setInsertionPointToStart(dropBlock);
      emitFreeOp(b, alloc);
      Value cFalse = b.create<arith::ConstantOp>(
          alloc.loc, b.getI1Type(), b.getBoolAttr(false));
      b.create<memref::StoreOp>(alloc.loc, cFalse, flagSlot, ValueRange{});
      b.create<cf::BranchOp>(alloc.loc, contBlock);
      setBlockScopes(dropBlock, blockScopes, b);

      curBlock = contBlock;
      // `insertBefore` is now the first op of `contBlock`.
    }
  }
}

struct AutoAwaitScope {
  int64_t scopeId = 0;
  std::string lifetime;
  SymbolRefAttr context;
  std::string waitKind = "gpu::wait";
};

void emitWaitOp(OpBuilder &b, Location loc, const AutoAwaitScope &scope) {
  const bool isTpu = StringRef(scope.waitKind).starts_with("tpu::");
  OperationState st(loc, isTpu ? TpuIntrinsicOp::getOperationName()
                               : HostIntrinsicOp::getOperationName());
  st.addAttribute("kind", b.getStringAttr(scope.waitKind));
  st.addAttribute("context", scope.context);
  Operation *waitOp = b.create(st);
  waitOp->setAttr("metreon.loan_release_lifetime",
                  b.getStringAttr(scope.lifetime));
  waitOp->setAttr("metreon.auto_await", b.getUnitAttr());
}

// Stage 1 (MEM-2 / G7): Lower structured `gpu::scope(@cx) @exec` and
// `TpuDmaStream` (`@exec`) exits to explicit `gpu::wait` / `tpu::wait_dma`
// operations strictly BEFORE any buffer drops on the same exit.
LogicalResult lowerStructuredAutoAwaitScopes(func::FuncOp fn) {
  auto arr = fn->getAttrOfType<ArrayAttr>("metreon.auto_await_scopes");
  if (!arr || arr.empty()) return success();

  std::map<int64_t, AutoAwaitScope> scopeById;
  for (Attribute item : arr) {
    auto dict = dyn_cast<DictionaryAttr>(item);
    if (!dict) {
      fn.emitOpError("malformed metreon.auto_await_scopes entry");
      return failure();
    }
    auto sid = dict.getAs<IntegerAttr>("scope_id");
    auto life = dict.getAs<StringAttr>("lifetime");
    auto ctx = dict.getAs<SymbolRefAttr>("context");
    auto wk = dict.getAs<StringAttr>("wait_kind");
    if (!sid || !life || !ctx) {
      fn.emitOpError("incomplete metreon.auto_await_scopes entry");
      return failure();
    }
    scopeById[sid.getInt()] = AutoAwaitScope{
        sid.getInt(), life.getValue().str(), ctx,
        wk ? wk.getValue().str() : std::string("gpu::wait")};
  }

  // Forward may-active loan-lifetime analysis over CFG.
  using ActiveSet = std::set<std::string>;
  llvm::DenseMap<Block *, ActiveSet> activeIn, activeOut;
  for (Block &b : fn.getBody()) {
    activeIn[&b] = {};
    activeOut[&b] = {};
  }
  auto stepActive = [](Operation &op, ActiveSet &active) {
    if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
      active.insert(acq.getValue().str());
    }
    if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
      eraseMatchingLoans(active, rel.getValue());
    }
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &b : fn.getBody()) {
      ActiveSet inSet;
      for (Block *pred : b.getPredecessors()) {
        const auto &pOut = activeOut[pred];
        inSet.insert(pOut.begin(), pOut.end());
      }
      ActiveSet outSet = inSet;
      for (Operation &op : b) stepActive(op, outSet);
      if (inSet != activeIn[&b] || outSet != activeOut[&b]) {
        activeIn[&b] = std::move(inSet);
        activeOut[&b] = std::move(outSet);
        changed = true;
      }
    }
  }

  OpBuilder builder(fn.getContext());
  SmallVector<Block *> origBlocks;
  for (Block &b : fn.getBody()) origBlocks.push_back(&b);

  for (Block *b : origBlocks) {
    Operation *term = b->getTerminator();
    if (!term) continue;
    ActiveSet beforeTerm = activeIn[b];
    for (Operation &op : *b) {
      if (&op == term) break;
      stepActive(op, beforeTerm);
    }
    const SmallVector<int64_t> srcScopes = getBlockScopes(b);

    auto collectExitedAutoAwaits = [&](ArrayRef<int64_t> dstScopes) {
      SmallVector<AutoAwaitScope> exited;
      for (std::size_t r = srcScopes.size(); r > 0; --r) {
        const int64_t sc = srcScopes[r - 1];
        if (containsScope(dstScopes, sc)) continue;
        auto it = scopeById.find(sc);
        if (it == scopeById.end()) continue;
        if (hasMatchingLoan(beforeTerm, it->second.lifetime)) {
          exited.push_back(it->second);
        }
      }
      return exited;
    };

    if (isa<func::ReturnOp>(term)) {
      const auto exited = collectExitedAutoAwaits({});
      builder.setInsertionPoint(term);
      for (const auto &sc : exited) emitWaitOp(builder, term->getLoc(), sc);
    } else if (auto br = dyn_cast<cf::BranchOp>(term)) {
      const auto exited = collectExitedAutoAwaits(getBlockScopes(br.getDest()));
      builder.setInsertionPoint(term);
      for (const auto &sc : exited) emitWaitOp(builder, term->getLoc(), sc);
    } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
      for (unsigned succIdx = 0; succIdx < 2; ++succIdx) {
        Block *succ = cbr->getSuccessor(succIdx);
        const SmallVector<int64_t> dstScopes = getBlockScopes(succ);
        const auto exited = collectExitedAutoAwaits(dstScopes);
        if (exited.empty()) continue;
        Block *trampoline = new Block();
        fn.getBody().getBlocks().insert(succ->getIterator(), trampoline);
        builder.setInsertionPointToStart(trampoline);
        for (const auto &sc : exited) emitWaitOp(builder, term->getLoc(), sc);
        builder.create<cf::BranchOp>(term->getLoc(), succ);
        setBlockScopes(trampoline, dstScopes, builder);
        cbr->setSuccessor(trampoline, succIdx);
      }
    }
  }
  return success();
}

// Stage 2 (MEM-2): Async-loan-aware early last-use reclamation.
// Reclaims dead statically-`Live` allocations immediately after
// `max(last_use, last_loan_release)` (e.g., reclaiming Phase 1/2 buffers right
// after Phase 2's `gpu::wait` before Phase 3 launches).
void insertEarlyLastUseDrops(func::FuncOp fn,
                             const std::vector<AllocDescriptor> &allocs,
                             const std::map<int64_t, std::size_t> &allocIndex,
                             const llvm::DenseMap<Value, int64_t> &valueToAlloc) {
  if (allocs.empty()) return;

  using LiveBits = SmallVector<bool>;
  using LoanSet = std::set<std::string>;
  using LoanVec = SmallVector<LoanSet>;

  auto opUsesAlloc = [&](Operation &op, LiveBits &live) {
    if (op.hasAttr("metreon.dropped_alloc_id")) return;
    for (Value operand : op.getOperands()) {
      if (auto it = valueToAlloc.find(operand); it != valueToAlloc.end()) {
        live[allocIndex.at(it->second)] = true;
      }
    }
    for (int64_t id : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
      if (auto it = allocIndex.find(id); it != allocIndex.end())
        live[it->second] = true;
    }
    for (int64_t id : getIntArrayAttr(&op, "metreon.moved_alloc_ids")) {
      if (auto it = allocIndex.find(id); it != allocIndex.end())
        live[it->second] = true;
    }
  };

  auto computeLiveness = [&](llvm::DenseMap<Block *, LiveBits> &liveIn,
                             llvm::DenseMap<Block *, LiveBits> &liveOut) {
    for (Block &b : fn.getBody()) {
      liveIn[&b] = LiveBits(allocs.size(), false);
      liveOut[&b] = LiveBits(allocs.size(), false);
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        LiveBits out(allocs.size(), false);
        for (Block *succ : b.getSuccessors()) {
          const auto &sIn = liveIn[succ];
          for (std::size_t i = 0; i < allocs.size(); ++i) out[i] = out[i] || sIn[i];
        }
        LiveBits in = out;
        for (auto it = b.rbegin(); it != b.rend(); ++it) {
          Operation &op = *it;
          if (auto defId = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
            if (auto idxIt = allocIndex.find(defId.getInt()); idxIt != allocIndex.end())
              in[idxIt->second] = false;
          }
          opUsesAlloc(op, in);
        }
        if (in != liveIn[&b] || out != liveOut[&b]) {
          liveIn[&b] = std::move(in);
          liveOut[&b] = std::move(out);
          changed = true;
        }
      }
    }
  };

  auto computeLoans = [&](llvm::DenseMap<Block *, LoanVec> &loanIn,
                          llvm::DenseMap<Block *, LoanVec> &loanOut) {
    for (Block &b : fn.getBody()) {
      loanIn[&b] = LoanVec(allocs.size());
      loanOut[&b] = LoanVec(allocs.size());
    }
    auto stepLoans = [&](Operation &op, LoanVec &loans) {
      if (auto acqLife = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
        for (int64_t id : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
          if (auto it = allocIndex.find(id); it != allocIndex.end())
            loans[it->second].insert(acqLife.getValue().str());
        }
      }
      if (auto relLife = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
        for (auto &set : loans) {
          eraseMatchingLoans(set, relLife.getValue());
        }
      }
    };
    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        LoanVec in(allocs.size());
        for (Block *pred : b.getPredecessors()) {
          const auto &pOut = loanOut[pred];
          for (std::size_t i = 0; i < allocs.size(); ++i)
            in[i].insert(pOut[i].begin(), pOut[i].end());
        }
        LoanVec out = in;
        for (Operation &op : b) stepLoans(op, out);
        if (in != loanIn[&b] || out != loanOut[&b]) {
          loanIn[&b] = std::move(in);
          loanOut[&b] = std::move(out);
          changed = true;
        }
      }
    }
  };

  // Compute RPO block order so upstream early drops propagate cleanly before
  // inspecting downstream blocks.
  SmallVector<Block *> rpoBlocks;
  {
    std::set<Block *> visited;
    std::function<void(Block *)> dfs = [&](Block *b) {
      if (!visited.insert(b).second) return;
      for (Block *succ : b->getSuccessors()) dfs(succ);
      rpoBlocks.push_back(b);
    };
    dfs(&fn.getBody().front());
    std::reverse(rpoBlocks.begin(), rpoBlocks.end());
  }

  llvm::DenseMap<Block *, LiveBits> liveIn, liveOut;
  llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
  computeLiveness(liveIn, liveOut);
  computeLoans(loanIn, loanOut);

  OpBuilder builder(fn.getContext());
  bool insertedAny = true;
  while (insertedAny) {
    insertedAny = false;
    llvm::DenseMap<Block *, StateVec> ownIn, ownOut;
    computeOwnDataflow(fn, allocs, allocIndex, ownIn, ownOut);

    for (Block *b : rpoBlocks) {
      if (b->empty()) continue;
      Operation *term = b->getTerminator();
      SmallVector<Operation *> ops;
      for (Operation &op : *b) ops.push_back(&op);

      // Compute post-op liveness for each op in block `b`.
      SmallVector<LiveBits> liveAfter(ops.size(), liveOut[b]);
      {
        LiveBits cur = liveOut[b];
        for (std::size_t r = ops.size(); r > 0; --r) {
          const std::size_t idx = r - 1;
          liveAfter[idx] = cur;
          Operation &op = *ops[idx];
          if (auto defId = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
            if (auto idxIt = allocIndex.find(defId.getInt()); idxIt != allocIndex.end())
              cur[idxIt->second] = false;
          }
          opUsesAlloc(op, cur);
        }
      }

      StateVec curOwn = ownIn[b];
      LoanVec curLoans = loanIn[b];
      bool modifiedBlock = false;

      // Helper: returns true if `allocId` is already dropped in `b` starting
      // from `startIt` before any re-allocation of `allocId`. Guarantees strict
      // termination of the fixpoint loop (at most one early drop per live span).
      auto alreadyDroppedAhead = [&](Block::iterator startIt, int64_t allocId) {
        for (auto it = startIt; it != b->end(); ++it) {
          if (auto defId = it->getAttrOfType<IntegerAttr>("metreon.alloc_id");
              defId && defId.getInt() == allocId)
            return false;
          if (auto dropId = it->getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id");
              dropId && dropId.getInt() == allocId)
            return true;
        }
        return false;
      };

      // Case A: Allocation is statically Live on entry to `b`, dead throughout
      // `b` and its successors, and has zero active async loans -> reclaim at
      // entry of `b` (handles unused `else` branches without needing drop flags).
      if (ops.size() > 1 || !isa<func::ReturnOp>(term)) {
        SmallVector<std::size_t> entryDrops;
        for (std::size_t r = allocs.size(); r > 0; --r) {
          const std::size_t i = r - 1;
          if (curOwn[i] == OwnState::Live && !liveIn[b][i] &&
              curLoans[i].empty() &&
              !alreadyDroppedAhead(b->begin(), allocs[i].allocId)) {
            entryDrops.push_back(i);
          }
        }
        if (!entryDrops.empty()) {
          builder.setInsertionPointToStart(b);
          for (std::size_t i : entryDrops) {
            Operation *freeOp = emitFreeOp(builder, allocs[i]);
            freeOp->setAttr("metreon.early_drop", builder.getUnitAttr());
            curOwn[i] = OwnState::Freed;
            modifiedBlock = true;
          }
        }
      }

      // Case B: After each non-terminator op, reclaim any statically Live
      // allocation with zero future uses and zero active async loans.
      for (std::size_t opIdx = 0; opIdx < ops.size(); ++opIdx) {
        Operation *op = ops[opIdx];
        if (op == term) break;
        stepOperationOwnState(*op, curOwn, allocIndex);
        if (auto acqLife = op->getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
          for (int64_t id : getIntArrayAttr(op, "metreon.loan_alloc_ids")) {
            if (auto it = allocIndex.find(id); it != allocIndex.end())
              curLoans[it->second].insert(acqLife.getValue().str());
          }
        }
        if (auto relLife = op->getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
          for (auto &set : curLoans) {
            eraseMatchingLoans(set, relLife.getValue());
          }
        }
        if (op->hasAttr("metreon.dropped_alloc_id")) continue;

        auto nextIt = std::next(Block::iterator(op));
        SmallVector<std::size_t> afterDrops;
        for (std::size_t r = allocs.size(); r > 0; --r) {
          const std::size_t i = r - 1;
          if (curOwn[i] == OwnState::Live && !liveAfter[opIdx][i] &&
              curLoans[i].empty() &&
              !alreadyDroppedAhead(nextIt, allocs[i].allocId)) {
            afterDrops.push_back(i);
          }
        }
        if (!afterDrops.empty()) {
          builder.setInsertionPointAfter(op);
          for (std::size_t i : afterDrops) {
            Operation *freeOp = emitFreeOp(builder, allocs[i]);
            freeOp->setAttr("metreon.early_drop", builder.getUnitAttr());
            curOwn[i] = OwnState::Freed;
            modifiedBlock = true;
          }
        }
      }

      if (modifiedBlock) {
        insertedAny = true;
        break; // Recompute forward ownership dataflow immediately.
      }
    }
  }
}

LogicalResult elaborateFunctionDrops(func::FuncOp fn,
                                     bool enableEarlyReclamation) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  // Stage 1 (MEM-2): Lower structured `gpu::scope` auto-awaits strictly BEFORE
  // early reclamation or scope-exit drop planning.
  if (failed(lowerStructuredAutoAwaitScopes(fn))) return failure();

  std::vector<AllocDescriptor> allocs;
  std::map<int64_t, std::size_t> allocIndex;
  llvm::DenseMap<Value, int64_t> valueToAlloc;
  if (!collectAllocations(fn, allocs, allocIndex, valueToAlloc))
    return failure();
  if (allocs.empty()) return success();

  // Stage 2 (MEM-2): Async-loan-aware early last-use reclamation.
  if (enableEarlyReclamation) {
    insertEarlyLastUseDrops(fn, allocs, allocIndex, valueToAlloc);
  }

  // Stage 3 (MEM-1): Compute remaining pre-drop ownership dataflow across CFG.
  llvm::DenseMap<Block *, StateVec> blockIn, blockOut;
  computeOwnDataflow(fn, allocs, allocIndex, blockIn, blockOut);

  // Plan drops per CFG exit (ReturnOp or scope-exiting BranchOp / CondBranchOp).
  struct ReturnDropPlan {
    Block *block = nullptr;
    SmallVector<std::pair<std::size_t, OwnState>> drops;
  };
  struct EdgeDropPlan {
    Block *from = nullptr;
    unsigned succIndex = 0; // 0 for BranchOp or CondBranch true; 1 for CondBranch false
    Block *to = nullptr;
    SmallVector<std::pair<std::size_t, OwnState>> drops;
  };

  std::vector<ReturnDropPlan> returnPlans;
  std::vector<EdgeDropPlan> edgePlans;
  std::set<std::size_t> needsDropFlag;

  // Snapshot original blocks before any CFG splitting.
  SmallVector<Block *> origBlocks;
  for (Block &b : fn.getBody()) origBlocks.push_back(&b);

  for (Block *b : origBlocks) {
    Operation *term = b->getTerminator();
    if (!term) continue;
    // Compute state right BEFORE the terminator executes (so moved return
    // operands are excluded, while other live allocs are dropped before return).
    StateVec beforeTerm = blockIn[b];
    for (Operation &op : *b) {
      if (&op == term) break;
      stepOperationOwnState(op, beforeTerm, allocIndex);
    }

    if (isa<func::ReturnOp>(term)) {
      StateVec afterTerm = beforeTerm;
      stepOperationOwnState(*term, afterTerm, allocIndex);
      ReturnDropPlan plan;
      plan.block = b;
      // Drop in reverse allocation order.
      for (std::size_t r = allocs.size(); r > 0; --r) {
        const std::size_t idx = r - 1;
        const OwnState st = afterTerm[idx];
        if (st == OwnState::Live || st == OwnState::MaybeLive) {
          plan.drops.push_back({idx, st});
          if (st == OwnState::MaybeLive) needsDropFlag.insert(idx);
        }
      }
      if (!plan.drops.empty()) returnPlans.push_back(std::move(plan));
      continue;
    }

    const SmallVector<int64_t> srcScopes = getBlockScopes(b);
    auto planEdge = [&](unsigned succIdx, Block *succ) {
      const SmallVector<int64_t> dstScopes = getBlockScopes(succ);
      EdgeDropPlan plan;
      plan.from = b;
      plan.succIndex = succIdx;
      plan.to = succ;
      for (std::size_t r = allocs.size(); r > 0; --r) {
        const std::size_t idx = r - 1;
        const int64_t sc = allocs[idx].scopeId;
        if (sc == 0) continue; // Function-level scope only exits on ReturnOp.
        if (containsScope(srcScopes, sc) && !containsScope(dstScopes, sc)) {
          const OwnState st = beforeTerm[idx];
          if (st == OwnState::Live || st == OwnState::MaybeLive) {
            plan.drops.push_back({idx, st});
            if (st == OwnState::MaybeLive) needsDropFlag.insert(idx);
          }
        }
      }
      if (!plan.drops.empty()) edgePlans.push_back(std::move(plan));
    };

    if (auto br = dyn_cast<cf::BranchOp>(term)) {
      planEdge(0, br.getDest());
    } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
      planEdge(0, cbr.getTrueDest());
      planEdge(1, cbr.getFalseDest());
    }
  }

  // Allocate 1-bit `memref<i1>` drop flags ONLY for `MaybeLive` allocations.
  OpBuilder builder(fn.getContext());
  std::map<std::size_t, Value> dropFlags;
  if (!needsDropFlag.empty()) {
    Block &entry = fn.getBody().front();
    builder.setInsertionPointToStart(&entry);
    MemRefType flagTy = MemRefType::get({}, builder.getI1Type());
    for (std::size_t idx : needsDropFlag) {
      const AllocDescriptor &alloc = allocs[idx];
      auto slot = builder.create<memref::AllocaOp>(alloc.loc, flagTy);
      slot->setAttr("metreon.drop_flag_alloc_id",
                    builder.getI64IntegerAttr(alloc.allocId));
      Value initVal = builder.create<arith::ConstantOp>(
          alloc.loc, builder.getI1Type(),
          builder.getBoolAttr(alloc.defOp == nullptr));
      builder.create<memref::StoreOp>(alloc.loc, initVal, slot, ValueRange{});
      dropFlags.emplace(idx, slot);
    }

    // Set flag = true on definition, flag = false on every move.
    for (std::size_t idx : needsDropFlag) {
      const AllocDescriptor &alloc = allocs[idx];
      Value slot = dropFlags.at(idx);
      if (alloc.defOp) {
        builder.setInsertionPointAfter(alloc.defOp);
        Value cTrue = builder.create<arith::ConstantOp>(
            alloc.loc, builder.getI1Type(), builder.getBoolAttr(true));
        builder.create<memref::StoreOp>(alloc.loc, cTrue, slot, ValueRange{});
      }
    }
    fn.walk([&](Operation *op) {
      for (int64_t movedId : getIntArrayAttr(op, "metreon.moved_alloc_ids")) {
        auto it = allocIndex.find(movedId);
        if (it == allocIndex.end()) continue;
        auto fIt = dropFlags.find(it->second);
        if (fIt == dropFlags.end()) continue;
        builder.setInsertionPoint(op);
        Value cFalse = builder.create<arith::ConstantOp>(
            op->getLoc(), builder.getI1Type(), builder.getBoolAttr(false));
        builder.create<memref::StoreOp>(op->getLoc(), cFalse, fIt->second,
                                        ValueRange{});
      }
      if (auto droppedAttr = op->getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
        auto it = allocIndex.find(droppedAttr.getInt());
        if (it != allocIndex.end()) {
          if (auto fIt = dropFlags.find(it->second); fIt != dropFlags.end()) {
            builder.setInsertionPointAfter(op);
            Value cFalse = builder.create<arith::ConstantOp>(
                op->getLoc(), builder.getI1Type(), builder.getBoolAttr(false));
            builder.create<memref::StoreOp>(op->getLoc(), cFalse, fIt->second,
                                            ValueRange{});
          }
        }
      }
    });
  }

  // Emit return-site drops.
  for (const ReturnDropPlan &plan : returnPlans) {
    Block *cur = plan.block;
    Operation *term = cur->getTerminator();
    const SmallVector<int64_t> scopes = getBlockScopes(cur);
    emitDropSequence(cur, term, plan.drops, allocs, dropFlags, scopes, builder);
  }

  // Emit edge drops (branching out of scopes, `break`, `continue`).
  for (const EdgeDropPlan &plan : edgePlans) {
    Operation *term = plan.from->getTerminator();
    const SmallVector<int64_t> dstScopes = getBlockScopes(plan.to);
    if (auto br = dyn_cast<cf::BranchOp>(term)) {
      Block *cur = plan.from;
      const SmallVector<int64_t> srcScopes = getBlockScopes(cur);
      emitDropSequence(cur, term, plan.drops, allocs, dropFlags, srcScopes,
                       builder);
    } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
      // Split the exiting edge into a dedicated trampoline block.
      Block *trampoline = new Block();
      fn.getBody().getBlocks().insert(plan.to->getIterator(), trampoline);
      builder.setInsertionPointToStart(trampoline);
      auto jump = builder.create<cf::BranchOp>(term->getLoc(), plan.to);
      setBlockScopes(trampoline, dstScopes, builder);
      cbr->setSuccessor(trampoline, plan.succIndex);
      Block *cur = trampoline;
      emitDropSequence(cur, jump.getOperation(), plan.drops, allocs, dropFlags,
                       dstScopes, builder);
    }
  }

  return success();
}

// Independent CompCert-style pre-erasure ownership, drop, and async-loan
// verifier. Never trusts `elaborateFunctionDrops` blindly.
LogicalResult verifyFunctionOwnershipAndDrops(func::FuncOp fn) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  std::vector<AllocDescriptor> allocs;
  std::map<int64_t, std::size_t> allocIndex;
  llvm::DenseMap<Value, int64_t> valueToAlloc;
  if (!collectAllocations(fn, allocs, allocIndex, valueToAlloc))
    return failure();
  if (allocs.empty()) return success();

  // Map drop-guard branch targets so `if (flag) { drop }` cleanly refines
  // MaybeLive -> Live on the true branch and MaybeLive -> Freed on the false
  // branch (sound path-sensitive verification of drop flags).
  struct GuardEdge {
    std::size_t allocIdx = 0;
    OwnState refinedState = OwnState::Live;
  };
  std::map<std::pair<Block *, Block *>, GuardEdge> guardRefinements;
  for (Block &b : fn.getBody()) {
    if (auto cbr = dyn_cast<cf::CondBranchOp>(b.getTerminator())) {
      if (auto guardId = cbr->getAttrOfType<IntegerAttr>("metreon.drop_guard_alloc_id")) {
        if (auto it = allocIndex.find(guardId.getInt()); it != allocIndex.end()) {
          guardRefinements[{&b, cbr.getTrueDest()}] = {it->second, OwnState::Live};
          guardRefinements[{&b, cbr.getFalseDest()}] = {it->second, OwnState::Freed};
        }
      }
    }
  }

  // Per-allocation active async loan lifetimes (may-active set for soundness).
  using LoanSet = std::set<std::string>;
  using LoanVec = SmallVector<LoanSet>;

  Block *entry = &fn.getBody().front();
  StateVec entryOwn(allocs.size(), OwnState::Unborn);
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    if (allocs[i].defOp == nullptr) entryOwn[i] = OwnState::Live;
  }

  llvm::DenseMap<Block *, StateVec> ownIn, ownOut;
  llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
  for (Block &b : fn.getBody()) {
    ownIn[&b] = StateVec(allocs.size(), OwnState::Unborn);
    ownOut[&b] = StateVec(allocs.size(), OwnState::Unborn);
    loanIn[&b] = LoanVec(allocs.size());
    loanOut[&b] = LoanVec(allocs.size());
  }

  auto stepLoans = [&](Operation &op, LoanVec &loans) {
    if (auto acqLife = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
      for (int64_t id : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
        if (auto it = allocIndex.find(id); it != allocIndex.end()) {
          loans[it->second].insert(acqLife.getValue().str());
        }
      }
    }
    if (auto relLife = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
      const std::string life = relLife.getValue().str();
      for (auto &set : loans) {
        if (life.empty()) set.clear();
        else set.erase(life);
      }
    }
  };

  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &b : fn.getBody()) {
      StateVec curOwn(allocs.size(), OwnState::Unborn);
      LoanVec curLoans(allocs.size());
      if (&b == entry) {
        curOwn = entryOwn;
      } else {
        for (Block *pred : b.getPredecessors()) {
          StateVec pOwn = ownOut[pred];
          if (auto gIt = guardRefinements.find({pred, &b});
              gIt != guardRefinements.end()) {
            pOwn[gIt->second.allocIdx] = gIt->second.refinedState;
          }
          const LoanVec &pLoans = loanOut[pred];
          for (std::size_t i = 0; i < allocs.size(); ++i) {
            curOwn[i] = joinOwnState(curOwn[i], pOwn[i]);
            curLoans[i].insert(pLoans[i].begin(), pLoans[i].end());
          }
        }
      }
      StateVec outOwn = curOwn;
      LoanVec outLoans = curLoans;
      for (Operation &op : b) {
        stepOperationOwnState(op, outOwn, allocIndex);
        stepLoans(op, outLoans);
      }
      if (curOwn != ownIn[&b] || outOwn != ownOut[&b] ||
          curLoans != loanIn[&b] || outLoans != loanOut[&b]) {
        ownIn[&b] = std::move(curOwn);
        ownOut[&b] = std::move(outOwn);
        loanIn[&b] = std::move(curLoans);
        loanOut[&b] = std::move(outLoans);
        changed = true;
      }
    }
  }

  // Final verification pass over every operation and return in every block.
  bool valid = true;
  for (Block &b : fn.getBody()) {
    StateVec state = ownIn[&b];
    LoanVec loans = loanIn[&b];
    for (Operation &op : b) {
      // 1. Check loop-iteration overwrite leak (re-allocating while Live).
      if (auto idAttr = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
        const std::size_t idx = allocIndex.at(idAttr.getInt());
        if (state[idx] == OwnState::Live || state[idx] == OwnState::MaybeLive) {
          op.emitOpError("ownership verifier: allocation overwritten while still live (potential loop leak)");
          valid = false;
        }
      }

      // 2. Check drops (double-free & async use-after-free).
      if (auto dropAttr = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
        auto it = allocIndex.find(dropAttr.getInt());
        if (it == allocIndex.end()) {
          op.emitOpError("ownership verifier: drop refers to unknown alloc_id");
          valid = false;
        } else {
          const std::size_t idx = it->second;
          if (state[idx] == OwnState::Freed || state[idx] == OwnState::Moved ||
              state[idx] == OwnState::Unborn) {
            op.emitOpError("ownership verifier: double-free or drop of non-live allocation");
            valid = false;
          } else if (state[idx] == OwnState::MaybeLive) {
            op.emitOpError("ownership verifier: unguarded drop on MaybeLive allocation");
            valid = false;
          }
          if (!loans[idx].empty()) {
            op.emitOpError("ownership verifier: async use-after-free (drop while async loan in `@" +
                           *loans[idx].begin() + "` is still active)");
            valid = false;
          }
        }
      } else {
        // 3. Check synchronous use-after-free / use-after-move for all operands.
        for (Value operand : op.getOperands()) {
          auto vIt = valueToAlloc.find(operand);
          if (vIt == valueToAlloc.end()) continue;
          const std::size_t idx = allocIndex.at(vIt->second);
          if (state[idx] == OwnState::Freed || state[idx] == OwnState::Moved) {
            op.emitOpError("ownership verifier: use-after-free or use-after-move of owned allocation");
            valid = false;
          }
        }
      }

      // Advance state across this op.
      stepOperationOwnState(op, state, allocIndex);
      stepLoans(op, loans);

      // 4. Check leak freedom & active loans at every return.
      if (isa<func::ReturnOp>(op)) {
        for (std::size_t i = 0; i < allocs.size(); ++i) {
          if (state[i] == OwnState::Live || state[i] == OwnState::MaybeLive) {
            op.emitOpError("ownership verifier: memory leak (owned allocation `" +
                           std::to_string(allocs[i].allocId) +
                           "` is still live at return)");
            valid = false;
          }
          if (!loans[i].empty()) {
            op.emitOpError("ownership verifier: active async loan in `@" +
                           *loans[i].begin() + "` escapes function return");
            valid = false;
          }
        }
      }
    }
  }

  return valid ? success() : failure();
}

struct MetreonDropElaborationPass
    : PassWrapper<MetreonDropElaborationPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonDropElaborationPass)

  explicit MetreonDropElaborationPass(bool earlyReclamation = true)
      : enableEarlyReclamation(earlyReclamation) {}

  StringRef getArgument() const final { return "metreon-drop-elaboration"; }
  StringRef getDescription() const final {
    return "Deterministic path-sensitive drop elaboration, structured auto-await, and early reclamation";
  }

  void runOnOperation() override {
    if (failed(elaborateMetreonDrops(getOperation(), enableEarlyReclamation))) {
      signalPassFailure();
    }
  }

  bool enableEarlyReclamation = true;
};

} // namespace

LogicalResult elaborateMetreonDrops(ModuleOp module,
                                    bool enableEarlyReclamation) {
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (failed(elaborateFunctionDrops(fn, enableEarlyReclamation)))
      return failure();
  }
  if (failed(verify(module))) return failure();
  return verifyElaboratedOwnershipAndDrops(module);
}

std::unique_ptr<Pass>
createMetreonDropElaborationPass(bool enableEarlyReclamation) {
  return std::make_unique<MetreonDropElaborationPass>(enableEarlyReclamation);
}

LogicalResult verifyElaboratedOwnershipAndDrops(ModuleOp module) {
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (failed(verifyFunctionOwnershipAndDrops(fn))) return failure();
  }
  return success();
}

} // namespace metreon
