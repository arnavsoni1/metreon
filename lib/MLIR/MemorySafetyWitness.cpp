#include "metreon/MLIR/MemorySafetyWitness.h"
#include "metreon/MLIR/Dialect.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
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
  MaybeLive = 4
};

const char *ownStateAtom(OwnState s) {
  switch (s) {
  case OwnState::Unborn: return "unborn";
  case OwnState::Live: return "live";
  case OwnState::Moved: return "moved";
  case OwnState::Freed: return "freed";
  case OwnState::MaybeLive: return "maybe";
  }
  return "unborn";
}

// Join lattice matching `own_state_le` in `formal/rocq/memory/MemorySafetyValidator.v`.
OwnState joinOwn(OwnState a, OwnState b) {
  if (a == b) return a;
  if (a == OwnState::MaybeLive || b == OwnState::MaybeLive)
    return OwnState::MaybeLive;
  if (a == OwnState::Live || b == OwnState::Live)
    return OwnState::MaybeLive;
  // Dead states (Unborn, Moved, Freed) join to Freed (all satisfy `<= OSFreed`).
  return OwnState::Freed;
}

SmallVector<int64_t> getIntArrayAttr(Operation *op, StringRef name) {
  SmallVector<int64_t> out;
  if (auto arr = op->getAttrOfType<ArrayAttr>(name)) {
    for (Attribute a : arr) {
      if (auto ia = dyn_cast<IntegerAttr>(a)) out.push_back(ia.getInt());
    }
  }
  return out;
}

bool dropBlockActuallyFrees(Block *dropBlock, int64_t allocId) {
  if (!dropBlock) return false;
  for (Operation &op : *dropBlock) {
    if (auto dropped = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id");
        dropped && dropped.getInt() == allocId) {
      return true;
    }
  }
  return false;
}

std::string exportFunctionMemoryCert(
    func::FuncOp fn,
    std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes) {
  if (fn.isExternal() || fn.getBody().empty()) return "";

  // 1. Collect all allocations, slabs, and slices.
  struct SlabInfo {
    int64_t id = -1;
    std::string space;
    int64_t peakUnits = 0;
    bool isSymbolic = false;
  };
  struct SliceInfo {
    int64_t sliceId = -1;
    int64_t parentId = -1;
    int64_t offsetUnits = 0;
    int64_t sizeUnits = 0;
    Value result;
  };

  std::vector<int64_t> allocIds;
  std::map<int64_t, std::size_t> allocIndex;
  std::vector<int64_t> initLiveIds;
  llvm::DenseMap<Value, int64_t> valueToAlloc;
  std::vector<SlabInfo> slabs;
  std::vector<SliceInfo> slices;
  std::map<int64_t, std::size_t> memberToSliceIdx;
  llvm::DenseMap<Value, std::size_t> valToSliceIdx;

  auto registerAlloc = [&](int64_t aid, Value val, bool isInitLive) {
    if (!allocIndex.contains(aid)) {
      allocIndex[aid] = allocIds.size();
      allocIds.push_back(aid);
    }
    if (val) valueToAlloc[val] = aid;
    if (isInitLive) initLiveIds.push_back(aid);
  };

  if (auto paramArr = fn->getAttrOfType<ArrayAttr>("metreon.owned_param_allocs")) {
    for (Attribute a : paramArr) {
      auto d = dyn_cast<DictionaryAttr>(a);
      if (!d) continue;
      auto idAttr = d.getAs<IntegerAttr>("alloc_id");
      auto idxAttr = d.getAs<IntegerAttr>("arg_index");
      if (!idAttr || !idxAttr) continue;
      const unsigned argIdx = static_cast<unsigned>(idxAttr.getInt());
      Value argVal = argIdx < fn.getNumArguments() ? fn.getArgument(argIdx) : Value{};
      registerAlloc(idAttr.getInt(), argVal, true);
    }
  }

  fn.walk([&](Operation *op) {
    if (auto idAttr = op->getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
      const int64_t aid = idAttr.getInt();
      Value res = op->getNumResults() == 1 ? op->getResult(0) : Value{};
      registerAlloc(aid, res, false);
      if (op->hasAttr("metreon.is_static_slab")) {
        SlabInfo s;
        s.id = aid;
        if (auto sp = op->getAttrOfType<StringAttr>("metreon.alloc_space"))
          s.space = sp.getValue().str();
        if (auto pk = op->getAttrOfType<IntegerAttr>("metreon.slab_peak_units"))
          s.peakUnits = pk.getInt();
        if (auto sym = op->getAttrOfType<BoolAttr>("metreon.slab_is_symbolic"))
          s.isSymbolic = sym.getValue();
        slabs.push_back(std::move(s));
      }
    }
  });

  fn.walk([&](Operation *op) {
    if (auto parentAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_parent_alloc_id")) {
      auto memAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_member_id");
      auto offAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_offset_units");
      auto szAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_size_units");
      if (!memAttr || !offAttr || !szAttr || op->getNumResults() != 1) return;
      const std::size_t idx = slices.size();
      SliceInfo sl{memAttr.getInt(), parentAttr.getInt(), offAttr.getInt(),
                   szAttr.getInt(), op->getResult(0)};
      memberToSliceIdx[sl.sliceId] = idx;
      valToSliceIdx[sl.result] = idx;
      if (allocIndex.contains(sl.parentId)) {
        valueToAlloc[sl.result] = sl.parentId;
      }
      slices.push_back(std::move(sl));
    }
  });

  if (allocIds.empty()) return "";

  // 2. Identify conditional drop-guard diamonds and collect reachable blocks.
  // A guard block terminating in `cf.cond_br %flag, ^dropBlock, ^contBlock` with
  // `metreon.drop_guard_alloc_id = aid` collapses into `(cond_free aid)` -> `^contBlock`
  // ONLY IF `^dropBlock` genuinely contains a drop of `aid`.
  std::map<Block *, std::pair<int64_t, Block *>> collapsedGuards;
  std::set<Block *> skippedDropBlocks;
  for (Block &b : fn.getBody()) {
    if (b.empty()) continue;
    if (auto cbr = dyn_cast<cf::CondBranchOp>(b.getTerminator())) {
      if (auto guardAttr = cbr->getAttrOfType<IntegerAttr>("metreon.drop_guard_alloc_id")) {
        const int64_t aid = guardAttr.getInt();
        if (dropBlockActuallyFrees(cbr.getTrueDest(), aid)) {
          collapsedGuards[&b] = {aid, cbr.getFalseDest()};
          skippedDropBlocks.insert(cbr.getTrueDest());
        }
      }
    }
  }

  auto getSuccessors = [&](Block *b) -> SmallVector<Block *> {
    SmallVector<Block *> out;
    if (auto it = collapsedGuards.find(b); it != collapsedGuards.end()) {
      out.push_back(it->second.second);
      return out;
    }
    for (Block *s : b->getSuccessors()) out.push_back(s);
    return out;
  };

  Block *entry = &fn.getBody().front();
  std::vector<Block *> reachable;
  std::map<Block *, std::size_t> blockId;
  {
    std::set<Block *> seen;
    SmallVector<Block *> worklist{entry};
    seen.insert(entry);
    for (std::size_t i = 0; i < worklist.size(); ++i) {
      Block *b = worklist[i];
      if (skippedDropBlocks.contains(b)) continue;
      blockId[b] = reachable.size();
      reachable.push_back(b);
      for (Block *s : getSuccessors(b)) {
        if (!skippedDropBlocks.contains(s) && seen.insert(s).second) {
          worklist.push_back(s);
        }
      }
    }
  }

  // Intern async loan lifetime names to positive integers (>= 1; 0 = release all).
  std::map<std::string, std::size_t> lifeIds;
  auto internLife = [&](StringRef name) -> std::size_t {
    if (name.empty()) return 0;
    const std::string key = name.str();
    auto [it, inserted] = lifeIds.emplace(key, lifeIds.size() + 1);
    return it->second;
  };

  // 3. Compute block-entry ownership & may-active loan invariants on the
  // collapsed CFG (so the Rocq validator can independently verify every block
  // and edge in one linear pass).
  const std::size_t N = allocIds.size();
  using OwnVec = std::vector<OwnState>;
  using LoanSet = std::set<std::pair<int64_t, std::size_t>>;

  OwnVec entryOwn(N, OwnState::Unborn);
  for (int64_t aid : initLiveIds) entryOwn[allocIndex[aid]] = OwnState::Live;

  std::map<Block *, OwnVec> ownIn, ownOut;
  std::map<Block *, LoanSet> loanIn, loanOut;
  std::map<Block *, bool> ownSeeded;
  for (Block *b : reachable) {
    ownIn[b] = OwnVec(N, OwnState::Unborn);
    ownOut[b] = OwnVec(N, OwnState::Unborn);
    ownSeeded[b] = false;
  }
  ownIn[entry] = entryOwn;
  ownSeeded[entry] = true;

  auto stepOpState = [&](Operation &op, OwnVec &own, LoanSet &loans) {
    if (auto idAttr = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
      if (auto it = allocIndex.find(idAttr.getInt()); it != allocIndex.end())
        own[it->second] = OwnState::Live;
    }
    for (int64_t mid : getIntArrayAttr(&op, "metreon.moved_alloc_ids")) {
      if (auto it = allocIndex.find(mid); it != allocIndex.end())
        own[it->second] = OwnState::Moved;
    }
    if (auto dAttr = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
      if (auto it = allocIndex.find(dAttr.getInt()); it != allocIndex.end())
        own[it->second] = OwnState::Freed;
    }
    if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
      const std::size_t lid = internLife(acq.getValue());
      for (int64_t aid : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
        if (allocIndex.contains(aid)) loans.insert({aid, lid});
      }
    }
    if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
      const std::size_t lid = internLife(rel.getValue());
      if (lid == 0) {
        loans.clear();
      } else {
        for (auto it = loans.begin(); it != loans.end();) {
          if (it->second == lid) it = loans.erase(it);
          else ++it;
        }
      }
    }
  };

  // Precompute predecessors on the reachable collapsed CFG.
  std::map<Block *, SmallVector<Block *>> preds;
  for (Block *b : reachable) {
    for (Block *s : getSuccessors(b)) {
      if (blockId.contains(s)) preds[s].push_back(b);
    }
  }

  bool changed = true;
  while (changed) {
    changed = false;
    for (Block *b : reachable) {
      if (b != entry) {
        OwnVec inO(N, OwnState::Unborn);
        LoanSet inL;
        bool anyPred = false;
        for (Block *p : preds[b]) {
          if (!ownSeeded[p]) continue;
          if (!anyPred) {
            inO = ownOut[p];
            anyPred = true;
          } else {
            for (std::size_t i = 0; i < N; ++i)
              inO[i] = joinOwn(inO[i], ownOut[p][i]);
          }
          inL.insert(loanOut[p].begin(), loanOut[p].end());
        }
        if (anyPred && (!ownSeeded[b] || inO != ownIn[b] || inL != loanIn[b])) {
          ownIn[b] = std::move(inO);
          loanIn[b] = std::move(inL);
          ownSeeded[b] = true;
          changed = true;
        }
      }
      if (!ownSeeded[b]) continue;
      OwnVec outO = ownIn[b];
      LoanSet outL = loanIn[b];
      for (Operation &op : *b) stepOpState(op, outO, outL);
      if (auto gIt = collapsedGuards.find(b); gIt != collapsedGuards.end()) {
        if (auto aIt = allocIndex.find(gIt->second.first); aIt != allocIndex.end())
          outO[aIt->second] = OwnState::Freed;
      }
      if (outO != ownOut[b] || outL != loanOut[b]) {
        ownOut[b] = std::move(outO);
        loanOut[b] = std::move(outL);
        changed = true;
      }
    }
  }

  // 4. Compute exact slice liveness & active slice loans across the CFG so
  // every program point emits accurate `(slice_active (...))` snapshots.
  const std::size_t S = slices.size();
  using BitVec = std::vector<bool>;
  using SliceLoanVec = std::vector<std::set<std::size_t>>;
  std::map<Block *, BitVec> sliceLiveIn, sliceLiveOut;
  std::map<Block *, SliceLoanVec> sliceLoanIn, sliceLoanOut;
  if (S > 0) {
    for (Block *b : reachable) {
      sliceLiveIn[b] = BitVec(S, false);
      sliceLiveOut[b] = BitVec(S, false);
      sliceLoanIn[b] = SliceLoanVec(S);
      sliceLoanOut[b] = SliceLoanVec(S);
    }
    auto opUsesSlice = [&](Operation &op, BitVec &live) {
      for (Value v : op.getOperands()) {
        if (auto it = valToSliceIdx.find(v); it != valToSliceIdx.end())
          live[it->second] = true;
      }
      for (int64_t mid : getIntArrayAttr(&op, "metreon.slab_loan_member_ids")) {
        if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
          live[it->second] = true;
      }
    };
    bool sChanged = true;
    while (sChanged) {
      sChanged = false;
      for (Block *b : reachable) {
        BitVec out(S, false);
        for (Block *s : getSuccessors(b)) {
          if (!blockId.contains(s)) continue;
          const auto &sIn = sliceLiveIn[s];
          for (std::size_t i = 0; i < S; ++i) out[i] = out[i] || sIn[i];
        }
        BitVec in = out;
        for (auto it = b->rbegin(); it != b->rend(); ++it) {
          if (auto memAttr = it->getAttrOfType<IntegerAttr>("metreon.slab_member_id")) {
            if (auto sIt = memberToSliceIdx.find(memAttr.getInt());
                sIt != memberToSliceIdx.end())
              in[sIt->second] = false;
          }
          opUsesSlice(*it, in);
        }
        if (in != sliceLiveIn[b] || out != sliceLiveOut[b]) {
          sliceLiveIn[b] = std::move(in);
          sliceLiveOut[b] = std::move(out);
          sChanged = true;
        }
      }
    }

    auto stepSliceLoans = [&](Operation &op, SliceLoanVec &loans) {
      if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
        const std::size_t lid = internLife(acq.getValue());
        for (int64_t mid : getIntArrayAttr(&op, "metreon.slab_loan_member_ids")) {
          if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
            loans[it->second].insert(lid);
        }
      }
      if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
        const std::size_t lid = internLife(rel.getValue());
        for (auto &ls : loans) {
          if (lid == 0) ls.clear();
          else ls.erase(lid);
        }
      }
    };

    sChanged = true;
    while (sChanged) {
      sChanged = false;
      for (Block *b : reachable) {
        SliceLoanVec in(S);
        for (Block *p : preds[b]) {
          const auto &pOut = sliceLoanOut[p];
          for (std::size_t i = 0; i < S; ++i)
            in[i].insert(pOut[i].begin(), pOut[i].end());
        }
        SliceLoanVec out = in;
        for (Operation &op : *b) stepSliceLoans(op, out);
        if (in != sliceLoanIn[b] || out != sliceLoanOut[b]) {
          sliceLoanIn[b] = std::move(in);
          sliceLoanOut[b] = std::move(out);
          sChanged = true;
        }
      }
    }
  }

  // 5. Emit `(function <entry> (<init_live...>) (slabs (...)) (slices (...)) (blocks (...)))`.
  std::ostringstream out;
  out << "    (function " << blockId[entry] << " (";
  for (std::size_t i = 0; i < initLiveIds.size(); ++i) {
    if (i) out << " ";
    out << initLiveIds[i];
  }
  out << ")\n";

  // Slabs
  out << "      (slabs (";
  for (std::size_t i = 0; i < slabs.size(); ++i) {
    if (i) out << " ";
    const auto &sd = slabs[i];
    std::string budget = "none";
    if (!sd.isSymbolic) {
      if (sd.space == "gpu" && maxGpuSlabBytes)
        budget = "(some " + std::to_string(*maxGpuSlabBytes / 4) + ")";
      else if (sd.space == "host" && maxHostSlabBytes)
        budget = "(some " + std::to_string(*maxHostSlabBytes / 4) + ")";
    }
    out << "(slab " << sd.id << " " << sd.peakUnits << " " << budget << ")";
  }
  out << "))\n";

  // Slices
  out << "      (slices (";
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (i) out << " ";
    const auto &sl = slices[i];
    out << "(slice " << sl.sliceId << " " << sl.parentId << " "
        << sl.offsetUnits << " " << sl.sizeUnits << ")";
  }
  out << "))\n";

  // Blocks
  out << "      (blocks (\n";
  for (Block *b : reachable) {
    out << "        (block " << blockId[b] << " (";
    bool firstOwn = true;
    for (std::size_t i = 0; i < N; ++i) {
      if (ownIn[b][i] == OwnState::Unborn) continue;
      if (!firstOwn) out << " ";
      firstOwn = false;
      out << "(" << allocIds[i] << " " << ownStateAtom(ownIn[b][i]) << ")";
    }
    out << ") (";
    bool firstLoan = true;
    for (const auto &[aid, lid] : loanIn[b]) {
      if (!firstLoan) out << " ";
      firstLoan = false;
      out << "(" << aid << " " << lid << ")";
    }
    out << ") (";

    // Build per-op event sequence for block `b`.
    std::vector<std::string> events;
    SmallVector<Operation *> ops;
    for (Operation &op : *b) ops.push_back(&op);

    std::vector<BitVec> sliceLiveAfter;
    SliceLoanVec curSliceLoans;
    if (S > 0) {
      sliceLiveAfter.assign(ops.size(), sliceLiveOut[b]);
      BitVec cur = sliceLiveOut[b];
      for (std::size_t r = ops.size(); r > 0; --r) {
        const std::size_t idx = r - 1;
        sliceLiveAfter[idx] = cur;
        if (auto memAttr = ops[idx]->getAttrOfType<IntegerAttr>("metreon.slab_member_id")) {
          if (auto sIt = memberToSliceIdx.find(memAttr.getInt());
              sIt != memberToSliceIdx.end())
            cur[sIt->second] = false;
        }
        for (Value v : ops[idx]->getOperands()) {
          if (auto it = valToSliceIdx.find(v); it != valToSliceIdx.end())
            cur[it->second] = true;
        }
        for (int64_t mid : getIntArrayAttr(ops[idx], "metreon.slab_loan_member_ids")) {
          if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
            cur[it->second] = true;
        }
      }
      curSliceLoans = sliceLoanIn[b];
    }

    std::vector<int64_t> lastActiveSnapshot;
    auto emitActiveSnapshot = [&](const BitVec &live, const SliceLoanVec &loans) {
      if (S == 0) return;
      std::vector<int64_t> active;
      for (std::size_t i = 0; i < S; ++i) {
        if (live[i] || !loans[i].empty()) active.push_back(slices[i].sliceId);
      }
      if (active.size() < 2 || active == lastActiveSnapshot) return;
      lastActiveSnapshot = active;
      std::ostringstream ss;
      ss << "(slice_active (";
      for (std::size_t i = 0; i < active.size(); ++i) {
        if (i) ss << " ";
        ss << active[i];
      }
      ss << "))";
      events.push_back(ss.str());
    };

    if (S > 0) emitActiveSnapshot(sliceLiveIn[b], curSliceLoans);

    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
      Operation *op = ops[idx];

      if (S > 0) {
        BitVec atOp = sliceLiveAfter[idx];
        for (Value v : op->getOperands()) {
          if (auto it = valToSliceIdx.find(v); it != valToSliceIdx.end())
            atOp[it->second] = true;
        }
        for (int64_t mid : getIntArrayAttr(op, "metreon.slab_loan_member_ids")) {
          if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
            atOp[it->second] = true;
        }
        emitActiveSnapshot(atOp, curSliceLoans);
      }

      if (auto dropAttr = op->getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
        events.push_back("(free " + std::to_string(dropAttr.getInt()) + ")");
      } else {
        std::set<int64_t> usedAllocs;
        for (Value v : op->getOperands()) {
          if (auto it = valueToAlloc.find(v); it != valueToAlloc.end())
            usedAllocs.insert(it->second);
        }
        for (int64_t aid : usedAllocs) {
          events.push_back("(use " + std::to_string(aid) + ")");
        }
        if (auto idAttr = op->getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
          events.push_back("(alloc " + std::to_string(idAttr.getInt()) + ")");
        }
        for (int64_t mid : getIntArrayAttr(op, "metreon.moved_alloc_ids")) {
          events.push_back("(move " + std::to_string(mid) + ")");
        }
        if (auto acq = op->getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
          const std::size_t lid = internLife(acq.getValue());
          for (int64_t aid : getIntArrayAttr(op, "metreon.loan_alloc_ids")) {
            if (allocIndex.contains(aid))
              events.push_back("(loan_acq " + std::to_string(aid) + " " +
                               std::to_string(lid) + ")");
          }
        }
        if (auto rel = op->getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
          const std::size_t lid = internLife(rel.getValue());
          events.push_back("(loan_rel " + std::to_string(lid) + ")");
        }
      }

      if (S > 0) {
        if (auto acq = op->getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
          const std::size_t lid = internLife(acq.getValue());
          for (int64_t mid : getIntArrayAttr(op, "metreon.slab_loan_member_ids")) {
            if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
              curSliceLoans[it->second].insert(lid);
          }
        }
        if (auto rel = op->getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
          const std::size_t lid = internLife(rel.getValue());
          for (auto &ls : curSliceLoans) {
            if (lid == 0) ls.clear();
            else ls.erase(lid);
          }
        }
        emitActiveSnapshot(sliceLiveAfter[idx], curSliceLoans);
      }
    }

    if (auto gIt = collapsedGuards.find(b); gIt != collapsedGuards.end()) {
      events.push_back("(cond_free " + std::to_string(gIt->second.first) + ")");
    }

    for (std::size_t i = 0; i < events.size(); ++i) {
      if (i) out << " ";
      out << events[i];
    }
    out << ") (";

    const auto succs = getSuccessors(b);
    bool firstSucc = true;
    for (Block *s : succs) {
      if (!blockId.contains(s)) continue;
      if (!firstSucc) out << " ";
      firstSucc = false;
      out << blockId[s];
    }
    const bool isRet = !b->empty() && isa<func::ReturnOp>(b->getTerminator());
    out << ") " << (isRet ? "true" : "false") << ")\n";
  }
  out << "      )))\n";
  return out.str();
}

} // namespace

std::string exportCertifiedMemoryWitness(
    ModuleOp module,
    std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes) {
  std::ostringstream out;
  out << "(metreon_memory_witness_v1 (\n";
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    const std::string cert =
        exportFunctionMemoryCert(fn, maxGpuSlabBytes, maxHostSlabBytes);
    if (!cert.empty()) out << cert;
  }
  out << "))\n";
  return out.str();
}

verification::RocqCertificationResult certifyMLIRMemoryWithRocq(
    ModuleOp module,
    std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes) {
  const std::string witness =
      exportCertifiedMemoryWitness(module, maxGpuSlabBytes, maxHostSlabBytes);
  return verification::certifyMemoryWitnessWithRocq(witness);
}

void requireRocqMemoryCertification(
    ModuleOp module,
    std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes) {
  const auto res =
      certifyMLIRMemoryWithRocq(module, maxGpuSlabBytes, maxHostSlabBytes);
  if (!res.certified) {
    throw std::runtime_error(
        "Rocq certified memory-safety validator rejected elaborated MLIR module: " +
        res.validatorOutput);
  }
}

} // namespace metreon
