#include "metreon/MLIR/StaticArenaPlanner.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

constexpr int64_t kGpuAlignmentElems = 64;  // 64 * 4B = 256B CUDA/AMDGPU align
constexpr int64_t kHostAlignmentElems = 16; // 16 * 4B = 64B cache-line align
constexpr int64_t kTpuTileSublanes = 8;
constexpr int64_t kTpuTileLanes = 128;
constexpr int64_t kTpuVregTileElems = kTpuTileSublanes * kTpuTileLanes; // 1024
constexpr int64_t kTpuSmemAlignmentBytes = 64;

int64_t alignUp(int64_t value, int64_t alignment) {
  if (alignment <= 1 || value <= 0) return value;
  return ((value + alignment - 1) / alignment) * alignment;
}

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

int64_t getAllocElemBytes(Operation *op) {
  if (auto eb = op->getAttrOfType<IntegerAttr>("metreon.elem_bytes")) {
    if (eb.getInt() > 0) return eb.getInt();
  }
  if (op->getNumResults() == 1) {
    if (auto mr = dyn_cast<MemRefType>(op->getResult(0).getType())) {
      Type et = mr.getElementType();
      if (et.isIntOrFloat()) {
        const unsigned bits = et.getIntOrFloatBitWidth();
        if (bits >= 8) return static_cast<int64_t>(bits / 8);
      }
    }
  }
  return 4;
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

// Evaluates a simple static size expression as either:
//   - constant: base == nullptr, coeff == constant element count (> 0)
//   - symbolic linear: base != nullptr, coeff >= 1 meaning `coeff * base`
struct SizeExpr {
  Value base = nullptr; // nullptr => pure constant
  int64_t coeff = 0;    // constant element count OR positive multiplier
  bool valid = false;
};

int64_t computeAlignedAllocUnits(Operation *op, StringRef space,
                                 const SizeExpr &sz, int64_t elemBytes) {
  if (sz.base) return sz.coeff;
  if (space == "gpu") return alignUp(sz.coeff, kGpuAlignmentElems);
  if (space == "host") return alignUp(sz.coeff, kHostAlignmentElems);
  if (space == "tpu::vmem") {
    int64_t dtypeBytes = elemBytes;
    if (auto db = op->getAttrOfType<IntegerAttr>("metreon.dtype_bytes");
        db && db.getInt() > 0) {
      dtypeBytes = db.getInt();
    }
    SmallVector<int64_t> dims = getIntArrayAttr(op, "metreon.tile_shape");
    if (dims.empty()) {
      if (auto dense = op->getAttrOfType<DenseI64ArrayAttr>("metreon.tile_shape")) {
        for (int64_t d : dense.asArrayRef()) dims.push_back(d);
      }
    }
    int64_t alignedBytes = 0;
    if (dims.size() >= 2) {
      int64_t batch = 1;
      for (std::size_t k = 0; k + 2 < dims.size(); ++k) {
        if (dims[k] > 0) batch *= dims[k];
      }
      const int64_t rows = std::max<int64_t>(1, batch * dims[dims.size() - 2]);
      const int64_t cols = std::max<int64_t>(1, dims[dims.size() - 1]);
      alignedBytes = alignUp(rows, kTpuTileSublanes) *
                     alignUp(cols, kTpuTileLanes) * dtypeBytes;
    } else {
      const int64_t rawBytes = sz.coeff * elemBytes;
      const int64_t elemCount =
          std::max<int64_t>(1, (rawBytes + dtypeBytes - 1) / dtypeBytes);
      alignedBytes = alignUp(elemCount, kTpuVregTileElems) * dtypeBytes;
    }
    return std::max<int64_t>(sz.coeff, (alignedBytes + elemBytes - 1) / elemBytes);
  }
  if (space == "tpu::smem") {
    const int64_t alignedBytes =
        alignUp(sz.coeff * elemBytes, kTpuSmemAlignmentBytes);
    return std::max<int64_t>(sz.coeff, (alignedBytes + elemBytes - 1) / elemBytes);
  }
  return sz.coeff;
}

SizeExpr analyzeSizeExpr(Value v) {
  if (!v) return {};
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) {
      const int64_t val = ia.getInt();
      if (val > 0) return {nullptr, val, true};
    }
    return {};
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    SizeExpr lhs = analyzeSizeExpr(mul.getLhs());
    SizeExpr rhs = analyzeSizeExpr(mul.getRhs());
    if (lhs.valid && rhs.valid) {
      if (!lhs.base && !rhs.base) {
        return {nullptr, lhs.coeff * rhs.coeff, true};
      }
      if (!lhs.base && rhs.base) {
        return {rhs.base, lhs.coeff * rhs.coeff, true};
      }
      if (lhs.base && !rhs.base) {
        return {lhs.base, lhs.coeff * rhs.coeff, true};
      }
    }
    return {};
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>()) {
    SizeExpr lhs = analyzeSizeExpr(add.getLhs());
    SizeExpr rhs = analyzeSizeExpr(add.getRhs());
    if (lhs.valid && rhs.valid && lhs.base == rhs.base) {
      return {lhs.base, lhs.coeff + rhs.coeff, true};
    }
    return {};
  }
  // Treat any dominating runtime index SSA value (e.g., function argument `n`)
  // as `1 * v`.
  return {v, 1, true};
}

Value materializeUnits(OpBuilder &b, Location loc, Value symbolicBase,
                       int64_t units) {
  Value cUnits =
      b.create<arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(units));
  if (!symbolicBase) return cUnits;
  if (units == 0) return cUnits;
  if (units == 1) return symbolicBase;
  return b.create<arith::MulIOp>(loc, symbolicBase, cUnits);
}

struct MemberAlloc {
  int64_t allocId = -1;
  Operation *allocOp = nullptr;
  SymbolRefAttr contextAttr;
  int64_t elemBytes = 4;
  std::string space;
  std::string lifetime;
  int64_t scopeId = 0;
  SizeExpr size;
  int64_t alignedUnits = 0;
  int64_t offsetUnits = 0;
  SmallVector<Operation *> dropOps;
};

// Returns true if `block` is part of a natural loop backedge relative to `entry`
// (i.e., `block` can reach itself along a non-empty CFG cycle that does not
// exit `scopeId`). Allocations inside loops that re-execute per iteration are
// kept on per-iteration drops rather than merged into an outer slab.
bool isInsideLoopWithinScope(Block *target, int64_t scopeId) {
  std::set<Block *> visited;
  SmallVector<Block *> worklist;
  for (Block *succ : target->getSuccessors()) {
    worklist.push_back(succ);
    visited.insert(succ);
  }
  for (std::size_t i = 0; i < worklist.size(); ++i) {
    Block *curr = worklist[i];
    if (curr == target) return true;
    // Do not walk outside `scopeId`.
    if (scopeId != 0 && !curr->empty()) {
      auto sc = getIntArrayAttr(curr->getTerminator(), "metreon.block_scopes");
      if (std::find(sc.begin(), sc.end(), scopeId) == sc.end()) continue;
    }
    for (Block *succ : curr->getSuccessors()) {
      if (visited.insert(succ).second) worklist.push_back(succ);
    }
  }
  return false;
}

// Plan and rewrite all eligible static slabs in one `func::FuncOp`.
LogicalResult planFunctionSlabs(func::FuncOp fn,
                                std::vector<SlabPlanSummary> *outSummaries) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  // Gather all existing alloc_ids (so new slab IDs never collide), moved IDs,
  // and drop-flagged IDs.
  int64_t maxAllocId = 0;
  std::set<int64_t> movedIds;
  std::set<int64_t> flaggedIds;
  std::map<int64_t, SmallVector<Operation *>> dropsByAlloc;

  if (auto paramArr = fn->getAttrOfType<ArrayAttr>("metreon.owned_param_allocs")) {
    for (Attribute a : paramArr) {
      if (auto d = dyn_cast<DictionaryAttr>(a)) {
        if (auto id = d.getAs<IntegerAttr>("alloc_id"))
          maxAllocId = std::max(maxAllocId, id.getInt());
      }
    }
  }
  fn.walk([&](Operation *op) {
    if (auto id = op->getAttrOfType<IntegerAttr>("metreon.alloc_id"))
      maxAllocId = std::max(maxAllocId, id.getInt());
    for (int64_t m : getIntArrayAttr(op, "metreon.moved_alloc_ids"))
      movedIds.insert(m);
    if (auto f = op->getAttrOfType<IntegerAttr>("metreon.drop_flag_alloc_id"))
      flaggedIds.insert(f.getInt());
    if (auto d = op->getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id"))
      dropsByAlloc[d.getInt()].push_back(op);
  });

  // Collect candidate non-escaping allocs grouped by `(scopeId, space, resultType, baseValue)`.
  struct GroupKey {
    int64_t scopeId;
    std::string space;
    Type resultType;
    Value symbolicBase;
    bool operator<(const GroupKey &o) const {
      if (scopeId != o.scopeId) return scopeId < o.scopeId;
      if (space != o.space) return space < o.space;
      if (resultType.getAsOpaquePointer() != o.resultType.getAsOpaquePointer())
        return resultType.getAsOpaquePointer() <
               o.resultType.getAsOpaquePointer();
      return symbolicBase.getAsOpaquePointer() <
             o.symbolicBase.getAsOpaquePointer();
    }
  };

  std::map<GroupKey, std::vector<MemberAlloc>> groups;
  fn.walk([&](Operation *op) {
    SymbolRefAttr ctxAttr;
    if (auto hi = dyn_cast<HostIntrinsicOp>(op)) ctxAttr = hi.getContextAttr();
    else if (auto ti = dyn_cast<TpuIntrinsicOp>(op)) ctxAttr = ti.getContextAttr();
    else return;

    if (op->hasAttr("metreon.is_static_slab")) return;
    if (auto pol = op->getAttrOfType<StringAttr>("metreon.alloc_policy")) {
      if (pol.getValue() == "scoped_drop" || pol.getValue() == "dry_run") return;
    }
    auto idAttr = op->getAttrOfType<IntegerAttr>("metreon.alloc_id");
    auto spaceAttr = op->getAttrOfType<StringAttr>("metreon.alloc_space");
    auto scopeAttr = op->getAttrOfType<IntegerAttr>("metreon.scope_id");
    if (!idAttr || !spaceAttr || op->getNumOperands() != 1 ||
        op->getNumResults() != 1)
      return;
    const int64_t aid = idAttr.getInt();
    if (movedIds.contains(aid) || flaggedIds.contains(aid)) return;
    const int64_t scopeId = scopeAttr ? scopeAttr.getInt() : 0;
    if (isInsideLoopWithinScope(op->getBlock(), scopeId)) return;

    SizeExpr sz = analyzeSizeExpr(op->getOperand(0));
    if (!sz.valid || sz.coeff <= 0) return;

    const std::string space = spaceAttr.getValue().str();
    if (space != "gpu" && space != "host" && space != "tpu::vmem" &&
        space != "tpu::smem")
      return;

    const int64_t elemBytes = getAllocElemBytes(op);
    const int64_t aligned = computeAlignedAllocUnits(op, space, sz, elemBytes);
    MemberAlloc member;
    member.allocId = aid;
    member.allocOp = op;
    member.contextAttr = ctxAttr;
    member.elemBytes = elemBytes;
    member.space = space;
    if (auto l = op->getAttrOfType<StringAttr>("metreon.lifetime"))
      member.lifetime = l.getValue().str();
    member.scopeId = scopeId;
    member.size = sz;
    member.alignedUnits = aligned;
    if (auto dIt = dropsByAlloc.find(aid); dIt != dropsByAlloc.end())
      member.dropOps = dIt->second;
    groups[{scopeId, space, op->getResult(0).getType(), sz.base}].push_back(
        std::move(member));
  });

  DominanceInfo domInfo(fn);
  bool anySlabCreated = false;

  for (auto &[key, members] : groups) {
    if (members.size() < 2) continue;

    // Require the first member's block to dominate all other members (and the
    // symbolic size base, if any, to dominate that insertion point).
    Operation *firstAllocOp = members.front().allocOp;
    bool dominatesAll = true;
    for (auto &m : members) {
      if (!domInfo.dominates(firstAllocOp->getBlock(), m.allocOp->getBlock())) {
        dominatesAll = false;
        break;
      }
      if (firstAllocOp->getBlock() == m.allocOp->getBlock() &&
          m.allocOp->isBeforeInBlock(firstAllocOp)) {
        firstAllocOp = m.allocOp;
      }
    }
    if (!dominatesAll) continue;
    if (key.symbolicBase) {
      if (Operation *baseDef = key.symbolicBase.getDefiningOp()) {
        if (!domInfo.properlyDominates(baseDef, firstAllocOp)) continue;
      }
    }

    const std::size_t M = members.size();
    std::map<int64_t, std::size_t> memberIdx;
    llvm::DenseMap<Value, std::size_t> valToMember;
    SmallVector<Operation *> sliceInsertPoints(M, nullptr);
    for (std::size_t i = 0; i < M; ++i) {
      memberIdx[members[i].allocId] = i;
      valToMember[members[i].allocOp->getResult(0)] = i;
      // Find nearest common dominating block of all non-drop uses.
      Block *ncaBlock = nullptr;
      for (Operation *user : members[i].allocOp->getResult(0).getUsers()) {
        if (user->hasAttr("metreon.dropped_alloc_id")) continue;
        Block *uBlock = user->getBlock();
        ncaBlock = ncaBlock ? domInfo.findNearestCommonDominator(ncaBlock, uBlock)
                            : uBlock;
      }
      if (!ncaBlock ||
          !domInfo.dominates(firstAllocOp->getBlock(), ncaBlock) ||
          isInsideLoopWithinScope(ncaBlock, key.scopeId)) {
        sliceInsertPoints[i] = members[i].allocOp;
      } else {
        Operation *earliest = ncaBlock->getTerminator();
        for (Operation *user : members[i].allocOp->getResult(0).getUsers()) {
          if (user->hasAttr("metreon.dropped_alloc_id")) continue;
          if (user->getBlock() == ncaBlock && user->isBeforeInBlock(earliest)) {
            earliest = user;
          }
        }
        Value cnt = members[i].allocOp->getOperand(0);
        if (Operation *cntDef = cnt.getDefiningOp();
            cntDef && !domInfo.properlyDominates(cntDef, earliest)) {
          sliceInsertPoints[i] = members[i].allocOp;
        } else {
          sliceInsertPoints[i] = earliest;
        }
      }
    }

    // Build CFG-wide interference graph over true `[sliceInsertPoint .. max(last_use, last_loan)]`
    // using backward value liveness + forward may-active async loans.
    using BitVec = SmallVector<bool>;
    using LoanVec = SmallVector<std::set<std::string>>;
    llvm::DenseMap<Block *, BitVec> liveIn, liveOut;
    llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
    for (Block &b : fn.getBody()) {
      liveIn[&b] = BitVec(M, false);
      liveOut[&b] = BitVec(M, false);
      loanIn[&b] = LoanVec(M);
      loanOut[&b] = LoanVec(M);
    }

    auto opUsesMember = [&](Operation &op, BitVec &live) {
      if (op.hasAttr("metreon.dropped_alloc_id")) return;
      for (Value v : op.getOperands()) {
        if (auto it = valToMember.find(v); it != valToMember.end())
          live[it->second] = true;
      }
      for (int64_t lid : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
        if (auto it = memberIdx.find(lid); it != memberIdx.end())
          live[it->second] = true;
      }
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        BitVec outL(M, false);
        for (Block *succ : b.getSuccessors()) {
          const auto &sIn = liveIn[succ];
          for (std::size_t i = 0; i < M; ++i) outL[i] = outL[i] || sIn[i];
        }
        BitVec inL = outL;
        for (auto it = b.rbegin(); it != b.rend(); ++it) {
          Operation *op = &*it;
          opUsesMember(*op, inL);
          for (std::size_t i = 0; i < M; ++i) {
            if (sliceInsertPoints[i] == op) inL[i] = false;
          }
        }
        if (inL != liveIn[&b] || outL != liveOut[&b]) {
          liveIn[&b] = std::move(inL);
          liveOut[&b] = std::move(outL);
          changed = true;
        }
      }
    }

    auto stepLoans = [&](Operation &op, LoanVec &loans) {
      if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
        for (int64_t lid : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
          if (auto it = memberIdx.find(lid); it != memberIdx.end())
            loans[it->second].insert(acq.getValue().str());
        }
      }
      if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
        for (auto &ls : loans) {
          eraseMatchingLoans(ls, rel.getValue());
        }
      }
    };

    changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        LoanVec inLoan(M);
        for (Block *pred : b.getPredecessors()) {
          const auto &pLoan = loanOut[pred];
          for (std::size_t i = 0; i < M; ++i)
            inLoan[i].insert(pLoan[i].begin(), pLoan[i].end());
        }
        LoanVec outLoan = inLoan;
        for (Operation &op : b) stepLoans(op, outLoan);
        if (inLoan != loanIn[&b] || outLoan != loanOut[&b]) {
          loanIn[&b] = std::move(inLoan);
          loanOut[&b] = std::move(outLoan);
          changed = true;
        }
      }
    }

    std::vector<std::set<std::size_t>> interferes(M);
    auto recordCliques = [&](const BitVec &live, const LoanVec &loans) {
      SmallVector<std::size_t> active;
      for (std::size_t i = 0; i < M; ++i) {
        if (live[i] || !loans[i].empty()) active.push_back(i);
      }
      for (std::size_t a = 0; a < active.size(); ++a) {
        for (std::size_t b = a + 1; b < active.size(); ++b) {
          interferes[active[a]].insert(active[b]);
          interferes[active[b]].insert(active[a]);
        }
      }
    };

    for (Block &b : fn.getBody()) {
      SmallVector<Operation *> ops;
      for (Operation &op : b) ops.push_back(&op);
      SmallVector<BitVec> liveAfter(ops.size(), liveOut[&b]);
      {
        BitVec cur = liveOut[&b];
        for (std::size_t r = ops.size(); r > 0; --r) {
          const std::size_t idx = r - 1;
          liveAfter[idx] = cur;
          opUsesMember(*ops[idx], cur);
          for (std::size_t i = 0; i < M; ++i) {
            if (sliceInsertPoints[i] == ops[idx]) cur[i] = false;
          }
        }
      }
      LoanVec loans = loanIn[&b];
      recordCliques(liveIn[&b], loans);
      for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        BitVec atOp = liveAfter[idx];
        opUsesMember(*ops[idx], atOp);
        recordCliques(atOp, loans);
        stepLoans(*ops[idx], loans);
        recordCliques(liveAfter[idx], loans);
      }
    }

    // Greedy first-fit interval coloring (largest buffers placed first).
    std::vector<std::size_t> order(M);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return members[a].alignedUnits > members[b].alignedUnits;
    });

    std::vector<bool> placed(M, false);
    int64_t peakUnits = 0;
    int64_t naiveUnits = 0;
    for (std::size_t i : order) {
      naiveUnits += members[i].alignedUnits;
      std::vector<std::pair<int64_t, int64_t>> blocked;
      for (std::size_t nb : interferes[i]) {
        if (!placed[nb]) continue;
        blocked.push_back(
            {members[nb].offsetUnits,
             members[nb].offsetUnits + members[nb].alignedUnits});
      }
      std::sort(blocked.begin(), blocked.end());
      int64_t candidate = 0;
      const int64_t sz = members[i].alignedUnits;
      for (const auto &[bStart, bEnd] : blocked) {
        if (candidate + sz <= bStart) break;
        candidate = std::max(candidate, bEnd);
      }
      members[i].offsetUnits = candidate;
      placed[i] = true;
      peakUnits = std::max(peakUnits, candidate + sz);
    }

    // Emit the single static slab allocation right before `firstAllocOp`.
    OpBuilder builder(fn.getContext());
    builder.setInsertionPoint(firstAllocOp);
    const Location slabLoc = firstAllocOp->getLoc();
    Value peakVal = materializeUnits(builder, slabLoc, key.symbolicBase, peakUnits);
    const bool isTpuSpace = StringRef(key.space).starts_with("tpu::");
    StringRef allocKind = "host::alloc";
    StringRef sliceKind = "host::slab_slice";
    if (key.space == "gpu") {
      allocKind = "gpu::alloc";
      sliceKind = "gpu::slab_slice";
    } else if (key.space == "tpu::vmem") {
      allocKind = "tpu::alloc_vmem";
      sliceKind = "tpu::vmem_slab_slice";
    } else if (key.space == "tpu::smem") {
      allocKind = "tpu::alloc_smem";
      sliceKind = "tpu::smem_slab_slice";
    }
    const auto slabCtx = members.front().contextAttr;
    const Type memrefTy = members.front().allocOp->getResult(0).getType();
    const StringRef intrinsicOpName =
        isTpuSpace ? TpuIntrinsicOp::getOperationName()
                   : HostIntrinsicOp::getOperationName();

    OperationState slabState(slabLoc, intrinsicOpName);
    slabState.addAttribute("kind", builder.getStringAttr(allocKind));
    slabState.addAttribute("context", slabCtx);
    slabState.addOperands(peakVal);
    slabState.addTypes(memrefTy);
    Operation *slabOp = builder.create(slabState);

    const int64_t slabAllocId = ++maxAllocId;
    slabOp->setAttr("metreon.alloc_id", builder.getI64IntegerAttr(slabAllocId));
    slabOp->setAttr("metreon.alloc_space", builder.getStringAttr(key.space));
    slabOp->setAttr("metreon.scope_id", builder.getI64IntegerAttr(key.scopeId));
    slabOp->setAttr("metreon.elem_bytes",
                    builder.getI64IntegerAttr(members.front().elemBytes));
    if (!members.front().lifetime.empty())
      slabOp->setAttr("metreon.lifetime",
                      builder.getStringAttr(members.front().lifetime));
    slabOp->setAttr("metreon.is_static_slab", builder.getUnitAttr());
    slabOp->setAttr("metreon.slab_peak_units", builder.getI64IntegerAttr(peakUnits));
    slabOp->setAttr("metreon.slab_naive_units", builder.getI64IntegerAttr(naiveUnits));
    slabOp->setAttr("metreon.slab_is_symbolic",
                    builder.getBoolAttr(key.symbolicBase != nullptr));

    Value slabHandle = slabOp->getResult(0);

    // Replace each member's `alloc` with `slab_slice(slab, off, size)` placed
    // at its dominating `sliceInsertPoints[i]` right before its first use.
    for (std::size_t i = 0; i < M; ++i) {
      auto &m = members[i];
      builder.setInsertionPoint(sliceInsertPoints[i]);
      Value offVal =
          materializeUnits(builder, m.allocOp->getLoc(), key.symbolicBase,
                           m.offsetUnits);
      Value countVal = m.allocOp->getOperand(0);
      OperationState sliceState(m.allocOp->getLoc(), intrinsicOpName);
      sliceState.addAttribute("kind", builder.getStringAttr(sliceKind));
      sliceState.addAttribute("context", m.contextAttr);
      sliceState.addOperands(ValueRange{slabHandle, offVal, countVal});
      sliceState.addTypes(memrefTy);
      Operation *sliceOp = builder.create(sliceState);
      sliceOp->setAttr("metreon.slab_parent_alloc_id",
                       builder.getI64IntegerAttr(slabAllocId));
      sliceOp->setAttr("metreon.slab_member_id",
                       builder.getI64IntegerAttr(m.allocId));
      sliceOp->setAttr("metreon.slab_offset_units",
                       builder.getI64IntegerAttr(m.offsetUnits));
      sliceOp->setAttr("metreon.slab_size_units",
                       builder.getI64IntegerAttr(m.alignedUnits));
      if (auto ts = m.allocOp->getAttr("metreon.tile_shape"))
        sliceOp->setAttr("metreon.tile_shape", ts);
      if (auto db = m.allocOp->getAttr("metreon.dtype_bytes"))
        sliceOp->setAttr("metreon.dtype_bytes", db);
      m.allocOp->getResult(0).replaceAllUsesWith(sliceOp->getResult(0));
    }

    // Rewrite `metreon.loan_alloc_ids` referencing any packed member to also
    // loan the parent `slabAllocId` (while preserving member IDs for
    // `verifyStaticSlabDisjointness`!).
    fn.walk([&](Operation *op) {
      auto ids = getIntArrayAttr(op, "metreon.loan_alloc_ids");
      if (ids.empty()) return;
      SmallVector<int64_t> memberLoans;
      bool touchesSlab = false;
      for (int64_t id : ids) {
        if (memberIdx.contains(id)) {
          touchesSlab = true;
          memberLoans.push_back(id);
        }
      }
      if (!touchesSlab) return;
      SmallVector<Attribute> updatedLoans;
      for (int64_t id : ids) {
        if (!memberIdx.contains(id))
          updatedLoans.push_back(builder.getI64IntegerAttr(id));
      }
      updatedLoans.push_back(builder.getI64IntegerAttr(slabAllocId));
      op->setAttr("metreon.loan_alloc_ids", builder.getArrayAttr(updatedLoans));

      SmallVector<Attribute> existingMemberLoans;
      for (int64_t mid : getIntArrayAttr(op, "metreon.slab_loan_member_ids"))
        existingMemberLoans.push_back(builder.getI64IntegerAttr(mid));
      for (int64_t mid : memberLoans)
        existingMemberLoans.push_back(builder.getI64IntegerAttr(mid));
      op->setAttr("metreon.slab_loan_member_ids",
                  builder.getArrayAttr(existingMemberLoans));
    });

    // Erase individual member drops and original member allocs.
    for (auto &m : members) {
      for (Operation *dropOp : m.dropOps) dropOp->erase();
      m.allocOp->erase();
    }

    anySlabCreated = true;
    if (outSummaries) {
      outSummaries->push_back(SlabPlanSummary{
          fn.getName().str(),
          key.space,
          key.scopeId,
          slabAllocId,
          key.symbolicBase != nullptr,
          peakUnits,
          naiveUnits,
          M});
    }
  }

  (void)anySlabCreated;
  return success();
}

// EFF-2: Assign interval-colored non-overlapping offsets inside caller-owned
// backing spans for `PreallocatedRingPool` (`metreon.ring_pool_member_id`) with
// zero `gpu::alloc` / `gpu::free` calls!
LogicalResult planFunctionRingPools(func::FuncOp fn,
                                    std::vector<SlabPlanSummary> *outSummaries) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  struct RingSlice {
    int64_t memberId = -1;
    int64_t scopeId = 0;
    std::string space;
    HostIntrinsicOp sliceOp;
    Value backing;
    SizeExpr size;
    int64_t alignedUnits = 0;
    int64_t offsetUnits = 0;
  };
  struct RingGroupKey {
    int64_t scopeId;
    Value backing;
    Value symbolicBase;
    bool operator<(const RingGroupKey &o) const {
      if (scopeId != o.scopeId) return scopeId < o.scopeId;
      if (backing.getAsOpaquePointer() != o.backing.getAsOpaquePointer())
        return backing.getAsOpaquePointer() < o.backing.getAsOpaquePointer();
      return symbolicBase.getAsOpaquePointer() < o.symbolicBase.getAsOpaquePointer();
    }
  };

  std::map<RingGroupKey, std::vector<RingSlice>> groups;
  fn.walk([&](HostIntrinsicOp op) {
    auto memAttr = op->getAttrOfType<IntegerAttr>("metreon.ring_pool_member_id");
    auto scAttr = op->getAttrOfType<IntegerAttr>("metreon.ring_pool_scope_id");
    auto spAttr = op->getAttrOfType<StringAttr>("metreon.alloc_space");
    if (!memAttr || !scAttr || !spAttr || op.getInputs().size() != 3 ||
        op.getNumResults() != 1)
      return;
    SizeExpr sz = analyzeSizeExpr(op.getInputs()[2]);
    if (!sz.valid || sz.coeff <= 0) return;
    const std::string space = spAttr.getValue().str();
    const int64_t aligned =
        sz.base ? sz.coeff
                : alignUp(sz.coeff, space == "gpu" ? kGpuAlignmentElems
                                                   : kHostAlignmentElems);
    RingSlice rs{memAttr.getInt(), scAttr.getInt(), space, op,
                 op.getInputs()[0], sz, aligned, 0};
    groups[{rs.scopeId, rs.backing, sz.base}].push_back(std::move(rs));
  });

  OpBuilder builder(fn.getContext());
  for (auto &[key, members] : groups) {
    const std::size_t M = members.size();
    std::map<int64_t, std::size_t> memberIdx;
    llvm::DenseMap<Value, std::size_t> valToMember;
    for (std::size_t i = 0; i < M; ++i) {
      memberIdx[members[i].memberId] = i;
      valToMember[members[i].sliceOp.getResult(0)] = i;
    }

    using BitVec = SmallVector<bool>;
    using LoanVec = SmallVector<std::set<std::string>>;
    llvm::DenseMap<Block *, BitVec> liveIn, liveOut;
    llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
    for (Block &b : fn.getBody()) {
      liveIn[&b] = BitVec(M, false);
      liveOut[&b] = BitVec(M, false);
      loanIn[&b] = LoanVec(M);
      loanOut[&b] = LoanVec(M);
    }

    auto opUses = [&](Operation &op, BitVec &live) {
      for (Value v : op.getOperands()) {
        if (auto it = valToMember.find(v); it != valToMember.end())
          live[it->second] = true;
      }
      for (int64_t mid : getIntArrayAttr(&op, "metreon.ring_pool_loan_member_ids")) {
        if (auto it = memberIdx.find(mid); it != memberIdx.end())
          live[it->second] = true;
      }
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        BitVec outL(M, false);
        for (Block *succ : b.getSuccessors()) {
          const auto &sIn = liveIn[succ];
          for (std::size_t i = 0; i < M; ++i) outL[i] = outL[i] || sIn[i];
        }
        BitVec inL = outL;
        for (auto it = b.rbegin(); it != b.rend(); ++it) {
          Operation *op = &*it;
          opUses(*op, inL);
          if (auto mA = op->getAttrOfType<IntegerAttr>("metreon.ring_pool_member_id")) {
            if (auto mIt = memberIdx.find(mA.getInt()); mIt != memberIdx.end())
              inL[mIt->second] = false;
          }
        }
        if (inL != liveIn[&b] || outL != liveOut[&b]) {
          liveIn[&b] = std::move(inL);
          liveOut[&b] = std::move(outL);
          changed = true;
        }
      }
    }

    auto stepLoans = [&](Operation &op, LoanVec &loans) {
      if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
        for (int64_t mid : getIntArrayAttr(&op, "metreon.ring_pool_loan_member_ids")) {
          if (auto it = memberIdx.find(mid); it != memberIdx.end())
            loans[it->second].insert(acq.getValue().str());
        }
      }
      if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
        for (auto &ls : loans) {
          eraseMatchingLoans(ls, rel.getValue());
        }
      }
    };

    changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        LoanVec inLoan(M);
        for (Block *pred : b.getPredecessors()) {
          const auto &pLoan = loanOut[pred];
          for (std::size_t i = 0; i < M; ++i)
            inLoan[i].insert(pLoan[i].begin(), pLoan[i].end());
        }
        LoanVec outLoan = inLoan;
        for (Operation &op : b) stepLoans(op, outLoan);
        if (inLoan != loanIn[&b] || outLoan != loanOut[&b]) {
          loanIn[&b] = std::move(inLoan);
          loanOut[&b] = std::move(outLoan);
          changed = true;
        }
      }
    }

    std::vector<std::set<std::size_t>> interferes(M);
    auto recordCliques = [&](const BitVec &live, const LoanVec &loans) {
      SmallVector<std::size_t> active;
      for (std::size_t i = 0; i < M; ++i) {
        if (live[i] || !loans[i].empty()) active.push_back(i);
      }
      for (std::size_t a = 0; a < active.size(); ++a) {
        for (std::size_t b = a + 1; b < active.size(); ++b) {
          interferes[active[a]].insert(active[b]);
          interferes[active[b]].insert(active[a]);
        }
      }
    };

    for (Block &b : fn.getBody()) {
      SmallVector<Operation *> ops;
      for (Operation &op : b) ops.push_back(&op);
      SmallVector<BitVec> liveAfter(ops.size(), liveOut[&b]);
      {
        BitVec cur = liveOut[&b];
        for (std::size_t r = ops.size(); r > 0; --r) {
          const std::size_t idx = r - 1;
          liveAfter[idx] = cur;
          opUses(*ops[idx], cur);
          if (auto mA = ops[idx]->getAttrOfType<IntegerAttr>("metreon.ring_pool_member_id")) {
            if (auto mIt = memberIdx.find(mA.getInt()); mIt != memberIdx.end())
              cur[mIt->second] = false;
          }
        }
      }
      LoanVec loans = loanIn[&b];
      recordCliques(liveIn[&b], loans);
      for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        BitVec atOp = liveAfter[idx];
        opUses(*ops[idx], atOp);
        recordCliques(atOp, loans);
        stepLoans(*ops[idx], loans);
        recordCliques(liveAfter[idx], loans);
      }
    }

    std::vector<std::size_t> order(M);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return members[a].alignedUnits > members[b].alignedUnits;
    });

    std::vector<bool> placed(M, false);
    int64_t peakUnits = 0, naiveUnits = 0;
    for (std::size_t i : order) {
      naiveUnits += members[i].alignedUnits;
      std::vector<std::pair<int64_t, int64_t>> blocked;
      for (std::size_t nb : interferes[i]) {
        if (!placed[nb]) continue;
        blocked.push_back({members[nb].offsetUnits,
                           members[nb].offsetUnits + members[nb].alignedUnits});
      }
      std::sort(blocked.begin(), blocked.end());
      int64_t cand = 0;
      const int64_t sz = members[i].alignedUnits;
      for (const auto &[bs, be] : blocked) {
        if (cand + sz <= bs) break;
        cand = std::max(cand, be);
      }
      members[i].offsetUnits = cand;
      placed[i] = true;
      peakUnits = std::max(peakUnits, cand + sz);
    }

    for (auto &m : members) {
      builder.setInsertionPoint(m.sliceOp);
      Value offVal =
          materializeUnits(builder, m.sliceOp.getLoc(), key.symbolicBase,
                           m.offsetUnits);
      m.sliceOp->setOperand(1, offVal);
      m.sliceOp->setAttr("metreon.ring_pool_offset_units",
                         builder.getI64IntegerAttr(m.offsetUnits));
      m.sliceOp->setAttr("metreon.ring_pool_size_units",
                         builder.getI64IntegerAttr(m.alignedUnits));
      m.sliceOp->setAttr("metreon.ring_pool_peak_units",
                         builder.getI64IntegerAttr(peakUnits));
    }

    if (outSummaries) {
      outSummaries->push_back(SlabPlanSummary{
          fn.getName().str(),
          members.front().space + "_ring_pool",
          key.scopeId,
          -1,
          key.symbolicBase != nullptr,
          peakUnits,
          naiveUnits,
          M});
    }
  }
  return success();
}

// EFF-2: `PeakMemoryDryRun` — computes exact interval-colored peak VRAM/RAM
// bytes statically and erases all dry-run allocations & GPU driver calls so the
// driver runs as a zero-GPU-alloc dry-run!
LogicalResult planFunctionDryRuns(func::FuncOp fn,
                                  std::vector<SlabPlanSummary> *outSummaries) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  struct DryAlloc {
    int64_t allocId = -1;
    int64_t scopeId = 0;
    std::string space;
    HostIntrinsicOp allocOp;
    SizeExpr size;
    int64_t alignedUnits = 0;
  };
  struct DryGroupKey {
    int64_t scopeId;
    std::string space;
    Value symbolicBase;
    bool operator<(const DryGroupKey &o) const {
      if (scopeId != o.scopeId) return scopeId < o.scopeId;
      if (space != o.space) return space < o.space;
      return symbolicBase.getAsOpaquePointer() < o.symbolicBase.getAsOpaquePointer();
    }
  };

  std::map<DryGroupKey, std::vector<DryAlloc>> groups;
  std::set<int64_t> dryAllocIds;
  llvm::DenseSet<Value> dryValues;

  fn.walk([&](HostIntrinsicOp op) {
    auto pol = op->getAttrOfType<StringAttr>("metreon.alloc_policy");
    if (!pol || pol.getValue() != "dry_run") return;
    auto idAttr = op->getAttrOfType<IntegerAttr>("metreon.alloc_id");
    auto spAttr = op->getAttrOfType<StringAttr>("metreon.alloc_space");
    auto scAttr = op->getAttrOfType<IntegerAttr>("metreon.scope_id");
    if (!idAttr || !spAttr || op.getInputs().size() != 1 || op.getNumResults() != 1)
      return;
    SizeExpr sz = analyzeSizeExpr(op.getInputs()[0]);
    if (!sz.valid || sz.coeff <= 0) return;
    const std::string space = spAttr.getValue().str();
    const int64_t aligned =
        sz.base ? sz.coeff
                : alignUp(sz.coeff, space == "gpu" ? kGpuAlignmentElems
                                                   : kHostAlignmentElems);
    DryAlloc da{idAttr.getInt(), scAttr ? scAttr.getInt() : 0, space, op, sz, aligned};
    dryAllocIds.insert(da.allocId);
    dryValues.insert(op.getResult(0));
    groups[{da.scopeId, space, sz.base}].push_back(std::move(da));
  });

  if (dryAllocIds.empty()) return success();

  DominanceInfo domInfo(fn);
  OpBuilder builder(fn.getContext());
  int64_t totalGpuPeakBytes = 0, totalGpuNaiveBytes = 0;
  int64_t totalHostPeakBytes = 0, totalHostNaiveBytes = 0;
  bool anyGpuDryRun = false, anyHostDryRun = false;

  for (auto &[key, members] : groups) {
    const std::size_t M = members.size();
    std::map<int64_t, std::size_t> memberIdx;
    llvm::DenseMap<Value, std::size_t> valToMember;
    SmallVector<Operation *> firstUsePoints(M, nullptr);
    for (std::size_t i = 0; i < M; ++i) {
      memberIdx[members[i].allocId] = i;
      valToMember[members[i].allocOp.getResult(0)] = i;
      Block *ncaBlock = nullptr;
      for (Operation *user : members[i].allocOp.getResult(0).getUsers()) {
        if (user->hasAttr("metreon.dropped_alloc_id")) continue;
        Block *uBlock = user->getBlock();
        ncaBlock = ncaBlock ? domInfo.findNearestCommonDominator(ncaBlock, uBlock) : uBlock;
      }
      if (!ncaBlock || isInsideLoopWithinScope(ncaBlock, key.scopeId)) {
        firstUsePoints[i] = members[i].allocOp.getOperation();
      } else {
        Operation *earliest = ncaBlock->getTerminator();
        for (Operation *user : members[i].allocOp.getResult(0).getUsers()) {
          if (user->hasAttr("metreon.dropped_alloc_id")) continue;
          if (user->getBlock() == ncaBlock && user->isBeforeInBlock(earliest)) {
            earliest = user;
          }
        }
        firstUsePoints[i] = earliest;
      }
    }

    // Compute loan-extended interference graph to get exact interval-colored peak.
    using BitVec = SmallVector<bool>;
    using LoanVec = SmallVector<std::set<std::string>>;
    llvm::DenseMap<Block *, BitVec> liveIn, liveOut;
    llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
    for (Block &b : fn.getBody()) {
      liveIn[&b] = BitVec(M, false);
      liveOut[&b] = BitVec(M, false);
      loanIn[&b] = LoanVec(M);
      loanOut[&b] = LoanVec(M);
    }

    auto opUses = [&](Operation &op, BitVec &live) {
      if (op.hasAttr("metreon.dropped_alloc_id")) return;
      for (Value v : op.getOperands()) {
        if (auto it = valToMember.find(v); it != valToMember.end())
          live[it->second] = true;
      }
      for (int64_t lid : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
        if (auto it = memberIdx.find(lid); it != memberIdx.end())
          live[it->second] = true;
      }
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        BitVec outL(M, false);
        for (Block *succ : b.getSuccessors()) {
          const auto &sIn = liveIn[succ];
          for (std::size_t i = 0; i < M; ++i) outL[i] = outL[i] || sIn[i];
        }
        BitVec inL = outL;
        for (auto it = b.rbegin(); it != b.rend(); ++it) {
          Operation *op = &*it;
          opUses(*op, inL);
          for (std::size_t i = 0; i < M; ++i) {
            if (firstUsePoints[i] == op) inL[i] = false;
          }
        }
        if (inL != liveIn[&b] || outL != liveOut[&b]) {
          liveIn[&b] = std::move(inL);
          liveOut[&b] = std::move(outL);
          changed = true;
        }
      }
    }

    auto stepLoans = [&](Operation &op, LoanVec &loans) {
      if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
        for (int64_t lid : getIntArrayAttr(&op, "metreon.loan_alloc_ids")) {
          if (auto it = memberIdx.find(lid); it != memberIdx.end())
            loans[it->second].insert(acq.getValue().str());
        }
      }
      if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
        for (auto &ls : loans) {
          eraseMatchingLoans(ls, rel.getValue());
        }
      }
    };

    changed = true;
    while (changed) {
      changed = false;
      for (Block &b : fn.getBody()) {
        LoanVec inLoan(M);
        for (Block *pred : b.getPredecessors()) {
          const auto &pLoan = loanOut[pred];
          for (std::size_t i = 0; i < M; ++i)
            inLoan[i].insert(pLoan[i].begin(), pLoan[i].end());
        }
        LoanVec outLoan = inLoan;
        for (Operation &op : b) stepLoans(op, outLoan);
        if (inLoan != loanIn[&b] || outLoan != loanOut[&b]) {
          loanIn[&b] = std::move(inLoan);
          loanOut[&b] = std::move(outLoan);
          changed = true;
        }
      }
    }

    std::vector<std::set<std::size_t>> interferes(M);
    auto recordCliques = [&](const BitVec &live, const LoanVec &loans) {
      SmallVector<std::size_t> active;
      for (std::size_t i = 0; i < M; ++i) {
        if (live[i] || !loans[i].empty()) active.push_back(i);
      }
      for (std::size_t a = 0; a < active.size(); ++a) {
        for (std::size_t b = a + 1; b < active.size(); ++b) {
          interferes[active[a]].insert(active[b]);
          interferes[active[b]].insert(active[a]);
        }
      }
    };

    for (Block &b : fn.getBody()) {
      SmallVector<Operation *> ops;
      for (Operation &op : b) ops.push_back(&op);
      SmallVector<BitVec> liveAfter(ops.size(), liveOut[&b]);
      {
        BitVec cur = liveOut[&b];
        for (std::size_t r = ops.size(); r > 0; --r) {
          const std::size_t idx = r - 1;
          liveAfter[idx] = cur;
          opUses(*ops[idx], cur);
          for (std::size_t i = 0; i < M; ++i) {
            if (firstUsePoints[i] == ops[idx]) cur[i] = false;
          }
        }
      }
      LoanVec loans = loanIn[&b];
      recordCliques(liveIn[&b], loans);
      for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        BitVec atOp = liveAfter[idx];
        opUses(*ops[idx], atOp);
        recordCliques(atOp, loans);
        stepLoans(*ops[idx], loans);
        recordCliques(liveAfter[idx], loans);
      }
    }

    std::vector<std::size_t> order(M);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return members[a].alignedUnits > members[b].alignedUnits;
    });

    std::vector<int64_t> offsets(M, 0);
    std::vector<bool> placed(M, false);
    int64_t peakUnits = 0, naiveUnits = 0;
    for (std::size_t i : order) {
      naiveUnits += members[i].alignedUnits;
      std::vector<std::pair<int64_t, int64_t>> blocked;
      for (std::size_t nb : interferes[i]) {
        if (!placed[nb]) continue;
        blocked.push_back({offsets[nb], offsets[nb] + members[nb].alignedUnits});
      }
      std::sort(blocked.begin(), blocked.end());
      int64_t cand = 0;
      const int64_t sz = members[i].alignedUnits;
      for (const auto &[bs, be] : blocked) {
        if (cand + sz <= bs) break;
        cand = std::max(cand, be);
      }
      offsets[i] = cand;
      placed[i] = true;
      peakUnits = std::max(peakUnits, cand + sz);
    }

    const int64_t peakMetric = key.symbolicBase ? peakUnits : peakUnits * 4;
    const int64_t naiveMetric = key.symbolicBase ? naiveUnits : naiveUnits * 4;
    if (key.space == "gpu") {
      anyGpuDryRun = true;
      totalGpuPeakBytes += peakMetric;
      totalGpuNaiveBytes += naiveMetric;
    } else {
      anyHostDryRun = true;
      totalHostPeakBytes += peakMetric;
      totalHostNaiveBytes += naiveMetric;
    }

    if (outSummaries) {
      outSummaries->push_back(SlabPlanSummary{
          fn.getName().str(),
          key.space + "_dry_run",
          key.scopeId,
          -1,
          key.symbolicBase != nullptr,
          peakUnits,
          naiveUnits,
          M});
    }
  }

  if (anyGpuDryRun) {
    fn->setAttr("metreon.dry_run_gpu_peak_bytes",
                builder.getI64IntegerAttr(totalGpuPeakBytes));
    fn->setAttr("metreon.dry_run_gpu_naive_bytes",
                builder.getI64IntegerAttr(totalGpuNaiveBytes));
  }
  if (anyHostDryRun) {
    fn->setAttr("metreon.dry_run_host_peak_bytes",
                builder.getI64IntegerAttr(totalHostPeakBytes));
    fn->setAttr("metreon.dry_run_host_naive_bytes",
                builder.getI64IntegerAttr(totalHostNaiveBytes));
  }

  // Erase all ops consuming dry-run buffers (replacing `host::load` with 0.0f)
  // and erase the dry-run allocations themselves, leaving 0 GPU allocations/calls!
  SmallVector<Operation *> toErase;
  fn.walk([&](HostIntrinsicOp hi) {
    if (auto dAttr = hi->getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id");
        dAttr && dryAllocIds.contains(dAttr.getInt())) {
      toErase.push_back(hi);
      return;
    }
    bool touchesDry = false;
    for (Value v : hi.getOperands()) {
      if (dryValues.contains(v)) {
        touchesDry = true;
        break;
      }
    }
    if (touchesDry) {
      if (hi.getKind() == "host::load" && hi.getNumResults() == 1) {
        builder.setInsertionPoint(hi);
        Value zero = builder.create<arith::ConstantOp>(
            hi.getLoc(), builder.getF32FloatAttr(0.0f));
        hi.getResult(0).replaceAllUsesWith(zero);
      }
      toErase.push_back(hi);
    }
  });
  for (Operation *op : toErase) op->erase();

  SmallVector<Operation *> dryAllocsToErase;
  fn.walk([&](HostIntrinsicOp hi) {
    if (auto id = hi->getAttrOfType<IntegerAttr>("metreon.alloc_id");
        id && dryAllocIds.contains(id.getInt())) {
      dryAllocsToErase.push_back(hi);
    }
  });
  for (Operation *a : dryAllocsToErase) a->erase();

  // Also erase dry-run `gpu::wait` if no live GPU loans remain anywhere in `fn`.
  bool anyRemainingGpuLoan = false;
  fn.walk([&](HostIntrinsicOp hi) {
    if (hi.getKind() == "gpu::alloc" || hi.getKind() == "gpu::launch" ||
        hi.getKind() == "gpu::upload" || hi.getKind() == "gpu::download") {
      anyRemainingGpuLoan = true;
    }
  });
  if (anyGpuDryRun && !anyRemainingGpuLoan) {
    SmallVector<Operation *> waits;
    fn.walk([&](HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::wait") waits.push_back(hi);
    });
    for (Operation *w : waits) w->erase();
  }

  return success();
}

// Independent pre-erasure CompCert-style pairwise byte/element-disjointness
// verifier for static slab slices.
LogicalResult verifyFunctionSlabDisjointness(
    func::FuncOp fn, std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes,
    std::optional<int64_t> maxTpuVmemBytes,
    std::optional<int64_t> maxTpuSmemBytes) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  struct SlabInfo {
    int64_t slabId = -1;
    std::string space;
    int64_t peakUnits = 0;
    int64_t elemBytes = 4;
    bool isSymbolic = false;
    Operation *op = nullptr;
  };
  struct SliceInfo {
    int64_t parentSlabId = -1;
    int64_t memberId = -1;
    int64_t offsetUnits = 0;
    int64_t sizeUnits = 0;
    Value result;
    Operation *op = nullptr;
  };
  struct TopLevelTpuAlloc {
    int64_t allocId = -1;
    std::string space;
    int64_t bytes = 0;
    Operation *op = nullptr;
  };

  std::map<int64_t, SlabInfo> slabs;
  std::vector<SliceInfo> slices;
  std::map<int64_t, std::size_t> memberToSliceIdx;
  llvm::DenseMap<Value, std::size_t> valToSliceIdx;
  std::vector<TopLevelTpuAlloc> topLevelTpuAllocs;
  std::map<int64_t, std::size_t> tpuAllocIdx;

  bool valid = true;
  fn.walk([&](Operation *op) {
    if (op->hasAttr("metreon.is_static_slab")) {
      auto id = op->getAttrOfType<IntegerAttr>("metreon.alloc_id");
      auto peak = op->getAttrOfType<IntegerAttr>("metreon.slab_peak_units");
      auto space = op->getAttrOfType<StringAttr>("metreon.alloc_space");
      auto sym = op->getAttrOfType<BoolAttr>("metreon.slab_is_symbolic");
      if (!id || !peak || !space || peak.getInt() <= 0) {
        op->emitOpError("slab verifier: malformed static slab metadata");
        valid = false;
        return;
      }
      const int64_t elemBytes = getAllocElemBytes(op);
      SlabInfo info{id.getInt(), space.getValue().str(), peak.getInt(),
                    elemBytes, sym ? sym.getValue() : false, op};
      // Optional static byte-capacity ceiling check (for constant slabs).
      if (!info.isSymbolic) {
        const int64_t bytes = info.peakUnits * info.elemBytes;
        if (info.space == "gpu" && maxGpuSlabBytes && bytes > *maxGpuSlabBytes) {
          op->emitOpError("slab verifier: GPU static slab (" +
                          std::to_string(bytes) +
                          " bytes) exceeds profile capacity budget (" +
                          std::to_string(*maxGpuSlabBytes) + " bytes)");
          valid = false;
        }
        if (info.space == "host" && maxHostSlabBytes &&
            bytes > *maxHostSlabBytes) {
          op->emitOpError("slab verifier: host static slab (" +
                          std::to_string(bytes) +
                          " bytes) exceeds profile capacity budget (" +
                          std::to_string(*maxHostSlabBytes) + " bytes)");
          valid = false;
        }
        if (info.space == "tpu::vmem" && maxTpuVmemBytes &&
            bytes > *maxTpuVmemBytes) {
          op->emitOpError("slab verifier: TPU VMEM static slab (" +
                          std::to_string(bytes) +
                          " bytes) exceeds profile capacity budget (" +
                          std::to_string(*maxTpuVmemBytes) + " bytes)");
          valid = false;
        }
        if (info.space == "tpu::smem" && maxTpuSmemBytes &&
            bytes > *maxTpuSmemBytes) {
          op->emitOpError("slab verifier: TPU SMEM static slab (" +
                          std::to_string(bytes) +
                          " bytes) exceeds profile capacity budget (" +
                          std::to_string(*maxTpuSmemBytes) + " bytes)");
          valid = false;
        }
        if (info.space == "tpu::vmem" || info.space == "tpu::smem") {
          tpuAllocIdx[info.slabId] = topLevelTpuAllocs.size();
          topLevelTpuAllocs.push_back(
              TopLevelTpuAlloc{info.slabId, info.space, bytes, op});
        }
      }
      slabs[info.slabId] = std::move(info);
    } else if (auto id = op->getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
      auto spaceAttr = op->getAttrOfType<StringAttr>("metreon.alloc_space");
      if (spaceAttr && (spaceAttr.getValue() == "tpu::vmem" ||
                        spaceAttr.getValue() == "tpu::smem") &&
          op->getNumOperands() >= 1) {
        SizeExpr sz = analyzeSizeExpr(op->getOperand(0));
        if (sz.valid && !sz.base && sz.coeff > 0) {
          const int64_t elemBytes = getAllocElemBytes(op);
          const int64_t alignedUnits = computeAlignedAllocUnits(
              op, spaceAttr.getValue(), sz, elemBytes);
          const int64_t bytes = alignedUnits * elemBytes;
          if (spaceAttr.getValue() == "tpu::vmem" && maxTpuVmemBytes &&
              bytes > *maxTpuVmemBytes) {
            op->emitOpError("slab verifier: TPU VMEM allocation (" +
                            std::to_string(bytes) +
                            " bytes) exceeds profile capacity budget (" +
                            std::to_string(*maxTpuVmemBytes) + " bytes)");
            valid = false;
          }
          if (spaceAttr.getValue() == "tpu::smem" && maxTpuSmemBytes &&
              bytes > *maxTpuSmemBytes) {
            op->emitOpError("slab verifier: TPU SMEM allocation (" +
                            std::to_string(bytes) +
                            " bytes) exceeds profile capacity budget (" +
                            std::to_string(*maxTpuSmemBytes) + " bytes)");
            valid = false;
          }
          tpuAllocIdx[id.getInt()] = topLevelTpuAllocs.size();
          topLevelTpuAllocs.push_back(TopLevelTpuAlloc{
              id.getInt(), spaceAttr.getValue().str(), bytes, op});
        }
      }
    }
    if (auto parentAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_parent_alloc_id")) {
      auto memAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_member_id");
      auto offAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_offset_units");
      auto szAttr = op->getAttrOfType<IntegerAttr>("metreon.slab_size_units");
      if (!memAttr || !offAttr || !szAttr || op->getNumResults() != 1) {
        op->emitOpError("slab verifier: malformed slab_slice metadata");
        valid = false;
        return;
      }
      const std::size_t idx = slices.size();
      SliceInfo s{parentAttr.getInt(), memAttr.getInt(), offAttr.getInt(),
                  szAttr.getInt(), op->getResult(0), op};
      memberToSliceIdx[s.memberId] = idx;
      valToSliceIdx[s.result] = idx;
      slices.push_back(std::move(s));
    }
  });
  if (!valid) return failure();

  // Check CFG-wide co-live total VMEM/SMEM peak across nested/concurrent
  // top-level allocations whenever a profile ceiling is enforced.
  if (!topLevelTpuAllocs.empty() && (maxTpuVmemBytes || maxTpuSmemBytes)) {
    const std::size_t TA = topLevelTpuAllocs.size();
    using ActiveBits = SmallVector<bool>;
    llvm::DenseMap<Block *, ActiveBits> actIn, actOut;
    for (Block &b : fn.getBody()) {
      actIn[&b] = ActiveBits(TA, false);
      actOut[&b] = ActiveBits(TA, false);
    }
    bool ch = true;
    while (ch) {
      ch = false;
      for (Block &b : fn.getBody()) {
        ActiveBits in(TA, false);
        for (Block *pred : b.getPredecessors()) {
          const auto &pOut = actOut[pred];
          for (std::size_t i = 0; i < TA; ++i) in[i] = in[i] || pOut[i];
        }
        ActiveBits out = in;
        for (Operation &op : b) {
          if (auto id = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
            if (auto it = tpuAllocIdx.find(id.getInt()); it != tpuAllocIdx.end())
              out[it->second] = true;
          }
          if (auto dr = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
            if (auto it = tpuAllocIdx.find(dr.getInt()); it != tpuAllocIdx.end())
              out[it->second] = false;
          }
        }
        if (in != actIn[&b] || out != actOut[&b]) {
          actIn[&b] = std::move(in);
          actOut[&b] = std::move(out);
          ch = true;
        }
      }
    }
    for (Block &b : fn.getBody()) {
      ActiveBits cur = actIn[&b];
      for (Operation &op : b) {
        if (auto id = op.getAttrOfType<IntegerAttr>("metreon.alloc_id")) {
          if (auto it = tpuAllocIdx.find(id.getInt()); it != tpuAllocIdx.end()) {
            cur[it->second] = true;
            int64_t vmemSum = 0, smemSum = 0;
            for (std::size_t i = 0; i < TA; ++i) {
              if (!cur[i]) continue;
              if (topLevelTpuAllocs[i].space == "tpu::vmem")
                vmemSum += topLevelTpuAllocs[i].bytes;
              else if (topLevelTpuAllocs[i].space == "tpu::smem")
                smemSum += topLevelTpuAllocs[i].bytes;
            }
            if (maxTpuVmemBytes && vmemSum > *maxTpuVmemBytes) {
              op.emitOpError("slab verifier: co-live TPU VMEM peak (" +
                             std::to_string(vmemSum) +
                             " bytes) exceeds profile capacity budget (" +
                             std::to_string(*maxTpuVmemBytes) + " bytes)");
              return failure();
            }
            if (maxTpuSmemBytes && smemSum > *maxTpuSmemBytes) {
              op.emitOpError("slab verifier: co-live TPU SMEM peak (" +
                             std::to_string(smemSum) +
                             " bytes) exceeds profile capacity budget (" +
                             std::to_string(*maxTpuSmemBytes) + " bytes)");
              return failure();
            }
          }
        }
        if (auto dr = op.getAttrOfType<IntegerAttr>("metreon.dropped_alloc_id")) {
          if (auto it = tpuAllocIdx.find(dr.getInt()); it != tpuAllocIdx.end())
            cur[it->second] = false;
        }
      }
    }
  }

  if (slices.empty()) return success();

  // Check bounds `[0, peakUnits]` for every slice.
  for (const auto &s : slices) {
    auto it = slabs.find(s.parentSlabId);
    if (it == slabs.end()) {
      s.op->emitOpError("slab verifier: slab_slice references unknown parent slab");
      return failure();
    }
    if (s.offsetUnits < 0 || s.sizeUnits <= 0 ||
        s.offsetUnits + s.sizeUnits > it->second.peakUnits) {
      s.op->emitOpError("slab verifier: slab_slice range [" +
                        std::to_string(s.offsetUnits) + ", " +
                        std::to_string(s.offsetUnits + s.sizeUnits) +
                        ") exceeds parent slab peak size " +
                        std::to_string(it->second.peakUnits));
      return failure();
    }
  }

  // Compute exact backward liveness of every slice value + forward may-active
  // async loans on every slice member across the entire CFG.
  const std::size_t S = slices.size();
  using BitVec = SmallVector<bool>;
  using LoanVec = SmallVector<std::set<std::string>>;

  llvm::DenseMap<Block *, BitVec> liveIn, liveOut;
  llvm::DenseMap<Block *, LoanVec> loanIn, loanOut;
  for (Block &b : fn.getBody()) {
    liveIn[&b] = BitVec(S, false);
    liveOut[&b] = BitVec(S, false);
    loanIn[&b] = LoanVec(S);
    loanOut[&b] = LoanVec(S);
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

  bool changed = true;
  while (changed) {
    changed = false;
    for (Block &b : fn.getBody()) {
      BitVec out(S, false);
      for (Block *succ : b.getSuccessors()) {
        const auto &sIn = liveIn[succ];
        for (std::size_t i = 0; i < S; ++i) out[i] = out[i] || sIn[i];
      }
      BitVec in = out;
      for (auto it = b.rbegin(); it != b.rend(); ++it) {
        if (auto memAttr = it->getAttrOfType<IntegerAttr>("metreon.slab_member_id")) {
          if (auto sIt = memberToSliceIdx.find(memAttr.getInt());
              sIt != memberToSliceIdx.end())
            in[sIt->second] = false;
        }
        opUsesSlice(*it, in);
      }
      if (in != liveIn[&b] || out != liveOut[&b]) {
        liveIn[&b] = std::move(in);
        liveOut[&b] = std::move(out);
        changed = true;
      }
    }
  }

  auto stepLoans = [&](Operation &op, LoanVec &loans) {
    if (auto acq = op.getAttrOfType<StringAttr>("metreon.loan_acquire_lifetime")) {
      for (int64_t mid : getIntArrayAttr(&op, "metreon.slab_loan_member_ids")) {
        if (auto it = memberToSliceIdx.find(mid); it != memberToSliceIdx.end())
          loans[it->second].insert(acq.getValue().str());
      }
    }
    if (auto rel = op.getAttrOfType<StringAttr>("metreon.loan_release_lifetime")) {
      const std::string life = rel.getValue().str();
      for (auto &ls : loans) {
        if (life.empty()) ls.clear();
        else ls.erase(life);
      }
    }
  };

  changed = true;
  while (changed) {
    changed = false;
    for (Block &b : fn.getBody()) {
      LoanVec in(S);
      for (Block *pred : b.getPredecessors()) {
        const auto &pOut = loanOut[pred];
        for (std::size_t i = 0; i < S; ++i)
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

  auto checkCoLiveDisjoint = [&](const BitVec &live, const LoanVec &loans,
                                 Operation *atOp) {
    SmallVector<std::size_t> active;
    for (std::size_t i = 0; i < S; ++i) {
      if (live[i] || !loans[i].empty()) active.push_back(i);
    }
    for (std::size_t a = 0; a < active.size(); ++a) {
      for (std::size_t b = a + 1; b < active.size(); ++b) {
        const SliceInfo &sa = slices[active[a]];
        const SliceInfo &sb = slices[active[b]];
        if (sa.parentSlabId != sb.parentSlabId) continue;
        const int64_t aStart = sa.offsetUnits, aEnd = sa.offsetUnits + sa.sizeUnits;
        const int64_t bStart = sb.offsetUnits, bEnd = sb.offsetUnits + sb.sizeUnits;
        if (aStart < bEnd && bStart < aEnd) {
          atOp->emitOpError(
              "slab verifier: overlapping byte ranges [" +
              std::to_string(aStart) + ", " + std::to_string(aEnd) + ") and [" +
              std::to_string(bStart) + ", " + std::to_string(bEnd) +
              ") for co-live or concurrently loaned slab slices");
          return false;
        }
      }
    }
    return true;
  };

  for (Block &b : fn.getBody()) {
    SmallVector<Operation *> ops;
    for (Operation &op : b) ops.push_back(&op);
    SmallVector<BitVec> liveAfter(ops.size(), liveOut[&b]);
    {
      BitVec cur = liveOut[&b];
      for (std::size_t r = ops.size(); r > 0; --r) {
        const std::size_t idx = r - 1;
        liveAfter[idx] = cur;
        if (auto memAttr = ops[idx]->getAttrOfType<IntegerAttr>("metreon.slab_member_id")) {
          if (auto sIt = memberToSliceIdx.find(memAttr.getInt());
              sIt != memberToSliceIdx.end())
            cur[sIt->second] = false;
        }
        opUsesSlice(*ops[idx], cur);
      }
    }
    LoanVec loans = loanIn[&b];
    if (!ops.empty() && !checkCoLiveDisjoint(liveIn[&b], loans, ops.front()))
      return failure();
    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
      // Check BEFORE advancing loans (so operands of a LoanAcquire are checked
      // together with existing live slices) and AFTER advancing loans.
      BitVec atOpLive = liveAfter[idx];
      opUsesSlice(*ops[idx], atOpLive);
      if (!checkCoLiveDisjoint(atOpLive, loans, ops[idx])) return failure();
      stepLoans(*ops[idx], loans);
      if (!checkCoLiveDisjoint(liveAfter[idx], loans, ops[idx])) return failure();
    }
  }

  return success();
}

struct MetreonStaticArenaPlannerPass
    : PassWrapper<MetreonStaticArenaPlannerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonStaticArenaPlannerPass)

  StringRef getArgument() const final { return "metreon-static-arena-planner"; }
  StringRef getDescription() const final {
    return "Liveness interval-colored buffer reuse and static slab arena packing";
  }

  void runOnOperation() override {
    if (failed(planStaticSlabArenas(getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

LogicalResult planStaticSlabArenas(ModuleOp module,
                                   std::vector<SlabPlanSummary> *outSummaries) {
  std::vector<SlabPlanSummary> localSummaries;
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (failed(planFunctionDryRuns(fn, &localSummaries))) return failure();
    if (failed(planFunctionRingPools(fn, &localSummaries))) return failure();
    if (failed(planFunctionSlabs(fn, &localSummaries))) return failure();
  }
  bool anyRealSlab = std::any_of(
      localSummaries.begin(), localSummaries.end(),
      [](const SlabPlanSummary &s) { return s.slabAllocId >= 0; });
  if (anyRealSlab) {
    // Elaborate the single drop for every newly created static slab.
    if (failed(elaborateMetreonDrops(module, /*enableEarlyReclamation=*/true)))
      return failure();
  }
  if (outSummaries) {
    outSummaries->insert(outSummaries->end(), localSummaries.begin(),
                         localSummaries.end());
  }
  if (failed(verify(module))) return failure();
  if (failed(verifyStaticSlabDisjointness(module))) return failure();
  return verifyElaboratedOwnershipAndDrops(module);
}

std::unique_ptr<Pass> createMetreonStaticArenaPlannerPass() {
  return std::make_unique<MetreonStaticArenaPlannerPass>();
}

LogicalResult verifyStaticSlabDisjointness(
    ModuleOp module, std::optional<int64_t> maxGpuSlabBytes,
    std::optional<int64_t> maxHostSlabBytes,
    std::optional<int64_t> maxTpuVmemBytes,
    std::optional<int64_t> maxTpuSmemBytes) {
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (failed(verifyFunctionSlabDisjointness(fn, maxGpuSlabBytes,
                                              maxHostSlabBytes, maxTpuVmemBytes,
                                              maxTpuSmemBytes)))
      return failure();
  }
  return success();
}

} // namespace metreon
