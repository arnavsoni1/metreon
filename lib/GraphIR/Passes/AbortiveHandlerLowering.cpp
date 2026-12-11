#include "metreon/GraphIR/Passes.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace metreon::graphir::passes {
namespace {

using IdMap = std::unordered_map<CallableValueId, CallableValueId>;

std::string replaceAll(std::string text, const std::string &from,
                       const std::string &to) {
  if (from.empty() || from == to) return text;
  std::size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
  return text;
}

std::string substituteLifetimes(
    const std::string &text,
    const std::map<std::string, std::string> &lifetimes) {
  std::string out = text;
  for (const auto &[paramLife, actualLife] : lifetimes) {
    out = replaceAll(out, "(@" + paramLife + ")", "(@" + actualLife + ")");
  }
  return out;
}

std::vector<std::string> splitCommaList(const std::string &text) {
  std::vector<std::string> items;
  std::size_t start = 0;
  int depth = 0;
  for (std::size_t i = 0; i <= text.size(); ++i) {
    if (i < text.size()) {
      if (text[i] == '<') ++depth;
      else if (text[i] == '>') --depth;
    }
    if (i == text.size() || (text[i] == ',' && depth == 0)) {
      std::size_t a = start, b = i;
      while (a < b && text[a] == ' ') ++a;
      while (b > a && text[b - 1] == ' ') --b;
      if (b > a) items.push_back(text.substr(a, b - a));
      start = i + 1;
    }
  }
  return items;
}

std::string baseEffectName(const std::string &effStr) {
  const auto lt = effStr.find('<');
  return lt == std::string::npos ? effStr : effStr.substr(0, lt);
}

CallableValueId resolveId(CallableValueId id, const IdMap &remap) {
  CallableValueId curr = id;
  std::size_t hops = 0;
  while (hops < 64) {
    auto it = remap.find(curr);
    if (it == remap.end() || it->second == curr) break;
    curr = it->second;
    ++hops;
  }
  return curr;
}

CallableValueId mapId(CallableValueId id, const IdMap &idMap) {
  auto it = idMap.find(id);
  return it == idMap.end() ? id : it->second;
}

void remapOperandsRecursive(std::vector<CallableOperation> &ops,
                            const IdMap &remap) {
  for (auto &op : ops) {
    for (auto &operand : op.operands) operand = resolveId(operand, remap);
    for (auto &binding : op.handlerBindings) {
      for (auto &operand : binding.runtimeOperands)
        operand = resolveId(operand, remap);
    }
    remapOperandsRecursive(op.initialization, remap);
    remapOperandsRecursive(op.condition, remap);
    remapOperandsRecursive(op.body, remap);
    remapOperandsRecursive(op.alternative, remap);
    remapOperandsRecursive(op.step, remap);
    remapOperandsRecursive(op.offerBranches, remap);
  }
}

std::pair<std::string, std::string> zeroLiteralForType(const std::string &type) {
  if (type == "bool") return {"boolean", "false"};
  if (type == "f16" || type == "bf16" || type == "f32" || type == "f64")
    return {"floating", "0.0"};
  return {"integer", "0"};
}

CallableValueId emitZeroInitSlot(CallableGraph &target,
                                 std::vector<CallableOperation> &out,
                                 const std::string &name,
                                 const std::string &type,
                                 SourceLocation loc) {
  auto slot = target.makeOperation(CallableOperationKind::Variable, name, loc);
  const auto [litKind, litVal] = zeroLiteralForType(type);
  slot.attributes = {{"initialized", "true"},
                     {"initializer.kind", litKind},
                     {"initializer.value", litVal},
                     {"mutability", "mutable"},
                     {"mutable_local", "true"},
                     {"storage", "automatic"},
                     {"type", type}};
  const CallableValueId id = slot.id;
  out.push_back(std::move(slot));
  return id;
}

CallableValueId emitLiteral(CallableGraph &target,
                            std::vector<CallableOperation> &out,
                            const std::string &type,
                            const std::string &kind,
                            const std::string &value,
                            SourceLocation loc) {
  auto lit = target.makeOperation(CallableOperationKind::Literal, "", loc);
  lit.attributes = {{"kind", kind}, {"type", type}, {"value", value}};
  const CallableValueId id = lit.id;
  out.push_back(std::move(lit));
  return id;
}

CallableValueId emitLoad(CallableGraph &target,
                         std::vector<CallableOperation> &out,
                         CallableValueId slotId,
                         const std::string &type,
                         SourceLocation loc) {
  auto ld = target.makeOperation(CallableOperationKind::Load, "", loc);
  ld.attributes["type"] = type;
  ld.operands = {slotId};
  const CallableValueId id = ld.id;
  out.push_back(std::move(ld));
  return id;
}

void emitAssign(CallableGraph &target,
                std::vector<CallableOperation> &out,
                CallableValueId slotId,
                CallableValueId valId,
                SourceLocation loc) {
  auto st = target.makeOperation(CallableOperationKind::Assign, "", loc);
  st.attributes["type"] = "void";
  st.operands = {slotId, valId};
  out.push_back(std::move(st));
}

bool containsPerform(const std::vector<CallableOperation> &ops) {
  bool found = false;
  walkCallableOperations(ops, [&](const CallableOperation &op) {
    if (op.kind == CallableOperationKind::Perform) found = true;
  });
  return found;
}

struct ActiveAbortHandler {
  std::size_t ordinal = 0;
  HandlerBindingRecord binding;
  const HandlerGraph *graph = nullptr;
  IdMap setupIdMap;
  CallableValueId abortedSlot = 0;
  std::optional<CallableValueId> opTagSlot;
  // Indexed by op index in `graph->operations`, then runtime param index.
  std::vector<std::vector<CallableValueId>> argSlots;
};

struct RewriteStatus {
  bool terminated = false;
  bool nonAbortTerminated = false;
  std::set<std::size_t> mayAbortOrdinals;
};

class AbortiveLowerer {
public:
  explicit AbortiveLowerer(Module &module) : module_(module) {
    for (const auto &h : module_.handlerGraphs()) {
      handlers_[h.name] = &h;
    }
    for (const auto &p : module_.procedureGraphs()) {
      procedures_[p.name()] = &p;
    }
  }

  void run() {
    bool hasAnyClass2 = false;
    auto checkCallable = [&](const CallableGraph &cg) {
      if (hasAnyClass2) return;
      walkCallableOperations(cg.body(), [&](const CallableOperation &op) {
        if (op.kind == CallableOperationKind::HandlerRegion) {
          for (const auto &b : op.handlerBindings) {
            if (b.handlerClass == "class2_abortive") hasAnyClass2 = true;
          }
        }
      });
    };
    for (const auto &k : module_.kernelGraphs()) checkCallable(k);
    for (const auto &s : module_.stageGraphs()) checkCallable(s);
    for (const auto &p : module_.procedureGraphs()) checkCallable(p);
    if (!hasAnyClass2) return;

    for (auto &k : module_.kernelGraphs()) lowerCallable(k);
    for (auto &s : module_.stageGraphs()) lowerCallable(s);
    for (auto &p : module_.procedureGraphs()) lowerCallable(p);

    // Prune uncalled effect-polymorphic helper procedures that were inlined
    // into Class 2 handler regions and still contain unlowered `Perform` ops.
    if (!inlinedOriginals_.empty()) {
      std::unordered_set<std::string> liveCalls;
      auto scanCalls = [&](const CallableGraph &cg) {
        walkCallableOperations(cg.body(), [&](const CallableOperation &op) {
          if (op.kind == CallableOperationKind::Call) liveCalls.insert(op.name);
        });
      };
      for (const auto &k : module_.kernelGraphs()) scanCalls(k);
      for (const auto &s : module_.stageGraphs()) scanCalls(s);
      for (const auto &p : module_.procedureGraphs()) {
        if (!containsPerform(p.body())) scanCalls(p);
      }
      std::erase_if(module_.procedureGraphs(), [&](const ProcedureGraph &p) {
        return inlinedOriginals_.contains(p.name()) &&
               !liveCalls.contains(p.name());
      });
    }
  }

private:
  void cloneHandlerOps(CallableGraph &target,
                       const std::vector<CallableOperation> &srcOps,
                       std::vector<CallableOperation> &dstOps,
                       IdMap &idMap,
                       const std::map<std::string, std::string> &lifetimeArgs,
                       const ContextMetadataRef &contextArg) {
    for (const auto &src : srcOps) {
      CallableOperation cloned =
          target.makeOperation(src.kind, src.name, src.location);
      idMap[src.id] = cloned.id;
      cloned.attributes = src.attributes;
      if (auto tIt = cloned.attributes.find("type");
          tIt != cloned.attributes.end()) {
        tIt->second = substituteLifetimes(tIt->second, lifetimeArgs);
      }
      if (auto lIt = cloned.attributes.find("lifetime");
          lIt != cloned.attributes.end()) {
        if (auto mIt = lifetimeArgs.find(lIt->second);
            mIt != lifetimeArgs.end()) {
          lIt->second = mIt->second;
        }
      }
      if (auto llIt = cloned.attributes.find("loan_lifetime");
          llIt != cloned.attributes.end()) {
        if (auto mIt = lifetimeArgs.find(llIt->second);
            mIt != lifetimeArgs.end()) {
          llIt->second = mIt->second;
        }
      }
      cloned.context =
          contextArg ? contextArg : (src.context ? src.context : target.context());
      cloned.loopContext = src.loopContext;
      // Clone `initialization` and `condition` BEFORE remapping `src.operands`,
      // because `If`/`While`/`For`/`Until`/`Offer` operands reference IDs
      // defined inside `src.condition`!
      cloneHandlerOps(target, src.initialization, cloned.initialization, idMap,
                      lifetimeArgs, contextArg);
      cloneHandlerOps(target, src.condition, cloned.condition, idMap,
                      lifetimeArgs, contextArg);
      for (const auto operand : src.operands) {
        cloned.operands.push_back(mapId(operand, idMap));
      }
      cloneHandlerOps(target, src.body, cloned.body, idMap, lifetimeArgs,
                      contextArg);
      cloneHandlerOps(target, src.alternative, cloned.alternative, idMap,
                      lifetimeArgs, contextArg);
      cloneHandlerOps(target, src.step, cloned.step, idMap, lifetimeArgs,
                      contextArg);
      cloneHandlerOps(target, src.offerBranches, cloned.offerBranches, idMap,
                      lifetimeArgs, contextArg);
      dstOps.push_back(std::move(cloned));
    }
  }

  // Clone a procedure body into `target`, replacing `Return(v)` with
  // `Assign(retSlot, v); Assign(doneSlot, true);` and guarding subsequent ops
  // with `if (!doneSlot)` so early returns inside inlined callees work cleanly.
  struct InlineReturnStatus {
    bool terminated = false;
    bool mayReturn = false;
  };

  InlineReturnStatus cloneInlinedProcedureOps(
      CallableGraph &target,
      const std::vector<CallableOperation> &srcOps,
      std::vector<CallableOperation> &dstOps,
      IdMap &idMap,
      std::optional<CallableValueId> retSlot,
      CallableValueId doneSlot,
      bool inLoop) {
    InlineReturnStatus status;
    for (std::size_t i = 0; i < srcOps.size(); ++i) {
      const auto &src = srcOps[i];
      if (src.kind == CallableOperationKind::Return) {
        if (retSlot && !src.operands.empty()) {
          emitAssign(target, dstOps, *retSlot,
                     mapId(src.operands.front(), idMap), src.location);
        }
        const CallableValueId cTrue =
            emitLiteral(target, dstOps, "bool", "boolean", "true", src.location);
        emitAssign(target, dstOps, doneSlot, cTrue, src.location);
        status.mayReturn = true;
        if (inLoop) {
          dstOps.push_back(
              target.makeOperation(CallableOperationKind::Break, "", src.location));
          status.terminated = true;
        }
        return status;
      }

      CallableOperation cloned =
          target.makeOperation(src.kind, src.name, src.location);
      idMap[src.id] = cloned.id;
      cloned.attributes = src.attributes;
      cloned.context = src.context;
      cloned.loopContext = src.loopContext;
      for (auto b : src.handlerBindings) {
        for (auto &opnd : b.runtimeOperands) opnd = mapId(opnd, idMap);
        cloned.handlerBindings.push_back(std::move(b));
      }

      const bool isLoopOp =
          (src.kind == CallableOperationKind::For ||
           src.kind == CallableOperationKind::While ||
           src.kind == CallableOperationKind::Until ||
           src.kind == CallableOperationKind::Loop);
      InlineReturnStatus sub;
      if (src.kind == CallableOperationKind::If ||
          src.kind == CallableOperationKind::FairChoice) {
        cloneInlinedProcedureOps(target, src.condition, cloned.condition, idMap,
                                 retSlot, doneSlot, inLoop);
        for (const auto operand : src.operands) {
          cloned.operands.push_back(mapId(operand, idMap));
        }
        auto thenSt = cloneInlinedProcedureOps(target, src.body, cloned.body,
                                               idMap, retSlot, doneSlot, inLoop);
        InlineReturnStatus elseSt;
        if (!src.alternative.empty()) {
          elseSt = cloneInlinedProcedureOps(target, src.alternative,
                                            cloned.alternative, idMap, retSlot,
                                            doneSlot, inLoop);
        }
        sub.mayReturn = thenSt.mayReturn || elseSt.mayReturn;
        sub.terminated =
            thenSt.terminated && !src.alternative.empty() && elseSt.terminated;
      } else if (isLoopOp) {
        cloneInlinedProcedureOps(target, src.initialization,
                                 cloned.initialization, idMap, retSlot, doneSlot,
                                 inLoop);
        cloneInlinedProcedureOps(target, src.condition, cloned.condition, idMap,
                                 retSlot, doneSlot, inLoop);
        for (const auto operand : src.operands) {
          cloned.operands.push_back(mapId(operand, idMap));
        }
        auto bodySt = cloneInlinedProcedureOps(target, src.body, cloned.body,
                                               idMap, retSlot, doneSlot, true);
        cloneInlinedProcedureOps(target, src.step, cloned.step, idMap, retSlot,
                                 doneSlot, true);
        sub.mayReturn = bodySt.mayReturn;
        sub.terminated = false;
      } else {
        for (const auto operand : src.operands) {
          cloned.operands.push_back(mapId(operand, idMap));
        }
        auto bodySt = cloneInlinedProcedureOps(target, src.body, cloned.body,
                                               idMap, retSlot, doneSlot, inLoop);
        sub = bodySt;
      }
      dstOps.push_back(std::move(cloned));
      if (sub.terminated) {
        status.terminated = true;
        status.mayReturn = status.mayReturn || sub.mayReturn;
        return status;
      }
      if (sub.mayReturn) {
        status.mayReturn = true;
        if (inLoop) {
          auto guard =
              target.makeOperation(CallableOperationKind::If, "", src.location);
          const CallableValueId condId =
              emitLoad(target, guard.condition, doneSlot, "bool", src.location);
          guard.operands = {condId};
          auto thenBlk = target.makeOperation(CallableOperationKind::Block, "",
                                              src.location);
          thenBlk.body.push_back(
              target.makeOperation(CallableOperationKind::Break, "", src.location));
          guard.body.push_back(std::move(thenBlk));
          dstOps.push_back(std::move(guard));
        } else if (i + 1 < srcOps.size()) {
          auto guard =
              target.makeOperation(CallableOperationKind::If, "", src.location);
          const CallableValueId loaded =
              emitLoad(target, guard.condition, doneSlot, "bool", src.location);
          auto notOp =
              target.makeOperation(CallableOperationKind::Unary, "", src.location);
          notOp.attributes = {{"operator", "!"}, {"type", "bool"}};
          notOp.operands = {loaded};
          const CallableValueId notId = notOp.id;
          guard.condition.push_back(std::move(notOp));
          guard.operands = {notId};
          auto thenBlk = target.makeOperation(CallableOperationKind::Block, "",
                                              src.location);
          std::vector<CallableOperation> tail(srcOps.begin() + static_cast<std::ptrdiff_t>(i + 1),
                                              srcOps.end());
          auto tailSt = cloneInlinedProcedureOps(target, tail, thenBlk.body,
                                                 idMap, retSlot, doneSlot, inLoop);
          guard.body.push_back(std::move(thenBlk));
          dstOps.push_back(std::move(guard));
          status.mayReturn = status.mayReturn || tailSt.mayReturn;
          return status;
        }
      }
    }
    return status;
  }

  const ActiveAbortHandler *findActiveAbort(
      const std::vector<ActiveAbortHandler> &active,
      const std::string &alias,
      const std::string &effectName) const {
    if (!alias.empty()) {
      for (auto it = active.rbegin(); it != active.rend(); ++it) {
        if (it->binding.effectAlias == alias) return &*it;
      }
    }
    for (auto it = active.rbegin(); it != active.rend(); ++it) {
      if (it->binding.handledEffect == effectName) return &*it;
    }
    return nullptr;
  }

  CallableValueId buildAnyAbortedCondition(
      CallableGraph &target,
      std::vector<CallableOperation> &condOps,
      const std::vector<ActiveAbortHandler> &active,
      const std::set<std::size_t> &ordinals,
      SourceLocation loc) {
    std::vector<CallableValueId> slots;
    for (const auto &ah : active) {
      if (ordinals.contains(ah.ordinal)) slots.push_back(ah.abortedSlot);
    }
    if (slots.size() == 1) {
      return emitLoad(target, condOps, slots.front(), "bool", loc);
    }
    // ScalarLowering supports `==`/`!=` on `bool` (not `||`); use a short-circuit
    // `If` chain into a local slot when multiple Class 2 handlers are active.
    const CallableValueId accSlot = emitZeroInitSlot(
        target, condOps, "__eff_any_aborted", "bool", loc);
    for (CallableValueId s : slots) {
      const CallableValueId val = emitLoad(target, condOps, s, "bool", loc);
      auto setIf = target.makeOperation(CallableOperationKind::If, "", loc);
      setIf.operands = {val};
      auto blk = target.makeOperation(CallableOperationKind::Block, "", loc);
      const CallableValueId cTrue =
          emitLiteral(target, blk.body, "bool", "boolean", "true", loc);
      emitAssign(target, blk.body, accSlot, cTrue, loc);
      setIf.body.push_back(std::move(blk));
      condOps.push_back(std::move(setIf));
    }
    return emitLoad(target, condOps, accSlot, "bool", loc);
  }

  void emitAbortDispatch(CallableGraph &target,
                         std::vector<CallableOperation> &out,
                         const ActiveAbortHandler &ah,
                         SourceLocation loc,
                         bool unconditional = false) {
    auto emitDispatchBody = [&](std::vector<CallableOperation> &dst) {
      const std::size_t opCount = ah.graph->operations.size();
      for (std::size_t j = 0; j < opCount; ++j) {
        const auto &opGraph = ah.graph->operations[j];
        auto emitOpBody = [&](std::vector<CallableOperation> &opDst) {
          IdMap idMap = ah.setupIdMap;
          std::size_t pIdx = 0;
          for (const auto &p : opGraph.parameters) {
            if (!p.id) continue;
            if (pIdx < ah.argSlots[j].size()) {
              const CallableValueId loadedArg =
                  emitLoad(target, opDst, ah.argSlots[j][pIdx], p.type, p.location);
              idMap[*p.id] = loadedArg;
            }
            ++pIdx;
          }
          cloneHandlerOps(target, opGraph.body, opDst, idMap,
                          ah.binding.lifetimeArgs, ah.binding.contextArg);
        };

        if (opCount == 1) {
          emitOpBody(dst);
        } else {
          auto tagIf = target.makeOperation(CallableOperationKind::If, "",
                                            opGraph.location);
          const CallableValueId tagVal =
              emitLoad(target, tagIf.condition, *ah.opTagSlot, "i32",
                       opGraph.location);
          const CallableValueId tagLit = emitLiteral(
              target, tagIf.condition, "i32", "integer", std::to_string(j),
              opGraph.location);
          auto eqOp = target.makeOperation(CallableOperationKind::Binary, "",
                                           opGraph.location);
          eqOp.attributes = {{"operator", "=="}, {"type", "bool"}};
          eqOp.operands = {tagVal, tagLit};
          const CallableValueId eqId = eqOp.id;
          tagIf.condition.push_back(std::move(eqOp));
          tagIf.operands = {eqId};

          auto opBlk = target.makeOperation(CallableOperationKind::Block, "",
                                            opGraph.location);
          emitOpBody(opBlk.body);
          tagIf.body.push_back(std::move(opBlk));
          dst.push_back(std::move(tagIf));
        }
      }
    };

    if (unconditional) {
      emitDispatchBody(out);
      return;
    }

    auto outerIf = target.makeOperation(CallableOperationKind::If, "", loc);
    const CallableValueId abortedVal =
        emitLoad(target, outerIf.condition, ah.abortedSlot, "bool", loc);
    outerIf.operands = {abortedVal};

    auto thenBlk = target.makeOperation(CallableOperationKind::Block, "", loc);
    emitDispatchBody(thenBlk.body);
    outerIf.body.push_back(std::move(thenBlk));
    out.push_back(std::move(outerIf));
  }

  RewriteStatus rewriteOps(CallableGraph &target,
                           std::vector<CallableOperation> &ops,
                           std::vector<CallableOperation> &out,
                           std::vector<ActiveAbortHandler> &active,
                           IdMap &valueRemap,
                           bool inLoop) {
    RewriteStatus total;
    for (std::size_t i = 0; i < ops.size(); ++i) {
      auto &op = ops[i];
      for (auto &operand : op.operands) operand = resolveId(operand, valueRemap);

      // 1. Class 2 HandlerRegion: allocate abort slots, rewrite body, then emit
      // structured abort dispatch strictly outside all inner scopes!
      if (op.kind == CallableOperationKind::HandlerRegion) {
        std::vector<HandlerBindingRecord> remainingBindings;
        std::vector<ActiveAbortHandler> localHandlers;
        const std::size_t savedActiveSize = active.size();

        for (auto &b : op.handlerBindings) {
          for (auto &operand : b.runtimeOperands)
            operand = resolveId(operand, valueRemap);
          const auto hIt = handlers_.find(b.handlerName);
          if (b.handlerClass == "class2_abortive" && hIt != handlers_.end()) {
            ActiveAbortHandler ah;
            ah.ordinal = nextAbortOrdinal_++;
            ah.binding = b;
            ah.graph = hIt->second;

            // Bind handler constructor parameters to actual runtime operands.
            std::size_t rtIdx = 0;
            for (const auto &hp : ah.graph->parameters) {
              if (!hp.id) continue;
              if (rtIdx < b.runtimeOperands.size()) {
                ah.setupIdMap[*hp.id] = b.runtimeOperands[rtIdx++];
              }
            }
            // Emit handler setup statements in outer scope (so setup state is
            // visible in both body and abort dispatch!).
            if (!ah.graph->setupBody.empty()) {
              cloneHandlerOps(target, ah.graph->setupBody, out, ah.setupIdMap,
                              b.lifetimeArgs, b.contextArg);
            }
            // Emit zero-initialized abort flag, optional op tag, and arg slots.
            const std::string pfx =
                "__eff_abort_" + std::to_string(ah.ordinal);
            ah.abortedSlot =
                emitZeroInitSlot(target, out, pfx + "_flag", "bool", b.location);
            if (ah.graph->operations.size() > 1) {
              ah.opTagSlot = emitZeroInitSlot(target, out, pfx + "_tag", "i32",
                                              b.location);
            }
            ah.argSlots.resize(ah.graph->operations.size());
            for (std::size_t j = 0; j < ah.graph->operations.size(); ++j) {
              const auto &opGraph = ah.graph->operations[j];
              std::size_t pIdx = 0;
              for (const auto &p : opGraph.parameters) {
                if (!p.id) continue;
                const CallableValueId slotId = emitZeroInitSlot(
                    target, out,
                    pfx + "_op" + std::to_string(j) + "_a" +
                        std::to_string(pIdx++),
                    p.type, p.location);
                ah.argSlots[j].push_back(slotId);
              }
            }
            localHandlers.push_back(ah);
            active.push_back(std::move(ah));
          } else {
            remainingBindings.push_back(std::move(b));
          }
        }

        if (localHandlers.empty()) {
          // No Class 2 handlers on this region — just rewrite its body for any
          // outer active Class 2 handlers.
          std::vector<CallableOperation> rewrittenBody;
          RewriteStatus bodySt =
              rewriteOps(target, op.body, rewrittenBody, active, valueRemap, inLoop);
          op.handlerBindings = std::move(remainingBindings);
          op.body = std::move(rewrittenBody);
          out.push_back(std::move(op));
          if (bodySt.terminated) {
            total.terminated = true;
            total.mayAbortOrdinals.insert(bodySt.mayAbortOrdinals.begin(),
                                          bodySt.mayAbortOrdinals.end());
            return total;
          }
          if (!bodySt.mayAbortOrdinals.empty()) {
            total.mayAbortOrdinals.insert(bodySt.mayAbortOrdinals.begin(),
                                          bodySt.mayAbortOrdinals.end());
            if (!handlePostMayAbort(target, ops, i, out, active, valueRemap,
                                    inLoop, bodySt.mayAbortOrdinals, total)) {
              return total;
            }
          }
          continue;
        }

        // Rewrite the region body with the new Class 2 handlers active.
        // Note: inner `inLoop = false` so a `perform` targeting THIS handler
        // unwinds to THIS handler's dispatch right after the region, not an
        // outer loop! Wait — if an outer loop surrounds this `handle` block,
        // `inLoop = false` inside the `handle` body means inner loops still set
        // `inLoop = true` and break cleanly, while top-level `perform` falls out
        // of the `handle` body directly to the abort dispatch right below!
        std::vector<CallableOperation> rewrittenBody;
        RewriteStatus bodySt =
            rewriteOps(target, op.body, rewrittenBody, active, valueRemap, false);
        active.resize(savedActiveSize);

        // Emit the wrapped region body (preserving LifetimeScope or remaining
        // Class 3 bindings cleanly).
        if (remainingBindings.empty()) {
          const auto lifeIt = op.attributes.find("lifetime");
          if (lifeIt != op.attributes.end() && !lifeIt->second.empty()) {
            op.kind = CallableOperationKind::LifetimeScope;
            op.handlerBindings.clear();
            op.body = std::move(rewrittenBody);
            out.push_back(std::move(op));
          } else {
            auto blk =
                target.makeOperation(CallableOperationKind::Block, "", op.location);
            blk.body = std::move(rewrittenBody);
            out.push_back(std::move(blk));
          }
        } else {
          op.handlerBindings = std::move(remainingBindings);
          op.body = std::move(rewrittenBody);
          out.push_back(std::move(op));
        }

        // Emit abort dispatch for each local Class 2 handler right outside the
        // region (inner scopes have already exited and unwound!).
        std::set<std::size_t> localOrdinals;
        for (const auto &lh : localHandlers) localOrdinals.insert(lh.ordinal);

        std::set<std::size_t> outerAborts;
        for (std::size_t ord : bodySt.mayAbortOrdinals) {
          if (!localOrdinals.contains(ord)) outerAborts.insert(ord);
        }

        const bool onlyLocalSingleHandler =
            (localHandlers.size() == 1 && outerAborts.empty());
        const bool unconditionalDispatch =
            onlyLocalSingleHandler && bodySt.nonAbortTerminated &&
            !bodySt.mayAbortOrdinals.empty();
        for (const auto &lh : localHandlers) {
          emitAbortDispatch(target, out, lh, op.location, unconditionalDispatch);
        }

        if (unconditionalDispatch) {
          // Check if the unconditional dispatch itself ends with a `Return`.
          if (!out.empty() && out.back().kind == CallableOperationKind::Return) {
            total.terminated = true;
            total.nonAbortTerminated = true;
            return total;
          }
        }
        if (bodySt.terminated && bodySt.mayAbortOrdinals.empty()) {
          total.terminated = true;
          total.nonAbortTerminated = true;
          return total;
        }
        if (!outerAborts.empty()) {
          total.mayAbortOrdinals.insert(outerAborts.begin(), outerAborts.end());
          if (!handlePostMayAbort(target, ops, i, out, active, valueRemap,
                                  inLoop, outerAborts, total)) {
            return total;
          }
        }
        continue;
      }

      // 2. `Perform` targeting an active Class 2 abortive handler!
      if (op.kind == CallableOperationKind::Perform) {
        const std::string alias =
            op.attributes.contains("alias") ? op.attributes.at("alias") : "";
        const std::string effName =
            op.attributes.contains("effect") ? op.attributes.at("effect") : alias;
        const std::string opName =
            op.attributes.contains("operation") ? op.attributes.at("operation") : "";
        if (const auto *ah = findActiveAbort(active, alias, effName)) {
          std::size_t opIdx = 0;
          bool foundOp = false;
          for (std::size_t j = 0; j < ah->graph->operations.size(); ++j) {
            if (ah->graph->operations[j].name == opName) {
              opIdx = j;
              foundOp = true;
              break;
            }
          }
          if (foundOp) {
            for (std::size_t p = 0;
                 p < ah->argSlots[opIdx].size() && p < op.operands.size(); ++p) {
              emitAssign(target, out, ah->argSlots[opIdx][p], op.operands[p],
                         op.location);
            }
            if (ah->opTagSlot) {
              const CallableValueId tagLit =
                  emitLiteral(target, out, "i32", "integer",
                              std::to_string(opIdx), op.location);
              emitAssign(target, out, *ah->opTagSlot, tagLit, op.location);
            }
            const CallableValueId cTrue = emitLiteral(
                target, out, "bool", "boolean", "true", op.location);
            emitAssign(target, out, ah->abortedSlot, cTrue, op.location);
            total.mayAbortOrdinals.insert(ah->ordinal);
            if (inLoop) {
              out.push_back(target.makeOperation(CallableOperationKind::Break,
                                                 "", op.location));
              total.terminated = true;
            }
            // Any remaining statements in this straight-line block are dead
            // after an unconditional abort!
            return total;
          }
        }
        out.push_back(std::move(op));
        continue;
      }

      // 3. Cross-procedure Class 2 propagation: inline a called user procedure
      // whose effect row includes an active Class 2 handled effect!
      if (op.kind == CallableOperationKind::Call &&
          op.attributes.contains("callee_kind") &&
          op.attributes.at("callee_kind") == "procedure" &&
          !active.empty()) {
        if (auto pIt = procedures_.find(op.name); pIt != procedures_.end()) {
          const ProcedureGraph *callee = pIt->second;
          const auto eIt = callee->attributes().find("effects");
          bool matchesActiveClass2 = false;
          if (eIt != callee->attributes().end() && !eIt->second.empty()) {
            for (const auto &effItem : splitCommaList(eIt->second)) {
              const std::string effBase = baseEffectName(effItem);
              if (findActiveAbort(active, effBase, effBase)) {
                matchesActiveClass2 = true;
                break;
              }
            }
          }
          if (matchesActiveClass2) {
            inlinedOriginals_.insert(callee->name());
            const std::string retType =
                callee->attributes().contains("return_type")
                    ? callee->attributes().at("return_type")
                    : "void";
            const std::string ipfx =
                "__eff_inline_" + std::to_string(nextInlineOrdinal_++);
            const CallableValueId doneSlot =
                emitZeroInitSlot(target, out, ipfx + "_done", "bool", op.location);
            std::optional<CallableValueId> retSlot;
            if (retType != "void") {
              retSlot = emitZeroInitSlot(target, out, ipfx + "_ret", retType,
                                         op.location);
            }
            IdMap inlineMap;
            std::size_t argIdx = 0;
            for (const auto &cp : callee->parameters()) {
              if (!cp.id) continue;
              if (argIdx < op.operands.size()) {
                inlineMap[*cp.id] = op.operands[argIdx++];
              }
            }
            std::vector<CallableOperation> inlinedOps;
            cloneInlinedProcedureOps(target, callee->body(), inlinedOps,
                                     inlineMap, retSlot, doneSlot, false);
            auto inlineBlk = target.makeOperation(CallableOperationKind::Block,
                                                  "", op.location);
            RewriteStatus subSt = rewriteOps(target, inlinedOps, inlineBlk.body,
                                             active, valueRemap, inLoop);
            out.push_back(std::move(inlineBlk));
            if (retSlot) {
              const CallableValueId loadedRet =
                  emitLoad(target, out, *retSlot, retType, op.location);
              valueRemap[op.id] = loadedRet;
            }
            if (subSt.terminated) {
              total.terminated = true;
              total.mayAbortOrdinals.insert(subSt.mayAbortOrdinals.begin(),
                                            subSt.mayAbortOrdinals.end());
              return total;
            }
            if (!subSt.mayAbortOrdinals.empty()) {
              total.mayAbortOrdinals.insert(subSt.mayAbortOrdinals.begin(),
                                            subSt.mayAbortOrdinals.end());
              if (!handlePostMayAbort(target, ops, i, out, active, valueRemap,
                                      inLoop, subSt.mayAbortOrdinals, total)) {
                return total;
              }
            }
            continue;
          }
        }
      }

      // 4. Terminators (`Return`, `Break`, `Continue`): pass through and stop!
      if (op.kind == CallableOperationKind::Return ||
          op.kind == CallableOperationKind::Break ||
          op.kind == CallableOperationKind::Continue) {
        const bool isRet = (op.kind == CallableOperationKind::Return);
        out.push_back(std::move(op));
        total.terminated = true;
        if (isRet) total.nonAbortTerminated = true;
        return total;
      }

      // 5. Structured control flow & lexical scopes.
      const bool isLoopOp =
          (op.kind == CallableOperationKind::For ||
           op.kind == CallableOperationKind::While ||
           op.kind == CallableOperationKind::Until ||
           op.kind == CallableOperationKind::Loop);
      RewriteStatus sub;
      if (op.kind == CallableOperationKind::If ||
          op.kind == CallableOperationKind::FairChoice) {
        if (!op.condition.empty()) {
          std::vector<CallableOperation> rc;
          rewriteOps(target, op.condition, rc, active, valueRemap, inLoop);
          op.condition = std::move(rc);
        }
        RewriteStatus thenSt, elseSt;
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          thenSt = rewriteOps(target, op.body, rb, active, valueRemap, inLoop);
          op.body = std::move(rb);
        }
        if (!op.alternative.empty()) {
          std::vector<CallableOperation> ra;
          elseSt =
              rewriteOps(target, op.alternative, ra, active, valueRemap, inLoop);
          op.alternative = std::move(ra);
        }
        sub.mayAbortOrdinals.insert(thenSt.mayAbortOrdinals.begin(),
                                    thenSt.mayAbortOrdinals.end());
        sub.mayAbortOrdinals.insert(elseSt.mayAbortOrdinals.begin(),
                                    elseSt.mayAbortOrdinals.end());
        sub.terminated =
            thenSt.terminated && !op.alternative.empty() && elseSt.terminated;
        sub.nonAbortTerminated =
            thenSt.nonAbortTerminated && !op.alternative.empty() &&
            elseSt.nonAbortTerminated;
      } else if (isLoopOp) {
        if (!op.initialization.empty()) {
          std::vector<CallableOperation> ri;
          rewriteOps(target, op.initialization, ri, active, valueRemap, inLoop);
          op.initialization = std::move(ri);
        }
        if (!op.condition.empty()) {
          std::vector<CallableOperation> rc;
          rewriteOps(target, op.condition, rc, active, valueRemap, inLoop);
          op.condition = std::move(rc);
        }
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          RewriteStatus bodySt =
              rewriteOps(target, op.body, rb, active, valueRemap, true);
          op.body = std::move(rb);
          sub.mayAbortOrdinals = std::move(bodySt.mayAbortOrdinals);
        }
        if (!op.step.empty()) {
          std::vector<CallableOperation> rs;
          rewriteOps(target, op.step, rs, active, valueRemap, true);
          op.step = std::move(rs);
        }
        sub.terminated = false;
      } else {
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          sub = rewriteOps(target, op.body, rb, active, valueRemap, inLoop);
          op.body = std::move(rb);
        }
      }

      const SourceLocation opLoc = op.location;
      out.push_back(std::move(op));
      if (sub.terminated) {
        total.terminated = true;
        if (sub.nonAbortTerminated) total.nonAbortTerminated = true;
        total.mayAbortOrdinals.insert(sub.mayAbortOrdinals.begin(),
                                      sub.mayAbortOrdinals.end());
        return total;
      }
      if (!sub.mayAbortOrdinals.empty()) {
        if (sub.nonAbortTerminated) total.nonAbortTerminated = true;
        total.mayAbortOrdinals.insert(sub.mayAbortOrdinals.begin(),
                                      sub.mayAbortOrdinals.end());
        (void)opLoc;
        if (!handlePostMayAbort(target, ops, i, out, active, valueRemap, inLoop,
                                sub.mayAbortOrdinals, total)) {
          return total;
        }
      }
    }
    return total;
  }

  // Returns false if remaining ops were consumed inside a guarded `If` tail
  // (caller should return immediately).
  bool handlePostMayAbort(CallableGraph &target,
                          std::vector<CallableOperation> &ops,
                          std::size_t currentIdx,
                          std::vector<CallableOperation> &out,
                          std::vector<ActiveAbortHandler> &active,
                          IdMap &valueRemap,
                          bool inLoop,
                          const std::set<std::size_t> &abortedOrdinals,
                          RewriteStatus &total) {
    const SourceLocation loc = ops[currentIdx].location;
    if (inLoop) {
      auto brkIf = target.makeOperation(CallableOperationKind::If, "", loc);
      const CallableValueId condId = buildAnyAbortedCondition(
          target, brkIf.condition, active, abortedOrdinals, loc);
      brkIf.operands = {condId};
      auto thenBlk =
          target.makeOperation(CallableOperationKind::Block, "", loc);
      thenBlk.body.push_back(
          target.makeOperation(CallableOperationKind::Break, "", loc));
      brkIf.body.push_back(std::move(thenBlk));
      out.push_back(std::move(brkIf));
      return true;
    }
    if (currentIdx + 1 >= ops.size()) return true;

    // Wrap all remaining statements `[currentIdx + 1 .. ops.size())` inside
    // `if (!aborted) { ... }`.
    auto guardIf = target.makeOperation(CallableOperationKind::If, "", loc);
    const CallableValueId anyAborted = buildAnyAbortedCondition(
        target, guardIf.condition, active, abortedOrdinals, loc);
    auto notOp = target.makeOperation(CallableOperationKind::Unary, "", loc);
    notOp.attributes = {{"operator", "!"}, {"type", "bool"}};
    notOp.operands = {anyAborted};
    const CallableValueId notId = notOp.id;
    guardIf.condition.push_back(std::move(notOp));
    guardIf.operands = {notId};

    std::vector<CallableOperation> remaining;
    remaining.reserve(ops.size() - (currentIdx + 1));
    for (std::size_t k = currentIdx + 1; k < ops.size(); ++k) {
      remaining.push_back(std::move(ops[k]));
    }
    auto thenBlk = target.makeOperation(CallableOperationKind::Block, "", loc);
    RewriteStatus tailSt =
        rewriteOps(target, remaining, thenBlk.body, active, valueRemap, false);
    guardIf.body.push_back(std::move(thenBlk));
    out.push_back(std::move(guardIf));
    if (tailSt.nonAbortTerminated) total.nonAbortTerminated = true;
    total.mayAbortOrdinals.insert(tailSt.mayAbortOrdinals.begin(),
                                  tailSt.mayAbortOrdinals.end());
    return false;
  }

  void lowerCallable(CallableGraph &callable) {
    std::vector<ActiveAbortHandler> active;
    IdMap valueRemap;
    std::vector<CallableOperation> rewritten;
    rewriteOps(callable, callable.body(), rewritten, active, valueRemap, false);
    if (!valueRemap.empty()) {
      remapOperandsRecursive(rewritten, valueRemap);
    }
    callable.setBody(std::move(rewritten));
  }

  Module &module_;
  std::unordered_map<std::string, const HandlerGraph *> handlers_;
  std::unordered_map<std::string, const ProcedureGraph *> procedures_;
  std::unordered_set<std::string> inlinedOriginals_;
  std::size_t nextAbortOrdinal_ = 0;
  std::size_t nextInlineOrdinal_ = 0;
};

} // namespace

void AbortiveHandlerLoweringPass::run(Module &module) const {
  AbortiveLowerer(module).run();
}

} // namespace metreon::graphir::passes
