#include "metreon/GraphIR/Passes.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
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

// Single-hop translation across distinct ID namespaces (handler/callee -> target).
// Must NEVER chase transitively, as target IDs can numerically overlap handler IDs!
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

struct SplitOpClause {
  const HandlerOpGraph *opGraph = nullptr;
  std::vector<CallableOperation> preOps;
  const CallableOperation *resumeOp = nullptr;
  std::vector<CallableOperation> postOps;
  bool hasNonTrivialPost = false;
};

SplitOpClause splitOpClause(const HandlerOpGraph &opGraph) {
  SplitOpClause split;
  split.opGraph = &opGraph;
  bool afterResume = false;
  for (const auto &op : opGraph.body) {
    if (!afterResume) {
      if (op.kind == CallableOperationKind::Resume) {
        split.resumeOp = &op;
        afterResume = true;
      } else {
        split.preOps.push_back(op);
      }
    } else {
      split.postOps.push_back(op);
    }
  }
  // Check whether `postOps` is trivial pass-through:
  //   - empty, OR
  //   - `[Return(resumeId)]`, OR
  //   - `[Variable x = resumeId; Return(x)]` (with optional single Load if slot).
  if (split.resumeOp && !split.postOps.empty()) {
    const CallableValueId resId = split.resumeOp->id;
    bool trivial = false;
    if (split.postOps.size() == 1 &&
        split.postOps[0].kind == CallableOperationKind::Return &&
        (split.postOps[0].operands.empty() ||
         split.postOps[0].operands.front() == resId)) {
      trivial = true;
    } else if (split.postOps.size() == 2 &&
               split.postOps[0].kind == CallableOperationKind::Variable &&
               split.postOps[0].operands.size() == 1 &&
               split.postOps[0].operands.front() == resId &&
               split.postOps[1].kind == CallableOperationKind::Return &&
               split.postOps[1].operands.size() == 1 &&
               split.postOps[1].operands.front() == split.postOps[0].id) {
      trivial = true;
    }
    split.hasNonTrivialPost = !trivial;
  }
  return split;
}

struct CapturedSite {
  std::size_t siteIndex = 0;
  std::size_t opIndex = 0;
  CallableValueId activeSlot = 0;
  std::vector<CallableValueId> argSlots;
  SourceLocation location;
};

struct ActiveCoroHandler {
  std::size_t ordinal = 0;
  HandlerBindingRecord binding;
  const HandlerGraph *graph = nullptr;
  std::vector<SplitOpClause> splitOps;
  IdMap setupIdMap;
  CallableValueId stateSlot = 0;
  CallableValueId abortedSlot = 0;
  CallableValueId returnedSlot = 0;
  CallableValueId exitedSlot = 0;
  std::optional<CallableValueId> resultSlot;
  std::string enclosingReturnType = "void";
  std::vector<CapturedSite> capturedSites;
};

struct CoroRewriteStatus {
  bool terminated = false;
  bool nonAbortReturned = false;
  std::set<std::size_t> mayExitOrdinals;
};

class OneShotCoroutineLowerer {
public:
  explicit OneShotCoroutineLowerer(Module &module) : module_(module) {
    for (const auto &h : module_.handlerGraphs()) {
      handlers_[h.name] = &h;
    }
    for (const auto &p : module_.procedureGraphs()) {
      procedures_[p.name()] = &p;
    }
  }

  void run() {
    bool hasAnyClass3 = false;
    auto checkCallable = [&](const CallableGraph &cg) {
      if (hasAnyClass3) return;
      walkCallableOperations(cg.body(), [&](const CallableOperation &op) {
        if (op.kind == CallableOperationKind::HandlerRegion) {
          for (const auto &b : op.handlerBindings) {
            if (b.handlerClass == "class3_linear_one_shot") hasAnyClass3 = true;
          }
        }
      });
    };
    for (const auto &k : module_.kernelGraphs()) checkCallable(k);
    for (const auto &s : module_.stageGraphs()) checkCallable(s);
    for (const auto &p : module_.procedureGraphs()) checkCallable(p);
    if (!hasAnyClass3) return;

    for (auto &k : module_.kernelGraphs()) lowerCallable(k, /*isGpu=*/true);
    for (auto &s : module_.stageGraphs()) {
      const bool isGpu =
          s.attributes().contains("execution_domain") &&
          s.attributes().at("execution_domain") == "Gpu";
      lowerCallable(s, isGpu);
    }
    for (auto &p : module_.procedureGraphs()) {
      const bool isGpu =
          p.attributes().contains("execution_domain") &&
          p.attributes().at("execution_domain") == "Gpu";
      lowerCallable(p, isGpu);
    }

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
  ContextMetadataRef getOrCreateLoopContext(bool isGpu, SourceLocation loc) {
    const std::string targetName = isGpu ? "Gpu::Loop" : "Host::Loop";
    for (const auto &ctx : module_.contexts()) {
      if (ctx && ctx->name() == targetName && ctx->genericArity() == 0 &&
          ctx->hasIdentifier()) {
        return ctx;
      }
    }
    const std::string ident = isGpu ? "__coro_gpu_loop" : "__coro_host_loop";
    return module_.addContextMetadata(targetName, ident, 0,
                                      ContextResolution::Declared, loc);
  }

  // Synthesizes a first-class GraphIR `ResourceGraph` (`metreon.resource`)
  // describing the zero-heap stackless FSM states and transitions of a lowered
  // Class 3 linear one-shot coroutine handler.
  void synthesizeCoroutineResourceFSM(const std::string &callableName,
                                      const ActiveCoroHandler &ch,
                                      SourceLocation loc) {
    const std::string resName =
        "__coro_fsm_" + callableName + "_" + std::to_string(ch.ordinal);
    std::map<std::string, std::string> resAttrs = {
        {"coroutine_effect", ch.binding.handledEffect},
        {"coroutine_handler", ch.binding.handlerName},
        {"coroutine_lowering", "stackless_fsm"},
        {"generic_arity", "0"},
        {"generic_parameters", ""}};
    ResourceGraph &rg =
        module_.addResourceGraph(resName, std::move(resAttrs), loc);

    auto makeStateAttrs = [](bool withStateField) {
      std::map<std::string, std::string> a;
      if (withStateField) {
        a["field_count"] = "1";
        a["field.0.name"] = "state";
        a["field.0.type"] = "i32";
      } else {
        a["field_count"] = "0";
      }
      return a;
    };

    const ResourceNodeId stInit =
        rg.addState("Init", makeStateAttrs(true), loc);
    const ResourceNodeId stRunning =
        rg.addState("Running", makeStateAttrs(true), loc);
    const ResourceNodeId stPost =
        rg.addState("PostResume", makeStateAttrs(true), loc);
    const ResourceNodeId stDone =
        rg.addState("Done", makeStateAttrs(false), loc);
    const ResourceNodeId stAborted =
        rg.addState("Aborted", makeStateAttrs(false), loc);
    rg.addEntryState(stInit);

    auto addTr = [&](ResourceNodeId from, const std::string &fromName,
                     ResourceNodeId to, const std::string &toName,
                     const std::string &trName) {
      std::map<std::string, std::string> trAttrs = {
          {"await", "false"},
          {"context_evidence", ""},
          {"effects", ""},
          {"generic_parameters", ""},
          {"name", trName},
          {"parameters", "self: own " + fromName},
          {"source_type", "own " + fromName},
          {"target_type", toName},
          {"where", ""}};
      rg.addTransition(from, to, std::move(trAttrs), loc);
    };

    addTr(stInit, "Init", stRunning, "Running", "start");
    for (const auto &opGraph : ch.graph->operations) {
      const std::string yStateName = "Yield_" + opGraph.name;
      const ResourceNodeId stYield =
          rg.addState(yStateName, makeStateAttrs(true), opGraph.location);
      addTr(stRunning, "Running", stYield, yStateName, "yield_" + opGraph.name);
      addTr(stYield, yStateName, stRunning, "Running", "resume_" + opGraph.name);
      addTr(stYield, yStateName, stAborted, "Aborted", "abort_" + opGraph.name);
    }
    addTr(stRunning, "Running", stPost, "PostResume", "unwind");
    addTr(stPost, "PostResume", stDone, "Done", "complete");
  }

  // Clones handler setup / pre-resume / post-resume ops.
  // - In `Mode::Setup`: ordinary clone.
  // - In `Mode::PreResume`: any `Return` becomes an affine abort
  //   (`aborted = true; state = -2; if non-void operand: result = v, returned = true`).
  // - In `Mode::PostResume`: any `Return(v)` updates `result = v; returned = true`.
  enum class CloneMode { Setup, PreResume, PostResume };

  struct CloneStatus {
    bool mayAbort = false;
  };

  CloneStatus cloneHandlerOps(
      CallableGraph &target,
      const std::vector<CallableOperation> &srcOps,
      std::vector<CallableOperation> &dstOps,
      IdMap &idMap,
      const ActiveCoroHandler &ch,
      CloneMode mode,
      const CallableOperation *tailResumeOp = nullptr,
      std::optional<CallableValueId> tailResumeSlot = std::nullopt) {
    CloneStatus st;
    for (std::size_t i = 0; i < srcOps.size(); ++i) {
      const auto &src = srcOps[i];
      if (src.kind == CallableOperationKind::Return) {
        if (mode == CloneMode::PreResume) {
          if (ch.resultSlot && !src.operands.empty()) {
            emitAssign(target, dstOps, *ch.resultSlot,
                       mapId(src.operands.front(), idMap), src.location);
            const CallableValueId cTrue = emitLiteral(
                target, dstOps, "bool", "boolean", "true", src.location);
            emitAssign(target, dstOps, ch.returnedSlot, cTrue, src.location);
          }
          const CallableValueId cTrue = emitLiteral(
              target, dstOps, "bool", "boolean", "true", src.location);
          emitAssign(target, dstOps, ch.abortedSlot, cTrue, src.location);
          emitAssign(target, dstOps, ch.exitedSlot, cTrue, src.location);
          const CallableValueId cAborted = emitLiteral(
              target, dstOps, "i32", "integer", "-2", src.location);
          emitAssign(target, dstOps, ch.stateSlot, cAborted, src.location);
          st.mayAbort = true;
          return st;
        }
        if (mode == CloneMode::PostResume) {
          if (ch.resultSlot && !src.operands.empty()) {
            emitAssign(target, dstOps, *ch.resultSlot,
                       mapId(src.operands.front(), idMap), src.location);
            const CallableValueId cTrue = emitLiteral(
                target, dstOps, "bool", "boolean", "true", src.location);
            emitAssign(target, dstOps, ch.returnedSlot, cTrue, src.location);
          }
          return st;
        }
      }

      CallableOperation cloned =
          target.makeOperation(src.kind, src.name, src.location);
      idMap[src.id] = cloned.id;
      cloned.attributes = src.attributes;
      if (auto tIt = cloned.attributes.find("type");
          tIt != cloned.attributes.end()) {
        tIt->second = substituteLifetimes(tIt->second, ch.binding.lifetimeArgs);
      }
      if (auto lIt = cloned.attributes.find("lifetime");
          lIt != cloned.attributes.end()) {
        if (auto mIt = ch.binding.lifetimeArgs.find(lIt->second);
            mIt != ch.binding.lifetimeArgs.end()) {
          lIt->second = mIt->second;
        }
      }
      if (auto llIt = cloned.attributes.find("loan_lifetime");
          llIt != cloned.attributes.end()) {
        if (auto mIt = ch.binding.lifetimeArgs.find(llIt->second);
            mIt != ch.binding.lifetimeArgs.end()) {
          llIt->second = mIt->second;
        }
      }
      cloned.context = ch.binding.contextArg
                           ? ch.binding.contextArg
                           : (src.context ? src.context : target.context());
      cloned.loopContext = src.loopContext;

      CloneStatus sub;
      cloneHandlerOps(target, src.initialization, cloned.initialization, idMap,
                      ch, mode);
      cloneHandlerOps(target, src.condition, cloned.condition, idMap, ch, mode);
      for (const auto operand : src.operands) {
        cloned.operands.push_back(mapId(operand, idMap));
      }
      auto bodySt =
          cloneHandlerOps(target, src.body, cloned.body, idMap, ch, mode);
      auto altSt = cloneHandlerOps(target, src.alternative, cloned.alternative,
                                   idMap, ch, mode);
      cloneHandlerOps(target, src.step, cloned.step, idMap, ch, mode);
      cloneHandlerOps(target, src.offerBranches, cloned.offerBranches, idMap,
                      ch, mode);
      sub.mayAbort = bodySt.mayAbort || altSt.mayAbort;
      dstOps.push_back(std::move(cloned));

      if (mode == CloneMode::PreResume && sub.mayAbort) {
        st.mayAbort = true;
        if (i + 1 < srcOps.size() || (tailResumeOp && tailResumeSlot)) {
          auto guardIf =
              target.makeOperation(CallableOperationKind::If, "", src.location);
          const CallableValueId ab =
              emitLoad(target, guardIf.condition, ch.abortedSlot, "bool",
                       src.location);
          auto notOp = target.makeOperation(CallableOperationKind::Unary, "",
                                            src.location);
          notOp.attributes = {{"operator", "!"}, {"type", "bool"}};
          notOp.operands = {ab};
          const CallableValueId notId = notOp.id;
          guardIf.condition.push_back(std::move(notOp));
          guardIf.operands = {notId};
          std::vector<CallableOperation> tail(
              srcOps.begin() + static_cast<std::ptrdiff_t>(i + 1), srcOps.end());
          auto thenBlk = target.makeOperation(CallableOperationKind::Block, "",
                                              src.location);
          cloneHandlerOps(target, tail, thenBlk.body, idMap, ch, mode,
                          tailResumeOp, tailResumeSlot);
          guardIf.body.push_back(std::move(thenBlk));
          dstOps.push_back(std::move(guardIf));
          return st;
        }
      }
    }
    if (mode == CloneMode::PreResume && tailResumeOp && tailResumeSlot &&
        !tailResumeOp->operands.empty()) {
      const CallableValueId argVal =
          mapId(tailResumeOp->operands.front(), idMap);
      emitAssign(target, dstOps, *tailResumeSlot, argVal,
                 tailResumeOp->location);
    }
    return st;
  }

  // Inline a user procedure whose effect row contains an active Class 3 effect.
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
        sub = cloneInlinedProcedureOps(target, src.body, cloned.body, idMap,
                                       retSlot, doneSlot, inLoop);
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
          std::vector<CallableOperation> tail(
              srcOps.begin() + static_cast<std::ptrdiff_t>(i + 1), srcOps.end());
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

  ActiveCoroHandler *findActiveCoro(std::vector<ActiveCoroHandler> &active,
                                    const std::string &alias,
                                    const std::string &effectName) {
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

  CallableValueId buildAnyExitedCondition(
      CallableGraph &target,
      std::vector<CallableOperation> &condOps,
      const std::vector<ActiveCoroHandler> &active,
      const std::set<std::size_t> &ordinals,
      SourceLocation loc) {
    std::vector<CallableValueId> slots;
    for (const auto &ch : active) {
      if (ordinals.contains(ch.ordinal)) slots.push_back(ch.exitedSlot);
    }
    if (slots.size() == 1) {
      return emitLoad(target, condOps, slots.front(), "bool", loc);
    }
    const CallableValueId accSlot = emitZeroInitSlot(
        target, condOps, "__coro_any_exited", "bool", loc);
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

  CoroRewriteStatus rewriteOps(
      CallableGraph &target,
      std::vector<CallableOperation> &ops,
      std::vector<CallableOperation> &out,
      std::vector<ActiveCoroHandler> &active,
      std::vector<CallableOperation> *outerSlotDecls,
      IdMap &valueRemap,
      bool isGpu,
      bool inLoop) {
    CoroRewriteStatus total;
    for (std::size_t i = 0; i < ops.size(); ++i) {
      auto &op = ops[i];
      for (auto &operand : op.operands) operand = resolveId(operand, valueRemap);

      // 1. Class 3 HandlerRegion -> Synthesized `metreon.resource` FSM +
      //    Zero-Heap Stackless `While` State Machine!
      if (op.kind == CallableOperationKind::HandlerRegion) {
        std::vector<HandlerBindingRecord> remainingBindings;
        std::vector<std::size_t> localIndices;
        const std::size_t savedActiveSize = active.size();

        const std::string fnRetTy =
            target.attributes().contains("return_type")
                ? target.attributes().at("return_type")
                : "void";

        for (auto &b : op.handlerBindings) {
          for (auto &operand : b.runtimeOperands)
            operand = resolveId(operand, valueRemap);
          const auto hIt = handlers_.find(b.handlerName);
          if (b.handlerClass == "class3_linear_one_shot" &&
              hIt != handlers_.end()) {
            ActiveCoroHandler ch;
            ch.ordinal = nextCoroOrdinal_++;
            ch.binding = b;
            ch.graph = hIt->second;
            ch.enclosingReturnType = fnRetTy;

            for (const auto &opGraph : ch.graph->operations) {
              ch.splitOps.push_back(splitOpClause(opGraph));
            }

            std::size_t rtIdx = 0;
            for (const auto &hp : ch.graph->parameters) {
              if (!hp.id) continue;
              if (rtIdx < b.runtimeOperands.size()) {
                ch.setupIdMap[*hp.id] = b.runtimeOperands[rtIdx++];
              }
            }
            if (!ch.graph->setupBody.empty()) {
              cloneHandlerOps(target, ch.graph->setupBody, out, ch.setupIdMap,
                              ch, CloneMode::Setup);
            }

            const std::string pfx =
                "__coro_" + std::to_string(ch.ordinal);
            ch.stateSlot =
                emitZeroInitSlot(target, out, pfx + "_state", "i32", b.location);
            ch.abortedSlot =
                emitZeroInitSlot(target, out, pfx + "_aborted", "bool", b.location);
            ch.returnedSlot =
                emitZeroInitSlot(target, out, pfx + "_returned", "bool", b.location);
            ch.exitedSlot =
                emitZeroInitSlot(target, out, pfx + "_exited", "bool", b.location);
            if (fnRetTy != "void") {
              ch.resultSlot = emitZeroInitSlot(target, out, pfx + "_result",
                                               fnRetTy, b.location);
            }

            // Synthesize first-class `metreon.resource` FSM descriptor in Module!
            synthesizeCoroutineResourceFSM(target.name(), ch, op.location);

            localIndices.push_back(active.size());
            active.push_back(std::move(ch));
          } else {
            remainingBindings.push_back(std::move(b));
          }
        }

        if (localIndices.empty()) {
          std::vector<CallableOperation> rewrittenBody;
          CoroRewriteStatus bodySt = rewriteOps(
              target, op.body, rewrittenBody, active, outerSlotDecls,
              valueRemap, isGpu, inLoop);
          op.handlerBindings = std::move(remainingBindings);
          op.body = std::move(rewrittenBody);
          out.push_back(std::move(op));
          if (bodySt.terminated) {
            total.terminated = true;
            total.mayExitOrdinals.insert(bodySt.mayExitOrdinals.begin(),
                                         bodySt.mayExitOrdinals.end());
            return total;
          }
          if (!bodySt.mayExitOrdinals.empty()) {
            total.mayExitOrdinals.insert(bodySt.mayExitOrdinals.begin(),
                                         bodySt.mayExitOrdinals.end());
            if (!handlePostMayExit(target, ops, i, out, active, outerSlotDecls,
                                   valueRemap, isGpu, inLoop,
                                   bodySt.mayExitOrdinals, total)) {
              return total;
            }
          }
          continue;
        }

        // Collect per-site capture slot declarations in `siteSlotDecls` (emitted
        // right BEFORE the `While` loop so they dominate both State 0 & State 1!).
        std::vector<CallableOperation> siteSlotDecls;
        std::vector<CallableOperation> state0Ops;
        CoroRewriteStatus bodySt =
            rewriteOps(target, op.body, state0Ops, active, &siteSlotDecls,
                       valueRemap, isGpu, /*inLoop=*/false);

        // Emit per-site capture slots right before the `While` FSM.
        for (auto &declOp : siteSlotDecls) out.push_back(std::move(declOp));

        // Snapshot local handlers (popping them from `active` afterward).
        std::vector<ActiveCoroHandler> localHandlers;
        std::set<std::size_t> localOrdinals;
        for (std::size_t idx : localIndices) {
          localOrdinals.insert(active[idx].ordinal);
          localHandlers.push_back(active[idx]);
        }
        active.resize(savedActiveSize);

        // Use the innermost local Class 3 handler as the FSM driver.
        const ActiveCoroHandler &primary = localHandlers.back();
        const bool hasAnyPostSites = !primary.capturedSites.empty();

        // Build the zero-heap stackless `While (__coro_state >= 0)` FSM!
        auto fsmWhile =
            target.makeOperation(CallableOperationKind::While, "", op.location);
        fsmWhile.loopContext = getOrCreateLoopContext(isGpu, op.location);
        fsmWhile.attributes["coroutine_fsm"] =
            "__coro_fsm_" + target.name() + "_" +
            std::to_string(primary.ordinal);
        {
          const CallableValueId stVal = emitLoad(
              target, fsmWhile.condition, primary.stateSlot, "i32", op.location);
          const CallableValueId cZero = emitLiteral(
              target, fsmWhile.condition, "i32", "integer", "0", op.location);
          auto cmp = target.makeOperation(CallableOperationKind::Binary, "",
                                          op.location);
          cmp.attributes = {{"operator", ">="}, {"type", "bool"}};
          cmp.operands = {stVal, cZero};
          const CallableValueId cmpId = cmp.id;
          fsmWhile.condition.push_back(std::move(cmp));
          fsmWhile.operands = {cmpId};
        }

        // Build State 0 body (preserving LifetimeScope or remaining bindings).
        std::vector<CallableOperation> state0Wrapped;
        if (remainingBindings.empty()) {
          const auto lifeIt = op.attributes.find("lifetime");
          if (lifeIt != op.attributes.end() && !lifeIt->second.empty()) {
            auto ls = target.makeOperation(
                CallableOperationKind::LifetimeScope, op.name, op.location);
            ls.attributes = op.attributes;
            ls.context = op.context;
            ls.body = std::move(state0Ops);
            state0Wrapped.push_back(std::move(ls));
          } else {
            auto blk =
                target.makeOperation(CallableOperationKind::Block, "", op.location);
            blk.body = std::move(state0Ops);
            state0Wrapped.push_back(std::move(blk));
          }
        } else {
          auto hr = target.makeOperation(CallableOperationKind::HandlerRegion,
                                         op.name, op.location);
          hr.attributes = op.attributes;
          hr.context = op.context;
          hr.handlerBindings = std::move(remainingBindings);
          hr.body = std::move(state0Ops);
          state0Wrapped.push_back(std::move(hr));
        }

        // State 0 transition:
        //   if (__coro_aborted) { state = -2; }
        //   else { state = hasAnyPostSites ? 1 : -1; }
        {
          auto transIf =
              target.makeOperation(CallableOperationKind::If, "", op.location);
          const CallableValueId ab = emitLoad(
              target, transIf.condition, primary.abortedSlot, "bool", op.location);
          transIf.operands = {ab};
          auto abBlk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          const CallableValueId cM2 = emitLiteral(
              target, abBlk.body, "i32", "integer", "-2", op.location);
          emitAssign(target, abBlk.body, primary.stateSlot, cM2, op.location);
          transIf.body.push_back(std::move(abBlk));

          auto okBlk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          const CallableValueId nextSt = emitLiteral(
              target, okBlk.body, "i32", "integer",
              hasAnyPostSites ? "1" : "-1", op.location);
          emitAssign(target, okBlk.body, primary.stateSlot, nextSt, op.location);
          transIf.alternative.push_back(std::move(okBlk));
          state0Wrapped.push_back(std::move(transIf));
        }

        if (!hasAnyPostSites) {
          auto loopBlk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          loopBlk.body = std::move(state0Wrapped);
          fsmWhile.body.push_back(std::move(loopBlk));
        } else {
          auto dispatchIf =
              target.makeOperation(CallableOperationKind::If, "", op.location);
          const CallableValueId stVal = emitLoad(
              target, dispatchIf.condition, primary.stateSlot, "i32", op.location);
          const CallableValueId cZero = emitLiteral(
              target, dispatchIf.condition, "i32", "integer", "0", op.location);
          auto eq0 = target.makeOperation(CallableOperationKind::Binary, "",
                                          op.location);
          eq0.attributes = {{"operator", "=="}, {"type", "bool"}};
          eq0.operands = {stVal, cZero};
          const CallableValueId eq0Id = eq0.id;
          dispatchIf.condition.push_back(std::move(eq0));
          dispatchIf.operands = {eq0Id};

          auto s0Blk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          s0Blk.body = std::move(state0Wrapped);
          dispatchIf.body.push_back(std::move(s0Blk));

          // State 1: LIFO Post-Resume Continuation Unwind!
          auto s1Blk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          for (std::size_t r = primary.capturedSites.size(); r > 0; --r) {
            const auto &site = primary.capturedSites[r - 1];
            const auto &split = primary.splitOps[site.opIndex];
            auto siteIf = target.makeOperation(CallableOperationKind::If, "",
                                               site.location);
            const CallableValueId act = emitLoad(
                target, siteIf.condition, site.activeSlot, "bool", site.location);
            siteIf.operands = {act};
            auto siteBlk = target.makeOperation(CallableOperationKind::Block,
                                                "", site.location);
            IdMap postMap = primary.setupIdMap;
            std::size_t pIdx = 0;
            for (const auto &p : split.opGraph->parameters) {
              if (!p.id) continue;
              if (pIdx < site.argSlots.size()) {
                const CallableValueId loadedArg = emitLoad(
                    target, siteBlk.body, site.argSlots[pIdx], p.type,
                    p.location);
                postMap[*p.id] = loadedArg;
              }
              ++pIdx;
            }
            if (split.resumeOp && primary.resultSlot) {
              const CallableValueId contRes = emitLoad(
                  target, siteBlk.body, *primary.resultSlot,
                  primary.enclosingReturnType, split.resumeOp->location);
              postMap[split.resumeOp->id] = contRes;
            }
            cloneHandlerOps(target, split.postOps, siteBlk.body, postMap,
                            primary, CloneMode::PostResume);
            siteIf.body.push_back(std::move(siteBlk));
            s1Blk.body.push_back(std::move(siteIf));
          }
          const CallableValueId cDone = emitLiteral(
              target, s1Blk.body, "i32", "integer", "-1", op.location);
          emitAssign(target, s1Blk.body, primary.stateSlot, cDone, op.location);
          dispatchIf.alternative.push_back(std::move(s1Blk));

          auto loopBlk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          loopBlk.body.push_back(std::move(dispatchIf));
          fsmWhile.body.push_back(std::move(loopBlk));
        }

        out.push_back(std::move(fsmWhile));

        // After the `While` FSM exits, propagate return value if returned!
        if (primary.resultSlot) {
          const bool alwaysReturned =
              bodySt.nonAbortReturned &&
              (i + 1 == ops.size()) &&
              active.empty();
          if (alwaysReturned) {
            const CallableValueId resVal = emitLoad(
                target, out, *primary.resultSlot, primary.enclosingReturnType,
                op.location);
            auto retOp =
                target.makeOperation(CallableOperationKind::Return, "", op.location);
            retOp.operands = {resVal};
            out.push_back(std::move(retOp));
            total.terminated = true;
            total.nonAbortReturned = true;
            return total;
          }
          auto retIf =
              target.makeOperation(CallableOperationKind::If, "", op.location);
          const CallableValueId didRet = emitLoad(
              target, retIf.condition, primary.returnedSlot, "bool", op.location);
          retIf.operands = {didRet};
          auto retBlk =
              target.makeOperation(CallableOperationKind::Block, "", op.location);
          const CallableValueId resVal = emitLoad(
              target, retBlk.body, *primary.resultSlot,
              primary.enclosingReturnType, op.location);
          auto retOp =
              target.makeOperation(CallableOperationKind::Return, "", op.location);
          retOp.operands = {resVal};
          retBlk.body.push_back(std::move(retOp));
          retIf.body.push_back(std::move(retBlk));
          out.push_back(std::move(retIf));
        }

        std::set<std::size_t> outerExits;
        for (std::size_t ord : bodySt.mayExitOrdinals) {
          if (!localOrdinals.contains(ord)) outerExits.insert(ord);
        }
        if (!outerExits.empty()) {
          total.mayExitOrdinals.insert(outerExits.begin(), outerExits.end());
          if (!handlePostMayExit(target, ops, i, out, active, outerSlotDecls,
                                 valueRemap, isGpu, inLoop, outerExits, total)) {
            return total;
          }
        }
        continue;
      }

      // 2. `Perform` targeting an active Class 3 linear one-shot handler!
      if (op.kind == CallableOperationKind::Perform) {
        const std::string alias =
            op.attributes.contains("alias") ? op.attributes.at("alias") : "";
        const std::string effName =
            op.attributes.contains("effect") ? op.attributes.at("effect") : alias;
        const std::string opName =
            op.attributes.contains("operation") ? op.attributes.at("operation") : "";
        if (ActiveCoroHandler *ch = findActiveCoro(active, alias, effName)) {
          std::size_t opIdx = 0;
          bool foundOp = false;
          for (std::size_t j = 0; j < ch->graph->operations.size(); ++j) {
            if (ch->graph->operations[j].name == opName) {
              opIdx = j;
              foundOp = true;
              break;
            }
          }
          if (foundOp) {
            const auto &split = ch->splitOps[opIdx];
            const auto &opGraph = *split.opGraph;
            const std::string resType =
                op.attributes.contains("type") ? op.attributes.at("type") : "void";

            // Capture site arguments into fixed stack slots if postOps exist.
            if (split.hasNonTrivialPost) {
              if (inLoop) {
                throw std::runtime_error(
                    "Class 3 handler `" + ch->binding.handlerName +
                    "` with non-trivial post-resume continuation cannot capture "
                    "unbounded per-iteration state inside a dynamic loop");
              }
              CapturedSite site;
              site.siteIndex = ch->capturedSites.size();
              site.opIndex = opIdx;
              site.location = op.location;
              auto &declTarget = outerSlotDecls ? *outerSlotDecls : out;
              const std::string spfx = "__coro_" + std::to_string(ch->ordinal) +
                                       "_s" + std::to_string(site.siteIndex);
              site.activeSlot = emitZeroInitSlot(
                  target, declTarget, spfx + "_active", "bool", op.location);
              const CallableValueId cTrue = emitLiteral(
                  target, out, "bool", "boolean", "true", op.location);
              emitAssign(target, out, site.activeSlot, cTrue, op.location);
              std::size_t pIdx = 0;
              for (const auto &p : opGraph.parameters) {
                if (!p.id) continue;
                const CallableValueId aSlot = emitZeroInitSlot(
                    target, declTarget, spfx + "_a" + std::to_string(pIdx),
                    p.type, p.location);
                if (pIdx < op.operands.size()) {
                  emitAssign(target, out, aSlot, op.operands[pIdx], op.location);
                }
                site.argSlots.push_back(aSlot);
                ++pIdx;
              }
              ch->capturedSites.push_back(std::move(site));
            }

            IdMap idMap = ch->setupIdMap;
            std::size_t pIdx = 0;
            for (const auto &p : opGraph.parameters) {
              if (!p.id) continue;
              if (pIdx < op.operands.size()) {
                idMap[*p.id] = op.operands[pIdx++];
              }
            }

            // Prepare a zero-initialized resume value slot if `perform` has a
            // non-void result type.
            std::optional<CallableValueId> resumeSlot;
            if (resType != "void") {
              resumeSlot = emitZeroInitSlot(
                  target, out,
                  "__coro_rval_" + std::to_string(nextResumeValOrdinal_++),
                  resType, op.location);
            }

            // Clone `preOps` + tail `resume(arg)` store into `resumeSlot`
            // (so `resume`'s argument is guaranteed in the exact same lexical
            // scope as the ops computing it, even after an affine abort guard!).
            const CloneStatus preSt = cloneHandlerOps(
                target, split.preOps, out, idMap, *ch, CloneMode::PreResume,
                split.resumeOp, resumeSlot);

            if (resumeSlot) {
              const CallableValueId loaded =
                  emitLoad(target, out, *resumeSlot, resType, op.location);
              valueRemap[op.id] = loaded;
            }

            if (preSt.mayAbort) {
              total.mayExitOrdinals.insert(ch->ordinal);
              if (!handlePostMayExit(target, ops, i, out, active,
                                     outerSlotDecls, valueRemap, isGpu, inLoop,
                                     {ch->ordinal}, total)) {
                return total;
              }
            }
            continue;
          }
        }
        out.push_back(std::move(op));
        continue;
      }

      // 3. `Return` inside an active Class 3 handler body: capture into
      //    `__coro_result` + `__coro_returned = true` so the FSM transitions
      //    into State 1 (`PostResume` unwind) before returning from the function!
      if (op.kind == CallableOperationKind::Return && !active.empty()) {
        const ActiveCoroHandler &inner = active.back();
        if (inner.resultSlot && !op.operands.empty()) {
          emitAssign(target, out, *inner.resultSlot, op.operands.front(),
                     op.location);
        }
        const CallableValueId cTrue =
            emitLiteral(target, out, "bool", "boolean", "true", op.location);
        emitAssign(target, out, inner.returnedSlot, cTrue, op.location);
        emitAssign(target, out, inner.exitedSlot, cTrue, op.location);
        total.nonAbortReturned = true;
        total.mayExitOrdinals.insert(inner.ordinal);
        if (inLoop) {
          out.push_back(
              target.makeOperation(CallableOperationKind::Break, "", op.location));
          total.terminated = true;
        }
        return total;
      }

      // 4. Cross-procedure Class 3 propagation: inline a called user procedure
      // whose effect row includes an active Class 3 handled effect!
      if (op.kind == CallableOperationKind::Call &&
          op.attributes.contains("callee_kind") &&
          op.attributes.at("callee_kind") == "procedure" &&
          !active.empty()) {
        if (auto pIt = procedures_.find(op.name); pIt != procedures_.end()) {
          const ProcedureGraph *callee = pIt->second;
          const auto eIt = callee->attributes().find("effects");
          bool matchesActiveClass3 = false;
          if (eIt != callee->attributes().end() && !eIt->second.empty()) {
            for (const auto &effItem : splitCommaList(eIt->second)) {
              const std::string effBase = baseEffectName(effItem);
              if (findActiveCoro(active, effBase, effBase)) {
                matchesActiveClass3 = true;
                break;
              }
            }
          }
          if (matchesActiveClass3) {
            inlinedOriginals_.insert(callee->name());
            const std::string retType =
                callee->attributes().contains("return_type")
                    ? callee->attributes().at("return_type")
                    : "void";
            const std::string ipfx =
                "__coro_inline_" + std::to_string(nextInlineOrdinal_++);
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
            CoroRewriteStatus subSt =
                rewriteOps(target, inlinedOps, inlineBlk.body, active,
                           outerSlotDecls, valueRemap, isGpu, inLoop);
            out.push_back(std::move(inlineBlk));
            if (retSlot) {
              const CallableValueId loadedRet =
                  emitLoad(target, out, *retSlot, retType, op.location);
              valueRemap[op.id] = loadedRet;
            }
            if (subSt.terminated) {
              total.terminated = true;
              total.mayExitOrdinals.insert(subSt.mayExitOrdinals.begin(),
                                           subSt.mayExitOrdinals.end());
              return total;
            }
            if (!subSt.mayExitOrdinals.empty()) {
              total.mayExitOrdinals.insert(subSt.mayExitOrdinals.begin(),
                                           subSt.mayExitOrdinals.end());
              if (!handlePostMayExit(target, ops, i, out, active,
                                     outerSlotDecls, valueRemap, isGpu, inLoop,
                                     subSt.mayExitOrdinals, total)) {
                return total;
              }
            }
            continue;
          }
        }
      }

      // 5. Terminators (`Return` outside Class 3, `Break`, `Continue`).
      if (op.kind == CallableOperationKind::Return ||
          op.kind == CallableOperationKind::Break ||
          op.kind == CallableOperationKind::Continue) {
        out.push_back(std::move(op));
        total.terminated = true;
        return total;
      }

      // 6. Structured control flow & lexical scopes.
      const bool isLoopOp =
          (op.kind == CallableOperationKind::For ||
           op.kind == CallableOperationKind::While ||
           op.kind == CallableOperationKind::Until ||
           op.kind == CallableOperationKind::Loop);
      CoroRewriteStatus sub;
      if (op.kind == CallableOperationKind::If ||
          op.kind == CallableOperationKind::FairChoice) {
        if (!op.condition.empty()) {
          std::vector<CallableOperation> rc;
          rewriteOps(target, op.condition, rc, active, outerSlotDecls,
                     valueRemap, isGpu, inLoop);
          op.condition = std::move(rc);
        }
        CoroRewriteStatus thenSt, elseSt;
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          thenSt = rewriteOps(target, op.body, rb, active, outerSlotDecls,
                              valueRemap, isGpu, inLoop);
          op.body = std::move(rb);
        }
        if (!op.alternative.empty()) {
          std::vector<CallableOperation> ra;
          elseSt = rewriteOps(target, op.alternative, ra, active,
                              outerSlotDecls, valueRemap, isGpu, inLoop);
          op.alternative = std::move(ra);
        }
        sub.mayExitOrdinals.insert(thenSt.mayExitOrdinals.begin(),
                                   thenSt.mayExitOrdinals.end());
        sub.mayExitOrdinals.insert(elseSt.mayExitOrdinals.begin(),
                                   elseSt.mayExitOrdinals.end());
        sub.terminated =
            thenSt.terminated && !op.alternative.empty() && elseSt.terminated;
        sub.nonAbortReturned =
            thenSt.nonAbortReturned && !op.alternative.empty() &&
            elseSt.nonAbortReturned;
      } else if (isLoopOp) {
        if (!op.initialization.empty()) {
          std::vector<CallableOperation> ri;
          rewriteOps(target, op.initialization, ri, active, outerSlotDecls,
                     valueRemap, isGpu, inLoop);
          op.initialization = std::move(ri);
        }
        if (!op.condition.empty()) {
          std::vector<CallableOperation> rc;
          rewriteOps(target, op.condition, rc, active, outerSlotDecls,
                     valueRemap, isGpu, inLoop);
          op.condition = std::move(rc);
        }
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          CoroRewriteStatus bodySt =
              rewriteOps(target, op.body, rb, active, outerSlotDecls,
                         valueRemap, isGpu, true);
          op.body = std::move(rb);
          sub.mayExitOrdinals = std::move(bodySt.mayExitOrdinals);
        }
        if (!op.step.empty()) {
          std::vector<CallableOperation> rs;
          rewriteOps(target, op.step, rs, active, outerSlotDecls, valueRemap,
                     isGpu, true);
          op.step = std::move(rs);
        }
        sub.terminated = false;
      } else {
        if (!op.body.empty()) {
          std::vector<CallableOperation> rb;
          sub = rewriteOps(target, op.body, rb, active, outerSlotDecls,
                           valueRemap, isGpu, inLoop);
          op.body = std::move(rb);
        }
      }

      out.push_back(std::move(op));
      if (sub.terminated) {
        total.terminated = true;
        if (sub.nonAbortReturned) total.nonAbortReturned = true;
        total.mayExitOrdinals.insert(sub.mayExitOrdinals.begin(),
                                     sub.mayExitOrdinals.end());
        return total;
      }
      if (!sub.mayExitOrdinals.empty()) {
        if (sub.nonAbortReturned) total.nonAbortReturned = true;
        total.mayExitOrdinals.insert(sub.mayExitOrdinals.begin(),
                                     sub.mayExitOrdinals.end());
        if (!handlePostMayExit(target, ops, i, out, active, outerSlotDecls,
                               valueRemap, isGpu, inLoop, sub.mayExitOrdinals,
                               total)) {
          return total;
        }
      }
    }
    return total;
  }

  bool handlePostMayExit(CallableGraph &target,
                         std::vector<CallableOperation> &ops,
                         std::size_t currentIdx,
                         std::vector<CallableOperation> &out,
                         std::vector<ActiveCoroHandler> &active,
                         std::vector<CallableOperation> *outerSlotDecls,
                         IdMap &valueRemap,
                         bool isGpu,
                         bool inLoop,
                         const std::set<std::size_t> &exitOrdinals,
                         CoroRewriteStatus &total) {
    const SourceLocation loc = ops[currentIdx].location;
    if (inLoop) {
      auto brkIf = target.makeOperation(CallableOperationKind::If, "", loc);
      const CallableValueId condId = buildAnyExitedCondition(
          target, brkIf.condition, active, exitOrdinals, loc);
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

    auto guardIf = target.makeOperation(CallableOperationKind::If, "", loc);
    const CallableValueId anyExit = buildAnyExitedCondition(
        target, guardIf.condition, active, exitOrdinals, loc);
    auto notOp = target.makeOperation(CallableOperationKind::Unary, "", loc);
    notOp.attributes = {{"operator", "!"}, {"type", "bool"}};
    notOp.operands = {anyExit};
    const CallableValueId notId = notOp.id;
    guardIf.condition.push_back(std::move(notOp));
    guardIf.operands = {notId};

    std::vector<CallableOperation> remaining;
    remaining.reserve(ops.size() - (currentIdx + 1));
    for (std::size_t k = currentIdx + 1; k < ops.size(); ++k) {
      remaining.push_back(std::move(ops[k]));
    }
    auto thenBlk = target.makeOperation(CallableOperationKind::Block, "", loc);
    CoroRewriteStatus tailSt =
        rewriteOps(target, remaining, thenBlk.body, active, outerSlotDecls,
                   valueRemap, isGpu, false);
    guardIf.body.push_back(std::move(thenBlk));
    out.push_back(std::move(guardIf));
    if (tailSt.nonAbortReturned) total.nonAbortReturned = true;
    total.mayExitOrdinals.insert(tailSt.mayExitOrdinals.begin(),
                                 tailSt.mayExitOrdinals.end());
    return false;
  }

  void lowerCallable(CallableGraph &callable, bool isGpu) {
    std::vector<ActiveCoroHandler> active;
    IdMap valueRemap;
    std::vector<CallableOperation> rewritten;
    rewriteOps(callable, callable.body(), rewritten, active, nullptr,
               valueRemap, isGpu, false);
    if (!valueRemap.empty()) {
      remapOperandsRecursive(rewritten, valueRemap);
    }
    callable.setBody(std::move(rewritten));
  }

  Module &module_;
  std::unordered_map<std::string, const HandlerGraph *> handlers_;
  std::unordered_map<std::string, const ProcedureGraph *> procedures_;
  std::unordered_set<std::string> inlinedOriginals_;
  std::size_t nextCoroOrdinal_ = 0;
  std::size_t nextInlineOrdinal_ = 0;
  std::size_t nextResumeValOrdinal_ = 0;
};

} // namespace

void OneShotCoroutineLoweringPass::run(Module &module) const {
  OneShotCoroutineLowerer(module).run();
}

} // namespace metreon::graphir::passes
