#include "metreon/GraphIR/Passes.h"

#include <algorithm>
#include <map>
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

std::string substituteLifetimes(const std::string &text,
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

std::string joinCommaList(const std::vector<std::string> &items) {
  std::ostringstream ss;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i) ss << ", ";
    ss << items[i];
  }
  return ss.str();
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

bool containsPerform(const std::vector<CallableOperation> &ops) {
  bool found = false;
  walkCallableOperations(ops, [&](const CallableOperation &op) {
    if (op.kind == CallableOperationKind::Perform) found = true;
  });
  return found;
}

struct ActiveClass1Handler {
  HandlerBindingRecord binding;
  const HandlerGraph *graph = nullptr;
  IdMap setupIdMap;
};

class Specializer {
public:
  explicit Specializer(Module &module) : module_(module) {
    for (const auto &h : module_.handlerGraphs()) {
      handlers_[h.name] = &h;
    }
    for (const auto &p : module_.procedureGraphs()) {
      origProcedures_[p.name()] = &p;
    }
  }

  void run() {
    // Run whenever user handlers OR built-in stdlib HandlerRegions exist.
    bool hasAnyHandler = !handlers_.empty();
    auto checkHasRegion = [&](const CallableGraph &cg) {
      if (hasAnyHandler) return;
      walkCallableOperations(cg.body(), [&](const CallableOperation &op) {
        if (op.kind == CallableOperationKind::HandlerRegion) hasAnyHandler = true;
      });
    };
    for (const auto &k : module_.kernelGraphs()) checkHasRegion(k);
    for (const auto &s : module_.stageGraphs()) checkHasRegion(s);
    for (const auto &p : module_.procedureGraphs()) checkHasRegion(p);
    if (!hasAnyHandler) return;

    // Specialize kernels, stages, and existing procedures.
    for (auto &kernel : module_.kernelGraphs()) {
      specializeCallable(kernel, {});
    }
    for (auto &stage : module_.stageGraphs()) {
      specializeCallable(stage, {});
    }
    const std::size_t origProcCount = module_.procedureGraphs().size();
    for (std::size_t i = 0; i < origProcCount; ++i) {
      specializeCallable(module_.procedureGraphs()[i], {});
    }

    // Append all newly monomorphized specialized helper procedures.
    for (auto &specProc : newProcedures_) {
      module_.procedureGraphs().push_back(std::move(specProc));
    }

    // Prune uncalled effect-polymorphic template procedures that still contain
    // unspecialized `Perform` ops (every call site was monomorphized).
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

    auto &procs = module_.procedureGraphs();
    std::erase_if(procs, [&](const ProcedureGraph &p) {
      return monomorphizedOriginals_.contains(p.name()) &&
             !liveCalls.contains(p.name());
    });
  }

private:
  // Clone a list of operations from a handler into `target`, remapping IDs,
  // lifetimes, and context metadata. If `resumeSlot` is set, replaces every
  // `Resume(v)` with `Assign(*resumeSlot, v)`. Otherwise, records the single
  // straight-line `Resume` operand into `directResumedValue`.
  void cloneHandlerOps(
      CallableGraph &target,
      const std::vector<CallableOperation> &srcOps,
      std::vector<CallableOperation> &dstOps,
      IdMap &idMap,
      const std::map<std::string, std::string> &lifetimeArgs,
      const ContextMetadataRef &contextArg,
      std::optional<CallableValueId> resumeSlot,
      std::optional<CallableValueId> &directResumedValue) {
    for (const auto &src : srcOps) {
      if (src.kind == CallableOperationKind::Resume) {
        if (!src.operands.empty()) {
          const CallableValueId v = mapId(src.operands.front(), idMap);
          if (resumeSlot) {
            auto assignOp = target.makeOperation(CallableOperationKind::Assign, "", src.location);
            assignOp.attributes["type"] = "void";
            assignOp.operands = {*resumeSlot, v};
            dstOps.push_back(std::move(assignOp));
          } else {
            directResumedValue = v;
          }
        }
        continue;
      }

      CallableOperation cloned = target.makeOperation(src.kind, src.name, src.location);
      idMap[src.id] = cloned.id;
      cloned.attributes = src.attributes;
      if (auto tIt = cloned.attributes.find("type"); tIt != cloned.attributes.end()) {
        tIt->second = substituteLifetimes(tIt->second, lifetimeArgs);
      }
      if (auto lIt = cloned.attributes.find("lifetime"); lIt != cloned.attributes.end()) {
        if (auto mIt = lifetimeArgs.find(lIt->second); mIt != lifetimeArgs.end()) {
          lIt->second = mIt->second;
        }
      }
      if (auto llIt = cloned.attributes.find("loan_lifetime"); llIt != cloned.attributes.end()) {
        if (auto mIt = lifetimeArgs.find(llIt->second); mIt != lifetimeArgs.end()) {
          llIt->second = mIt->second;
        }
      }
      cloned.context = contextArg ? contextArg : (src.context ? src.context : target.context());
      cloned.loopContext = src.loopContext;
      cloneHandlerOps(target, src.initialization, cloned.initialization, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);
      cloneHandlerOps(target, src.condition, cloned.condition, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);
      for (const auto operand : src.operands) {
        cloned.operands.push_back(mapId(operand, idMap));
      }
      cloneHandlerOps(target, src.body, cloned.body, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);
      cloneHandlerOps(target, src.alternative, cloned.alternative, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);
      cloneHandlerOps(target, src.step, cloned.step, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);
      cloneHandlerOps(target, src.offerBranches, cloned.offerBranches, idMap,
                      lifetimeArgs, contextArg, resumeSlot, directResumedValue);

      dstOps.push_back(std::move(cloned));
    }
  }

  // Clone an entire procedure body into a fresh monomorphic `CallableGraph`.
  void cloneProcedureBody(CallableGraph &dst,
                          const std::vector<CallableOperation> &srcOps,
                          std::vector<CallableOperation> &dstOps,
                          IdMap &idMap) {
    for (const auto &src : srcOps) {
      CallableOperation cloned = dst.makeOperation(src.kind, src.name, src.location);
      idMap[src.id] = cloned.id;
      cloned.attributes = src.attributes;
      cloned.context = src.context;
      cloned.loopContext = src.loopContext;
      cloneProcedureBody(dst, src.initialization, cloned.initialization, idMap);
      cloneProcedureBody(dst, src.condition, cloned.condition, idMap);
      for (const auto operand : src.operands) {
        cloned.operands.push_back(mapId(operand, idMap));
      }
      for (auto b : src.handlerBindings) {
        for (auto &opnd : b.runtimeOperands) opnd = mapId(opnd, idMap);
        cloned.handlerBindings.push_back(std::move(b));
      }
      cloneProcedureBody(dst, src.body, cloned.body, idMap);
      cloneProcedureBody(dst, src.alternative, cloned.alternative, idMap);
      cloneProcedureBody(dst, src.step, cloned.step, idMap);
      cloneProcedureBody(dst, src.offerBranches, cloned.offerBranches, idMap);
      dstOps.push_back(std::move(cloned));
    }
  }

  const ActiveClass1Handler *findActiveHandler(
      const std::vector<ActiveClass1Handler> &active,
      const std::string &alias,
      const std::string &effectName) const {
    // Prefer exact lexical alias match (e.g. `HostAlloc` vs `GpuAlloc` both handling `Alloc`).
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

  std::string monomorphizeCallee(
      const ProcedureGraph &orig,
      const std::vector<ActiveClass1Handler> &matchedHandlers,
      std::vector<CallableValueId> &extraCallOperands) {
    // Build a deterministic specialization cache key.
    std::ostringstream key;
    key << orig.name();
    for (const auto &ah : matchedHandlers) {
      key << "|" << ah.binding.handledEffect << "=" << ah.binding.handlerName;
      for (const auto &[k, v] : ah.binding.lifetimeArgs) {
        key << ":" << k << "->" << v;
      }
    }
    const std::string specKey = key.str();

    // Collect runtime handler constructor operands passed at this call site.
    for (const auto &ah : matchedHandlers) {
      for (const auto opnd : ah.binding.runtimeOperands) {
        extraCallOperands.push_back(opnd);
      }
    }

    if (auto it = specializedNames_.find(specKey); it != specializedNames_.end()) {
      return it->second;
    }

    const std::string specName =
        orig.name() + "__hspec_" + std::to_string(nextSpecOrdinal_++);
    specializedNames_[specKey] = specName;
    monomorphizedOriginals_.insert(orig.name());

    ProcedureGraph spec(specName, orig.location());
    auto attrs = orig.attributes();
    // Remove discharged algebraic effects from the specialized procedure's `effects`.
    if (auto eIt = attrs.find("effects"); eIt != attrs.end()) {
      std::unordered_set<std::string> discharged;
      for (const auto &ah : matchedHandlers)
        discharged.insert(ah.binding.handledEffect);
      std::vector<std::string> kept;
      for (const auto &item : splitCommaList(eIt->second)) {
        if (!discharged.contains(baseEffectName(item))) kept.push_back(item);
      }
      eIt->second = joinCommaList(kept);
    }
    spec.setSignature(std::move(attrs), orig.context());

    IdMap idMap;
    for (const auto &p : orig.parameters()) {
      auto newId = spec.addParameter(p.name, p.type, p.context, p.location,
                                     p.isLifetimeEvidence);
      if (p.id && newId) idMap[*p.id] = *newId;
    }

    // Add extra runtime parameters for each matched handler's runtime constructor args.
    std::vector<ActiveClass1Handler> innerActive;
    std::size_t hIdx = 0;
    for (const auto &ah : matchedHandlers) {
      ActiveClass1Handler inner = ah;
      inner.binding.runtimeOperands.clear();
      inner.setupIdMap.clear();
      std::size_t rtIdx = 0;
      for (const auto &hp : ah.graph->parameters) {
        if (!hp.id) continue;
        auto newParamId = spec.addParameter(
            "__h" + std::to_string(hIdx) + "_" + hp.name, hp.type, {},
            hp.location, false);
        inner.binding.runtimeOperands.push_back(*newParamId);
        ++rtIdx;
      }
      (void)rtIdx;
      innerActive.push_back(std::move(inner));
      ++hIdx;
    }

    std::vector<CallableOperation> clonedBody;
    cloneProcedureBody(spec, orig.body(), clonedBody, idMap);
    spec.setBody(std::move(clonedBody));
    specializeCallable(spec, innerActive);
    newProcedures_.push_back(std::move(spec));
    return specName;
  }

  void specializeOps(
      CallableGraph &target,
      std::vector<CallableOperation> &ops,
      std::vector<CallableOperation> &out,
      std::vector<ActiveClass1Handler> &active,
      IdMap &valueRemap) {
    for (auto &op : ops) {
      // Remap incoming operands first.
      for (auto &operand : op.operands) operand = resolveId(operand, valueRemap);

      if (op.kind == CallableOperationKind::HandlerRegion) {
        std::vector<HandlerBindingRecord> remainingBindings;
        const std::size_t savedActiveSize = active.size();
        std::vector<CallableOperation> setupEmitted;

        bool regionAutoAwait = false;
        ContextMetadataRef regionAutoAwaitCtx;
        for (auto &b : op.handlerBindings) {
          for (auto &operand : b.runtimeOperands)
            operand = resolveId(operand, valueRemap);
          if (b.isBuiltinStdlib) {
            ActiveClass1Handler ah;
            ah.binding = b;
            ah.graph = nullptr;
            if (b.handlerName == "StructuredStream" ||
                b.handlerName == "TpuDmaStream") {
              regionAutoAwait = true;
              regionAutoAwaitCtx = b.contextArg;
            }
            active.push_back(std::move(ah));
            continue;
          }
          const auto hIt = handlers_.find(b.handlerName);
          if (b.handlerClass == "class1_tail_resumptive" && hIt != handlers_.end()) {
            ActiveClass1Handler ah;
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
            if (!ah.graph->setupBody.empty()) {
              std::optional<CallableValueId> ignoredResume;
              cloneHandlerOps(target, ah.graph->setupBody, setupEmitted,
                              ah.setupIdMap, b.lifetimeArgs, b.contextArg,
                              std::nullopt, ignoredResume);
            }
            active.push_back(std::move(ah));
          } else {
            remainingBindings.push_back(std::move(b));
          }
        }

        std::vector<CallableOperation> specializedBody;
        for (auto &s : setupEmitted) specializedBody.push_back(std::move(s));
        specializeOps(target, op.body, specializedBody, active, valueRemap);
        active.resize(savedActiveSize);

        if (remainingBindings.empty()) {
          const auto lifeIt = op.attributes.find("lifetime");
          if (lifeIt != op.attributes.end() && !lifeIt->second.empty()) {
            op.kind = CallableOperationKind::LifetimeScope;
            if (regionAutoAwait) {
              op.attributes["auto_await"] = "true";
              if (regionAutoAwaitCtx) op.context = regionAutoAwaitCtx;
            }
            op.handlerBindings.clear();
            op.body = std::move(specializedBody);
            out.push_back(std::move(op));
          } else {
            // Pure lexical Class 1 handler with no fresh lifetime: flatten body
            // directly into the enclosing block (zero extra branches or blocks!).
            for (auto &s : specializedBody) out.push_back(std::move(s));
          }
        } else {
          op.handlerBindings = std::move(remainingBindings);
          op.body = std::move(specializedBody);
          out.push_back(std::move(op));
        }
        continue;
      }

      if (op.kind == CallableOperationKind::Perform) {
        const std::string alias =
            op.attributes.contains("alias") ? op.attributes.at("alias") : "";
        const std::string effName =
            op.attributes.contains("effect") ? op.attributes.at("effect") : alias;
        const std::string opName =
            op.attributes.contains("operation") ? op.attributes.at("operation") : "";
        const auto *ah = findActiveHandler(active, alias, effName);
        if (ah && ah->binding.isBuiltinStdlib) {
          // Built-in EFF-2 & EFF-4 stdlib handler specialization!
          const std::string &hName = ah->binding.handlerName;
          const ContextMetadataRef hCtx =
              ah->binding.contextArg ? ah->binding.contextArg : target.context();
          if (hName == "StructuredStream" || hName == "TpuDmaStream") {
            const bool isTpuDma = (hName == "TpuDmaStream");
            const std::string resolvedKind =
                op.attributes.contains("resolved_callee_kind")
                    ? op.attributes.at("resolved_callee_kind")
                    : "";
            const std::string resolvedCallee =
                op.attributes.contains("resolved_callee")
                    ? op.attributes.at("resolved_callee")
                    : "";
            op.context = hCtx;
            if (resolvedKind == "loan_release") {
              op.kind = CallableOperationKind::LoanRelease;
              op.name = isTpuDma ? "tpu::wait_dma" : "gpu::wait";
              op.attributes["callee_kind"] = "loan_release";
              op.attributes["await"] = "true";
            } else {
              op.kind = CallableOperationKind::LoanAcquire;
              op.name = resolvedCallee.empty()
                            ? (isTpuDma ? "tpu::enqueue_dma" : resolvedCallee)
                            : resolvedCallee;
              op.attributes["callee_kind"] = "loan_acquire";
              op.attributes["await"] = "false";
            }
            out.push_back(std::move(op));
            continue;
          }
          if (!ah->binding.stdlibPolicy.empty()) {
            const std::string &sp = ah->binding.stdlibSpace;
            op.kind = CallableOperationKind::Alloc;
            if (sp == "host") op.name = "host::alloc";
            else if (sp == "tpu::vmem") op.name = "tpu::alloc_vmem";
            else if (sp == "tpu::smem") op.name = "tpu::alloc_smem";
            else if (sp == "tpu::hbm") op.name = "tpu::alloc_hbm";
            else op.name = "gpu::alloc";
            op.context = hCtx;
            op.attributes["callee_kind"] = "alloc_buffer";
            op.attributes["alloc_policy"] = ah->binding.stdlibPolicy;
            op.attributes["memory_space"] = sp;
            if (auto lIt = ah->binding.lifetimeArgs.find("mem");
                lIt != ah->binding.lifetimeArgs.end()) {
              op.attributes["lifetime"] = lIt->second;
            }
            if (ah->binding.stdlibPolicy == "ring_pool" &&
                !ah->binding.runtimeOperands.empty()) {
              op.operands.push_back(ah->binding.runtimeOperands.front());
            }
            out.push_back(std::move(op));
            continue;
          }
          // EFF-4 & TPU-1 TileTransfer handlers: GPU, Host, and Mosaic TPU!
          if (hName == "GpuGlobalTileTransfer" || hName == "HostTileTransfer" ||
              hName == "MosaicTpuTileTransfer") {
            const bool isGpu = (hName == "GpuGlobalTileTransfer");
            const bool isTpu = (hName == "MosaicTpuTileTransfer");
            const std::string calleeKind =
                isTpu ? "tpu_builtin"
                      : (isGpu ? "gpu_builtin" : "host_builtin");
            const std::string loadName =
                isTpu ? "tpu::vmem_load"
                      : (isGpu ? "gpu::load" : "host::load");
            const std::string storeName =
                isTpu ? "tpu::vmem_store"
                      : (isGpu ? "gpu::store" : "host::store");
            const std::string effAttr =
                isTpu ? "tpu_vmem"
                      : (isGpu ? (opName == "load" ? "gpu_load" : "gpu_store")
                               : "host_memory");
            op.kind = isTpu
                          ? (opName == "load" ? CallableOperationKind::TileLoad
                                              : CallableOperationKind::TileStore)
                          : CallableOperationKind::Call;
            op.context = hCtx;
            op.attributes["callee_kind"] = calleeKind;
            op.attributes["await"] = "false";
            op.attributes["effects"] = effAttr;
            if (isTpu) {
              if (opName == "load") op.attributes["dma_src_space"] = "tpu::vmem";
              else op.attributes["dma_dst_space"] = "tpu::vmem";
            }
            if (opName == "load" && ah->binding.runtimeOperands.size() >= 1 &&
                op.operands.size() >= 1) {
              op.name = loadName;
              op.attributes["type"] = "f32";
              op.operands = {ah->binding.runtimeOperands[0], op.operands[0]};
            } else if (opName == "store" &&
                       ah->binding.runtimeOperands.size() >= 2 &&
                       op.operands.size() >= 2) {
              op.name = storeName;
              op.attributes["type"] = "void";
              op.operands = {ah->binding.runtimeOperands[1], op.operands[0],
                             op.operands[1]};
            }
            out.push_back(std::move(op));
            continue;
          }
          // EFF-4 & TPU-1 TensorMath handlers: Cuda / Rocdl / CpuRef / MosaicTpu!
          if (hName == "CudaTensorMath" || hName == "RocdlTensorMath" ||
              hName == "CpuRefTensorMath" || hName == "MosaicTpuTensorMath") {
            const std::string tgt =
                hName == "CudaTensorMath"
                    ? "nvvm"
                    : (hName == "RocdlTensorMath"
                           ? "rocdl"
                           : (hName == "MosaicTpuTensorMath" ? "mosaic_tpu"
                                                             : "cpu_ref"));
            auto makeF32Lit = [&](const std::string &val) {
              auto l = target.makeOperation(CallableOperationKind::Literal, "",
                                            op.location);
              l.attributes = {{"kind", "floating"}, {"type", "f32"}, {"value", val}};
              l.context = hCtx;
              const CallableValueId id = l.id;
              out.push_back(std::move(l));
              return id;
            };
            auto makeF32Bin = [&](const std::string &binOp, CallableValueId a,
                                  CallableValueId b) {
              auto bo = target.makeOperation(CallableOperationKind::Binary, "",
                                             op.location);
              bo.attributes = {{"operator", binOp},
                               {"tensor_math_target", tgt},
                               {"type", "f32"}};
              bo.context = hCtx;
              bo.operands = {a, b};
              const CallableValueId id = bo.id;
              out.push_back(std::move(bo));
              return id;
            };
            if (opName == "fma" && op.operands.size() >= 3) {
              const CallableValueId prod =
                  makeF32Bin("*", op.operands[0], op.operands[1]);
              const CallableValueId sum = makeF32Bin("+", prod, op.operands[2]);
              valueRemap[op.id] = sum;
              continue;
            }
            if ((opName == "silu" && op.operands.size() >= 1) ||
                (opName == "swiglu" && op.operands.size() >= 2)) {
              const CallableValueId x = op.operands[0];
              const CallableValueId c1 = makeF32Lit("1.0");
              const CallableValueId cHalf = makeF32Lit("0.5");
              const CallableValueId x2 = makeF32Bin("*", x, x);
              const CallableValueId denom = makeF32Bin("+", c1, x2);
              const CallableValueId halfX = makeF32Bin("*", cHalf, x);
              const CallableValueId ratio = makeF32Bin("/", halfX, denom);
              const CallableValueId sig = makeF32Bin("+", cHalf, ratio);
              CallableValueId res = makeF32Bin("*", x, sig);
              if (opName == "swiglu") {
                res = makeF32Bin("*", res, op.operands[1]);
              }
              valueRemap[op.id] = res;
              continue;
            }
          }
          // EFF-4 Direct Channel handlers: Host / GPU zero-cost channels!
          if (hName == "DirectHostChannel" || hName == "DirectGpuChannel") {
            const bool isGpu = (hName == "DirectGpuChannel");
            op.kind = CallableOperationKind::Call;
            op.context = hCtx;
            op.attributes["callee_kind"] = isGpu ? "gpu_builtin" : "host_builtin";
            op.attributes["await"] = "false";
            op.attributes["effects"] =
                isGpu ? (opName == "recv" ? "gpu_load" : "gpu_store")
                      : "host_memory";
            if (opName == "send" && ah->binding.runtimeOperands.size() >= 2 &&
                op.operands.size() >= 1) {
              op.name = isGpu ? "gpu::store" : "host::store";
              op.attributes["type"] = "void";
              op.operands = {ah->binding.runtimeOperands[0],
                             ah->binding.runtimeOperands[1], op.operands[0]};
            } else if (opName == "recv" &&
                       ah->binding.runtimeOperands.size() >= 2) {
              op.name = isGpu ? "gpu::load" : "host::load";
              op.attributes["type"] = "f32";
              op.operands = {ah->binding.runtimeOperands[0],
                             ah->binding.runtimeOperands[1]};
            }
            out.push_back(std::move(op));
            continue;
          }
        }
        if (ah && ah->graph) {
          const HandlerOpGraph *opGraph = nullptr;
          for (const auto &cand : ah->graph->operations) {
            if (cand.name == opName) {
              opGraph = &cand;
              break;
            }
          }
          if (opGraph) {
            IdMap idMap = ah->setupIdMap;
            std::size_t argIdx = 0;
            for (const auto &p : opGraph->parameters) {
              if (!p.id) continue;
              if (argIdx < op.operands.size()) {
                idMap[*p.id] = op.operands[argIdx++];
              }
            }
            const std::string resType =
                op.attributes.contains("type") ? op.attributes.at("type") : "void";
            const bool hasControlFlow = hasStructuredControlFlow(opGraph->body);

            if (!hasControlFlow) {
              // Straight-line tail-resumptive: inline ops directly, mapping
              // `perform` result ID -> resumed value ID with 0 extra copies!
              std::optional<CallableValueId> directResumed;
              cloneHandlerOps(target, opGraph->body, out, idMap,
                              ah->binding.lifetimeArgs, ah->binding.contextArg,
                              std::nullopt, directResumed);
              if (directResumed) {
                valueRemap[op.id] = *directResumed;
              }
            } else if (resType == "void") {
              std::optional<CallableValueId> ignored;
              cloneHandlerOps(target, opGraph->body, out, idMap,
                              ah->binding.lifetimeArgs, ah->binding.contextArg,
                              std::nullopt, ignored);
            } else {
              // Branching tail-resumptive with non-void return: materialize a
              // single local slot, assign in each tail `resume(v)`, then load.
              auto slotOp = target.makeOperation(CallableOperationKind::Variable,
                                                 "__resume_slot", op.location);
              slotOp.attributes = {{"initialized", "false"},
                                   {"mutability", "mutable"},
                                   {"mutable_local", "true"},
                                   {"storage", "automatic"},
                                   {"type", resType}};
              const CallableValueId slotId = slotOp.id;
              out.push_back(std::move(slotOp));
              std::optional<CallableValueId> ignored;
              cloneHandlerOps(target, opGraph->body, out, idMap,
                              ah->binding.lifetimeArgs, ah->binding.contextArg,
                              slotId, ignored);
              auto loadOp = target.makeOperation(CallableOperationKind::Load, "", op.location);
              loadOp.attributes["type"] = resType;
              loadOp.operands = {slotId};
              valueRemap[op.id] = loadOp.id;
              out.push_back(std::move(loadOp));
            }
            continue;
          }
        }
        out.push_back(std::move(op));
        continue;
      }

      // Cross-procedure monomorphization: if calling a user procedure whose
      // effect row includes an active Class 1 handled effect, specialize it!
      if (op.kind == CallableOperationKind::Call &&
          op.attributes.contains("callee_kind") &&
          op.attributes.at("callee_kind") == "procedure") {
        if (auto pIt = origProcedures_.find(op.name); pIt != origProcedures_.end()) {
          const ProcedureGraph *origProc = pIt->second;
          const auto eIt = origProc->attributes().find("effects");
          if (eIt != origProc->attributes().end() && !eIt->second.empty()) {
            std::vector<ActiveClass1Handler> matched;
            for (const auto &effItem : splitCommaList(eIt->second)) {
              const std::string effBase = baseEffectName(effItem);
              if (const auto *ah = findActiveHandler(active, effBase, effBase)) {
                matched.push_back(*ah);
              }
            }
            if (!matched.empty()) {
              bool anyBuiltin = false;
              for (const auto &ah : matched) {
                if (ah.binding.isBuiltinStdlib || !ah.graph) anyBuiltin = true;
              }
              if (anyBuiltin) {
                // Zero-cost direct inlining of effect-polymorphic helper into
                // GPU/TPU/Host callers when backed by built-in stdlib handlers
                // (e.g., `swiglu_tile` across NVVM, ROCDL, Mosaic TPU, CPU Ref)!
                monomorphizedOriginals_.insert(origProc->name());
                IdMap inlineMap;
                std::size_t argIdx = 0;
                for (const auto &cp : origProc->parameters()) {
                  if (!cp.id) continue;
                  if (argIdx < op.operands.size()) {
                    inlineMap[*cp.id] = op.operands[argIdx++];
                  }
                }
                std::vector<CallableOperation> clonedBody;
                cloneProcedureBody(target, origProc->body(), clonedBody,
                                   inlineMap);
                // Strip a trailing `Return` (capturing non-void return value
                // into `valueRemap[op.id]`) so inlined helpers continue cleanly.
                std::optional<CallableValueId> returnedVal;
                if (!clonedBody.empty() &&
                    clonedBody.back().kind == CallableOperationKind::Return) {
                  if (!clonedBody.back().operands.empty()) {
                    returnedVal = clonedBody.back().operands.front();
                  }
                  clonedBody.pop_back();
                }
                specializeOps(target, clonedBody, out, active, valueRemap);
                if (returnedVal) {
                  valueRemap[op.id] = resolveId(*returnedVal, valueRemap);
                }
                continue;
              }
              std::vector<CallableValueId> extraOperands;
              const std::string specName =
                  monomorphizeCallee(*origProc, matched, extraOperands);
              op.name = specName;
              for (auto extra : extraOperands) op.operands.push_back(extra);
              // Update call op's effects attribute to remove discharged effects.
              std::unordered_set<std::string> discharged;
              for (const auto &ah : matched)
                discharged.insert(ah.binding.handledEffect);
              std::vector<std::string> kept;
              for (const auto &item : splitCommaList(op.attributes["effects"])) {
                if (!discharged.contains(baseEffectName(item)))
                  kept.push_back(item);
              }
              op.attributes["effects"] = joinCommaList(kept);
            }
          }
        }
      }

      // Recurse into structured sub-regions.
      auto recurseChild = [&](std::vector<CallableOperation> &child) {
        if (child.empty()) return;
        std::vector<CallableOperation> rewritten;
        specializeOps(target, child, rewritten, active, valueRemap);
        child = std::move(rewritten);
      };
      recurseChild(op.initialization);
      recurseChild(op.condition);
      recurseChild(op.body);
      recurseChild(op.alternative);
      recurseChild(op.step);
      recurseChild(op.offerBranches);
      out.push_back(std::move(op));
    }
  }

  void specializeCallable(CallableGraph &callable,
                          std::vector<ActiveClass1Handler> initialActive) {
    IdMap valueRemap;
    std::vector<CallableOperation> rewritten;
    specializeOps(callable, callable.body(), rewritten, initialActive, valueRemap);
    if (!valueRemap.empty()) {
      remapOperandsRecursive(rewritten, valueRemap);
    }
    callable.setBody(std::move(rewritten));
  }

  Module &module_;
  std::unordered_map<std::string, const HandlerGraph *> handlers_;
  std::unordered_map<std::string, const ProcedureGraph *> origProcedures_;
  std::unordered_map<std::string, std::string> specializedNames_;
  std::unordered_set<std::string> monomorphizedOriginals_;
  std::vector<ProcedureGraph> newProcedures_;
  std::size_t nextSpecOrdinal_ = 0;
};

} // namespace

void HandlerSpecializationPass::run(Module &module) const {
  Specializer(module).run();
}

} // namespace metreon::graphir::passes
