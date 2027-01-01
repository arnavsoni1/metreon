#include "metreon/Verification/TPUVerification.h"

#include "metreon/GraphIR/Behavioral.h"
#include "metreon/GraphIR/ControlFlow.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace metreon::verification {
namespace {

using Kind = graphir::CallableOperationKind;

bool startsWith(std::string_view text, std::string_view prefix) noexcept {
  return text.size() >= prefix.size() &&
         text.substr(0, prefix.size()) == prefix;
}

std::string_view trimSpaces(std::string_view text) noexcept {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

std::string_view stripGenerics(std::string_view text) noexcept {
  const auto angle = text.find('<');
  return angle == std::string_view::npos ? text : text.substr(0, angle);
}

std::string_view stripOwnershipAndLifetime(std::string_view typeText) noexcept {
  typeText = trimSpaces(typeText);
  for (std::string_view kw : {"own", "mut_view", "view"}) {
    if (startsWith(typeText, kw)) {
      const auto rest = typeText.substr(kw.size());
      if (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t' ||
                            rest.front() == '(')) {
        typeText = trimSpaces(rest);
        if (!typeText.empty() && typeText.front() == '(') {
          const auto close = typeText.find(')');
          if (close != std::string_view::npos) {
            typeText = trimSpaces(typeText.substr(close + 1));
          }
        }
        break;
      }
    }
  }
  return typeText;
}

std::optional<std::int64_t> parseSigned(std::string_view text) noexcept {
  text = trimSpaces(text);
  if (text.empty()) return std::nullopt;
  std::int64_t val = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), val);
  if (ec != std::errc{} || ptr != text.data() + text.size()) return std::nullopt;
  return val;
}

std::optional<std::size_t> parseUnsigned(std::string_view text) noexcept {
  const auto v = parseSigned(text);
  if (!v || *v < 0) return std::nullopt;
  return static_cast<std::size_t>(*v);
}

std::size_t alignUpSize(std::size_t val, std::size_t align) noexcept {
  if (align <= 1 || val == 0) return val;
  return ((val + align - 1) / align) * align;
}

std::vector<std::string_view> splitTopLevelArgs(std::string_view text) {
  std::vector<std::string_view> args;
  const auto open = text.find('<');
  const auto close = text.rfind('>');
  if (open == std::string_view::npos || close == std::string_view::npos ||
      close <= open) {
    return args;
  }
  std::string_view inner = text.substr(open + 1, close - open - 1);
  std::size_t depth = 0;
  std::size_t start = 0;
  for (std::size_t i = 0; i < inner.size(); ++i) {
    if (inner[i] == '<' || inner[i] == '(' || inner[i] == '[') ++depth;
    else if ((inner[i] == '>' || inner[i] == ')' || inner[i] == ']') &&
             depth > 0)
      --depth;
    else if (inner[i] == ',' && depth == 0) {
      args.push_back(trimSpaces(inner.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (start <= inner.size()) {
    const auto tail = trimSpaces(inner.substr(start));
    if (!tail.empty()) args.push_back(tail);
  }
  return args;
}

std::size_t elementByteSize(std::string_view dtype) noexcept {
  dtype = trimSpaces(dtype);
  if (dtype == "bool" || dtype == "i8" || dtype == "u8" ||
      dtype == "f8e4m3fn") {
    return 1;
  }
  if (dtype == "f16" || dtype == "bf16" || dtype == "i16" || dtype == "u16") {
    return 2;
  }
  if (dtype == "f64" || dtype == "i64" || dtype == "u64" || dtype == "index") {
    return 8;
  }
  return 4; // f32, i32, u32 default
}

std::optional<TPUDtype> parseTPUDtype(std::string_view name) noexcept {
  name = trimSpaces(name);
  if (name == "bf16") return TPUDtype::BF16;
  if (name == "f16") return TPUDtype::F16;
  if (name == "f32") return TPUDtype::F32;
  if (name == "i32") return TPUDtype::I32;
  if (name == "i8") return TPUDtype::I8;
  if (name == "f8e4m3fn") return TPUDtype::F8E4M3FN;
  return std::nullopt;
}

std::optional<TPUMemorySpace>
classifyTPUTypeSpace(std::string_view rawType) noexcept {
  const auto clean = stripOwnershipAndLifetime(rawType);
  const auto base = stripGenerics(clean);
  if (base == "tpu::hbm_buffer" || base == "tpu::hbm_span")
    return TPUMemorySpace::Hbm;
  if (base == "tpu::vmem_tile" || base == "tpu::vmem_span")
    return TPUMemorySpace::Vmem;
  if (base == "tpu::smem_tile" || base == "tpu::smem_span")
    return TPUMemorySpace::Smem;
  if (base == "tpu::remote_hbm_span")
    return TPUMemorySpace::RemoteHbm;
  if (base == "tpu::semaphore" || base == "tpu::dma_semaphore")
    return TPUMemorySpace::SemaphoreMem;
  return std::nullopt;
}

// Parses shapes from either `128x128` attribute text or `tpu::vmem_span<bf16, 128, 128>`
// / `tpu::vmem_span<bf16, shape<128, 128>>` type strings.
std::vector<std::size_t> parseShapeDims(std::string_view shapeAttr,
                                        std::string_view typeText) {
  std::vector<std::size_t> dims;
  shapeAttr = trimSpaces(shapeAttr);
  if (!shapeAttr.empty()) {
    std::size_t start = 0;
    while (start <= shapeAttr.size()) {
      const auto sep = shapeAttr.find('x', start);
      const auto tok =
          sep == std::string_view::npos
              ? shapeAttr.substr(start)
              : shapeAttr.substr(start, sep - start);
      if (const auto d = parseUnsigned(tok)) dims.push_back(*d);
      if (sep == std::string_view::npos) break;
      start = sep + 1;
    }
    if (!dims.empty()) return dims;
  }

  const auto clean = stripOwnershipAndLifetime(typeText);
  const auto args = splitTopLevelArgs(clean);
  if (args.size() >= 2) {
    if (args.size() == 2 && startsWith(args[1], "shape<")) {
      for (const auto sub : splitTopLevelArgs(args[1])) {
        if (const auto d = parseUnsigned(sub)) dims.push_back(*d);
      }
    } else {
      for (std::size_t i = 1; i < args.size(); ++i) {
        if (const auto d = parseUnsigned(args[i])) dims.push_back(*d);
      }
    }
  }
  return dims;
}

std::string extractElementDtype(std::string_view typeText) {
  const auto clean = stripOwnershipAndLifetime(typeText);
  const auto args = splitTopLevelArgs(clean);
  if (!args.empty()) return std::string(args.front());
  return std::string(stripGenerics(clean));
}

bool isTPUCallable(const graphir::CallableGraph &callable) {
  const auto domIt = callable.attributes().find("execution_domain");
  if (domIt != callable.attributes().end() && domIt->second == "Tpu")
    return true;
  if (callable.context()) {
    const auto base = stripGenerics(callable.context()->name());
    if (startsWith(base, "Tpu::")) return true;
  }
  return false;
}

void addViolation(TPUVerificationReport &report, std::string gate,
                  std::string code, std::string callableName,
                  std::string subject, std::string message,
                  SourceLocation loc,
                  VerificationStatus failStatus = VerificationStatus::Rejected) {
  if (report.status != VerificationStatus::Rejected) {
    report.status = failStatus;
  }
  report.violations.push_back(TPUVerificationViolation{
      std::move(gate), std::move(code), std::move(callableName),
      std::move(subject), std::move(message), loc});
}

// Per-context grant index for O(1) capability queries.
struct ContextGrantTable {
  std::map<std::size_t, std::set<std::string>> grantsByOrdinal;
  std::map<std::size_t, std::optional<std::size_t>> vmemBudgetByOrdinal;
  std::map<std::size_t, std::optional<std::size_t>> smemBudgetByOrdinal;
};

ContextGrantTable buildContextGrantTable(const graphir::Module &module) {
  ContextGrantTable table;
  for (const auto &node : module.nodes()) {
    if (node.kind != graphir::NodeKind::Grant || !node.context) continue;
    std::size_t ord = 0;
    try {
      ord = module.contextOrdinal(node.context);
    } catch (const std::logic_error &) {
      continue;
    }
    table.grantsByOrdinal[ord].insert(node.name);
    const auto base = stripGenerics(node.name);
    if (base == "vmem_budget" || base == "smem_budget") {
      const auto args = splitTopLevelArgs(node.name);
      if (args.size() == 1) {
        if (const auto bytes = parseUnsigned(args[0])) {
          if (base == "vmem_budget") table.vmemBudgetByOrdinal[ord] = *bytes;
          else table.smemBudgetByOrdinal[ord] = *bytes;
        }
      }
    }
  }
  return table;
}

bool contextHasGrant(const graphir::Module &module,
                     const ContextGrantTable &table,
                     const graphir::ContextMetadataRef &ctx,
                     const std::string &expectedGrant) {
  if (!ctx) return false;
  try {
    const auto ord = module.contextOrdinal(ctx);
    const auto it = table.grantsByOrdinal.find(ord);
    return it != table.grantsByOrdinal.end() &&
           it->second.contains(expectedGrant);
  } catch (const std::logic_error &) {
    return false;
  }
}

struct ResourceModel {
  struct StateInfo {
    std::string lifecycle;
    bool hasEvent = false;
    bool hasAwaitOutgoing = false;
    std::vector<std::pair<std::string, std::string>> fields;
  };
  struct TransitionInfo {
    std::string sourceState;
    std::string targetState;
    std::string implKind;
    bool isAwait = false;
  };
  std::map<std::string, std::string> resourcePolicy;
  std::map<std::string, StateInfo> states; // "Res::State"
  std::map<std::string, TransitionInfo> transitions; // "Res::trans"
  std::map<std::string, const graphir::ResourcePoolDefinition *> pools;
};

ResourceModel buildResourceModel(const graphir::Module &module) {
  ResourceModel model;
  for (const auto &pool : module.resourcePools()) {
    model.pools[pool.name] = &pool;
  }
  for (const auto &raw : module.resourceGraphs()) {
    if (raw.attributes().contains("kind")) continue;
    const auto polIt = raw.attributes().find("soa_policy");
    if (polIt != raw.attributes().end()) {
      model.resourcePolicy[raw.name()] = polIt->second;
    }
    const auto expanded = graphir::expandResourceGraph(raw);
    std::map<graphir::ResourceNodeId, std::string> stateNameById;
    for (const auto &st : expanded.states) {
      stateNameById[st.id] = st.name;
      ResourceModel::StateInfo info;
      if (auto lIt = st.attributes.find("lifecycle");
          lIt != st.attributes.end()) {
        info.lifecycle = lIt->second;
      }
      if (auto fcIt = st.attributes.find("field_count");
          fcIt != st.attributes.end()) {
        const auto cnt = parseUnsigned(fcIt->second).value_or(0);
        for (std::size_t i = 0; i < cnt; ++i) {
          const std::string pfx = "field." + std::to_string(i) + ".";
          const auto nIt = st.attributes.find(pfx + "name");
          const auto tIt = st.attributes.find(pfx + "type");
          if (nIt != st.attributes.end() && tIt != st.attributes.end()) {
            info.fields.emplace_back(nIt->second, tIt->second);
            if (tIt->second.find("event<") != std::string::npos) {
              info.hasEvent = true;
            }
          }
        }
      }
      model.states[raw.name() + "::" + st.name] = std::move(info);
    }
    for (const auto &tr : expanded.transitions) {
      const auto nIt = tr.attributes.find("name");
      if (nIt == tr.attributes.end()) continue;
      const std::string src = stateNameById[tr.source];
      const std::string dst = stateNameById[tr.target];
      ResourceModel::TransitionInfo ti;
      ti.sourceState = raw.name() + "::" + src;
      ti.targetState = raw.name() + "::" + dst;
      if (auto aw = tr.attributes.find("await"); aw != tr.attributes.end()) {
        ti.isAwait = (aw->second == "true");
      }
      if (auto ik = tr.attributes.find("implementation.kind");
          ik != tr.attributes.end()) {
        ti.implKind = ik->second;
      }
      if (ti.isAwait) {
        model.states[ti.sourceState].hasAwaitOutgoing = true;
      }
      model.transitions[raw.name() + "::" + nIt->second] = std::move(ti);
    }
  }
  return model;
}

bool isMustCompleteState(const ResourceModel &resModel,
                         const std::string &qualifiedState) {
  auto it = resModel.states.find(qualifiedState);
  if (it == resModel.states.end()) return false;
  return it->second.lifecycle == "must_complete" || it->second.hasEvent ||
         it->second.hasAwaitOutgoing;
}

// Per-callable value provenance & constant table used across T1, T2, T3, T4.
struct ValueFacts {
  std::string name;
  std::string type;
  std::optional<TPUMemorySpace> space;
  std::string rootAlloc;
  std::string slotKey = "*";
  std::string lifetime;
  std::vector<std::size_t> shapeDims;
  std::optional<std::int64_t> constInt;
  bool fromRelayout = false;
  bool fedIntoRelayout = false;
  bool isLocalAlloc = false;
  std::size_t scopeId = 0;
  SourceLocation location;
};

struct ScopeFacts {
  std::size_t id = 0;
  std::string lifetime;
  bool autoAwait = false;
  graphir::ContextMetadataRef context;
  SourceLocation location;
};

struct CallableIndex {
  std::map<graphir::CallableValueId, const graphir::CallableOperation *> ops;
  std::map<graphir::CallableValueId, graphir::ContextMetadataRef> effectiveCtx;
  std::map<graphir::CallableValueId, ValueFacts> values;
  std::map<std::size_t, ScopeFacts> scopes;
  std::set<graphir::CallableValueId> opsInLoops;
  std::set<std::string> relayoutRoots;
};

CallableIndex indexCallable(const graphir::CallableGraph &callable,
                            const ResourceModel &resModel) {
  CallableIndex idx;
  for (const auto &param : callable.parameters()) {
    if (!param.id) continue;
    ValueFacts vf;
    vf.name = param.name;
    vf.type = param.type;
    vf.space = classifyTPUTypeSpace(param.type);
    vf.rootAlloc = param.name;
    vf.shapeDims = parseShapeDims("", param.type);
    vf.location = param.location;
    idx.values[*param.id] = std::move(vf);
  }

  std::function<void(const std::vector<graphir::CallableOperation> &,
                     graphir::ContextMetadataRef, bool, std::size_t)>
      walk = [&](const std::vector<graphir::CallableOperation> &ops,
                 graphir::ContextMetadataRef ambient, bool inLoop,
                 std::size_t curScope) {
        for (const auto &op : ops) {
          const auto eff =
              op.kind == Kind::ContextRegion
                  ? op.context
                  : (op.context ? op.context : ambient);
          idx.ops[op.id] = &op;
          idx.effectiveCtx[op.id] = eff;
          if (inLoop) idx.opsInLoops.insert(op.id);

          std::size_t childScope = curScope;
          if (op.kind == Kind::LifetimeScope) {
            ScopeFacts sf;
            sf.id = op.id;
            const auto lIt = op.attributes.find("lifetime");
            sf.lifetime =
                lIt != op.attributes.end() ? lIt->second : op.name;
            const auto aaIt = op.attributes.find("auto_await");
            sf.autoAwait =
                (aaIt != op.attributes.end() && aaIt->second == "true");
            sf.context = eff;
            sf.location = op.location;
            idx.scopes[op.id] = sf;
            childScope = op.id;
          }

          const bool nextLoop =
              inLoop || op.kind == Kind::For || op.kind == Kind::While ||
              op.kind == Kind::Until || op.kind == Kind::Loop;
          const auto childCtx =
              op.kind == Kind::ContextRegion ? op.context : ambient;

          walk(op.initialization, childCtx, inLoop, childScope);
          walk(op.condition, childCtx, nextLoop, childScope);

          ValueFacts vf;
          vf.name = op.name;
          vf.scopeId = curScope;
          vf.location = op.location;
          if (auto tIt = op.attributes.find("type");
              tIt != op.attributes.end()) {
            vf.type = tIt->second;
            vf.space = classifyTPUTypeSpace(vf.type);
          }
          if (auto lIt = op.attributes.find("lifetime");
              lIt != op.attributes.end()) {
            vf.lifetime = lIt->second;
          }
          const std::string shapeAttr =
              op.attributes.contains("tile_shape")
                  ? op.attributes.at("tile_shape")
                  : "";
          vf.shapeDims = parseShapeDims(shapeAttr, vf.type);

          if (op.kind == Kind::Literal) {
            const auto kIt = op.attributes.find("kind");
            const auto vIt = op.attributes.find("value");
            if (kIt != op.attributes.end() && kIt->second == "integer" &&
                vIt != op.attributes.end()) {
              vf.constInt = parseSigned(vIt->second);
            }
          } else if (op.kind == Kind::Alloc) {
            vf.isLocalAlloc = true;
            vf.rootAlloc =
                op.name + "#" + std::to_string(op.id);
            if (op.name == "tpu::alloc_vmem") vf.space = TPUMemorySpace::Vmem;
            else if (op.name == "tpu::alloc_smem")
              vf.space = TPUMemorySpace::Smem;
            else if (op.name == "tpu::alloc_hbm")
              vf.space = TPUMemorySpace::Hbm;
            if (vf.shapeDims.empty()) {
              for (auto opnd : op.operands) {
                if (auto cIt = idx.values.find(opnd);
                    cIt != idx.values.end() && cIt->second.constInt &&
                    *cIt->second.constInt > 0) {
                  vf.shapeDims.push_back(
                      static_cast<std::size_t>(*cIt->second.constInt));
                }
              }
            }
          } else if (op.kind == Kind::Call && op.name == "tpu::sem_alloc") {
            vf.isLocalAlloc = true;
            vf.rootAlloc = "sem#" + std::to_string(op.id);
            vf.space = TPUMemorySpace::SemaphoreMem;
          } else if (op.kind == Kind::Variable || op.kind == Kind::Load ||
                     op.kind == Kind::BorrowView) {
            if (!op.operands.empty()) {
              if (auto pIt = idx.values.find(op.operands[0]);
                  pIt != idx.values.end()) {
                if (!op.name.empty() && op.kind == Kind::Variable &&
                    pIt->second.isLocalAlloc) {
                  // Give human-readable variable name to the root allocation!
                  const std::string oldRoot = pIt->second.rootAlloc;
                  pIt->second.name = op.name;
                  vf.rootAlloc = oldRoot;
                } else {
                  vf.rootAlloc = pIt->second.rootAlloc;
                }
                vf.slotKey = pIt->second.slotKey;
                if (!vf.space) vf.space = pIt->second.space;
                if (vf.shapeDims.empty()) vf.shapeDims = pIt->second.shapeDims;
                if (vf.lifetime.empty()) vf.lifetime = pIt->second.lifetime;
                vf.constInt = pIt->second.constInt;
                vf.fromRelayout = pIt->second.fromRelayout;
              }
            }
            if (vf.rootAlloc.empty() && !op.name.empty()) {
              vf.rootAlloc = op.name;
            }
          } else if (op.kind == Kind::TileSlice) {
            if (!op.operands.empty()) {
              if (auto pIt = idx.values.find(op.operands[0]);
                  pIt != idx.values.end()) {
                vf.rootAlloc = pIt->second.rootAlloc;
                if (!vf.space) vf.space = pIt->second.space;
                if (vf.shapeDims.empty()) vf.shapeDims = pIt->second.shapeDims;
                std::string sk = "*";
                if (op.operands.size() >= 3) {
                  const auto r = idx.values[op.operands[1]].constInt;
                  const auto c = idx.values[op.operands[2]].constInt;
                  if (r && c) {
                    sk = std::to_string(*r) + ":" + std::to_string(*c);
                  }
                }
                vf.slotKey = sk;
              }
            }
          } else if (op.kind == Kind::TileRelayout) {
            vf.fromRelayout = true;
            if (!op.operands.empty()) {
              if (auto pIt = idx.values.find(op.operands[0]);
                  pIt != idx.values.end()) {
                pIt->second.fedIntoRelayout = true;
                if (!pIt->second.rootAlloc.empty())
                  idx.relayoutRoots.insert(pIt->second.rootAlloc);
                vf.rootAlloc = pIt->second.rootAlloc;
                if (!vf.space) vf.space = pIt->second.space;
              }
            }
          } else if (op.kind == Kind::ResourceConstruct) {
            const auto poolIt = op.attributes.find("pool");
            const std::string poolName =
                poolIt != op.attributes.end() ? poolIt->second : "anon_pool";
            std::string slotStr = "*";
            if (!op.operands.empty()) {
              if (auto sIt = idx.values.find(op.operands[0]);
                  sIt != idx.values.end() && sIt->second.constInt) {
                slotStr = std::to_string(*sIt->second.constInt);
              }
            }
            vf.rootAlloc = "pool:" + poolName;
            vf.slotKey = slotStr;
            if (auto pm = resModel.pools.find(poolName);
                pm != resModel.pools.end()) {
              vf.space = parseTPUMemorySpace(pm->second->memorySpace);
            }
          } else if (op.kind == Kind::ResourceFieldWrite ||
                     (op.kind == Kind::Call &&
                      op.attributes.contains("callee_kind") &&
                      op.attributes.at("callee_kind") == "transition")) {
            if (!op.operands.empty()) {
              if (auto pIt = idx.values.find(op.operands[0]);
                  pIt != idx.values.end()) {
                vf.rootAlloc = pIt->second.rootAlloc;
                vf.slotKey = pIt->second.slotKey;
                vf.space = pIt->second.space;
              }
            }
          }

          idx.values[op.id] = std::move(vf);

          walk(op.offerBranches, childCtx, nextLoop, childScope);
          walk(op.body, childCtx, nextLoop, childScope);
          walk(op.alternative, childCtx, nextLoop, childScope);
          walk(op.step, childCtx, nextLoop, childScope);
        }
      };

  walk(callable.body(), callable.context(), false, 0);
  return idx;
}

bool slotsOverlap(const std::string &a, const std::string &b) noexcept {
  return a == "*" || b == "*" || a == b;
}

} // namespace

// ============================================================================
// Gate T1: Context, Directional Grant & Memory-Space Isolation
// ============================================================================
void verifyTPUMemoryAndContext(const graphir::Module &module,
                               const TPUTargetProfile &profile,
                               TPUVerificationReport &report) {
  const auto profileReport = validateTPUVerificationProfile(module, profile);
  report.checkedContexts = profileReport.checkedContexts;
  for (const auto &v : profileReport.violations) {
    addViolation(report, "T1", v.code, "<module>", v.subject, v.message,
                 v.location, profileReport.status);
  }

  const auto grantTable = buildContextGrantTable(module);
  const auto resModel = buildResourceModel(module);

  auto checkCallable = [&](const graphir::CallableGraph &callable) {
    if (!isTPUCallable(callable)) return;
    ++report.checkedCallables;
    const auto idx = indexCallable(callable, resModel);
    const auto ambient = callable.context();
    if (!ambient) {
      addViolation(report, "T1", "tpu.t1.missing_context", callable.name(),
                   callable.name(),
                   "TPU callable requires an explicit nominal Tpu::* context",
                   callable.location());
      return;
    }
    const auto scopeOpt = classifyTPUContextExecutionScope(ambient->name());

    for (const auto &[opId, opPtr] : idx.ops) {
      const auto &op = *opPtr;
      const auto eff = idx.effectiveCtx.at(opId);
      if (eff && !eff->hasSameIdentity(*ambient)) {
        addViolation(report, "T1", "tpu.t1.context_mismatch", callable.name(),
                     op.name,
                     "operation switches nominal TPU execution context from `" +
                         ambient->identifier() + "` to `" + eff->identifier() +
                         "`",
                     op.location);
      }
      const auto activeCtx = eff ? eff : ambient;

      // Check direct memory-space isolation on load/store/matmul/resource ops.
      auto checkDirectAccessOperand = [&](graphir::CallableValueId valId,
                                          const std::string &opLabel) {
        const auto vIt = idx.values.find(valId);
        if (vIt == idx.values.end() || !vIt->second.space) return;
        const TPUMemorySpace sp = *vIt->second.space;
        if (!canDirectlyAccessTPUMemorySpace(sp)) {
          const std::string code =
              sp == TPUMemorySpace::SemaphoreMem
                  ? "tpu.t1.direct_semaphore_mem_access"
                  : "tpu.t1.direct_hbm_access";
          addViolation(report, "T1", code, callable.name(), opLabel,
                       "direct access to `" +
                           std::string(tpuMemorySpaceName(sp)) +
                           "` is forbidden on TPU; use DMA or semaphore ops",
                       op.location);
        }
      };

      if (op.kind == Kind::TileLoad || op.kind == Kind::TileStore) {
        if (!op.operands.empty())
          checkDirectAccessOperand(op.operands[0], op.name);
        const std::string spAttr =
            op.kind == Kind::TileLoad
                ? (op.attributes.contains("dma_src_space")
                       ? op.attributes.at("dma_src_space")
                       : "")
                : (op.attributes.contains("dma_dst_space")
                       ? op.attributes.at("dma_dst_space")
                       : "");
        if (const auto sp = parseTPUMemorySpace(spAttr)) {
          if (!canDirectlyAccessTPUMemorySpace(*sp)) {
            addViolation(report, "T1", "tpu.t1.direct_hbm_access",
                         callable.name(), op.name,
                         "tile load/store cannot directly target `" + spAttr +
                             "`",
                         op.location);
          } else {
            const std::string reqGrant =
                (*sp == TPUMemorySpace::Smem) ? "tpu_smem" : "tpu_vmem";
            if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
              addViolation(report, "T1", "tpu.t1.missing_scratchpad_grant",
                           callable.name(), op.name,
                           "context lacks `" + reqGrant + "` grant for `" +
                               op.name + "`",
                           op.location);
            }
          }
        }
      } else if (op.kind == Kind::ResourceFieldRead ||
                 op.kind == Kind::ResourceFieldWrite) {
        if (!op.operands.empty())
          checkDirectAccessOperand(op.operands[0], op.name);
      } else if (op.kind == Kind::TensorMatmul) {
        if (scopeOpt && !scopeAllowsMXUCompute(*scopeOpt)) {
          addViolation(report, "T1", "tpu.t1.vector_unit_forbids_mxu",
                       callable.name(), op.name,
                       "MXU `tpu::matmul` is forbidden in `" + ambient->name() +
                           "` scope",
                       op.location);
        }
        for (std::size_t k = 0; k < std::min<std::size_t>(3, op.operands.size());
             ++k) {
          checkDirectAccessOperand(op.operands[k], op.name);
        }
        const std::string dtype =
            op.attributes.contains("dtype") ? op.attributes.at("dtype") : "bf16";
        const std::string reqGrant = "tensor_compute<" + dtype + ">";
        if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
          addViolation(report, "T1", "tpu.t1.missing_tensor_compute_grant",
                       callable.name(), op.name,
                       "context lacks `" + reqGrant + "` grant for MXU matmul",
                       op.location);
        }
      } else if (op.kind == Kind::AccumulatorInit ||
                 op.kind == Kind::AccumulatorFinalize) {
        const auto scIt = op.attributes.find("scope");
        if (scIt != op.attributes.end() && scIt->second == "tpu::mxu" &&
            scopeOpt && !scopeAllowsMXUCompute(*scopeOpt)) {
          addViolation(report, "T1", "tpu.t1.vector_unit_forbids_mxu",
                       callable.name(), op.name,
                       "MXU accumulator scope `tpu::mxu` is forbidden in `" +
                           ambient->name() + "`",
                       op.location);
        }
      } else if (op.kind == Kind::TileTranspose ||
                 op.kind == Kind::TileRelayout ||
                 op.kind == Kind::VectorReduce ||
                 (op.kind == Kind::Call &&
                  (op.name == "tpu::exp" || op.name == "tpu::rsqrt" ||
                   op.name == "tpu::tanh"))) {
        const std::string dtype =
            op.attributes.contains("dtype") ? op.attributes.at("dtype") : "f32";
        const std::string reqGrant = "vector_compute<" + dtype + ">";
        if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
          addViolation(report, "T1", "tpu.t1.missing_vector_compute_grant",
                       callable.name(), op.name,
                       "context lacks `" + reqGrant + "` grant for VPU op `" +
                           op.name + "`",
                       op.location);
        }
      } else if (op.kind == Kind::LoanAcquire || op.kind == Kind::AsyncIssue) {
        ++report.checkedDMAs;
        std::string srcSp =
            op.attributes.contains("dma_src_space")
                ? op.attributes.at("dma_src_space")
                : (op.attributes.contains("source_space")
                       ? op.attributes.at("source_space")
                       : "");
        std::string dstSp =
            op.attributes.contains("dma_dst_space")
                ? op.attributes.at("dma_dst_space")
                : (op.attributes.contains("destination_space")
                       ? op.attributes.at("destination_space")
                       : "");
        if (srcSp.empty() && op.operands.size() >= 1) {
          if (const auto sp = idx.values.at(op.operands[0]).space)
            srcSp = std::string("tpu::") + tpuMemorySpaceName(*sp);
        }
        if (dstSp.empty() && op.operands.size() >= 2) {
          if (const auto sp = idx.values.at(op.operands[1]).space)
            dstSp = std::string("tpu::") + tpuMemorySpaceName(*sp);
        }
        const auto pSrc = parseTPUMemorySpace(srcSp);
        const auto pDst = parseTPUMemorySpace(dstSp);
        if (!pSrc || !pDst || !isValidTPUDMATransfer(*pSrc, *pDst)) {
          addViolation(report, "T1", "tpu.t1.invalid_dma_spaces",
                       callable.name(), op.name,
                       "illegal TPU DMA transfer `" + srcSp + " -> " + dstSp +
                           "`",
                       op.location);
        } else {
          const std::string reqGrant =
              "dma_copy<tpu::" + std::string(tpuMemorySpaceName(*pSrc)) +
              ", tpu::" + std::string(tpuMemorySpaceName(*pDst)) + ">";
          if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
            addViolation(report, "T1", "tpu.t1.missing_directional_dma_grant",
                         callable.name(), op.name,
                         "context lacks directional DMA grant `" + reqGrant +
                             "`",
                         op.location);
          }
        }
      } else if (op.kind == Kind::LoanRelease || op.kind == Kind::AsyncWait) {
        const std::string dom =
            op.attributes.contains("semaphore_domain")
                ? op.attributes.at("semaphore_domain")
                : "tpu::LocalDma";
        const std::string reqGrant = "await_completion<" + dom + ">";
        if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
          addViolation(report, "T1", "tpu.t1.missing_await_grant",
                       callable.name(), op.name,
                       "context lacks `" + reqGrant + "` grant for DMA wait",
                       op.location);
        }
      } else if (op.kind == Kind::SemaphoreSignal) {
        const std::string dom =
            op.attributes.contains("semaphore_domain")
                ? op.attributes.at("semaphore_domain")
                : "tpu::core";
        const std::string reqGrant = "semaphore_signal<" + dom + ">";
        if (!contextHasGrant(module, grantTable, activeCtx, reqGrant)) {
          addViolation(report, "T1", "tpu.t1.missing_semaphore_grant",
                       callable.name(), op.name,
                       "context lacks `" + reqGrant +
                           "` grant for semaphore signal",
                       op.location);
        }
      }
    }
  };

  for (const auto &p : module.procedureGraphs()) checkCallable(p);
  for (const auto &k : module.kernelGraphs()) checkCallable(k);
  for (const auto &s : module.stageGraphs()) checkCallable(s);
}

// ============================================================================
// Gate T2: Affine Ownership, Per-Slot/Per-Semaphore DMA Loans & Unwind Safety
// ============================================================================
void verifyTPUDMALoansAndOwnership(const graphir::Module &module,
                                   const TPUTargetProfile &profile,
                                   TPUVerificationReport &report) {
  (void)profile;
  const auto resModel = buildResourceModel(module);

  struct DMALoanEntry {
    std::string rootAlloc;
    std::string slotKey;
    std::string loanLifetime;
    std::string semKey;
    std::string generation;
    bool isExclusiveWrite = false;
    SourceLocation location;

    bool operator==(const DMALoanEntry &o) const noexcept {
      return rootAlloc == o.rootAlloc && slotKey == o.slotKey &&
             loanLifetime == o.loanLifetime && semKey == o.semKey &&
             generation == o.generation &&
             isExclusiveWrite == o.isExclusiveWrite;
    }
    bool operator<(const DMALoanEntry &o) const noexcept {
      return std::tie(rootAlloc, slotKey, loanLifetime, semKey, generation,
                      isExclusiveWrite) <
             std::tie(o.rootAlloc, o.slotKey, o.loanLifetime, o.semKey,
                      o.generation, o.isExclusiveWrite);
    }
  };

  enum class HandleState : std::uint8_t { Unborn, Live, Consumed, MaybeLive };
  auto joinHandle = [](HandleState a, HandleState b) {
    if (a == b) return a;
    if (a == HandleState::Unborn) return b;
    if (b == HandleState::Unborn) return a;
    return HandleState::MaybeLive;
  };

  struct BlockFlowState {
    std::set<DMALoanEntry> activeLoans;
    std::map<graphir::CallableValueId, HandleState> handles;
    std::map<graphir::CallableValueId, std::string> handleStateName;
    bool operator==(const BlockFlowState &) const = default;
  };

  auto checkCallable = [&](const graphir::CallableGraph &callable) {
    if (!isTPUCallable(callable)) return;
    const auto idx = indexCallable(callable, resModel);
    const auto cfg = graphir::buildControlFlow(callable);
    if (cfg.blocks.empty()) return;

    std::map<graphir::ControlFlowBlockId, const graphir::ControlFlowBlock *>
        blockById;
    for (const auto &b : cfg.blocks) blockById[b.id] = &b;

    // Detect synthetic Class 2 abort flag variables (`__eff_abort*_aborted`)
    // so auto-await insertions on abort unwind edges are classified accurately.
    bool hasAbortVariables = false;
    for (const auto &[opId, opPtr] : idx.ops) {
      (void)opId;
      if (opPtr->kind == Kind::Variable &&
          startsWith(opPtr->name, "__eff_abort")) {
        hasAbortVariables = true;
      }
    }

    auto applyScopeExits =
        [&](const std::vector<graphir::CallableValueId> &srcScopes,
            const std::vector<graphir::CallableValueId> &dstScopes,
            BlockFlowState &st, SourceLocation loc, bool isReturn,
            bool emitDiagnostics, std::set<std::string> *recordedAutoAwaits) {
          for (std::size_t r = srcScopes.size(); r > 0; --r) {
            const std::size_t scId = srcScopes[r - 1];
            if (std::find(dstScopes.begin(), dstScopes.end(), scId) !=
                dstScopes.end()) {
              continue;
            }
            const auto scIt = idx.scopes.find(scId);
            if (scIt == idx.scopes.end()) continue;
            const auto &sc = scIt->second;

            bool hadMatchingLoan = false;
            for (auto it = st.activeLoans.begin();
                 it != st.activeLoans.end();) {
              if (it->loanLifetime == sc.lifetime) {
                hadMatchingLoan = true;
                if (sc.autoAwait) {
                  it = st.activeLoans.erase(it);
                } else {
                  if (emitDiagnostics) {
                    addViolation(
                        report, "T2", "tpu.t2.leaked_in_flight_dma",
                        callable.name(), it->rootAlloc,
                        "in-flight TPU DMA in `@" + sc.lifetime +
                            "` escapes scope without a dominating `tpu::wait_dma`",
                        loc);
                  }
                  it = st.activeLoans.erase(it);
                }
              } else {
                ++it;
              }
            }

            if (sc.autoAwait && hadMatchingLoan && emitDiagnostics &&
                recordedAutoAwaits) {
              const std::string reason =
                  isReturn ? "early_return"
                           : (hasAbortVariables ? "abort_unwind" : "scope_exit");
              const std::string dedupKey =
                  sc.lifetime + ":" + reason + ":" + std::to_string(loc.line);
              if (recordedAutoAwaits->insert(dedupKey).second) {
                report.autoAwaitInsertions.push_back(TPUAutoAwaitInsertion{
                    callable.name(), sc.lifetime, reason, loc});
              }
            }
          }
        };

    auto stepBlock = [&](const graphir::ControlFlowBlock &blk,
                         BlockFlowState st, bool emitDiagnostics) {
      auto checkBufferAccess = [&](graphir::CallableValueId valId, bool isWrite,
                                   const std::string &opName,
                                   SourceLocation loc) {
        const auto vIt = idx.values.find(valId);
        if (vIt == idx.values.end() || vIt->second.rootAlloc.empty()) return;
        const auto &vf = vIt->second;
        for (const auto &loan : st.activeLoans) {
          if (loan.rootAlloc != vf.rootAlloc ||
              !slotsOverlap(loan.slotKey, vf.slotKey)) {
            continue;
          }
          if (loan.isExclusiveWrite) {
            if (emitDiagnostics) {
              addViolation(
                  report, "T2",
                  isWrite ? "tpu.t2.pre_wait_write_hazard"
                          : "tpu.t2.pre_wait_read_hazard",
                  callable.name(), vf.rootAlloc,
                  "operation `" + opName + "` accesses `" + vf.rootAlloc +
                      "` while an in-flight TPU DMA write loan is active",
                  loc);
            }
            return;
          }
          if (isWrite && !loan.isExclusiveWrite) {
            if (emitDiagnostics) {
              addViolation(
                  report, "T2", "tpu.t2.pre_wait_write_hazard",
                  callable.name(), vf.rootAlloc,
                  "operation `" + opName + "` mutates `" + vf.rootAlloc +
                      "` while an in-flight TPU DMA read loan is active",
                  loc);
            }
            return;
          }
        }
      };

      for (const auto opId : blk.operations) {
        const auto &op = *idx.ops.at(opId);

        // Track resource state handles (`ResourceConstruct`, `Variable`/`Load`/`Assign`
        // ownership moves, `ResourceFieldWrite`, `Accumulator*`, `Transition`, `ResourceDrop`).
        if ((op.kind == Kind::Variable || op.kind == Kind::Load) &&
            !op.operands.empty() && st.handles.contains(op.operands[0])) {
          const auto srcId = op.operands[0];
          const std::string stName = st.handleStateName[srcId];
          const HandleState prevSt = st.handles[srcId];
          st.handles[srcId] = HandleState::Consumed;
          st.handles[op.id] = prevSt;
          st.handleStateName[op.id] = stName;
        } else if (op.kind == Kind::Assign && op.operands.size() == 2 &&
                   st.handles.contains(op.operands[1])) {
          const auto dstId = op.operands[0];
          const auto srcId = op.operands[1];
          const std::string stName = st.handleStateName[srcId];
          const HandleState prevSt = st.handles[srcId];
          st.handles[srcId] = HandleState::Consumed;
          st.handles[dstId] = prevSt;
          st.handleStateName[dstId] = stName;
        } else if ((op.kind == Kind::ResourceFieldWrite ||
                    op.kind == Kind::AccumulatorInit ||
                    op.kind == Kind::AccumulatorUpdate ||
                    op.kind == Kind::AccumulatorFinalize) &&
                   !op.operands.empty() && st.handles.contains(op.operands[0])) {
          const auto srcId = op.operands[0];
          if (emitDiagnostics && st.handles[srcId] == HandleState::Consumed) {
            addViolation(report, "T2", "tpu.t2.double_consumption",
                         callable.name(), op.name,
                         "TPU resource op consumes an already-consumed handle",
                         op.location);
          }
          st.handles[srcId] = HandleState::Consumed;
          const auto tIt = op.attributes.find("type");
          const std::string stName =
              tIt != op.attributes.end()
                  ? std::string(
                        stripGenerics(stripOwnershipAndLifetime(tIt->second)))
                  : st.handleStateName[srcId];
          st.handles[op.id] = HandleState::Live;
          st.handleStateName[op.id] = stName;
        } else if (op.kind == Kind::ResourceConstruct) {
          const auto tIt = op.attributes.find("type");
          const std::string stName =
              tIt != op.attributes.end()
                  ? std::string(
                        stripGenerics(stripOwnershipAndLifetime(tIt->second)))
                  : "";
          if (emitDiagnostics && st.handles.contains(op.id) &&
              (st.handles[op.id] == HandleState::Live ||
               st.handles[op.id] == HandleState::MaybeLive) &&
              isMustCompleteState(resModel, st.handleStateName[op.id])) {
            addViolation(report, "T2",
                         "tpu.t2.unawaited_must_complete_resource",
                         callable.name(), st.handleStateName[op.id],
                         "loop overwrites live `must_complete` TPU resource",
                         op.location);
          }
          st.handles[op.id] = HandleState::Live;
          st.handleStateName[op.id] = stName;
        } else if (op.kind == Kind::ResourceDrop) {
          if (!op.operands.empty()) {
            const auto hId = op.operands[0];
            checkBufferAccess(hId, true, "resource::drop", op.location);
            if (st.handles.contains(hId)) {
              if (emitDiagnostics && st.handles[hId] == HandleState::Consumed) {
                addViolation(report, "T2", "tpu.t2.double_consumption",
                             callable.name(), "resource::drop",
                             "double drop/consumption of TPU resource handle",
                             op.location);
              }
              if (emitDiagnostics &&
                  isMustCompleteState(resModel, st.handleStateName[hId])) {
                addViolation(
                    report, "T2", "tpu.t2.unawaited_must_complete_resource",
                    callable.name(), st.handleStateName[hId],
                    "cannot drop `must_complete` TPU DMA state before awaiting completion",
                    op.location);
              }
              st.handles[hId] = HandleState::Consumed;
            }
          }
        } else if (op.kind == Kind::Call &&
                   op.attributes.contains("callee_kind") &&
                   op.attributes.at("callee_kind") == "transition") {
          if (!op.operands.empty()) {
            const auto selfId = op.operands[0];
            if (st.handles.contains(selfId)) {
              if (emitDiagnostics &&
                  st.handles[selfId] == HandleState::Consumed) {
                addViolation(report, "T2", "tpu.t2.double_consumption",
                             callable.name(), op.name,
                             "TPU transition consumes an already-consumed handle",
                             op.location);
              }
              st.handles[selfId] = HandleState::Consumed;
            }
          }
          if (auto trIt = resModel.transitions.find(op.name);
              trIt != resModel.transitions.end()) {
            st.handles[op.id] = HandleState::Live;
            st.handleStateName[op.id] = trIt->second.targetState;
            const auto &vf = idx.values.at(op.id);
            if (trIt->second.implKind == "tpu_dma_issue") {
              for (const auto &l : st.activeLoans) {
                if (l.rootAlloc == vf.rootAlloc &&
                    slotsOverlap(l.slotKey, vf.slotKey)) {
                  if (emitDiagnostics) {
                    addViolation(
                        report, "T2", "tpu.t2.overlapping_dma_alias_hazard",
                        callable.name(), vf.rootAlloc,
                        "overlapping TPU resource DMA issued on active slot `" +
                            vf.slotKey + "`",
                        op.location);
                  }
                  break;
                }
              }
              st.activeLoans.insert(DMALoanEntry{
                  vf.rootAlloc, vf.slotKey, "resource_dma", vf.slotKey, "0",
                  true, op.location});
            } else if (trIt->second.isAwait ||
                       trIt->second.implKind == "tpu_dma_wait") {
              std::erase_if(st.activeLoans, [&](const DMALoanEntry &l) {
                return l.rootAlloc == vf.rootAlloc &&
                       slotsOverlap(l.slotKey, vf.slotKey);
              });
            }
          }
        }

        // Check compute / memory reads & writes against active DMA loans.
        if (op.kind == Kind::TileLoad || op.kind == Kind::ResourceFieldRead) {
          if (!op.operands.empty())
            checkBufferAccess(op.operands[0], false, op.name, op.location);
        } else if (op.kind == Kind::TileStore ||
                   op.kind == Kind::ResourceFieldWrite) {
          if (!op.operands.empty())
            checkBufferAccess(op.operands[0], true, op.name, op.location);
        } else if (op.kind == Kind::TensorMatmul) {
          for (std::size_t k = 0;
               k < std::min<std::size_t>(3, op.operands.size()); ++k) {
            checkBufferAccess(op.operands[k], false, op.name, op.location);
          }
        } else if (op.kind == Kind::TileTranspose ||
                   op.kind == Kind::TileRelayout ||
                   op.kind == Kind::VectorReduce) {
          if (!op.operands.empty())
            checkBufferAccess(op.operands[0], false, op.name, op.location);
        } else if (op.kind == Kind::LoanAcquire ||
                   op.kind == Kind::AsyncIssue) {
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : (op.attributes.contains("slot") ? op.attributes.at("slot")
                                                    : "async");
          const std::string gen =
              op.attributes.contains("generation")
                  ? op.attributes.at("generation")
                  : "0";
          std::string semKey;
          if (op.operands.size() >= 3) {
            semKey = idx.values.at(op.operands[2]).rootAlloc;
          } else if (op.attributes.contains("slot")) {
            semKey = op.attributes.at("slot");
          }

          if (!semKey.empty()) {
            for (const auto &l : st.activeLoans) {
              if (l.semKey == semKey) {
                if (emitDiagnostics) {
                  addViolation(
                      report, "T2", "tpu.t2.in_flight_semaphore_reuse",
                      callable.name(), semKey,
                      "DMA semaphore `" + semKey +
                          "` is reused while an earlier DMA on it is still in flight",
                      op.location);
                }
                break;
              }
            }
          }

          if (op.operands.size() >= 2) {
            const auto &srcVf = idx.values.at(op.operands[0]);
            const auto &dstVf = idx.values.at(op.operands[1]);
            for (const auto &l : st.activeLoans) {
              // Source cannot overlap an active exclusive write loan.
              if (!srcVf.rootAlloc.empty() && l.rootAlloc == srcVf.rootAlloc &&
                  slotsOverlap(l.slotKey, srcVf.slotKey) &&
                  l.isExclusiveWrite) {
                if (emitDiagnostics) {
                  addViolation(
                      report, "T2", "tpu.t2.overlapping_dma_alias_hazard",
                      callable.name(), srcVf.rootAlloc,
                      "DMA source `" + srcVf.rootAlloc +
                          "` aliases an active in-flight DMA destination",
                      op.location);
                }
                break;
              }
              // Destination cannot overlap ANY active read or write loan.
              if (!dstVf.rootAlloc.empty() && l.rootAlloc == dstVf.rootAlloc &&
                  slotsOverlap(l.slotKey, dstVf.slotKey)) {
                if (emitDiagnostics) {
                  addViolation(
                      report, "T2", "tpu.t2.overlapping_dma_alias_hazard",
                      callable.name(), dstVf.rootAlloc,
                      "DMA destination `" + dstVf.rootAlloc + "` (slot `" +
                          dstVf.slotKey +
                          "`) overlaps an active in-flight DMA loan",
                      op.location);
                }
                break;
              }
            }
            if (!srcVf.rootAlloc.empty()) {
              st.activeLoans.insert(DMALoanEntry{
                  srcVf.rootAlloc, srcVf.slotKey, life, semKey, gen, false,
                  op.location});
            }
            if (!dstVf.rootAlloc.empty()) {
              st.activeLoans.insert(DMALoanEntry{
                  dstVf.rootAlloc, dstVf.slotKey, life, semKey, gen, true,
                  op.location});
            }
          }
        } else if (op.kind == Kind::LoanRelease || op.kind == Kind::AsyncWait) {
          const bool isAutoAwait =
              op.attributes.contains("auto_await") &&
              op.attributes.at("auto_await") == "true";
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : (op.attributes.contains("slot") ? op.attributes.at("slot")
                                                    : "");
          const std::optional<std::string> reqGen =
              op.attributes.contains("generation")
                  ? std::optional<std::string>(op.attributes.at("generation"))
                  : std::nullopt;
          std::string semKey;
          if (!op.operands.empty()) {
            semKey = idx.values.at(op.operands[0]).rootAlloc;
          } else if (op.attributes.contains("slot")) {
            semKey = op.attributes.at("slot");
          }

          const std::size_t removed =
              std::erase_if(st.activeLoans, [&](const DMALoanEntry &l) {
                if (!life.empty() && l.loanLifetime != life) return false;
                if (!semKey.empty() && l.semKey != semKey) return false;
                if (reqGen && l.generation != *reqGen) return false;
                return true;
              });
          if (removed == 0 && !isAutoAwait && emitDiagnostics) {
            addViolation(
                report, "T2", "tpu.t2.unissued_or_stale_dma_wait",
                callable.name(), semKey.empty() ? life : semKey,
                "`" + op.name +
                    "` has no matching in-flight TPU DMA token/generation",
                op.location);
          }
        }
      }
      return st;
    };

    // Fixed-point forward dataflow across CFG blocks.
    std::map<graphir::ControlFlowBlockId, BlockFlowState> inStates, outStates;
    bool changed = true;
    while (changed) {
      changed = false;
      for (const auto &blk : cfg.blocks) {
        BlockFlowState inSt;
        if (blk.id != cfg.entry) {
          for (const auto &pred : cfg.blocks) {
            const bool isSucc =
                (pred.terminator.successor &&
                 *pred.terminator.successor == blk.id) ||
                (pred.terminator.falseSuccessor &&
                 *pred.terminator.falseSuccessor == blk.id);
            if (!isSucc) continue;
            BlockFlowState edgeSt = outStates[pred.id];
            applyScopeExits(pred.scopes, blk.scopes, edgeSt,
                            pred.terminator.location, false, false, nullptr);
            inSt.activeLoans.insert(edgeSt.activeLoans.begin(),
                                    edgeSt.activeLoans.end());
            for (const auto &[hId, hSt] : edgeSt.handles) {
              inSt.handles[hId] = joinHandle(
                  inSt.handles.contains(hId) ? inSt.handles[hId]
                                             : HandleState::Unborn,
                  hSt);
              if (edgeSt.handleStateName.contains(hId)) {
                inSt.handleStateName[hId] = edgeSt.handleStateName.at(hId);
              }
            }
          }
        }
        BlockFlowState outSt = stepBlock(blk, inSt, false);
        if (inSt != inStates[blk.id] || outSt != outStates[blk.id]) {
          inStates[blk.id] = std::move(inSt);
          outStates[blk.id] = std::move(outSt);
          changed = true;
        }
      }
    }

    // Diagnostic pass at fixed point.
    std::set<std::string> recordedAutoAwaits;
    for (const auto &blk : cfg.blocks) {
      BlockFlowState endSt = stepBlock(blk, inStates[blk.id], true);
      if (blk.terminator.kind == graphir::ControlFlowTerminatorKind::Return) {
        // Consume any resource handle returned directly by value.
        for (auto retOpnd : blk.terminator.operands) {
          if (endSt.handles.contains(retOpnd)) {
            endSt.handles[retOpnd] = HandleState::Consumed;
          }
        }
        applyScopeExits(blk.scopes, {}, endSt, blk.terminator.location, true,
                        true, &recordedAutoAwaits);
        if (!endSt.activeLoans.empty()) {
          const auto &leaked = *endSt.activeLoans.begin();
          addViolation(
              report, "T2", "tpu.t2.leaked_in_flight_dma", callable.name(),
              leaked.rootAlloc,
              "TPU callable returns with unawaited in-flight DMA on `" +
                  leaked.rootAlloc + "`",
              blk.terminator.location);
        }
        for (const auto &[hId, hSt] : endSt.handles) {
          if ((hSt == HandleState::Live || hSt == HandleState::MaybeLive) &&
              isMustCompleteState(resModel, endSt.handleStateName[hId])) {
            addViolation(
                report, "T2", "tpu.t2.unawaited_must_complete_resource",
                callable.name(), endSt.handleStateName[hId],
                "TPU callable exits without completing `must_complete` DMA resource `" +
                    endSt.handleStateName[hId] + "`",
                blk.terminator.location);
          }
        }
      } else {
        for (const auto &succOpt :
             {blk.terminator.successor, blk.terminator.falseSuccessor}) {
          if (!succOpt) continue;
          BlockFlowState edgeSt = endSt;
          applyScopeExits(blk.scopes, blockById.at(*succOpt)->scopes, edgeSt,
                          blk.terminator.location, false, true,
                          &recordedAutoAwaits);
        }
      }
    }
  };

  for (const auto &p : module.procedureGraphs()) checkCallable(p);
  for (const auto &k : module.kernelGraphs()) checkCallable(k);
  for (const auto &s : module.stageGraphs()) checkCallable(s);
}

// ============================================================================
// Gate T3: 2D (8, 128) Tiling, Slice Bounds, MXU Dtypes & VMEM/SMEM Arena Plan
// ============================================================================
void verifyTPUCapacityAndTiling(const graphir::Module &module,
                                const TPUTargetProfile &profile,
                                TPUVerificationReport &report) {
  const auto grantTable = buildContextGrantTable(module);
  const auto resModel = buildResourceModel(module);
  const std::size_t vregTileElems = profile.tileSublanes * profile.tileLanes;

  // 1. Compute static module-level TPU VMEM & SMEM resource pool footprints
  //    and validate their 2D `(8, 128)` tile alignment.
  std::size_t staticPoolVmemBytes = 0;
  std::size_t staticPoolSmemBytes = 0;
  for (const auto &pool : module.resourcePools()) {
    const auto spOpt = parseTPUMemorySpace(pool.memorySpace);
    if (!spOpt) continue;
    if (*spOpt != TPUMemorySpace::Vmem && *spOpt != TPUMemorySpace::Smem)
      continue;

    ++report.checkedTiles;
    const std::size_t cap =
        pool.capacity && *pool.capacity > 0
            ? static_cast<std::size_t>(*pool.capacity)
            : 1u;

    if (*spOpt == TPUMemorySpace::Vmem && pool.tileShape.size() >= 2) {
      const std::size_t rows =
          static_cast<std::size_t>(pool.tileShape[pool.tileShape.size() - 2]);
      const std::size_t cols =
          static_cast<std::size_t>(pool.tileShape[pool.tileShape.size() - 1]);
      if (!isTileAlignedToVREG(rows, cols, profile)) {
        addViolation(report, "T3", "tpu.t3.misaligned_vreg_tile", "<module>",
                     pool.name,
                     "VMEM resource pool `" + pool.name + "` tile_shape [" +
                         std::to_string(rows) + ", " + std::to_string(cols) +
                         "] violates (8, 128) VREG sublane x lane alignment",
                     pool.location);
      }
    }

    std::size_t tileElems = 1;
    if (!pool.tileShape.empty()) {
      for (std::int64_t d : pool.tileShape) {
        if (d > 0) tileElems *= static_cast<std::size_t>(d);
      }
    } else if (pool.tileExtent && *pool.tileExtent > 0) {
      tileElems = static_cast<std::size_t>(*pool.tileExtent);
    }

    // Sum per-state maximum payload bytes across the target resource's states.
    std::size_t perSlotBytes = 4 * tileElems;
    std::size_t maxStateBytes = 0;
    for (const auto &[stKey, stInfo] : resModel.states) {
      if (!startsWith(stKey, pool.resourceName + "::")) continue;
      std::size_t stBytes = 0;
      for (const auto &[fName, fType] : stInfo.fields) {
        (void)fName;
        if (fType.find("event<") != std::string::npos) continue;
        const std::size_t eb = elementByteSize(extractElementDtype(fType));
        const auto fDims = parseShapeDims("", fType);
        std::size_t fElems = tileElems;
        if (!fDims.empty()) {
          fElems = 1;
          for (std::size_t d : fDims) fElems *= d;
        }
        stBytes += fElems * eb;
      }
      maxStateBytes = std::max(maxStateBytes, stBytes);
    }
    if (maxStateBytes > 0) perSlotBytes = maxStateBytes;

    if (*spOpt == TPUMemorySpace::Vmem) {
      staticPoolVmemBytes +=
          cap * alignUpSize(perSlotBytes, vregTileElems * 2);
    } else {
      staticPoolSmemBytes += cap * alignUpSize(perSlotBytes, 64);
    }
  }

  // 2. Per-callable tiling, static bounds, MXU dtype, and 2D VMEM/SMEM arena
  //    interference coloring & peak budget check.
  auto checkCallable = [&](const graphir::CallableGraph &callable) {
    if (!isTPUCallable(callable)) return;
    const auto idx = indexCallable(callable, resModel);
    const auto cfg = graphir::buildControlFlow(callable);

    std::size_t effVmemBudget = profile.vmemBytes;
    std::size_t effSmemBudget = profile.smemBytes;
    if (callable.context()) {
      try {
        const auto ord = module.contextOrdinal(callable.context());
        if (auto it = grantTable.vmemBudgetByOrdinal.find(ord);
            it != grantTable.vmemBudgetByOrdinal.end() && it->second) {
          effVmemBudget = std::min(effVmemBudget, *it->second);
        }
        if (auto it = grantTable.smemBudgetByOrdinal.find(ord);
            it != grantTable.smemBudgetByOrdinal.end() && it->second) {
          effSmemBudget = std::min(effSmemBudget, *it->second);
        }
      } catch (const std::logic_error &) {
      }
    }

    // Check parameter 2D VMEM tile shapes.
    for (const auto &param : callable.parameters()) {
      if (!param.id) continue;
      const auto &vf = idx.values.at(*param.id);
      if (vf.space == TPUMemorySpace::Vmem && vf.shapeDims.size() >= 2) {
        ++report.checkedTiles;
        const std::size_t r = vf.shapeDims[vf.shapeDims.size() - 2];
        const std::size_t c = vf.shapeDims[vf.shapeDims.size() - 1];
        if (!vf.fedIntoRelayout && !idx.relayoutRoots.contains(vf.rootAlloc) &&
            !isTileAlignedToVREG(r, c, profile)) {
          addViolation(
              report, "T3", "tpu.t3.misaligned_vreg_tile", callable.name(),
              param.name,
              "VMEM tile parameter `" + param.name + "` shape [" +
                  std::to_string(r) + ", " + std::to_string(c) +
                  "] is not aligned to (8, 128) and has no `tpu::relayout`",
              param.location);
        }
      }
    }

    struct LocalTileAlloc {
      graphir::CallableValueId opId = 0;
      std::string rootAlloc;
      std::string displayName;
      std::string space; // "tpu::vmem" or "tpu::smem"
      std::string lifetime;
      std::size_t rows = 0;
      std::size_t cols = 0;
      std::size_t elemBytes = 4;
      std::size_t rawBytes = 0;
      std::size_t alignedBytes = 0;
      std::size_t offsetBytes = 0;
      SourceLocation location;
    };
    std::vector<LocalTileAlloc> localAllocs;
    std::map<std::string, std::size_t> rootToAllocIdx;

    for (const auto &[opId, opPtr] : idx.ops) {
      const auto &op = *opPtr;
      const auto &vf = idx.values.at(opId);

      // Dynamic VMEM/SMEM allocation inside loop check + arena registration.
      if (op.kind == Kind::Alloc &&
          (vf.space == TPUMemorySpace::Vmem ||
           vf.space == TPUMemorySpace::Smem)) {
        ++report.checkedTiles;
        bool allConstDims = !op.operands.empty();
        std::vector<std::size_t> opndDims;
        for (auto opnd : op.operands) {
          const auto &ov = idx.values.at(opnd);
          if (ov.constInt && *ov.constInt > 0) {
            opndDims.push_back(static_cast<std::size_t>(*ov.constInt));
          } else {
            allConstDims = false;
          }
        }
        if (idx.opsInLoops.contains(opId)) {
          addViolation(
              report, "T3", "tpu.t3.dynamic_scratchpad_alloc_in_loop",
              callable.name(), op.name,
              "scratchpad TPU VMEM/SMEM allocation inside a loop is forbidden",
              op.location);
        }
        (void)allConstDims;

        const std::vector<std::size_t> &dims =
            !vf.shapeDims.empty() ? vf.shapeDims : opndDims;
        if (vf.space == TPUMemorySpace::Vmem && dims.size() >= 2) {
          const std::size_t r = dims[dims.size() - 2];
          const std::size_t c = dims[dims.size() - 1];
          if (!vf.fedIntoRelayout && !idx.relayoutRoots.contains(vf.rootAlloc) &&
              !isTileAlignedToVREG(r, c, profile)) {
            addViolation(
                report, "T3", "tpu.t3.misaligned_vreg_tile", callable.name(),
                vf.rootAlloc,
                "VMEM tile allocation shape [" + std::to_string(r) + ", " +
                    std::to_string(c) +
                    "] violates (8, 128) VREG sublane x lane geometry",
                op.location);
          }
        }

        if (!dims.empty()) {
          LocalTileAlloc la;
          la.opId = opId;
          la.rootAlloc = vf.rootAlloc;
          la.displayName = vf.name.empty() ? vf.rootAlloc : vf.name;
          la.space = (vf.space == TPUMemorySpace::Vmem) ? "tpu::vmem"
                                                        : "tpu::smem";
          la.lifetime = vf.lifetime;
          la.elemBytes = elementByteSize(extractElementDtype(vf.type));
          la.location = op.location;
          if (dims.size() >= 2) {
            std::size_t batch = 1;
            for (std::size_t d = 0; d + 2 < dims.size(); ++d) batch *= dims[d];
            la.rows = batch * dims[dims.size() - 2];
            la.cols = dims[dims.size() - 1];
            la.rawBytes = la.rows * la.cols * la.elemBytes;
            if (vf.space == TPUMemorySpace::Vmem) {
              const std::size_t pRows =
                  alignUpSize(la.rows, profile.tileSublanes);
              const std::size_t pCols = alignUpSize(la.cols, profile.tileLanes);
              la.alignedBytes = pRows * pCols * la.elemBytes;
            } else {
              la.alignedBytes = alignUpSize(la.rawBytes, 64);
            }
          } else {
            la.rows = 1;
            la.cols = dims[0];
            la.rawBytes = dims[0] * la.elemBytes;
            if (vf.space == TPUMemorySpace::Vmem) {
              la.alignedBytes =
                  alignUpSize(dims[0], vregTileElems) * la.elemBytes;
            } else {
              la.alignedBytes = alignUpSize(la.rawBytes, 64);
            }
          }
          rootToAllocIdx[la.rootAlloc] = localAllocs.size();
          localAllocs.push_back(std::move(la));
        }
      }

      // Static slice bounds check (`tpu::slice(@cx; span, row_off, col_off)`).
      if (op.kind == Kind::TileSlice && op.operands.size() >= 3) {
        const auto &srcVf = idx.values.at(op.operands[0]);
        const auto rOff = idx.values.at(op.operands[1]).constInt;
        const auto cOff = idx.values.at(op.operands[2]).constInt;
        if ((rOff && *rOff < 0) || (cOff && *cOff < 0)) {
          addViolation(report, "T3", "tpu.t3.slice_out_of_bounds",
                       callable.name(), op.name,
                       "negative tile slice offset in `tpu::slice`",
                       op.location);
        } else if (srcVf.shapeDims.size() >= 2) {
          const std::int64_t rows = static_cast<std::int64_t>(
              srcVf.shapeDims[srcVf.shapeDims.size() - 2]);
          const std::int64_t cols = static_cast<std::int64_t>(
              srcVf.shapeDims[srcVf.shapeDims.size() - 1]);
          if ((rOff && *rOff >= rows) || (cOff && *cOff >= cols)) {
            addViolation(
                report, "T3", "tpu.t3.slice_out_of_bounds", callable.name(),
                op.name,
                "`tpu::slice` offset (" +
                    (rOff ? std::to_string(*rOff) : "?") + ", " +
                    (cOff ? std::to_string(*cOff) : "?") +
                    ") exceeds tile bounds [" + std::to_string(rows) + ", " +
                    std::to_string(cols) + "]",
                op.location);
          }
        }
      }

      // Static element index bounds check on `TileLoad` / `TileStore`.
      if ((op.kind == Kind::TileLoad || op.kind == Kind::TileStore) &&
          op.operands.size() >= 2) {
        const auto &spanVf = idx.values.at(op.operands[0]);
        const auto elemIdx = idx.values.at(op.operands[1]).constInt;
        if (elemIdx && *elemIdx < 0) {
          addViolation(report, "T3", "tpu.t3.slice_out_of_bounds",
                       callable.name(), op.name,
                       "negative index in `" + op.name + "`", op.location);
        } else if (elemIdx && !spanVf.shapeDims.empty()) {
          std::size_t totalElems = 1;
          for (std::size_t d : spanVf.shapeDims) totalElems *= d;
          if (static_cast<std::size_t>(*elemIdx) >= totalElems) {
            addViolation(report, "T3", "tpu.t3.slice_out_of_bounds",
                         callable.name(), op.name,
                         "`" + op.name + "` index " +
                             std::to_string(*elemIdx) +
                             " exceeds static tile extent " +
                             std::to_string(totalElems),
                         op.location);
          }
        }
      }

      // MXU operand & accumulator dtype legality check on `TensorMatmul`.
      if (op.kind == Kind::TensorMatmul) {
        const std::string opDtStr =
            op.attributes.contains("dtype") ? op.attributes.at("dtype") : "bf16";
        const std::string accDtStr =
            op.attributes.contains("accum_dtype")
                ? op.attributes.at("accum_dtype")
                : "f32";
        const auto opDt = parseTPUDtype(opDtStr);
        const auto accDt = parseTPUDtype(accDtStr);
        if (!opDt || !accDt || !supportsMXUDtype(profile, *opDt, *accDt)) {
          addViolation(
              report, "T3", "tpu.t3.unsupported_mxu_dtype", callable.name(),
              op.name,
              "MXU matmul dtype combination `" + opDtStr + " -> " + accDtStr +
                  "` is unsupported on target `" +
                  std::string(profile.targetName) + "`",
              op.location);
        }
      }
    }

    // Build CFG-wide value-liveness + active-DMA-loan interference graph across
    // `localAllocs` and color non-overlapping VMEM/SMEM scratchpad offsets!
    const std::size_t M = localAllocs.size();
    std::vector<std::set<std::size_t>> interferes(M);
    if (M > 0 && !cfg.blocks.empty()) {
      using BitVec = std::vector<bool>;
      using LoanVec = std::vector<std::set<std::string>>;
      std::map<graphir::ControlFlowBlockId, BitVec> liveIn, liveOut;
      std::map<graphir::ControlFlowBlockId, LoanVec> loanIn, loanOut;
      for (const auto &b : cfg.blocks) {
        liveIn[b.id] = BitVec(M, false);
        liveOut[b.id] = BitVec(M, false);
        loanIn[b.id] = LoanVec(M);
        loanOut[b.id] = LoanVec(M);
      }

      auto markOpUses = [&](const graphir::CallableOperation &op, BitVec &lv) {
        for (auto opnd : op.operands) {
          const auto vIt = idx.values.find(opnd);
          if (vIt == idx.values.end()) continue;
          if (auto aIt = rootToAllocIdx.find(vIt->second.rootAlloc);
              aIt != rootToAllocIdx.end()) {
            lv[aIt->second] = true;
          }
        }
      };

      bool changed = true;
      while (changed) {
        changed = false;
        for (const auto &b : cfg.blocks) {
          BitVec out(M, false);
          for (const auto &succOpt :
               {b.terminator.successor, b.terminator.falseSuccessor}) {
            if (!succOpt) continue;
            const auto &sIn = liveIn[*succOpt];
            for (std::size_t i = 0; i < M; ++i) out[i] = out[i] || sIn[i];
          }
          BitVec in = out;
          for (auto opnd : b.terminator.operands) {
            if (auto vIt = idx.values.find(opnd); vIt != idx.values.end()) {
              if (auto aIt = rootToAllocIdx.find(vIt->second.rootAlloc);
                  aIt != rootToAllocIdx.end()) {
                in[aIt->second] = true;
              }
            }
          }
          for (auto it = b.operations.rbegin(); it != b.operations.rend();
               ++it) {
            const auto &op = *idx.ops.at(*it);
            if (op.kind == Kind::Alloc) {
              const auto &vf = idx.values.at(op.id);
              if (auto aIt = rootToAllocIdx.find(vf.rootAlloc);
                  aIt != rootToAllocIdx.end()) {
                in[aIt->second] = false;
              }
            }
            markOpUses(op, in);
          }
          if (in != liveIn[b.id] || out != liveOut[b.id]) {
            liveIn[b.id] = std::move(in);
            liveOut[b.id] = std::move(out);
            changed = true;
          }
        }
      }

      auto stepLoanTokens = [&](const graphir::CallableOperation &op,
                                LoanVec &loans) {
        if (op.kind == Kind::LoanAcquire || op.kind == Kind::AsyncIssue) {
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : "dma";
          const std::string sem =
              op.operands.size() >= 3 ? idx.values.at(op.operands[2]).rootAlloc
                                      : "";
          const std::string tok = sem.empty() ? life : (life + "::" + sem);
          for (std::size_t k = 0;
               k < std::min<std::size_t>(2, op.operands.size()); ++k) {
            const auto &vf = idx.values.at(op.operands[k]);
            if (auto aIt = rootToAllocIdx.find(vf.rootAlloc);
                aIt != rootToAllocIdx.end()) {
              loans[aIt->second].insert(tok);
            }
          }
        } else if (op.kind == Kind::LoanRelease || op.kind == Kind::AsyncWait) {
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : "";
          const std::string sem =
              !op.operands.empty() ? idx.values.at(op.operands[0]).rootAlloc
                                   : "";
          for (auto &s : loans) {
            std::erase_if(s, [&](const std::string &t) {
              if (!sem.empty()) return t == (life + "::" + sem) || t == sem;
              if (!life.empty())
                return t == life || startsWith(t, life + "::");
              return true;
            });
          }
        }
      };

      changed = true;
      while (changed) {
        changed = false;
        for (const auto &b : cfg.blocks) {
          LoanVec in(M);
          for (const auto &pred : cfg.blocks) {
            const bool isSucc =
                (pred.terminator.successor &&
                 *pred.terminator.successor == b.id) ||
                (pred.terminator.falseSuccessor &&
                 *pred.terminator.falseSuccessor == b.id);
            if (!isSucc) continue;
            LoanVec pOut = loanOut[pred.id];
            // Exiting an auto_await scope releases its loans on the edge!
            for (const auto scId : pred.scopes) {
              if (std::find(b.scopes.begin(), b.scopes.end(), scId) !=
                  b.scopes.end())
                continue;
              if (auto scIt = idx.scopes.find(scId);
                  scIt != idx.scopes.end() && scIt->second.autoAwait) {
                for (auto &s : pOut) {
                  std::erase_if(s, [&](const std::string &t) {
                    return t == scIt->second.lifetime ||
                           startsWith(t, scIt->second.lifetime + "::");
                  });
                }
              }
            }
            for (std::size_t i = 0; i < M; ++i)
              in[i].insert(pOut[i].begin(), pOut[i].end());
          }
          LoanVec out = in;
          for (auto opId : b.operations)
            stepLoanTokens(*idx.ops.at(opId), out);
          if (in != loanIn[b.id] || out != loanOut[b.id]) {
            loanIn[b.id] = std::move(in);
            loanOut[b.id] = std::move(out);
            changed = true;
          }
        }
      }

      auto addClique = [&](const BitVec &lv, const LoanVec &ln) {
        for (std::size_t a = 0; a < M; ++a) {
          if (!lv[a] && ln[a].empty()) continue;
          for (std::size_t b = a + 1; b < M; ++b) {
            if (!lv[b] && ln[b].empty()) continue;
            if (localAllocs[a].space != localAllocs[b].space) continue;
            interferes[a].insert(b);
            interferes[b].insert(a);
          }
        }
      };

      for (const auto &b : cfg.blocks) {
        std::vector<BitVec> after(b.operations.size(), liveOut[b.id]);
        {
          BitVec cur = liveOut[b.id];
          for (std::size_t r = b.operations.size(); r > 0; --r) {
            const std::size_t k = r - 1;
            after[k] = cur;
            const auto &op = *idx.ops.at(b.operations[k]);
            if (op.kind == Kind::Alloc) {
              const auto &vf = idx.values.at(op.id);
              if (auto aIt = rootToAllocIdx.find(vf.rootAlloc);
                  aIt != rootToAllocIdx.end()) {
                cur[aIt->second] = false;
              }
            }
            markOpUses(op, cur);
          }
        }
        LoanVec ln = loanIn[b.id];
        addClique(liveIn[b.id], ln);
        for (std::size_t k = 0; k < b.operations.size(); ++k) {
          BitVec atOp = after[k];
          markOpUses(*idx.ops.at(b.operations[k]), atOp);
          addClique(atOp, ln);
          stepLoanTokens(*idx.ops.at(b.operations[k]), ln);
          addClique(after[k], ln);
        }
      }
    }

    auto colorSpace = [&](const std::string &targetSpace,
                          std::size_t &outPeakBytes,
                          std::size_t &outNaiveBytes) {
      std::vector<std::size_t> members;
      for (std::size_t i = 0; i < M; ++i) {
        if (localAllocs[i].space == targetSpace) members.push_back(i);
      }
      std::stable_sort(members.begin(), members.end(),
                       [&](std::size_t a, std::size_t b) {
                         return localAllocs[a].alignedBytes >
                                localAllocs[b].alignedBytes;
                       });
      std::vector<bool> placed(M, false);
      outPeakBytes = 0;
      outNaiveBytes = 0;
      for (std::size_t i : members) {
        outNaiveBytes += localAllocs[i].alignedBytes;
        std::vector<std::pair<std::size_t, std::size_t>> blocked;
        for (std::size_t nb : interferes[i]) {
          if (!placed[nb]) continue;
          blocked.emplace_back(localAllocs[nb].offsetBytes,
                               localAllocs[nb].offsetBytes +
                                   localAllocs[nb].alignedBytes);
        }
        std::sort(blocked.begin(), blocked.end());
        std::size_t cand = 0;
        const std::size_t sz = localAllocs[i].alignedBytes;
        for (const auto &[bStart, bEnd] : blocked) {
          if (cand + sz <= bStart) break;
          cand = std::max(cand, bEnd);
        }
        localAllocs[i].offsetBytes = cand;
        placed[i] = true;
        outPeakBytes = std::max(outPeakBytes, cand + sz);
      }
    };

    TPUCallableArenaPlan plan;
    plan.callableName = callable.name();
    plan.staticPoolVmemBytes = staticPoolVmemBytes;
    plan.staticPoolSmemBytes = staticPoolSmemBytes;
    plan.effectiveVmemBudgetBytes = effVmemBudget;
    plan.effectiveSmemBudgetBytes = effSmemBudget;
    colorSpace("tpu::vmem", plan.dynamicPeakVmemBytes,
               plan.dynamicNaiveVmemBytes);
    colorSpace("tpu::smem", plan.dynamicPeakSmemBytes,
               plan.dynamicNaiveSmemBytes);
    plan.totalPeakVmemBytes =
        plan.staticPoolVmemBytes + plan.dynamicPeakVmemBytes;
    plan.totalPeakSmemBytes =
        plan.staticPoolSmemBytes + plan.dynamicPeakSmemBytes;

    for (const auto &la : localAllocs) {
      plan.members.push_back(TPUArenaMemberPlan{
          callable.name(), la.displayName, la.space, la.lifetime, la.rows,
          la.cols, la.elemBytes, la.rawBytes, la.alignedBytes, la.offsetBytes});
    }

    if (plan.totalPeakVmemBytes > effVmemBudget) {
      addViolation(
          report, "T3", "tpu.t3.vmem_budget_exceeded", callable.name(),
          callable.name(),
          "peak TPU VMEM footprint (" +
              std::to_string(plan.totalPeakVmemBytes) +
              " bytes) exceeds budget ceiling (" +
              std::to_string(effVmemBudget) + " bytes) on `" +
              std::string(profile.targetName) + "`",
          callable.location());
    }
    if (plan.totalPeakSmemBytes > effSmemBudget) {
      addViolation(
          report, "T3", "tpu.t3.smem_budget_exceeded", callable.name(),
          callable.name(),
          "peak TPU SMEM footprint (" +
              std::to_string(plan.totalPeakSmemBytes) +
              " bytes) exceeds budget ceiling (" +
              std::to_string(effSmemBudget) + " bytes) on `" +
              std::string(profile.targetName) + "`",
          callable.location());
    }

    report.arenaPlans.push_back(std::move(plan));
  };

  for (const auto &p : module.procedureGraphs()) checkCallable(p);
  for (const auto &k : module.kernelGraphs()) checkCallable(k);
  for (const auto &s : module.stageGraphs()) checkCallable(s);

  // Check double-buffered TPU pipeline VMEM staging footprints & (8, 128) tile
  // alignment against target profile & stage context VMEM budgets (`TPU-4`).
  for (const auto &pipeline : module.pipelineGraphs()) {
    bool isTpuPipe = false;
    std::size_t pingPongCap = 2;
    std::size_t effPipeVmemBudget = profile.vmemBytes;
    for (const auto &member : pipeline.members) {
      if (member.graph >= module.resourceGraphs().size() ||
          member.member >=
              module.resourceGraphs()[member.graph].references().size()) {
        continue;
      }
      const auto ref =
          module.resourceGraphs()[member.graph].references()[member.member].target;
      if (ref.kind == graphir::DefinitionKind::Stage) {
        const auto &st = module.stageGraphs().at(ref.index);
        if (isTPUCallable(st)) {
          isTpuPipe = true;
          if (st.context()) {
            try {
              const auto ord = module.contextOrdinal(st.context());
              if (auto gIt = grantTable.vmemBudgetByOrdinal.find(ord);
                  gIt != grantTable.vmemBudgetByOrdinal.end() && gIt->second) {
                effPipeVmemBudget =
                    std::min(effPipeVmemBudget, *gIt->second);
              }
            } catch (const std::logic_error &) {
            }
          }
        }
      } else if (ref.kind == graphir::DefinitionKind::PipelineEdge) {
        const auto &ed = module.compositionDefinitions().at(ref.index);
        if (auto sIt = ed.attributes.find("storage");
            sIt != ed.attributes.end() && startsWith(sIt->second, "tpu::")) {
          isTpuPipe = true;
          if (sIt->second == "tpu::vmem" && ed.attributes.contains("capacity")) {
            const std::size_t c =
                parseUnsigned(ed.attributes.at("capacity")).value_or(2);
            pingPongCap = std::max(pingPongCap, c);
          }
        }
      }
    }
    if (!isTpuPipe) continue;

    std::size_t stagingVmemBytes = staticPoolVmemBytes;
    for (const auto &param : pipeline.parameters) {
      const auto tyIt = param.attributes.find("type");
      if (tyIt == param.attributes.end()) continue;
      const auto sp = classifyTPUTypeSpace(tyIt->second);
      if (!sp || (*sp != TPUMemorySpace::Hbm && *sp != TPUMemorySpace::Vmem))
        continue;
      const auto dims = parseShapeDims("", tyIt->second);
      if (dims.size() < 2) continue;
      const std::size_t rows = dims[dims.size() - 2];
      const std::size_t cols = dims[dims.size() - 1];
      ++report.checkedTiles;
      if (!isTileAlignedToVREG(rows, cols, profile)) {
        addViolation(
            report, "T3", "tpu.t3.misaligned_vreg_tile", pipeline.name,
            param.name,
            "TPU pipeline parameter `" + param.name + "` tile shape [" +
                std::to_string(rows) + ", " + std::to_string(cols) +
                "] violates (8, 128) VREG sublane x lane geometry",
            param.location);
      }
      const std::size_t elemBytes =
          elementByteSize(extractElementDtype(tyIt->second));
      const std::size_t tileRaw = rows * cols * elemBytes;
      const std::size_t tileAligned =
          alignUpSize(tileRaw, vregTileElems * elemBytes);
      const bool isInput = param.kind == "input" ||
                           (param.attributes.contains("direction") &&
                            param.attributes.at("direction") == "input");
      // Input HBM streams are double-buffered (`pingPongCap` slots in VMEM);
      // output HBM tile occupies 1 VMEM writeback tile.
      stagingVmemBytes += isInput ? (pingPongCap * tileAligned) : tileAligned;
    }
    if (stagingVmemBytes > effPipeVmemBudget) {
      addViolation(
          report, "T3", "tpu.t3.vmem_budget_exceeded", pipeline.name,
          pipeline.name,
          "double-buffered TPU pipeline VMEM staging footprint (" +
              std::to_string(stagingVmemBytes) +
              " bytes) exceeds budget ceiling (" +
              std::to_string(effPipeVmemBudget) + " bytes) on `" +
              std::string(profile.targetName) + "`",
          pipeline.location);
    }
  }

  // Module-only pool overflow check when no TPU callables are declared.
  if (report.arenaPlans.empty()) {
    if (!fitsWithinVMEMBudget(profile, staticPoolVmemBytes)) {
      addViolation(report, "T3", "tpu.t3.vmem_budget_exceeded", "<module>",
                   "<pools>",
                   "static TPU VMEM resource pools exceed target VMEM ceiling",
                   {});
    }
    if (!fitsWithinSMEMBudget(profile, staticPoolSmemBytes)) {
      addViolation(report, "T3", "tpu.t3.smem_budget_exceeded", "<module>",
                   "<pools>",
                   "static TPU SMEM resource pools exceed target SMEM ceiling",
                   {});
    }
  }
}

// ============================================================================
// Gate T4: Software-Pipelined Ping-Pong Queues & Semaphore Balance
// ============================================================================
void verifyTPUPingPongAndSemaphores(const graphir::Module &module,
                                    const TPUTargetProfile &profile,
                                    TPUVerificationReport &report,
                                    std::size_t maxExploredStates) {
  const auto resModel = buildResourceModel(module);

  // 1. Check TPU ping-pong DMA resource pools enforce `capacity >= 2`.
  for (const auto &pool : module.resourcePools()) {
    const auto spOpt = parseTPUMemorySpace(pool.memorySpace);
    if (!spOpt ||
        (*spOpt != TPUMemorySpace::Vmem && *spOpt != TPUMemorySpace::Smem)) {
      continue;
    }
    bool hasAsyncDmaLifecycle = false;
    for (const auto &[stKey, stInfo] : resModel.states) {
      if (startsWith(stKey, pool.resourceName + "::") &&
          (stInfo.lifecycle == "must_complete" || stInfo.hasEvent ||
           stInfo.hasAwaitOutgoing)) {
        hasAsyncDmaLifecycle = true;
        break;
      }
    }
    if (hasAsyncDmaLifecycle) {
      const std::size_t cap =
          pool.capacity && *pool.capacity > 0
              ? static_cast<std::size_t>(*pool.capacity)
              : 0u;
      if (cap < profile.minPingPongCapacity) {
        addViolation(
            report, "T4", "tpu.t4.insufficient_ping_pong_capacity", "<module>",
            pool.name,
            "TPU async DMA ping-pong pool `" + pool.name +
                "` requires capacity >= " +
                std::to_string(profile.minPingPongCapacity) + " (got " +
                std::to_string(cap) + ")",
            pool.location);
      }
    }
  }

  // 2. Check TPU semaphore signal/wait balance & deadlock freedom across CFG.
  struct SemCounterRange {
    std::int64_t minCount = 0;
    std::int64_t maxCount = 0;
    bool operator==(const SemCounterRange &) const = default;
  };
  using SemStateMap = std::map<std::string, SemCounterRange>;

  auto checkCallableSemaphores = [&](const graphir::CallableGraph &callable) {
    if (!isTPUCallable(callable)) return;
    const auto idx = indexCallable(callable, resModel);
    const auto cfg = graphir::buildControlFlow(callable);
    if (cfg.blocks.empty()) return;

    std::set<std::string> localSyncSems;
    bool hasSemOps = false;
    for (const auto &[opId, opPtr] : idx.ops) {
      const auto &op = *opPtr;
      if (op.kind == Kind::Call && op.name == "tpu::sem_alloc") {
        const auto &vf = idx.values.at(opId);
        if (vf.type.find("tpu::semaphore") != std::string::npos) {
          localSyncSems.insert(vf.rootAlloc);
        }
      } else if (op.kind == Kind::SemaphoreSignal ||
                 op.kind == Kind::SemaphoreWait) {
        hasSemOps = true;
        ++report.checkedSemaphores;
      }
    }
    if (!hasSemOps) return;

    auto stepBlock = [&](const graphir::ControlFlowBlock &blk, SemStateMap st,
                         bool emitDiag) {
      for (auto opId : blk.operations) {
        const auto &op = *idx.ops.at(opId);
        if (op.kind != Kind::SemaphoreSignal && op.kind != Kind::SemaphoreWait)
          continue;
        if (op.operands.size() < 2) continue;
        const std::string semRoot = idx.values.at(op.operands[0]).rootAlloc;
        const auto deltaOpt = idx.values.at(op.operands[1]).constInt;
        if (deltaOpt && *deltaOpt <= 0) {
          if (emitDiag) {
            addViolation(report, "T4", "tpu.t4.invalid_semaphore_delta",
                         callable.name(), semRoot,
                         "`" + op.name + "` requires a positive integer delta",
                         op.location);
          }
          continue;
        }
        const std::int64_t delta = deltaOpt.value_or(1);
        auto &rng = st[semRoot];
        if (op.kind == Kind::SemaphoreSignal) {
          rng.minCount = std::min<std::int64_t>(rng.minCount + delta, 1024);
          rng.maxCount = std::min<std::int64_t>(rng.maxCount + delta, 1024);
        } else {
          if (rng.minCount < delta) {
            if (emitDiag && localSyncSems.contains(semRoot)) {
              addViolation(
                  report, "T4", "tpu.t4.unsignaled_semaphore_wait",
                  callable.name(), semRoot,
                  "`tpu::sem_wait` waits for count " + std::to_string(delta) +
                      " on `" + semRoot +
                      "` when minimum signaled count on path is " +
                      std::to_string(rng.minCount) + " (deadlock)",
                  op.location);
            }
            rng.minCount = 0;
            rng.maxCount = std::max<std::int64_t>(0, rng.maxCount - delta);
          } else {
            rng.minCount -= delta;
            rng.maxCount -= delta;
          }
        }
      }
      return st;
    };

    std::map<graphir::ControlFlowBlockId, SemStateMap> inMap, outMap;
    SemStateMap init;
    for (const auto &s : localSyncSems) init[s] = {0, 0};
    bool changed = true;
    while (changed) {
      changed = false;
      for (const auto &blk : cfg.blocks) {
        SemStateMap inSt;
        if (blk.id == cfg.entry) {
          inSt = init;
        } else {
          bool firstPred = true;
          for (const auto &pred : cfg.blocks) {
            const bool isSucc =
                (pred.terminator.successor &&
                 *pred.terminator.successor == blk.id) ||
                (pred.terminator.falseSuccessor &&
                 *pred.terminator.falseSuccessor == blk.id);
            if (!isSucc) continue;
            const auto &pOut = outMap[pred.id];
            if (firstPred) {
              inSt = pOut;
              firstPred = false;
            } else {
              for (const auto &[k, v] : pOut) {
                if (!inSt.contains(k)) {
                  inSt[k] = {0, v.maxCount};
                } else {
                  inSt[k].minCount = std::min(inSt[k].minCount, v.minCount);
                  inSt[k].maxCount = std::max(inSt[k].maxCount, v.maxCount);
                }
              }
            }
          }
        }
        SemStateMap outSt = stepBlock(blk, inSt, false);
        if (inSt != inMap[blk.id] || outSt != outMap[blk.id]) {
          inMap[blk.id] = std::move(inSt);
          outMap[blk.id] = std::move(outSt);
          changed = true;
        }
      }
    }

    for (const auto &blk : cfg.blocks) {
      SemStateMap endSt = stepBlock(blk, inMap[blk.id], true);
      if (blk.terminator.kind == graphir::ControlFlowTerminatorKind::Return) {
        for (const auto &semRoot : localSyncSems) {
          const auto &rng = endSt[semRoot];
          if (rng.minCount != 0 || rng.maxCount != 0) {
            addViolation(
                report, "T4", "tpu.t4.unbalanced_semaphore_exit",
                callable.name(), semRoot,
                "local TPU semaphore `" + semRoot +
                    "` exits callable with non-zero residual count [" +
                    std::to_string(rng.minCount) + ", " +
                    std::to_string(rng.maxCount) + "]",
                blk.terminator.location);
          }
        }
      }
    }
  };

  for (const auto &p : module.procedureGraphs()) checkCallableSemaphores(p);
  for (const auto &k : module.kernelGraphs()) checkCallableSemaphores(k);
  for (const auto &s : module.stageGraphs()) checkCallableSemaphores(s);

  // 3. Check TPU bounded-queue software-pipelined stage compositions (`PipelineGraph`).
  for (const auto &pipeline : module.pipelineGraphs()) {
    std::vector<const graphir::CallableGraph *> pipeStages;
    std::map<std::string, const graphir::CompositionDefinition *> pipeEdges;
    std::vector<const graphir::CompositionDefinition *> topologies;
    bool isTpuPipeline = false;

    for (const auto &member : pipeline.members) {
      if (member.graph >= module.resourceGraphs().size() ||
          member.member >=
              module.resourceGraphs()[member.graph].references().size()) {
        continue;
      }
      const auto ref =
          module.resourceGraphs()[member.graph].references()[member.member].target;
      if (ref.kind == graphir::DefinitionKind::Stage) {
        const auto &st = module.stageGraphs().at(ref.index);
        pipeStages.push_back(&st);
        if (isTPUCallable(st)) isTpuPipeline = true;
      } else if (ref.kind == graphir::DefinitionKind::PipelineEdge) {
        const auto &ed = module.compositionDefinitions().at(ref.index);
        const std::string shortName =
            ed.name.find("::") != std::string::npos
                ? ed.name.substr(ed.name.rfind("::") + 2)
                : ed.name;
        pipeEdges[shortName] = &ed;
        pipeEdges[ed.name] = &ed;
        if (auto sIt = ed.attributes.find("storage");
            sIt != ed.attributes.end() && startsWith(sIt->second, "tpu::")) {
          isTpuPipeline = true;
        }
      } else if (ref.kind == graphir::DefinitionKind::Topology) {
        topologies.push_back(&module.compositionDefinitions().at(ref.index));
      }
    }
    if (!isTpuPipeline) continue;
    ++report.checkedPipelines;

    // Map stage ports `Stage.port -> edgeShortName` and collect queue specs.
    struct TPUQueueEdge {
      std::string name;
      std::size_t capacity = 2;
      std::size_t seeded = 0;
      SourceLocation location;
    };
    std::vector<TPUQueueEdge> queues;
    std::map<std::string, std::size_t> queueIdxByName;
    std::map<std::string, std::map<std::string, std::string>> stagePortMaps;

    for (const auto &[key, edPtr] : pipeEdges) {
      if (key.find("::") != std::string::npos) continue;
      const auto &ed = *edPtr;
      const std::size_t cap =
          ed.attributes.contains("capacity")
              ? parseUnsigned(ed.attributes.at("capacity")).value_or(0)
              : 0;
      const std::size_t seeded =
          ed.attributes.contains("seeded_items")
              ? parseUnsigned(ed.attributes.at("seeded_items")).value_or(0)
              : 0;
      if (cap < profile.minPingPongCapacity) {
        addViolation(
            report, "T4", "tpu.t4.insufficient_ping_pong_capacity",
            pipeline.name, key,
            "TPU double-buffered channel `" + key +
                "` requires ping-pong capacity >= " +
                std::to_string(profile.minPingPongCapacity) + " (got " +
                std::to_string(cap) + ")",
            ed.location);
      }
      if (seeded > cap) {
        addViolation(report, "T4", "tpu.t4.invalid_seeded_credits",
                     pipeline.name, key,
                     "TPU channel `" + key +
                         "` seeded_items exceeds declared capacity",
                     ed.location);
        continue;
      }
      queueIdxByName[key] = queues.size();
      queues.push_back(TPUQueueEdge{key, std::max<std::size_t>(cap, 1), seeded,
                                    ed.location});
    }

    for (const auto *topo : topologies) {
      for (const auto &rec : topo->records) {
        if (rec.kind != "connection") continue;
        const auto eIt = rec.attributes.find("edge");
        if (eIt == rec.attributes.end()) continue;
        const std::string edgeName =
            eIt->second.find("::") != std::string::npos
                ? eIt->second.substr(eIt->second.rfind("::") + 2)
                : eIt->second;
        for (const char *epKey : {"source", "target"}) {
          const auto epIt = rec.attributes.find(epKey);
          if (epIt == rec.attributes.end()) continue;
          const auto dot = epIt->second.find('.');
          if (dot == std::string::npos) continue;
          const std::string stShort = epIt->second.substr(0, dot);
          const std::string port = epIt->second.substr(dot + 1);
          stagePortMaps[stShort][port] = edgeName;
          stagePortMaps[pipeline.name + "::" + stShort][port] = edgeName;
        }
      }
    }

    if (queues.empty() || pipeStages.empty()) continue;

    // Extract TPU stage behavioral automata, unfolding constant-bounded
    // counted `for<@cx: tloop> (T k) in begin..end` loops (`0 <= trips <= 32`)
    // that contain channel sends/receives so double-buffered ping-pong stages
    // check exact trip-count & credit conservation without false deadlocks.
    auto extractTPUStageAutomaton =
        [&](const graphir::CallableGraph &stage,
            const std::map<std::string, std::string> &portMap)
        -> BehavioralAutomaton {
      std::map<graphir::CallableValueId, std::int64_t> constInts;
      bool hasChannelFor = false;
      bool allChannelForsConstant = true;
      std::function<void(const std::vector<graphir::CallableOperation> &)>
          scanOps = [&](const std::vector<graphir::CallableOperation> &ops) {
            for (const auto &op : ops) {
              if (op.kind == Kind::Literal &&
                  op.attributes.contains("kind") &&
                  op.attributes.at("kind") == "integer" &&
                  op.attributes.contains("value")) {
                if (auto v = parseSigned(op.attributes.at("value")))
                  constInts[op.id] = *v;
              } else if (op.kind == Kind::Variable && !op.operands.empty() &&
                         constInts.contains(op.operands[0])) {
                constInts[op.id] = constInts.at(op.operands[0]);
              }
              if (op.kind == Kind::For) {
                bool bodyHasChannel = false;
                graphir::walkCallableOperations(
                    op.body, [&](const graphir::CallableOperation &inner) {
                      if (inner.kind == Kind::ChannelSend ||
                          inner.kind == Kind::ChannelReceive) {
                        bodyHasChannel = true;
                      }
                    });
                if (bodyHasChannel) {
                  hasChannelFor = true;
                  scanOps(op.initialization);
                  scanOps(op.condition);
                  std::optional<std::int64_t> lb, ub;
                  if (op.attributes.contains("iteration_kind") &&
                      op.attributes.at("iteration_kind") == "range" &&
                      !op.initialization.empty() &&
                      op.initialization.back().kind == Kind::Variable &&
                      !op.initialization.back().operands.empty()) {
                    const auto initValId =
                        op.initialization.back().operands[0];
                    if (constInts.contains(initValId)) lb = constInts.at(initValId);
                    for (const auto &cop : op.condition) {
                      if (cop.kind == Kind::Binary &&
                          cop.attributes.contains("operator") &&
                          cop.attributes.at("operator") == "<" &&
                          cop.operands.size() == 2 &&
                          constInts.contains(cop.operands[1])) {
                        ub = constInts.at(cop.operands[1]);
                      }
                    }
                  }
                  if (!lb || !ub || *ub < *lb || (*ub - *lb) > 32) {
                    allChannelForsConstant = false;
                  }
                }
              }
              scanOps(op.initialization);
              scanOps(op.condition);
              scanOps(op.body);
              scanOps(op.alternative);
              scanOps(op.step);
            }
          };
      scanOps(stage.body());

      if (!hasChannelFor || !allChannelForsConstant) {
        return extractStageAutomaton(stage, portMap);
      }

      BehavioralAutomaton aut;
      aut.name = stage.name();
      auto addState = [&](std::string label, SourceLocation loc,
                          bool isTerm) -> AutomatonStateId {
        const AutomatonStateId id = aut.states.size();
        aut.states.push_back(AutomatonState{
            id, std::move(label), isTerm, std::nullopt, loc});
        return id;
      };
      aut.initialState = addState("entry", stage.location(), false);
      AutomatonStateId cursor = aut.initialState;
      std::size_t stepSeq = 0;

      std::function<void(const std::vector<graphir::CallableOperation> &)>
          emitSeq = [&](const std::vector<graphir::CallableOperation> &ops) {
            for (const auto &op : ops) {
              if (op.kind == Kind::Block || op.kind == Kind::ContextRegion ||
                  op.kind == Kind::LifetimeScope) {
                emitSeq(op.body);
                continue;
              }
              if (op.kind == Kind::For) {
                std::int64_t lb = 0, ub = 0;
                if (!op.initialization.empty() &&
                    !op.initialization.back().operands.empty() &&
                    constInts.contains(op.initialization.back().operands[0])) {
                  lb = constInts.at(op.initialization.back().operands[0]);
                }
                for (const auto &cop : op.condition) {
                  if (cop.kind == Kind::Binary &&
                      cop.attributes.contains("operator") &&
                      cop.attributes.at("operator") == "<" &&
                      cop.operands.size() == 2 &&
                      constInts.contains(cop.operands[1])) {
                    ub = constInts.at(cop.operands[1]);
                  }
                }
                for (std::int64_t k = lb; k < ub; ++k) emitSeq(op.body);
                continue;
              }
              if (op.kind == Kind::ChannelSend ||
                  op.kind == Kind::ChannelReceive) {
                const AutomatonStateId nxt = addState(
                    "s" + std::to_string(++stepSeq), op.location, false);
                ProcessTransition tr;
                tr.source = cursor;
                tr.target = nxt;
                tr.kind = op.kind == Kind::ChannelSend
                              ? BehavioralActionKind::Send
                              : BehavioralActionKind::Receive;
                const std::string rawEp = op.attributes.contains("endpoint")
                                              ? op.attributes.at("endpoint")
                                              : "";
                auto pIt = portMap.find(rawEp);
                tr.endpoint = pIt != portMap.end() ? pIt->second : rawEp;
                tr.message = op.attributes.contains("message")
                                 ? op.attributes.at("message")
                                 : "";
                tr.delivery = graphir::ChannelDeliveryMode::BlockingQueue;
                tr.location = op.location;
                aut.transitions.push_back(std::move(tr));
                cursor = nxt;
              }
            }
          };
      emitSeq(stage.body());
      const AutomatonStateId termId =
          addState("terminal", stage.location(), true);
      ProcessTransition fin;
      fin.source = cursor;
      fin.target = termId;
      fin.kind = BehavioralActionKind::Internal;
      fin.location = stage.location();
      aut.transitions.push_back(std::move(fin));
      return aut;
    };

    std::vector<BehavioralAutomaton> automata;
    automata.reserve(pipeStages.size());
    for (const auto *st : pipeStages) {
      automata.push_back(extractTPUStageAutomaton(*st, stagePortMaps[st->name()]));
    }

    // Finite-state product exploration with credit conservation:
    //   freeCredits + reservedSlots + items.size() == capacity.
    CompositeSystemState init;
    for (const auto &aut : automata) init.stageStates.push_back(aut.initialState);
    for (const auto &q : queues) {
      BoundedQueueRuntimeState qs;
      qs.capacity = q.capacity;
      qs.freeCredits = q.capacity - q.seeded;
      qs.reservedSlots = 0;
      qs.items.assign(q.seeded, "seeded_tile");
      init.queueStates.push_back(std::move(qs));
      init.protocolStates.emplace_back("active");
    }

    CompatibilityCertificate cert;
    cert.pipelineName = pipeline.name;
    for (const auto &q : queues) {
      cert.queueCapacities.push_back(q.capacity);
      cert.queueSeededItems.push_back(q.seeded);
    }

    std::map<CompositeSystemState, std::size_t> visited;
    visited[init] = 0;
    cert.states.push_back(init);
    cert.isAcceptingTerminalState.push_back(false);

    bool hitStateBound = false;
    for (std::size_t sIdx = 0; sIdx < cert.states.size(); ++sIdx) {
      const CompositeSystemState cur = cert.states[sIdx];
      bool allStagesTerminal = true;
      for (std::size_t i = 0; i < automata.size(); ++i) {
        if (!automata[i].states.at(cur.stageStates[i]).isAcceptingTerminal) {
          allStagesTerminal = false;
          break;
        }
      }

      // Check credit conservation in every reachable state.
      for (std::size_t qi = 0; qi < queues.size(); ++qi) {
        const auto &qs = cur.queueStates[qi];
        if (!holdsQueueSlotConservation(qs.capacity, qs.freeCredits,
                                        qs.reservedSlots, qs.items.size())) {
          addViolation(report, "T4", "tpu.t4.credit_conservation_violation",
                       pipeline.name, queues[qi].name,
                       "ping-pong credit conservation violated on `" +
                           queues[qi].name + "`",
                       queues[qi].location);
        }
      }

      std::size_t outgoingCount = 0;
      for (std::size_t i = 0; i < automata.size(); ++i) {
        const auto stId = cur.stageStates[i];
        for (const auto &tr : automata[i].transitions) {
          if (tr.source != stId) continue;
          CompositeSystemState next = cur;
          next.stageStates[i] = tr.target;
          if (tr.kind == BehavioralActionKind::Send) {
            const auto qIt = queueIdxByName.find(tr.endpoint);
            if (qIt == queueIdxByName.end()) continue;
            auto &qs = next.queueStates[qIt->second];
            if (qs.freeCredits == 0) continue; // full -> blocked
            --qs.freeCredits;
            qs.items.push_back(tr.message);
          } else if (tr.kind == BehavioralActionKind::Receive) {
            const auto qIt = queueIdxByName.find(tr.endpoint);
            if (qIt == queueIdxByName.end()) continue;
            auto &qs = next.queueStates[qIt->second];
            if (qs.items.empty()) continue; // empty -> blocked
            qs.items.erase(qs.items.begin());
            ++qs.freeCredits;
          }

          std::size_t dstIdx = 0;
          if (auto vIt = visited.find(next); vIt != visited.end()) {
            dstIdx = vIt->second;
          } else {
            if (cert.states.size() >= maxExploredStates) {
              hitStateBound = true;
              break;
            }
            dstIdx = cert.states.size();
            visited[next] = dstIdx;
            cert.states.push_back(next);
            cert.isAcceptingTerminalState.push_back(false);
          }
          ++outgoingCount;
          cert.edges.push_back(CompositeStepEdge{
              sIdx, dstIdx, i, tr.kind, tr.endpoint, tr.message, tr.fairTag,
              tr.fairBranchOutcome, tr.assumptionJustified, tr.progressMarkers});
        }
        if (hitStateBound) break;
      }
      if (hitStateBound) break;

      if (allStagesTerminal && outgoingCount == 0) {
        cert.isAcceptingTerminalState[sIdx] = true;
        for (std::size_t qi = 0; qi < queues.size(); ++qi) {
          if (cur.queueStates[qi].items.size() != queues[qi].seeded) {
            addViolation(
                report, "T4", "tpu.t4.unclean_ping_pong_drain", pipeline.name,
                queues[qi].name,
                "TPU ping-pong channel `" + queues[qi].name +
                    "` terminates with unconsumed in-flight tiles",
                queues[qi].location);
          }
        }
      } else if (!allStagesTerminal && outgoingCount == 0) {
        addViolation(
            report, "T4", "tpu.t4.ping_pong_deadlock", pipeline.name,
            pipeline.name,
            "reachable deadlock in TPU ping-pong pipeline `" + pipeline.name +
                "` (producer/consumer blocked on bounded buffer)",
            pipeline.location);
      }
    }

    if (hitStateBound) {
      report.behavioralStatus = VerificationStatus::Unknown;
    } else if (report.violations.empty()) {
      std::string certErr;
      if (!validateCompatibilityCertificate(cert, true, &certErr)) {
        addViolation(report, "T4", "tpu.t4.invalid_compatibility_certificate",
                     pipeline.name, pipeline.name,
                     "TPU ping-pong compatibility certificate failed check: " +
                         certErr,
                     pipeline.location);
      } else {
        report.behavioralStatus = VerificationStatus::UnboundedProved;
        report.certificates.push_back(std::move(cert));
      }
    }
  }
}

TPUVerificationReport verifyTPUModule(const graphir::Module &module,
                                      const TPUTargetProfile &profile,
                                      std::size_t maxExploredStates) {
  TPUVerificationReport report;
  report.profileId = std::string(profile.profileId);

  verifyTPUMemoryAndContext(module, profile, report);
  verifyTPUDMALoansAndOwnership(module, profile, report);
  verifyTPUCapacityAndTiling(module, profile, report);
  verifyTPUPingPongAndSemaphores(module, profile, report, maxExploredStates);
  return report;
}

// ============================================================================
// GraphIR TPU Auto-Await Elaborator (Normal Exit, Early Return & Class 2 Abort)
// ============================================================================
std::size_t elaborateGraphIRTPUAutoAwaits(graphir::Module &module) {
  std::size_t inserted = 0;

  auto makeAutoWaitOp = [&](graphir::CallableGraph &cg,
                            const std::string &lifetime,
                            const graphir::ContextMetadataRef &ctx,
                            SourceLocation loc) {
    auto op = cg.makeOperation(Kind::LoanRelease, "tpu::wait_dma", loc);
    op.context = ctx;
    op.attributes = {{"type", "void"},
                     {"callee_kind", "loan_release"},
                     {"await", "true"},
                     {"auto_await", "true"},
                     {"effects", "await_completion<tpu::LocalDma>"},
                     {"loan_lifetime", lifetime},
                     {"semaphore_domain", "tpu::LocalDma"}};
    return op;
  };

  struct ActiveAutoScope {
    std::string lifetime;
    graphir::ContextMetadataRef context;
    bool hasAcquireInScope = false;
  };

  auto elaborateCallable = [&](graphir::CallableGraph &cg) {
    if (!isTPUCallable(cg)) return;

    std::function<bool(std::vector<graphir::CallableOperation> &,
                       std::vector<ActiveAutoScope> &,
                       graphir::ContextMetadataRef)>
        rewriteList =
            [&](std::vector<graphir::CallableOperation> &ops,
                std::vector<ActiveAutoScope> &scopes,
                graphir::ContextMetadataRef ambient) -> bool {
      std::vector<graphir::CallableOperation> out;
      bool blockTerminated = false;

      for (auto &op : ops) {
        const auto eff =
            op.kind == Kind::ContextRegion
                ? op.context
                : (op.context ? op.context : ambient);

        if (op.kind == Kind::LoanAcquire || op.kind == Kind::AsyncIssue) {
          const auto lIt = op.attributes.find("loan_lifetime");
          if (lIt != op.attributes.end()) {
            for (auto &sc : scopes) {
              if (sc.lifetime == lIt->second) sc.hasAcquireInScope = true;
            }
          }
          out.push_back(std::move(op));
          continue;
        }

        if (op.kind == Kind::LoanRelease || op.kind == Kind::AsyncWait) {
          const auto lIt = op.attributes.find("loan_lifetime");
          if (lIt != op.attributes.end() && op.operands.empty()) {
            for (auto &sc : scopes) {
              if (sc.lifetime == lIt->second) sc.hasAcquireInScope = false;
            }
          }
          out.push_back(std::move(op));
          continue;
        }

        if (op.kind == Kind::Return || op.kind == Kind::Break ||
            op.kind == Kind::Continue) {
          for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            if (it->hasAcquireInScope) {
              out.push_back(
                  makeAutoWaitOp(cg, it->lifetime, it->context, op.location));
              ++inserted;
            }
          }
          out.push_back(std::move(op));
          blockTerminated = true;
          continue;
        }

        if (op.kind == Kind::LifetimeScope) {
          const bool isAuto =
              op.attributes.contains("auto_await") &&
              op.attributes.at("auto_await") == "true";
          const std::string life =
              op.attributes.contains("lifetime")
                  ? op.attributes.at("lifetime")
                  : op.name;
          if (isAuto) {
            scopes.push_back(ActiveAutoScope{life, eff, false});
            const bool bodyTerm = rewriteList(op.body, scopes, eff);
            const ActiveAutoScope finished = scopes.back();
            scopes.pop_back();
            if (!bodyTerm && finished.hasAcquireInScope) {
              op.body.push_back(makeAutoWaitOp(cg, finished.lifetime,
                                               finished.context, op.location));
              ++inserted;
            }
          } else {
            (void)rewriteList(op.body, scopes, eff);
          }
          out.push_back(std::move(op));
          continue;
        }

        if (op.kind == Kind::If || op.kind == Kind::FairChoice) {
          (void)rewriteList(op.condition, scopes, eff);
          auto thenScopes = scopes;
          auto elseScopes = scopes;
          (void)rewriteList(op.body, thenScopes, eff);
          (void)rewriteList(op.alternative, elseScopes, eff);
          for (std::size_t k = 0; k < scopes.size(); ++k) {
            scopes[k].hasAcquireInScope =
                thenScopes[k].hasAcquireInScope ||
                (!op.alternative.empty() ? elseScopes[k].hasAcquireInScope
                                         : scopes[k].hasAcquireInScope);
          }
          out.push_back(std::move(op));
          continue;
        }

        const auto childCtx =
            op.kind == Kind::ContextRegion ? op.context : ambient;
        (void)rewriteList(op.initialization, scopes, childCtx);
        (void)rewriteList(op.condition, scopes, childCtx);
        (void)rewriteList(op.offerBranches, scopes, childCtx);
        (void)rewriteList(op.body, scopes, childCtx);
        (void)rewriteList(op.alternative, scopes, childCtx);
        (void)rewriteList(op.step, scopes, childCtx);
        out.push_back(std::move(op));
      }

      ops = std::move(out);
      return blockTerminated;
    };

    std::vector<ActiveAutoScope> active;
    auto body = cg.body();
    (void)rewriteList(body, active, cg.context());
    cg.setBody(std::move(body));
  };

  for (auto &p : module.procedureGraphs()) elaborateCallable(p);
  for (auto &k : module.kernelGraphs()) elaborateCallable(k);
  for (auto &s : module.stageGraphs()) elaborateCallable(s);
  return inserted;
}

} // namespace metreon::verification
