#include "metreon/Verification/CertifiedWitness.h"

#include "metreon/Verification/GPUOwnershipAndLoans.h"
#include "metreon/Verification/Toolchain.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace metreon::verification {
namespace {

std::string scopeAtom(std::string_view typeName) {
  if (typeName == "Host::Loop") return "HostLoop";
  if (typeName == "Gpu::Loop") return "GpuLoop";
  if (typeName.starts_with("Host::")) return "Host";
  if (typeName == "Gpu::Grid") return "GpuGrid";
  if (typeName == "Gpu::Block" ||
      typeName.starts_with("Gpu::PersistentWorker"))
    return "GpuBlock";
  if (typeName == "Gpu::Warp") return "GpuWarp";
  if (typeName == "Gpu::Thread") return "GpuThread";
  return "GpuThread";
}

std::string addrSpaceAtom(std::string_view typeOrSpace) {
  if (typeOrSpace.find("host::") != std::string_view::npos) return "Host0";
  if (typeOrSpace.find("shared") != std::string_view::npos) return "Shared3";
  if (typeOrSpace.find("constant") != std::string_view::npos) return "Const4";
  if (typeOrSpace.find("private") != std::string_view::npos) return "Private5";
  return "Global1";
}

std::string paramKindAtom(std::string_view typeStr, bool isOutput) {
  if (typeStr == "gpu::span<f32>" || (isOutput && typeStr == "f32"))
    return "span_f32";
  if (typeStr == "index") return "index";
  if (typeStr == "i32") return "i32";
  if (typeStr == "i64" || typeStr == "u64") return "i64";
  return "f32";
}

std::size_t expandedSlots(std::string_view kind) {
  return kind == "span_f32" ? 5u : 1u;
}

std::string capSexp(const std::string &grantName,
                    const std::map<std::string, std::size_t> &ctxIdByName) {
  if (grantName == "host_memory") return "host_memory";
  if (grantName == "host_io") return "host_io";
  if (grantName == "gpu_alloc") return "gpu_alloc";
  if (grantName == "gpu_free") return "gpu_free";
  if (grantName == "gpu_copy") return "gpu_copy";
  if (grantName == "gpu_await") return "gpu_await";
  if (grantName == "gpu_load") return "gpu_load";
  if (grantName == "gpu_store") return "gpu_store";
  if (grantName == "gpu_barrier") return "gpu_barrier";
  if (grantName == "gpu_warp_barrier") return "gpu_warp_barrier";
  if (grantName == "gpu_grid_sync") return "gpu_grid_sync";
  if (grantName == "gpu_async_copy") return "gpu_async_copy";
  if (grantName.starts_with("gpu_launch<") && grantName.back() == '>') {
    const std::string target = grantName.substr(11, grantName.size() - 12);
    const std::size_t k =
        ctxIdByName.contains(target) ? ctxIdByName.at(target) : 999999u;
    return "(gpu_launch " + std::to_string(k) + ")";
  }
  return "";
}

std::string seqWrap(const std::vector<std::string> &items) {
  if (items.empty()) return "nop";
  std::string acc = items.back();
  for (std::size_t i = items.size() - 1; i > 0; --i) {
    acc = "(seq " + items[i - 1] + " " + acc + ")";
  }
  return acc;
}

std::string emitCtxOps(
    const std::vector<graphir::CallableOperation> &ops,
    std::size_t ambientKey,
    const std::map<std::string, std::size_t> &ctxIdByName,
    const std::map<std::string, std::size_t> &targetCtxByLaunchName,
    const std::map<graphir::CallableValueId, std::string> &valType,
    std::map<std::string, std::size_t> &slotIds,
    std::map<std::string, std::size_t> &genIds) {
  std::vector<std::string> emitted;
  auto resolveCtxKey = [&](const graphir::ContextMetadataRef &ref) -> std::size_t {
    if (!ref) return ambientKey;
    const auto it = ctxIdByName.find(ref->identifier());
    return it != ctxIdByName.end() ? it->second : ambientKey;
  };
  auto internSlot = [&](const std::string &s) -> std::size_t {
    auto [it, inserted] = slotIds.emplace(s, slotIds.size());
    return it->second;
  };
  auto internGen = [&](const std::string &g) -> std::size_t {
    auto [it, inserted] = genIds.emplace(g, genIds.size());
    return it->second;
  };

  for (const auto &op : ops) {
    const std::size_t k = resolveCtxKey(op.context);
    switch (op.kind) {
    case graphir::CallableOperationKind::ContextRegion: {
      const std::string inner = emitCtxOps(
          op.body, k, ctxIdByName, targetCtxByLaunchName, valType, slotIds,
          genIds);
      emitted.push_back("(region " + std::to_string(k) + " " + inner + ")");
      break;
    }
    case graphir::CallableOperationKind::Block: {
      const std::string inner = emitCtxOps(
          op.body, ambientKey, ctxIdByName, targetCtxByLaunchName, valType,
          slotIds, genIds);
      if (inner != "nop") emitted.push_back(inner);
      break;
    }
    case graphir::CallableOperationKind::If: {
      const std::string t = emitCtxOps(
          op.body, ambientKey, ctxIdByName, targetCtxByLaunchName, valType,
          slotIds, genIds);
      const std::string e = emitCtxOps(
          op.alternative, ambientKey, ctxIdByName, targetCtxByLaunchName,
          valType, slotIds, genIds);
      emitted.push_back("(if " + t + " " + e + ")");
      break;
    }
    case graphir::CallableOperationKind::For:
    case graphir::CallableOperationKind::While:
    case graphir::CallableOperationKind::Until:
    case graphir::CallableOperationKind::Loop: {
      const std::size_t lk = op.loopContext &&
                                     ctxIdByName.contains(op.loopContext->identifier())
                                 ? ctxIdByName.at(op.loopContext->identifier())
                                 : 999999u;
      const std::string b = emitCtxOps(
          op.body, ambientKey, ctxIdByName, targetCtxByLaunchName, valType,
          slotIds, genIds);
      emitted.push_back("(loop " + std::to_string(lk) + " " + b + ")");
      break;
    }
    case graphir::CallableOperationKind::Call: {
      const std::string kind = op.attributes.contains("callee_kind")
                                   ? op.attributes.at("callee_kind")
                                   : "";
      if (kind == "gpu_builtin" || kind == "host_builtin") {
        if (op.name == "gpu::load" || op.name == "host::load") {
          const std::size_t a = op.operands.empty() ? 0u : op.operands[0];
          const std::string sp =
              op.name == "host::load"
                  ? "Host0"
                  : (valType.contains(a) ? addrSpaceAtom(valType.at(a))
                                         : "Global1");
          emitted.push_back("(load " + std::to_string(k) + " " + sp + " " +
                            std::to_string(a) + ")");
        } else if (op.name == "gpu::store" || op.name == "host::store") {
          const std::size_t a = op.operands.empty() ? 0u : op.operands[0];
          const std::string sp =
              op.name == "host::store"
                  ? "Host0"
                  : (valType.contains(a) ? addrSpaceAtom(valType.at(a))
                                         : "Global1");
          emitted.push_back("(store " + std::to_string(k) + " " + sp + " " +
                            std::to_string(a) + ")");
        } else if (op.name == "gpu::barrier") {
          emitted.push_back("(barrier " + std::to_string(k) + ")");
        } else if (op.name == "gpu::warp_barrier") {
          emitted.push_back("(warp_barrier " + std::to_string(k) + ")");
        } else if (op.name.starts_with("gpu::launch::")) {
          const std::string tgt = op.name.substr(13);
          const std::size_t tk = targetCtxByLaunchName.contains(tgt)
                                     ? targetCtxByLaunchName.at(tgt)
                                     : 999999u;
          emitted.push_back("(launch " + std::to_string(k) + " " +
                            std::to_string(tk) + ")");
        } else if (op.name == "gpu::free" || op.name == "host::free") {
          const std::size_t a = op.operands.empty() ? 0u : op.operands[0];
          const std::string sp = op.name == "host::free" ? "Host0" : "Global1";
          emitted.push_back("(free " + std::to_string(k) + " " + sp + " " +
                            std::to_string(a) + ")");
        }
      }
      break;
    }
    case graphir::CallableOperationKind::AsyncIssue: {
      const std::string sl =
          op.attributes.contains("slot") ? op.attributes.at("slot") : "s0";
      const std::string gn = op.attributes.contains("generation")
                                 ? op.attributes.at("generation")
                                 : "g0";
      const std::string sSp = op.attributes.contains("source_space")
                                  ? addrSpaceAtom(op.attributes.at("source_space"))
                                  : "Global1";
      const std::string dSp =
          op.attributes.contains("destination_space")
              ? addrSpaceAtom(op.attributes.at("destination_space"))
              : "Shared3";
      const std::size_t sA = op.operands.size() >= 1 ? op.operands[0] : 0u;
      const std::size_t dA = op.operands.size() >= 2 ? op.operands[1] : 1u;
      emitted.push_back("(async_issue " + std::to_string(k) + " " + sSp + " " +
                        dSp + " " + std::to_string(sA) + " " +
                        std::to_string(dA) + " " +
                        std::to_string(internSlot(sl)) + " " +
                        std::to_string(internGen(gn)) + ")");
      break;
    }
    case graphir::CallableOperationKind::AsyncWait: {
      const std::string sl =
          op.attributes.contains("slot") ? op.attributes.at("slot") : "s0";
      const std::string gn = op.attributes.contains("generation")
                                 ? op.attributes.at("generation")
                                 : "g0";
      emitted.push_back("(async_wait " + std::to_string(k) + " " +
                        std::to_string(internSlot(sl)) + " " +
                        std::to_string(internGen(gn)) + ")");
      break;
    }
    default:
      break;
    }
  }
  return seqWrap(emitted);
}

std::string emitSIMTFromOps(
    const std::vector<graphir::CallableOperation> &ops,
    const std::set<graphir::CallableValueId> &laneDivergentIds,
    std::size_t &nextId) {
  std::vector<std::string> items;
  for (const auto &op : ops) {
    if (op.kind == graphir::CallableOperationKind::ContextRegion ||
        op.kind == graphir::CallableOperationKind::Block) {
      const std::string sub = emitSIMTFromOps(op.body, laneDivergentIds, nextId);
      if (sub != "nop") items.push_back(sub);
    } else if (op.kind == graphir::CallableOperationKind::Call) {
      if (op.name == "gpu::barrier") {
        items.push_back("(wg_barrier " + std::to_string(nextId++) + ")");
      } else if (op.name == "gpu::warp_barrier") {
        items.push_back("(sg_collective " + std::to_string(nextId++) + ")");
      }
    } else if (op.kind == graphir::CallableOperationKind::ChannelSend ||
               op.kind == graphir::CallableOperationKind::ChannelReceive) {
      // Lowered ring-buffer uses warp-convergent subgroup shuffle synchronization.
      items.push_back("(sg_collective " + std::to_string(nextId++) + ")");
    } else if (op.kind == graphir::CallableOperationKind::If) {
      bool laneDiv = false;
      for (auto id : op.operands)
        if (laneDivergentIds.contains(id)) laneDiv = true;
      const std::string u = laneDiv ? "lane" : "wg";
      const std::string t = emitSIMTFromOps(op.body, laneDivergentIds, nextId);
      const std::string e =
          emitSIMTFromOps(op.alternative, laneDivergentIds, nextId);
      if (t != "nop" || e != "nop") {
        items.push_back("(if " + std::to_string(nextId++) + " " + u + " " + t +
                        " " + e + ")");
      }
    } else if (op.kind == graphir::CallableOperationKind::For ||
               op.kind == graphir::CallableOperationKind::While ||
               op.kind == graphir::CallableOperationKind::Until ||
               op.kind == graphir::CallableOperationKind::Loop) {
      bool laneDiv = false;
      for (auto id : op.operands)
        if (laneDivergentIds.contains(id)) laneDiv = true;
      for (const auto &cop : op.condition)
        if (laneDivergentIds.contains(cop.id)) laneDiv = true;
      const std::string u = laneDiv ? "lane" : "wg";
      const std::string b = emitSIMTFromOps(op.body, laneDivergentIds, nextId);
      if (b != "nop") {
        items.push_back("(loop " + std::to_string(nextId++) + " " + u + " " +
                        b + ")");
      }
    }
  }
  return seqWrap(items);
}

struct GuardCtx {
  std::optional<std::int64_t> eqBid;
  std::optional<std::int64_t> eqTid;
  std::optional<std::int64_t> eqWarp;
};

struct AffineSummary {
  std::int64_t c0 = 0;
  std::int64_t cBid = 0;
  std::int64_t cTid = 0;
  std::int64_t cGid = 0;
  std::int64_t cIv = 0;
};

void collectAffineAndAccesses(
    const std::vector<graphir::CallableOperation> &ops,
    std::map<graphir::CallableValueId, AffineSummary> &exprs,
    std::map<graphir::CallableValueId, GuardCtx> &condGuards,
    const std::map<graphir::CallableValueId, std::size_t> &bufIds,
    const std::map<graphir::CallableValueId, std::string> &valTypes,
    const GuardCtx &activeGuard,
    std::size_t &wgEpoch,
    std::size_t &sgEpoch,
    std::vector<std::string> &accessSexps) {
  auto optStr = [](std::optional<std::int64_t> v) -> std::string {
    return v ? ("(some " + std::to_string(*v) + ")") : "none";
  };

  for (const auto &op : ops) {
    if (op.kind == graphir::CallableOperationKind::ContextRegion ||
        op.kind == graphir::CallableOperationKind::Block) {
      collectAffineAndAccesses(op.body, exprs, condGuards, bufIds, valTypes,
                               activeGuard, wgEpoch, sgEpoch, accessSexps);
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::Literal) {
      if (op.attributes.contains("kind") &&
          op.attributes.at("kind") == "integer" &&
          op.attributes.contains("value")) {
        std::int64_t v = 0;
        const auto &s = op.attributes.at("value");
        (void)std::from_chars(s.data(), s.data() + s.size(), v);
        exprs[op.id] = AffineSummary{v, 0, 0, 0, 0};
      }
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::Variable ||
        op.kind == graphir::CallableOperationKind::Load) {
      if (!op.operands.empty() && exprs.contains(op.operands[0])) {
        exprs[op.id] = exprs[op.operands[0]];
      }
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::Binary) {
      const std::string oper =
          op.attributes.contains("operator") ? op.attributes.at("operator") : "";
      if (op.operands.size() == 2 && exprs.contains(op.operands[0]) &&
          exprs.contains(op.operands[1])) {
        const auto &l = exprs[op.operands[0]];
        const auto &r = exprs[op.operands[1]];
        if (oper == "+") {
          exprs[op.id] = AffineSummary{l.c0 + r.c0, l.cBid + r.cBid,
                                       l.cTid + r.cTid, l.cGid + r.cGid,
                                       l.cIv + r.cIv};
        } else if (oper == "-") {
          exprs[op.id] = AffineSummary{l.c0 - r.c0, l.cBid - r.cBid,
                                       l.cTid - r.cTid, l.cGid - r.cGid,
                                       l.cIv - r.cIv};
        } else if (oper == "*") {
          const bool lConst =
              l.cBid == 0 && l.cTid == 0 && l.cGid == 0 && l.cIv == 0;
          const bool rConst =
              r.cBid == 0 && r.cTid == 0 && r.cGid == 0 && r.cIv == 0;
          if (lConst) {
            exprs[op.id] = AffineSummary{l.c0 * r.c0, l.c0 * r.cBid,
                                         l.c0 * r.cTid, l.c0 * r.cGid,
                                         l.c0 * r.cIv};
          } else if (rConst) {
            exprs[op.id] = AffineSummary{l.c0 * r.c0, r.c0 * l.cBid,
                                         r.c0 * l.cTid, r.c0 * l.cGid,
                                         r.c0 * l.cIv};
          }
        } else if (oper == "==") {
          GuardCtx g;
          if (l.cBid == 1 && l.cTid == 0 && l.cGid == 0 && r.cBid == 0 &&
              r.cTid == 0 && r.cGid == 0) {
            g.eqBid = r.c0 - l.c0;
          } else if (l.cTid == 1 && l.cBid == 0 && l.cGid == 0 && r.cBid == 0 &&
                     r.cTid == 0 && r.cGid == 0) {
            g.eqTid = r.c0 - l.c0;
          }
          condGuards[op.id] = g;
        }
      }
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::If) {
      collectAffineAndAccesses(op.condition, exprs, condGuards, bufIds, valTypes,
                               activeGuard, wgEpoch, sgEpoch, accessSexps);
      GuardCtx thenG = activeGuard;
      if (!op.operands.empty() && condGuards.contains(op.operands[0])) {
        const auto &cg = condGuards[op.operands[0]];
        if (cg.eqBid) thenG.eqBid = cg.eqBid;
        if (cg.eqTid) thenG.eqTid = cg.eqTid;
        if (cg.eqWarp) thenG.eqWarp = cg.eqWarp;
      }
      collectAffineAndAccesses(op.body, exprs, condGuards, bufIds, valTypes,
                               thenG, wgEpoch, sgEpoch, accessSexps);
      collectAffineAndAccesses(op.alternative, exprs, condGuards, bufIds,
                               valTypes, activeGuard, wgEpoch, sgEpoch,
                               accessSexps);
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::For ||
        op.kind == graphir::CallableOperationKind::While ||
        op.kind == graphir::CallableOperationKind::Until ||
        op.kind == graphir::CallableOperationKind::Loop) {
      collectAffineAndAccesses(op.body, exprs, condGuards, bufIds, valTypes,
                               activeGuard, wgEpoch, sgEpoch, accessSexps);
      continue;
    }
    if (op.kind == graphir::CallableOperationKind::Call) {
      if (op.name == "gpu::global_id") {
        exprs[op.id] = AffineSummary{0, 0, 1, 1, 0};
      } else if (op.name == "gpu::thread_id") {
        exprs[op.id] = AffineSummary{0, 0, 1, 0, 0};
      } else if (op.name == "gpu::block_id") {
        exprs[op.id] = AffineSummary{0, 1, 0, 0, 0};
      } else if (op.name == "gpu::barrier") {
        ++wgEpoch;
        ++sgEpoch;
      } else if (op.name == "gpu::warp_barrier") {
        ++sgEpoch;
      } else if ((op.name == "gpu::load" || op.name == "gpu::store") &&
                 op.operands.size() >= 2) {
        const std::size_t bufId =
            bufIds.contains(op.operands[0]) ? bufIds.at(op.operands[0])
                                            : op.operands[0];
        const std::string sp =
            (valTypes.contains(op.operands[0]) &&
             valTypes.at(op.operands[0]).find("shared") != std::string::npos)
                ? "Shared3"
                : "Global1";
        const std::string mode = (op.name == "gpu::store") ? "write" : "read";
        const AffineSummary idx = exprs.contains(op.operands[1])
                                      ? exprs[op.operands[1]]
                                      : AffineSummary{};
        std::ostringstream os;
        os << "(access " << bufId << " " << sp << " " << mode << " " << wgEpoch
           << " " << sgEpoch << " (guard " << optStr(activeGuard.eqBid) << " "
           << optStr(activeGuard.eqTid) << " " << optStr(activeGuard.eqWarp)
           << ") (aff " << idx.c0 << " " << idx.cBid << " " << idx.cTid << " "
           << idx.cGid << " " << idx.cIv << "))";
        accessSexps.push_back(os.str());
      }
    }
  }
}

} // namespace

std::string exportCertifiedGPUWitness(
    const graphir::Module &module, const CertifiedWitnessOptions &options) {
  // 1. Index contexts and grants.
  std::map<std::string, std::size_t> ctxIdByName;
  std::map<std::size_t, std::vector<std::string>> grantsByCtx;
  for (std::size_t i = 0; i < module.contexts().size(); ++i) {
    ctxIdByName[module.contexts()[i]->identifier()] = i;
  }
  for (const auto &node : module.nodes()) {
    if (node.kind == graphir::NodeKind::Grant && node.context) {
      const std::size_t ord = module.contextOrdinal(node.context);
      grantsByCtx[ord].push_back(node.name);
    }
  }

  // Map launch targets (`kernel` and `pipeline` names) to their nominal GPU context key.
  std::map<std::string, std::size_t> targetCtxByLaunchName;
  for (const auto &k : module.kernelGraphs()) {
    if (k.context() && ctxIdByName.contains(k.context()->identifier())) {
      targetCtxByLaunchName[k.name()] = ctxIdByName[k.context()->identifier()];
    }
  }
  for (const auto &p : module.pipelineGraphs()) {
    for (const auto &m : p.members) {
      const auto ref =
          module.resourceGraphs()[m.graph].references()[m.member].target;
      if (ref.kind == graphir::DefinitionKind::Stage) {
        const auto &st = module.stageGraphs()[ref.index];
        if (st.context() && ctxIdByName.contains(st.context()->identifier())) {
          targetCtxByLaunchName[p.name] =
              ctxIdByName[st.context()->identifier()];
          break;
        }
      }
    }
  }

  std::ostringstream out;
  out << "(metreon_gpu_witness_v1\n";

  // Section 1: Context & Typestate Module
  out << "  (context_module\n    (";
  for (std::size_t i = 0; i < module.contexts().size(); ++i) {
    const auto &cx = module.contexts()[i];
    out << "(ctx " << i << " " << scopeAtom(cx->name()) << " (";
    bool firstG = true;
    for (const auto &g : grantsByCtx[i]) {
      const std::string cs = capSexp(g, ctxIdByName);
      if (cs.empty()) continue;
      if (!firstG) out << " ";
      firstG = false;
      out << cs;
    }
    out << ") " << cx->genericArity() << ") ";
  }
  out << ")\n    (";

  auto emitCallableWitness = [&](const graphir::CallableGraph &cg) {
    if (!cg.context() || !ctxIdByName.contains(cg.context()->identifier()))
      return;
    const std::size_t amb = ctxIdByName[cg.context()->identifier()];
    std::map<graphir::CallableValueId, std::string> valType;
    for (const auto &p : cg.parameters())
      if (p.id) valType[*p.id] = p.type;
    std::map<std::string, std::size_t> slotIds, genIds;
    const std::string body = emitCtxOps(
        cg.body(), amb, ctxIdByName, targetCtxByLaunchName, valType, slotIds,
        genIds);
    out << "(callable " << amb << " () " << body << ") ";
  };
  for (const auto &k : module.kernelGraphs()) emitCallableWitness(k);
  for (const auto &p : module.procedureGraphs()) emitCallableWitness(p);
  for (const auto &s : module.stageGraphs()) emitCallableWitness(s);
  out << "))\n";

  // Section 2 & 3: SIMT Uniformity + Affine Memory Accesses
  std::size_t simtId = 0;
  std::vector<std::string> simtParts;
  std::vector<std::string> accessSexps;
  std::size_t nextGlobalBuf = 0;
  std::size_t nextGlobalEpoch = 0;

  auto analyzeGPUCallable = [&](const graphir::CallableGraph &cg,
                                std::optional<std::int64_t> warpFixed,
                                const std::map<std::string, std::size_t> &paramBufMap,
                                std::size_t baseEpoch) {
    std::set<graphir::CallableValueId> laneDiv;
    std::map<graphir::CallableValueId, std::size_t> bufIds;
    std::map<graphir::CallableValueId, std::string> valTypes;
    for (const auto &p : cg.parameters()) {
      if (!p.id) continue;
      valTypes[*p.id] = p.type;
      if (paramBufMap.contains(p.name))
        bufIds[*p.id] = paramBufMap.at(p.name);
      else
        bufIds[*p.id] = nextGlobalBuf++;
    }
    graphir::walkCallableOperations(cg.body(), [&](const auto &op) {
      if (op.kind == graphir::CallableOperationKind::Call &&
          (op.name == "gpu::thread_id" || op.name == "gpu::global_id")) {
        laneDiv.insert(op.id);
      } else {
        for (auto id : op.operands)
          if (laneDiv.contains(id)) laneDiv.insert(op.id);
      }
    });
    std::string st = emitSIMTFromOps(cg.body(), laneDiv, simtId);
    if (warpFixed) {
      st = "(if " + std::to_string(simtId++) + " sg " + st + " nop)";
    }
    if (st != "nop") simtParts.push_back(st);

    std::map<graphir::CallableValueId, AffineSummary> exprs;
    std::map<graphir::CallableValueId, GuardCtx> condGuards;
    GuardCtx baseGuard;
    baseGuard.eqWarp = warpFixed;
    std::size_t wgEp = baseEpoch, sgEp = baseEpoch;
    collectAffineAndAccesses(cg.body(), exprs, condGuards, bufIds, valTypes,
                             baseGuard, wgEp, sgEp, accessSexps);
    nextGlobalEpoch = std::max(nextGlobalEpoch, std::max(wgEp, sgEp) + 1);
  };

  for (const auto &k : module.kernelGraphs()) {
    analyzeGPUCallable(k, std::nullopt, {}, nextGlobalEpoch);
  }

  std::int64_t minThreads = 1;
  std::vector<std::string> manifestParamKinds;
  if (!module.pipelineGraphs().empty()) {
    const auto &pipe = module.pipelineGraphs().front();
    const std::size_t pipeEpoch = nextGlobalEpoch;
    std::map<std::string, std::size_t> pipeBufId;
    for (std::size_t i = 0; i < pipe.parameters.size(); ++i) {
      const auto &pr = pipe.parameters[i];
      pipeBufId[pipe.name + "::" + pr.name] = nextGlobalBuf++;
      manifestParamKinds.push_back(paramKindAtom(
          pr.attributes.at("type"), pr.attributes.at("direction") == "output"));
    }
    std::map<std::string, std::map<std::string, std::size_t>> stagePortBuf;
    std::map<std::string, std::int64_t> stageWarp;
    std::int64_t maxWarp = 0;
    for (const auto &m : pipe.members) {
      const auto ref =
          module.resourceGraphs()[m.graph].references()[m.member].target;
      if (ref.kind == graphir::DefinitionKind::Topology) {
        const auto &topo = module.compositionDefinitions()[ref.index];
        for (const auto &rec : topo.records) {
          if (rec.kind != "connection" || rec.attributes.contains("edge"))
            continue;
          const std::string src = rec.attributes.at("source");
          const std::string dst = rec.attributes.at("target");
          const auto splitEp = [](const std::string &s) {
            const auto d = s.rfind('.');
            return d == std::string::npos
                       ? std::make_pair(s, std::string{})
                       : std::make_pair(s.substr(0, d), s.substr(d + 1));
          };
          const auto [sn, sp] = splitEp(src);
          const auto [dn, dp] = splitEp(dst);
          if (!dp.empty() && pipeBufId.contains(src))
            stagePortBuf[dn][dp] = pipeBufId[src];
          if (!sp.empty() && pipeBufId.contains(dst))
            stagePortBuf[sn][sp] = pipeBufId[dst];
        }
      } else if (ref.kind == graphir::DefinitionKind::Schedule) {
        const auto &sched = module.compositionDefinitions()[ref.index];
        for (const auto &rec : sched.records) {
          if (rec.kind == "placement" && rec.attributes.contains("unit") &&
              rec.attributes.at("unit") == "warp") {
            std::int64_t w0 = 0, w1 = 0;
            if (rec.attributes.contains("index")) {
              const auto &s = rec.attributes.at("index");
              (void)std::from_chars(s.data(), s.data() + s.size(), w0);
            }
            w1 = w0;
            if (rec.attributes.contains("end")) {
              const auto &s = rec.attributes.at("end");
              (void)std::from_chars(s.data(), s.data() + s.size(), w1);
            }
            maxWarp = std::max(maxWarp, std::max(w0, w1));
            if (!rec.references.empty()) {
              stageWarp[module.definitionName(rec.references[0])] = w0;
            }
          }
        }
      }
    }
    minThreads = (maxWarp + 1) * 32;
    // Account for top-level ring-buffer initialization workgroup barrier.
    simtParts.push_back("(wg_barrier " + std::to_string(simtId++) + ")");
    for (const auto &m : pipe.members) {
      const auto ref =
          module.resourceGraphs()[m.graph].references()[m.member].target;
      if (ref.kind == graphir::DefinitionKind::Stage) {
        const auto &st = module.stageGraphs()[ref.index];
        std::optional<std::int64_t> wf;
        if (stageWarp.contains(st.name())) wf = stageWarp[st.name()];
        analyzeGPUCallable(st, wf, stagePortBuf[st.name()], pipeEpoch);
      }
    }
  } else if (!module.kernelGraphs().empty()) {
    for (const auto &p : module.kernelGraphs().front().parameters()) {
      if (p.context) continue;
      manifestParamKinds.push_back(paramKindAtom(p.type, false));
    }
  }

  out << "  (simt " << seqWrap(simtParts) << ")\n";
  out << "  (accesses (";
  for (std::size_t i = 0; i < accessSexps.size(); ++i) {
    if (i) out << " ";
    out << accessSexps[i];
  }
  out << "))\n";

  // Section 4: Bounded-Queue Compatibility Certificates from GPU-4 solver
  const auto qRep = verifyGPUBoundedQueueCompatibility(module);
  out << "  (queues (";
  for (const auto &cert : qRep.certificates) {
    out << "(queue_cert (";
    for (std::size_t q = 0; q < cert.queueCapacities.size(); ++q) {
      const std::size_t cap = cert.queueCapacities[q];
      const std::size_t seed =
          q < cert.queueSeededItems.size() ? cert.queueSeededItems[q] : 0u;
      out << "(qspec " << cap << " " << seed
          << " workgroup_local acq_rel_wg true) ";
    }
    out << ") " << cert.initialStateIndex << " (";
    for (std::size_t s = 0; s < cert.states.size(); ++s) {
      const bool term = s < cert.isAcceptingTerminalState.size() &&
                        cert.isAcceptingTerminalState[s];
      out << "(state " << s << " " << (term ? "true" : "false") << " (";
      for (const auto &qs : cert.states[s].queueStates) {
        out << "(qs " << qs.freeCredits << " " << qs.reservedSlots << " "
            << qs.items.size() << ") ";
      }
      out << ")) ";
    }
    out << ") (";
    // Map edge endpoint names to queue indices via state delta inspection.
    for (const auto &e : cert.edges) {
      std::string kindSexp = "internal";
      if (e.actionKind == BehavioralActionKind::Send ||
          e.actionKind == BehavioralActionKind::Receive) {
        const auto &s1 = cert.states[e.fromStateIndex].queueStates;
        const auto &s2 = cert.states[e.toStateIndex].queueStates;
        for (std::size_t qi = 0; qi < s1.size() && qi < s2.size(); ++qi) {
          if (e.actionKind == BehavioralActionKind::Send &&
              s2[qi].items.size() == s1[qi].items.size() + 1) {
            kindSexp = "(send " + std::to_string(qi) + ")";
            break;
          }
          if (e.actionKind == BehavioralActionKind::Receive &&
              s1[qi].items.size() == s2[qi].items.size() + 1) {
            kindSexp = "(recv " + std::to_string(qi) + ")";
            break;
          }
        }
      }
      out << "(edge " << e.fromStateIndex << " " << e.toStateIndex << " "
          << kindSexp << ") ";
    }
    out << ")) ";
  }
  out << "))\n";

  // Section 5: Translation-Validation & Expanded Rank-1 MemRef ABI Witness
  std::size_t computedExpanded = 2;
  for (const auto &k : manifestParamKinds) computedExpanded += expandedSlots(k);
  const std::size_t hostArgs = options.overrideHostExpandedArgs != 0
                                   ? options.overrideHostExpandedArgs
                                   : computedExpanded;
  const std::int64_t launchThreads =
      std::max(minThreads, options.launchThreadsPerBlock);

  out << "  (translation " << options.loopLowerBound << " "
      << options.loopUpperBound << " "
      << (options.hasSExtHardwareId ? "true" : "false") << " "
      << (options.usesPrivateAS5Allocas ? "true" : "false") << " "
      << (options.preservesSharedAS3 ? "true" : "false") << " (";
  for (std::size_t i = 0; i < manifestParamKinds.size(); ++i) {
    if (i) out << " ";
    out << manifestParamKinds[i];
  }
  out << ") " << hostArgs << " " << minThreads << " " << launchThreads
      << "))\n";
  return out.str();
}

RocqCertificationResult certifyGPUWitnessWithRocq(
    const std::string &witnessSexp) {
  RocqCertificationResult res;
  res.witness = witnessSexp;

  const std::string validatorPath = toolchain::rocqValidatorPath;
  if (validatorPath.empty() || !std::filesystem::is_regular_file(validatorPath)) {
    throw std::runtime_error(
        "mandatory extracted Rocq validator binary is missing: " + validatorPath);
  }

  int inPipe[2] = {-1, -1};
  int outPipe[2] = {-1, -1};
  if (pipe(inPipe) != 0 || pipe(outPipe) != 0) {
    if (inPipe[0] >= 0) close(inPipe[0]);
    if (inPipe[1] >= 0) close(inPipe[1]);
    if (outPipe[0] >= 0) close(outPipe[0]);
    if (outPipe[1] >= 0) close(outPipe[1]);
    throw std::runtime_error("failed to create pipes for Rocq validator");
  }

  const pid_t pid = fork();
  if (pid < 0) {
    close(inPipe[0]);
    close(inPipe[1]);
    close(outPipe[0]);
    close(outPipe[1]);
    throw std::runtime_error("failed to fork Rocq validator process");
  }

  if (pid == 0) {
    dup2(inPipe[0], STDIN_FILENO);
    dup2(outPipe[1], STDOUT_FILENO);
    dup2(outPipe[1], STDERR_FILENO);
    close(inPipe[0]);
    close(inPipe[1]);
    close(outPipe[0]);
    close(outPipe[1]);

    std::string arg0 = validatorPath;
    std::string arg1 = "-";
    char *argv[] = {arg0.data(), arg1.data(), nullptr};
    execv(validatorPath.c_str(), argv);
    _exit(127);
  }

  close(inPipe[0]);
  close(outPipe[1]);

  std::size_t written = 0;
  while (written < witnessSexp.size()) {
    const ssize_t n =
        write(inPipe[1], witnessSexp.data() + written, witnessSexp.size() - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  close(inPipe[1]);

  char buf[512];
  for (;;) {
    const ssize_t n = read(outPipe[0], buf, sizeof(buf));
    if (n > 0) {
      res.validatorOutput.append(buf, static_cast<std::size_t>(n));
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  close(outPipe[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  while (!res.validatorOutput.empty() &&
         (res.validatorOutput.back() == '\n' ||
          res.validatorOutput.back() == '\r')) {
    res.validatorOutput.pop_back();
  }

  const bool exitedZero = WIFEXITED(status) && WEXITSTATUS(status) == 0;
  res.certified = exitedZero &&
                  res.validatorOutput.find("status=rocq-certified") !=
                      std::string::npos;
  return res;
}

RocqCertificationResult certifyMemoryWitnessWithRocq(
    const std::string &witnessSexp) {
  return certifyGPUWitnessWithRocq(witnessSexp);
}

RocqCertificationResult certifyGPUWithRocq(
    const graphir::Module &module, const CertifiedWitnessOptions &options) {
  if (!module.pipelineGraphs().empty()) {
    const auto qRep = verifyGPUBoundedQueueCompatibility(module);
    if (!qRep.accepted()) {
      RocqCertificationResult failRes;
      failRes.certified = false;
      failRes.validatorOutput =
          "context=true simt=true drf=true queues=false translation=true "
          "status=rejected (bounded-queue verification failed before certificate "
          "emission)";
      return failRes;
    }
  }
  const std::string witness = exportCertifiedGPUWitness(module, options);
  return certifyGPUWitnessWithRocq(witness);
}

void requireRocqGPUCertification(
    const graphir::Module &module, const CertifiedWitnessOptions &options) {
  if (module.kernelGraphs().empty() && module.pipelineGraphs().empty()) {
    return;
  }
  const auto res = certifyGPUWithRocq(module, options);
  if (!res.certified) {
    throw std::runtime_error(
        "Rocq certified GPU validator rejected module `" + module.sourceName() +
        "`: " + res.validatorOutput);
  }
}

} // namespace metreon::verification
