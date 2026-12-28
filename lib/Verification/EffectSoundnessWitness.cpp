#include "metreon/Verification/EffectSoundnessWitness.h"

#include "metreon/Sema/EffectValidator.h"
#include "metreon/Sema/StdlibEffects.h"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metreon::verification {
namespace {

std::string baseName(const std::string &text) {
  const auto lt = text.find('<');
  return lt == std::string::npos ? text : text.substr(0, lt);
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

struct ResumeSummary {
  unsigned minCount = 0;
  unsigned maxCount = 0;
  bool allTail = true;
  bool inLoop = false;
  bool escapingCont = false;
};

bool isResumeCall(const ast::Expression &e) {
  return e.kind == ast::ExpressionKind::Call &&
         e.name.components.size() == 1 &&
         e.name.components.front() == "resume";
}

ResumeSummary summarizeExpr(const ast::Expression &e, bool inLoop, bool allowTail) {
  if (e.kind == ast::ExpressionKind::Reference &&
      e.name.components.size() == 1 &&
      e.name.components.front() == "resume") {
    return {0, 0, false, inLoop, true};
  }
  if (isResumeCall(e)) {
    ResumeSummary r{1, 1, allowTail, inLoop, false};
    for (const auto &arg : e.arguments) {
      const auto sub = summarizeExpr(arg, inLoop, false);
      r.minCount += sub.minCount;
      r.maxCount += sub.maxCount;
      r.inLoop = r.inLoop || sub.inLoop;
      r.escapingCont = r.escapingCont || sub.escapingCont;
      if (sub.maxCount > 0) r.allTail = false;
    }
    return r;
  }
  ResumeSummary acc;
  for (const auto &arg : e.arguments) {
    const auto sub = summarizeExpr(arg, inLoop, false);
    acc.minCount += sub.minCount;
    acc.maxCount += sub.maxCount;
    acc.inLoop = acc.inLoop || sub.inLoop;
    acc.escapingCont = acc.escapingCont || sub.escapingCont;
    if (sub.maxCount > 0) acc.allTail = false;
  }
  return acc;
}

ResumeSummary summarizeStmtList(const std::vector<ast::Statement> &stmts,
                                bool inLoop, bool allowTail);

ResumeSummary summarizeStmt(const ast::Statement &s, bool inLoop, bool allowTail) {
  switch (s.kind) {
  case ast::StatementKind::Block:
  case ast::StatementKind::LifetimeScope:
  case ast::StatementKind::Handle:
    return summarizeStmtList(s.statements, inLoop, allowTail);
  case ast::StatementKind::Variable:
    return s.variable.initializer
               ? summarizeExpr(*s.variable.initializer, inLoop, false)
               : ResumeSummary{};
  case ast::StatementKind::Assignment:
    return s.expression ? summarizeExpr(*s.expression, inLoop, false)
                        : ResumeSummary{};
  case ast::StatementKind::Call:
  case ast::StatementKind::Return:
    return s.expression ? summarizeExpr(*s.expression, inLoop, allowTail)
                        : ResumeSummary{};
  case ast::StatementKind::If: {
    ResumeSummary cond =
        s.expression ? summarizeExpr(*s.expression, inLoop, false)
                     : ResumeSummary{};
    ResumeSummary t = summarizeStmtList(s.statements, inLoop, allowTail);
    ResumeSummary f = s.alternative.empty()
                          ? ResumeSummary{}
                          : summarizeStmtList(s.alternative, inLoop, allowTail);
    ResumeSummary m;
    m.minCount = cond.minCount + std::min(t.minCount, f.minCount);
    m.maxCount = cond.maxCount + std::max(t.maxCount, f.maxCount);
    m.allTail = cond.allTail && t.allTail && f.allTail && (cond.maxCount == 0);
    m.inLoop = cond.inLoop || t.inLoop || f.inLoop;
    m.escapingCont = cond.escapingCont || t.escapingCont || f.escapingCont;
    return m;
  }
  case ast::StatementKind::For:
  case ast::StatementKind::While:
  case ast::StatementKind::Until:
  case ast::StatementKind::Loop: {
    ResumeSummary c =
        s.expression ? summarizeExpr(*s.expression, true, false) : ResumeSummary{};
    ResumeSummary b = summarizeStmtList(s.statements, true, false);
    ResumeSummary m;
    m.minCount = 0;
    m.maxCount = c.maxCount + b.maxCount;
    m.allTail = false;
    m.inLoop = c.inLoop || b.inLoop || (m.maxCount > 0);
    m.escapingCont = c.escapingCont || b.escapingCont;
    return m;
  }
  case ast::StatementKind::Break:
  case ast::StatementKind::Continue:
    return {};
  }
  return {};
}

ResumeSummary summarizeStmtList(const std::vector<ast::Statement> &stmts,
                                bool inLoop, bool allowTail) {
  ResumeSummary acc;
  for (std::size_t i = 0; i < stmts.size(); ++i) {
    const bool isLast = (i + 1 == stmts.size());
    const auto cur = summarizeStmt(stmts[i], inLoop, allowTail && isLast);
    if (acc.maxCount > 0) acc.allTail = false;
    acc.minCount += cur.minCount;
    acc.maxCount += cur.maxCount;
    acc.allTail = acc.allTail && cur.allTail;
    acc.inLoop = acc.inLoop || cur.inLoop;
    acc.escapingCont = acc.escapingCont || cur.escapingCont;
  }
  return acc;
}

class StringInterner {
public:
  std::size_t id(const std::string &name) {
    auto [it, inserted] = table_.emplace(name, table_.size() + 1);
    return it->second;
  }

private:
  std::map<std::string, std::size_t> table_;
};

std::string emitList(const std::vector<std::size_t> &vals) {
  std::ostringstream ss;
  ss << "(";
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i) ss << " ";
    ss << vals[i];
  }
  ss << ")";
  return ss.str();
}

} // namespace

std::string exportCertifiedEffectWitness(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering) {
  const auto effAnalysis = sema::validateEffectsAndHandlers(astModule);

  StringInterner effIds, opIds, capIds;
  std::unordered_map<std::string, const ast::EffectDeclaration *> effByName;
  std::unordered_map<std::string, const ast::HandlerDeclaration *> handlerByName;

  for (const auto &eff : sema::getStdlibEffectRegistry().effects) {
    effByName[eff.name.str()] = &eff;
    (void)effIds.id(eff.name.str());
  }
  for (const auto &h : sema::getStdlibEffectRegistry().handlers) {
    handlerByName[h.name.str()] = &h;
  }
  for (const auto &eff : astModule.effects) {
    effByName[eff.name.str()] = &eff;
    (void)effIds.id(eff.name.str());
  }
  for (const auto &h : astModule.handlers) {
    handlerByName[h.name.str()] = &h;
  }

  // Helper: collect required capability IDs for a handler binding.
  auto handlerRequiredCaps = [&](const graphir::HandlerBindingRecord &b) {
    std::vector<std::size_t> caps;
    if (b.isBuiltinStdlib) {
      if (b.handlerName == "ScopedDropArena" ||
          b.handlerName == "StaticSlabArena") {
        if (b.stdlibSpace == "host") {
          caps.push_back(capIds.id("host_memory"));
        } else {
          caps.push_back(capIds.id("gpu_alloc"));
          caps.push_back(capIds.id("gpu_free"));
        }
      } else if (b.handlerName == "PreallocatedRingPool") {
        caps.push_back(
            capIds.id(b.stdlibSpace == "host" ? "host_memory" : "gpu_alloc"));
      } else if (b.handlerName == "StructuredStream") {
        caps.push_back(capIds.id("gpu_await"));
      } else if (b.handlerName == "TpuDmaStream") {
        caps.push_back(capIds.id("await_completion<tpu::LocalDma>"));
      } else if (b.handlerName == "TpuVmemArena" ||
                 b.handlerName == "MosaicTpuTileTransfer") {
        caps.push_back(capIds.id("tpu_vmem"));
      } else if (b.handlerName == "TpuSmemArena") {
        caps.push_back(capIds.id("tpu_smem"));
      } else if (b.handlerName == "GpuGlobalTileTransfer") {
        caps.push_back(capIds.id("gpu_load"));
        caps.push_back(capIds.id("gpu_store"));
      } else if (b.handlerName == "HostTileTransfer") {
        caps.push_back(capIds.id("host_memory"));
      }
      return caps;
    }
    if (auto it = handlerByName.find(b.handlerName); it != handlerByName.end()) {
      for (const auto &cl : it->second->allowsClauses) {
        for (const auto &c : cl.capabilities) {
          caps.push_back(capIds.id(c.str()));
        }
      }
    }
    return caps;
  };

  std::ostringstream out;
  out << "(metreon_effect_witness_v1\n";

  // 1. Handlers section.
  out << "  (handlers (\n";
  std::size_t hid = 1;
  for (const auto &h : astModule.handlers) {
    const std::string effName = h.handledEffect.name.str();
    const std::size_t eid = effIds.id(effName);
    const std::string cls =
        sema::handlerClassName(effAnalysis.handlerClasses.at(&h));

    std::vector<std::size_t> expectedOps;
    if (auto it = effByName.find(effName); it != effByName.end()) {
      for (const auto &op : it->second->operations) {
        expectedOps.push_back(opIds.id(effName + "::" + op.name));
      }
    }
    std::vector<std::size_t> reqCaps;
    for (const auto &cl : h.allowsClauses) {
      for (const auto &c : cl.capabilities) reqCaps.push_back(capIds.id(c.str()));
    }
    const auto setupSum = summarizeStmtList(h.setupStatements, false, false);
    const auto retSum = h.returnClause
                            ? summarizeStmt(h.returnClause->body, false, false)
                            : ResumeSummary{};

    out << "    (handler " << hid++ << " " << eid << " " << cls << " "
        << emitList(expectedOps) << " (";
    for (std::size_t i = 0; i < h.opClauses.size(); ++i) {
      const auto &oc = h.opClauses[i];
      const auto s = summarizeStmt(oc.body, false, true);
      if (i) out << " ";
      out << "(op " << opIds.id(effName + "::" + oc.name) << " " << s.minCount
          << " " << s.maxCount << " " << (s.allTail ? "true" : "false") << " "
          << (s.inLoop ? "true" : "false") << " "
          << (s.escapingCont ? "true" : "false") << ")";
    }
    out << ") " << emitList(reqCaps) << " "
        << (setupSum.maxCount > 0 ? "true" : "false") << " "
        << (retSum.maxCount > 0 ? "true" : "false") << ")\n";
  }
  out << "  ))\n";

  // Build map of post-lowering callables to count residual effect ops.
  std::unordered_map<std::string, const graphir::CallableGraph *> afterByName;
  for (const auto &k : afterLowering.kernelGraphs()) afterByName[k.name()] = &k;
  for (const auto &s : afterLowering.stageGraphs()) afterByName[s.name()] = &s;
  for (const auto &p : afterLowering.procedureGraphs()) afterByName[p.name()] = &p;

  // Map each context metadata identity to its granted capability IDs.
  auto grantsForContext = [&](const graphir::ContextMetadataRef &ctx) {
    std::set<std::size_t> gset;
    if (ctx) {
      for (const auto &node : beforeLowering.nodes()) {
        if (node.kind == graphir::NodeKind::Grant && node.context &&
            node.context->hasSameIdentity(*ctx)) {
          gset.insert(capIds.id(node.name));
        }
      }
    }
    return std::vector<std::size_t>(gset.begin(), gset.end());
  };

  std::function<std::string(const std::vector<graphir::CallableOperation> &)>
      emitStmtList;
  std::function<std::string(const graphir::CallableOperation &)> emitOp;

  emitOp = [&](const graphir::CallableOperation &op) -> std::string {
    using K = graphir::CallableOperationKind;
    if (op.kind == K::HandlerRegion) {
      std::vector<std::size_t> heffs, rcaps;
      for (const auto &b : op.handlerBindings) {
        heffs.push_back(effIds.id(baseName(b.handledEffect)));
        for (auto cid : handlerRequiredCaps(b)) rcaps.push_back(cid);
      }
      return "(handle " + emitList(heffs) + " " + emitList(rcaps) + " " +
             emitStmtList(op.body) + ")";
    }
    if (op.kind == K::Perform) {
      const std::string effName =
          baseName(op.attributes.contains("effect")
                       ? op.attributes.at("effect")
                       : (op.attributes.contains("alias")
                              ? op.attributes.at("alias")
                              : ""));
      const std::string opName =
          op.attributes.contains("operation") ? op.attributes.at("operation") : "";
      return "(perform " + std::to_string(effIds.id(effName)) + " " +
             std::to_string(opIds.id(effName + "::" + opName)) + ")";
    }
    if (op.kind == K::Call && op.attributes.contains("effects")) {
      std::vector<std::size_t> ceffs;
      for (const auto &item : splitCommaList(op.attributes.at("effects"))) {
        const std::string b = baseName(item);
        if (effByName.contains(b)) ceffs.push_back(effIds.id(b));
      }
      if (!ceffs.empty()) return "(call " + emitList(ceffs) + ")";
      return "(nop)";
    }
    if (op.kind == K::If || op.kind == K::FairChoice) {
      const std::string c = emitStmtList(op.condition);
      const std::string t = emitStmtList(op.body);
      const std::string f = emitStmtList(op.alternative);
      const std::string branch = "(if " + t + " " + f + ")";
      return c == "(nop)" ? branch : "(seq " + c + " " + branch + ")";
    }
    if (op.kind == K::For || op.kind == K::While ||
        op.kind == K::Until || op.kind == K::Loop) {
      return "(loop " + emitStmtList(op.body) + ")";
    }
    if (!op.body.empty()) {
      return emitStmtList(op.body);
    }
    return "(nop)";
  };

  emitStmtList = [&](const std::vector<graphir::CallableOperation> &ops) -> std::string {
    std::vector<std::string> nonTrivial;
    for (const auto &op : ops) {
      std::string s = emitOp(op);
      if (s != "(nop)") nonTrivial.push_back(std::move(s));
    }
    if (nonTrivial.empty()) return "(nop)";
    std::string acc = nonTrivial.back();
    for (std::size_t r = nonTrivial.size() - 1; r > 0; --r) {
      acc = "(seq " + nonTrivial[r - 1] + " " + acc + ")";
    }
    return acc;
  };

  // 2. Callables section.
  out << "  (callables (\n";
  auto emitCallable = [&](const graphir::CallableGraph &cg) {
    const auto afterIt = afterByName.find(cg.name());
    std::size_t resReg = 0, resPerf = 0, resRes = 0;
    if (afterIt != afterByName.end()) {
      graphir::walkCallableOperations(
          afterIt->second->body(), [&](const graphir::CallableOperation &op) {
            if (op.kind == graphir::CallableOperationKind::HandlerRegion) ++resReg;
            if (op.kind == graphir::CallableOperationKind::Perform) ++resPerf;
            if (op.kind == graphir::CallableOperationKind::Resume) ++resRes;
          });
    }
    // Note: if `cg` was an effect-polymorphic helper procedure that was
    // completely monomorphized/inlined and pruned from `afterLowering`, its
    // residual counts in `afterLowering` are 0!
    std::vector<std::size_t> grants = grantsForContext(cg.context());
    std::vector<std::size_t> declEffs;
    if (auto it = cg.attributes().find("effects"); it != cg.attributes().end()) {
      for (const auto &item : splitCommaList(it->second)) {
        const std::string b = baseName(item);
        if (effByName.contains(b)) declEffs.push_back(effIds.id(b));
      }
    }
    const std::string bodySexp = emitStmtList(cg.body());
    out << "    (callable " << emitList(grants) << " " << emitList(declEffs)
        << " " << bodySexp << " false " << resReg << " " << resPerf << " "
        << resRes << ")\n";
  };

  for (const auto &k : beforeLowering.kernelGraphs()) emitCallable(k);
  for (const auto &s : beforeLowering.stageGraphs()) emitCallable(s);
  for (const auto &p : beforeLowering.procedureGraphs()) emitCallable(p);
  // Also audit any newly monomorphized procedures in `afterLowering` for 0 residual ops!
  std::unordered_set<std::string> beforeNames;
  for (const auto &p : beforeLowering.procedureGraphs()) beforeNames.insert(p.name());
  for (const auto &p : afterLowering.procedureGraphs()) {
    if (beforeNames.contains(p.name())) continue;
    std::size_t resReg = 0, resPerf = 0, resRes = 0;
    graphir::walkCallableOperations(
        p.body(), [&](const graphir::CallableOperation &op) {
          if (op.kind == graphir::CallableOperationKind::HandlerRegion) ++resReg;
          if (op.kind == graphir::CallableOperationKind::Perform) ++resPerf;
          if (op.kind == graphir::CallableOperationKind::Resume) ++resRes;
        });
    out << "    (callable () () (nop) false " << resReg << " " << resPerf << " "
        << resRes << ")\n";
  }

  out << "  ))\n)\n";
  return out.str();
}

RocqCertificationResult certifyEffectWitnessWithRocq(
    const std::string &witnessSexp) {
  return certifyGPUWitnessWithRocq(witnessSexp);
}

RocqCertificationResult certifyModuleEffectsWithRocq(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering) {
  const std::string witness =
      exportCertifiedEffectWitness(astModule, beforeLowering, afterLowering);
  return certifyEffectWitnessWithRocq(witness);
}

void requireRocqEffectCertification(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering) {
  const auto res =
      certifyModuleEffectsWithRocq(astModule, beforeLowering, afterLowering);
  if (!res.certified) {
    throw std::runtime_error(
        "Rocq certified effect-soundness validator rejected module: " +
        res.validatorOutput);
  }
}

} // namespace metreon::verification
