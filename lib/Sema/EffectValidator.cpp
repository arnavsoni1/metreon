#include "metreon/Sema/EffectValidator.h"

#include "metreon/Basic/Diagnostic.h"
#include "metreon/Sema/CallableValidator.h"
#include "metreon/Sema/StdlibEffects.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metreon::sema {
namespace {

[[noreturn]] void fail(const std::string &code, const std::string &message,
                       SourceLocation location) {
  throw DiagnosticError({"sema." + code, message, location});
}

struct ResumeStats {
  unsigned minCount = 0;
  unsigned maxCount = 0;
  bool allTailPosition = true;
};

bool isResumeCall(const ast::Expression &expr) {
  return expr.kind == ast::ExpressionKind::Call &&
         expr.name.components.size() == 1 &&
         expr.name.components.front() == "resume";
}

// Inspects an expression for `resume` occurrences.
// `allowAsTailExpr` is true ONLY when the entire expression is the tail
// expression of an op clause (i.e. standalone `resume(...)` or `return resume(...);`).
ResumeStats analyzeExpressionResume(const ast::Expression &expr,
                                    bool inOpClause,
                                    bool inLoop,
                                    bool allowAsTailExpr) {
  if (expr.kind == ast::ExpressionKind::Reference &&
      expr.name.components.size() == 1 &&
      expr.name.components.front() == "resume") {
    fail("escaping_continuation",
         "`resume` continuation is second-class and cannot be used as a value",
         expr.location);
  }
  if (isResumeCall(expr)) {
    if (!inOpClause) {
      fail("resume_outside_op",
           "`resume(...)` is only allowed inside a handler `op` clause",
           expr.location);
    }
    if (inLoop) {
      fail("multishot_resume",
           "multi-shot `resume` inside a loop is forbidden; continuations are strictly linear (at most one call)",
           expr.location);
    }
    for (const ast::Expression &arg : expr.arguments) {
      const auto sub = analyzeExpressionResume(arg, inOpClause, inLoop, false);
      if (sub.maxCount > 0) {
        fail("multishot_resume",
             "nested `resume(...)` call violates linear one-shot continuation discipline",
             expr.location);
      }
    }
    return ResumeStats{1, 1, allowAsTailExpr};
  }

  ResumeStats total{0, 0, true};
  for (const ast::Expression &arg : expr.arguments) {
    const auto sub = analyzeExpressionResume(arg, inOpClause, inLoop, false);
    if (total.maxCount + sub.maxCount > 1) {
      fail("multishot_resume",
           "multi-shot `resume` (more than one invocation on a path) is statically forbidden",
           arg.location);
    }
    total.minCount += sub.minCount;
    total.maxCount += sub.maxCount;
    if (sub.maxCount > 0) {
      total.allTailPosition = false;
    }
  }
  return total;
}

ResumeStats analyzeStatementListResume(const std::vector<ast::Statement> &stmts,
                                       bool inOpClause,
                                       bool inLoop,
                                       bool inTailPosition);

ResumeStats analyzeStatementResume(const ast::Statement &stmt,
                                   bool inOpClause,
                                   bool inLoop,
                                   bool inTailPosition) {
  switch (stmt.kind) {
  case ast::StatementKind::Block:
  case ast::StatementKind::LifetimeScope:
    return analyzeStatementListResume(stmt.statements, inOpClause, inLoop, inTailPosition);
  case ast::StatementKind::Handle: {
    ResumeStats st =
        analyzeStatementListResume(stmt.statements, inOpClause, inLoop, inTailPosition);
    for (const auto &b : stmt.handlerBindings) {
      for (const auto &arg : b.arguments) {
        const auto a = analyzeExpressionResume(arg, inOpClause, inLoop, false);
        if (st.maxCount + a.maxCount > 1) {
          fail("multishot_resume",
               "multi-shot `resume` across handler binding and body is forbidden",
               arg.location);
        }
        st.minCount += a.minCount;
        st.maxCount += a.maxCount;
        if (a.maxCount > 0) st.allTailPosition = false;
      }
    }
    return st;
  }
  case ast::StatementKind::Variable:
    if (stmt.variable.initializer) {
      return analyzeExpressionResume(*stmt.variable.initializer, inOpClause,
                                     inLoop, false);
    }
    return {};
  case ast::StatementKind::Assignment:
    if (stmt.expression) {
      return analyzeExpressionResume(*stmt.expression, inOpClause, inLoop, false);
    }
    return {};
  case ast::StatementKind::Call:
    if (stmt.expression) {
      return analyzeExpressionResume(*stmt.expression, inOpClause, inLoop,
                                     inTailPosition);
    }
    return {};
  case ast::StatementKind::Return:
    if (stmt.expression) {
      return analyzeExpressionResume(*stmt.expression, inOpClause, inLoop,
                                     inTailPosition);
    }
    return {};
  case ast::StatementKind::If: {
    ResumeStats cond;
    if (stmt.expression) {
      cond = analyzeExpressionResume(*stmt.expression, inOpClause, inLoop, false);
    }
    ResumeStats thenStats =
        analyzeStatementListResume(stmt.statements, inOpClause, inLoop, inTailPosition);
    ResumeStats elseStats = stmt.alternative.empty()
                                ? ResumeStats{0, 0, true}
                                : analyzeStatementListResume(stmt.alternative, inOpClause,
                                                             inLoop, inTailPosition);
    const unsigned maxBranch = std::max(thenStats.maxCount, elseStats.maxCount);
    if (cond.maxCount + maxBranch > 1) {
      fail("multishot_resume",
           "multi-shot `resume` across condition and branch is statically forbidden",
           stmt.location);
    }
    ResumeStats merged;
    merged.minCount = cond.minCount + std::min(thenStats.minCount, elseStats.minCount);
    merged.maxCount = cond.maxCount + maxBranch;
    merged.allTailPosition =
        cond.allTailPosition && thenStats.allTailPosition && elseStats.allTailPosition;
    if (cond.maxCount > 0) merged.allTailPosition = false;
    return merged;
  }
  case ast::StatementKind::For:
  case ast::StatementKind::While:
  case ast::StatementKind::Until:
  case ast::StatementKind::Loop: {
    if (stmt.expression) {
      (void)analyzeExpressionResume(*stmt.expression, inOpClause, /*inLoop=*/true, false);
    }
    (void)analyzeStatementListResume(stmt.statements, inOpClause, /*inLoop=*/true, false);
    return {};
  }
  case ast::StatementKind::Break:
  case ast::StatementKind::Continue:
    return {};
  }
  return {};
}

ResumeStats analyzeStatementListResume(const std::vector<ast::Statement> &stmts,
                                       bool inOpClause,
                                       bool inLoop,
                                       bool inTailPosition) {
  ResumeStats acc{0, 0, true};
  for (std::size_t i = 0; i < stmts.size(); ++i) {
    const bool isLast = (i + 1 == stmts.size());
    const bool stmtTail = inTailPosition && isLast;
    const ResumeStats cur =
        analyzeStatementResume(stmts[i], inOpClause, inLoop, stmtTail);
    if (acc.maxCount + cur.maxCount > 1) {
      fail("multishot_resume",
           "multi-shot `resume` (more than one call on an execution path) is statically forbidden",
           stmts[i].location);
    }
    if (acc.maxCount > 0) {
      // Any statement executing AFTER a `resume` means that `resume` is NOT in tail position!
      acc.allTailPosition = false;
    }
    acc.minCount += cur.minCount;
    acc.maxCount += cur.maxCount;
    acc.allTailPosition = acc.allTailPosition && cur.allTailPosition;
  }
  return acc;
}

void validateEffectTypeRef(const ast::Module &module,
                           const ast::ValueType &type,
                           const std::unordered_set<std::string> &generics,
                           const std::unordered_set<std::string> &lifetimes,
                           bool allowVoid) {
  if (type.lifetime && !lifetimes.contains(*type.lifetime)) {
    fail("unknown_lifetime",
         "unknown lifetime `@" + *type.lifetime + "` in effect signature",
         type.location);
  }
  const std::string name = type.reference.name.str();
  // Second-class check: effects and handlers cannot appear as runtime types!
  for (const auto &eff : module.effects) {
    if (eff.name.str() == name) {
      fail("escaping_handler_capability",
           "effect `" + name + "` is second-class and cannot be used as a runtime type",
           type.location);
    }
  }
  for (const auto &h : module.handlers) {
    if (h.name.str() == name) {
      fail("escaping_handler_capability",
           "handler `" + name + "` is second-class and cannot be used as a runtime type",
           type.location);
    }
  }
  if (name == "Lifetime") {
    fail("runtime_lifetime_value", "lifetime evidence cannot be a runtime value", type.location);
  }
  if (generics.contains(name) && type.reference.arguments.empty()) {
    return;
  }
  if (name == "buffer" && type.reference.arguments.size() == 2) {
    return; // Parameterized `buffer<T, S>` in generic `effect Alloc<S>`
  }
  if ((name == "gpu::buffer" || name == "host::buffer" ||
       name == "gpu::span" || name == "host::span" ||
       name == "tpu::hbm_buffer" || name == "tpu::vmem_tile" ||
       name == "tpu::smem_tile" || name == "tpu::hbm_span" ||
       name == "tpu::vmem_span" || name == "tpu::smem_span" ||
       name == "tpu::remote_hbm_span" || name == "tpu::tile" ||
       name == "tpu::vreg") &&
      !type.reference.arguments.empty() &&
      generics.contains(type.reference.arguments[0].str())) {
    return;
  }
  validateValueType(module, type, allowVoid);
}

} // namespace

const char *handlerClassName(HandlerClass cls) {
  switch (cls) {
  case HandlerClass::Class1TailResumptive: return "class1_tail_resumptive";
  case HandlerClass::Class2Abortive: return "class2_abortive";
  case HandlerClass::Class3LinearOneShot: return "class3_linear_one_shot";
  }
  return "unknown";
}

EffectAnalysis validateEffectsAndHandlers(const ast::Module &module) {
  EffectAnalysis analysis;
  std::unordered_map<std::string, const ast::EffectDeclaration *> effectsByName;

  // Pre-seed built-in EFF-2 stdlib effects (user declarations may shadow).
  for (const ast::EffectDeclaration &eff : getStdlibEffectRegistry().effects) {
    effectsByName.emplace(eff.name.str(), &eff);
  }

  // 1. Validate all user-declared `effect` declarations.
  std::unordered_set<std::string> userEffectNames;
  for (const ast::EffectDeclaration &eff : module.effects) {
    const std::string effName = eff.name.str();
    if (!userEffectNames.insert(effName).second) {
      fail("duplicate_effect", "duplicate effect declaration `" + effName + "`",
           eff.location);
    }
    effectsByName[effName] = &eff;

    std::unordered_set<std::string> effGenerics;
    for (const ast::ContextParameter &gp : eff.genericParameters) {
      if (!effGenerics.insert(gp.name).second) {
        fail("duplicate_effect_parameter",
             "duplicate generic parameter `" + gp.name + "` in effect `" + effName + "`",
             gp.location);
      }
    }

    std::unordered_set<std::string> effLifetimes;
    for (const ast::TransitionParameter &lp : eff.lifetimeParameters) {
      if (!effLifetimes.insert(lp.name).second || effGenerics.contains(lp.name)) {
        fail("duplicate_lifetime",
             "duplicate lifetime parameter `@" + lp.name + "` in effect `" + effName + "`",
             lp.location);
      }
    }

    std::unordered_set<std::string> opNames;
    for (const ast::EffectOperationDeclaration &op : eff.operations) {
      if (!opNames.insert(op.name).second) {
        fail("duplicate_effect_operation",
             "duplicate operation `" + op.name + "` in effect `" + effName + "`",
             op.location);
      }
      std::unordered_set<std::string> opGenerics = effGenerics;
      for (const ast::ContextParameter &gp : op.genericParameters) {
        if (!opGenerics.insert(gp.name).second) {
          fail("duplicate_effect_parameter",
               "duplicate generic parameter `" + gp.name + "` in operation `" +
                   effName + "::" + op.name + "`",
               gp.location);
        }
      }
      std::unordered_set<std::string> paramNames;
      for (const ast::TransitionParameter &p : op.parameters) {
        if (!paramNames.insert(p.name).second) {
          fail("duplicate_effect_parameter",
               "duplicate parameter `" + p.name + "` in operation `" +
                   effName + "::" + op.name + "`",
               p.location);
        }
        if (p.isCompileTimeEvidence()) {
          fail("invalid_effect_op_parameter",
               "effect operation parameters cannot declare `@` evidence; attach `@life: Lifetime` to the enclosing `effect`",
               p.location);
        }
        validateEffectTypeRef(module, p.type, opGenerics, effLifetimes, false);
      }
      validateEffectTypeRef(module, op.resultType, opGenerics, effLifetimes, true);
    }
  }

  // 2. Validate all `handler` declarations and statically stratify them.
  std::unordered_set<std::string> handlerNames;
  for (const ast::HandlerDeclaration &handler : module.handlers) {
    const std::string hName = handler.name.str();
    if (!handlerNames.insert(hName).second) {
      fail("duplicate_handler", "duplicate handler declaration `" + hName + "`",
           handler.location);
    }

    const std::string effName = handler.handledEffect.name.str();
    const auto effIt = effectsByName.find(effName);
    if (effIt == effectsByName.end()) {
      fail("unknown_effect",
           "handler `" + hName + "` handles unknown effect `" + effName + "`",
           handler.handledEffect.location);
    }
    const ast::EffectDeclaration &eff = *effIt->second;
    if (handler.handledEffect.arguments.size() != eff.genericParameters.size()) {
      fail("effect_arity",
           "handler `" + hName + "` supplies " +
               std::to_string(handler.handledEffect.arguments.size()) +
               " generic arguments for effect `" + effName + "` (expected " +
               std::to_string(eff.genericParameters.size()) + ")",
           handler.handledEffect.location);
    }
    if (handler.handledLifetimes.size() != eff.lifetimeParameters.size()) {
      fail("effect_arity",
           "handler `" + hName + "` supplies " +
               std::to_string(handler.handledLifetimes.size()) +
               " lifetime arguments for effect `" + effName + "` (expected " +
               std::to_string(eff.lifetimeParameters.size()) + ")",
           handler.handledEffect.location);
    }

    std::unordered_set<std::string> paramNames;
    std::unordered_set<std::string> handlerLifetimes;
    std::unordered_set<std::string> handlerContexts;
    for (const ast::TransitionParameter &p : handler.parameters) {
      if (!paramNames.insert(p.name).second) {
        fail("duplicate_handler_parameter",
             "duplicate parameter `" + p.name + "` in handler `" + hName + "`",
             p.location);
      }
      if (p.isLifetimeEvidence) {
        handlerLifetimes.insert(p.name);
      } else if (p.isContextEvidence) {
        handlerContexts.insert(p.name);
      } else {
        validateEffectTypeRef(module, p.type, {}, handlerLifetimes, false);
      }
    }

    for (const std::string &hl : handler.handledLifetimes) {
      if (!handlerLifetimes.contains(hl)) {
        fail("unknown_lifetime",
             "handled lifetime `@" + hl + "` is not declared in handler `" + hName + "`",
             handler.location);
      }
    }

    // Validate `outlives` clauses for unknown lifetimes & cycles.
    std::unordered_map<std::string, std::unordered_set<std::string>> edges;
    for (const ast::OutlivesClause &clause : handler.outlivesClauses) {
      if (!handlerLifetimes.contains(clause.longer)) {
        fail("unknown_lifetime",
             "unknown lifetime `@" + clause.longer + "` in handler `" + hName + "`",
             clause.location);
      }
      if (!handlerLifetimes.contains(clause.shorter)) {
        fail("unknown_lifetime",
             "unknown lifetime `@" + clause.shorter + "` in handler `" + hName + "`",
             clause.location);
      }
      if (clause.longer != clause.shorter) {
        edges[clause.longer].insert(clause.shorter);
      }
    }
    for (const ast::OutlivesClause &clause : handler.outlivesClauses) {
      if (clause.longer == clause.shorter) continue;
      std::unordered_set<std::string> visited = {clause.shorter};
      std::vector<std::string> worklist = {clause.shorter};
      for (std::size_t i = 0; i < worklist.size(); ++i) {
        if (auto it = edges.find(worklist[i]); it != edges.end()) {
          for (const std::string &next : it->second) {
            if (next == clause.longer) {
              fail("cyclic_lifetime_outlives",
                   "cyclic outlives constraint in handler `" + hName + "`",
                   clause.location);
            }
            if (visited.insert(next).second) worklist.push_back(next);
          }
        }
      }
    }

    // Check `setupStatements` and `returnClause` never call `resume`.
    (void)analyzeStatementListResume(handler.setupStatements, /*inOpClause=*/false,
                                     /*inLoop=*/false, false);
    if (handler.returnClause) {
      (void)analyzeStatementListResume({handler.returnClause->body},
                                       /*inOpClause=*/false,
                                       /*inLoop=*/false, false);
    }

    // Check operation coverage and statically classify `resume` behavior.
    std::unordered_map<std::string, const ast::EffectOperationDeclaration *> expectedOps;
    for (const ast::EffectOperationDeclaration &op : eff.operations) {
      expectedOps[op.name] = &op;
    }

    std::unordered_set<std::string> implementedOps;
    bool allZeroResume = true;
    bool allTailResume = true;

    for (const ast::HandlerOpClause &clause : handler.opClauses) {
      const auto opIt = expectedOps.find(clause.name);
      if (opIt == expectedOps.end()) {
        fail("unknown_handler_op",
             "handler `" + hName + "` implements unknown operation `" + clause.name +
                 "` not declared in effect `" + effName + "`",
             clause.location);
      }
      if (!implementedOps.insert(clause.name).second) {
        fail("duplicate_handler_op",
             "duplicate `op " + clause.name + "` clause in handler `" + hName + "`",
             clause.location);
      }
      if (clause.parameters.size() != opIt->second->parameters.size()) {
        fail("handler_op_arity",
             "handler `" + hName + "` op `" + clause.name + "` expects " +
                 std::to_string(opIt->second->parameters.size()) +
                 " parameters, got " + std::to_string(clause.parameters.size()),
             clause.location);
      }

      const ResumeStats stats =
          analyzeStatementResume(clause.body, /*inOpClause=*/true,
                                 /*inLoop=*/false, /*inTailPosition=*/true);
      if (stats.maxCount > 0) allZeroResume = false;
      if (!(stats.minCount == 1 && stats.maxCount == 1 && stats.allTailPosition)) {
        allTailResume = false;
      }
    }

    for (const ast::EffectOperationDeclaration &op : eff.operations) {
      if (!implementedOps.contains(op.name)) {
        fail("missing_handler_op",
             "handler `" + hName + "` is missing implementation for operation `" +
                 effName + "::" + op.name + "`",
             handler.location);
      }
    }

    HandlerClass cls = HandlerClass::Class3LinearOneShot;
    if (allZeroResume) {
      cls = HandlerClass::Class2Abortive;
    } else if (allTailResume) {
      cls = HandlerClass::Class1TailResumptive;
    }
    analysis.handlerClasses[&handler] = cls;
  }

  return analysis;
}

} // namespace metreon::sema
