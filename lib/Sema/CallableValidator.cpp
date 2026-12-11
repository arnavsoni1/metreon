#include "metreon/Sema/CallableValidator.h"

#include "metreon/Basic/Diagnostic.h"
#include "metreon/Sema/StdlibEffects.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <unordered_set>
#include <utility>

namespace metreon::sema {
namespace {

using Bindings = std::unordered_map<std::string, ast::TypeReference>;

[[noreturn]] void fail(const std::string &code, const std::string &message,
                       SourceLocation location) {
  throw DiagnosticError({"sema." + code, message, location});
}

ast::ValueType simpleType(const std::string &name, SourceLocation location) {
  ast::ValueType type;
  type.location = location;
  type.reference.location = location;
  type.reference.name = {{name}, location};
  return type;
}

bool isVoid(const ast::ValueType &type) {
  return type.reference.name.str() == "void";
}

bool isInteger(const std::string &name) {
  static const std::unordered_set<std::string> names = {
      "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "index"};
  return names.contains(name);
}

bool isFloating(const std::string &name) {
  return name == "f16" || name == "bf16" || name == "f32" || name == "f64";
}

bool isBorrowQualifier(ast::OwnershipQualifier q) {
  return q == ast::OwnershipQualifier::View ||
         q == ast::OwnershipQualifier::MutView;
}

struct Callable {
  const ast::CallableDeclaration *declaration;
  bool isKernel;
};

struct Transition {
  const ast::ResourceDeclaration *resource;
  const ast::ResourceTransitionDeclaration *declaration;
};

struct AsyncLoan {
  std::string loanLifetime;
  bool isMutable = false;
  SourceLocation location;
};

struct CallBorrowRecord {
  std::string rootLocal;
  bool isMutable = false;
  std::string bufferLifetime;
  SourceLocation location;
};

struct ActiveHandlerFrame {
  std::string alias;
  const ast::EffectDeclaration *effect = nullptr;
  ast::TypeReference handledEffectRef;
  std::unordered_map<std::string, std::string> lifetimeBindings;
  bool isBuiltinStdlib = false;
  std::string builtinHandlerName;
};

struct Local {
  ast::ValueType type;
  bool initialized = false;
  bool consumed = false;
  bool constant = false;
  std::string borrowedFrom = {};
  std::size_t sharedBorrows = 0;
  bool mutableBorrowed = false;
  std::vector<AsyncLoan> asyncLoans = {};
};
using Scopes = std::vector<std::unordered_map<std::string, Local>>;
enum Flow : unsigned { Next = 1, Returned = 2, Broken = 4, Continued = 8 };
struct LoopFrame {
  std::size_t depth;
  std::size_t lifetimeDepth;
  std::vector<Scopes> breaks;
  std::vector<Scopes> continues;
};

class Validator {
public:
  explicit Validator(const ast::Module &module, bool contextOnly) : module_(module), contextOnly_(contextOnly) {}
  CallableAnalysis run();

private:
  void validateSignature(const Callable &callable);
  void validateType(const ast::ValueType &type, bool allowVoid = false) const;
  void validateLifetimeInScope(const ast::ValueType &type) const;
  bool outlives(const std::string &longer, const std::string &shorter) const;
  std::string lifetimeArgument(const ast::Expression &arg);
  Local *findLocal(const std::string &name);
  std::string rootBorrowedLocal(const std::string &name) const;
  void popScope(const std::optional<std::string> &exitingLifetime = std::nullopt);
  void checkBorrowConflict(const std::string &rootName, bool isMutable,
                           SourceLocation location) const;
  void acquireAsyncLoans(const std::string &loanLifetime,
                         const std::vector<CallBorrowRecord> &borrows);
  void releaseAsyncLoans(const std::string &loanLifetime);
  void requireCapabilities(const std::vector<ast::TypeReference> &capabilities,
                           const ast::ContextDeclaration *context,
                           SourceLocation location) const;
  void requireEffects(const std::vector<ast::TypeReference> &effects,
                      SourceLocation location) const;
  Local &lookup(const ast::Expression &expression);
  ast::ValueType expression(const ast::Expression &expression);
  ast::ValueType call(const ast::Expression &expression);
  ast::ValueType borrowBuiltin(const ast::Expression &expression);
  ast::ValueType gpuBuiltin(const ast::Expression &expression);
  ast::ValueType hostBuiltin(const ast::Expression &expression);
  ast::ValueType tpuBuiltin(const ast::Expression &expression);
  ast::ValueType channelBuiltin(const ast::Expression &expression);
  ast::ValueType resourceBuiltin(const ast::Expression &expression);
  ast::ValueType accumulatorBuiltin(const ast::Expression &expression);
  void match(const ast::Expression &expression, const ast::ValueType &actual,
             const ast::ValueType &expected, bool isReturn = false);
  unsigned block(const ast::Statement &block, bool nested,
                 const std::optional<std::string> &scopeLifetime = std::nullopt);
  unsigned conditional(const ast::Statement &statement);
  unsigned loop(const ast::Statement &statement);
  void merge(const std::vector<Scopes> &paths);
  const ast::ContextDeclaration *contextArgument(const ast::Expression &arg);
  ast::TypeReference substitute(const ast::TypeReference &type,
                                const Bindings &bindings) const;
  void infer(const ast::TypeReference &pattern, const ast::TypeReference &actual,
             const std::unordered_set<std::string> &generics, Bindings &bindings,
             SourceLocation location) const;
  ast::ValueType transitionCall(const ast::Expression &expression,
                               const Transition &transition);
  bool isDeclaredEffect(const ast::TypeReference &ref) const;
  bool isHandledEffect(const ast::TypeReference &ref) const;
  ast::ValueType performExpr(const ast::Expression &expr);
  unsigned handleStmt(const ast::Statement &statement);

  const ast::Module &module_;
  bool contextOnly_;
  CallableAnalysis analysis_;
  std::unordered_map<std::string, const ast::ContextDeclaration *> contexts_;
  std::unordered_map<std::string, const ast::ResourceDeclaration *> resources_;
  std::unordered_map<std::string, const ast::ResourcePoolDeclaration *> resourcePools_;
  std::unordered_map<std::string, const ast::ResourceDeclaration *> states_;
  std::unordered_map<std::string, const ast::EffectDeclaration *> effects_;
  std::unordered_map<std::string, const ast::HandlerDeclaration *> handlers_;
  std::unordered_map<std::string, Callable> callables_;
  std::unordered_map<std::string, Transition> transitions_;
  std::vector<std::unordered_map<std::string, Local>> scopes_;
  std::vector<LoopFrame> loops_;
  std::vector<ActiveHandlerFrame> handledEffects_;
  const ast::CallableDeclaration *current_ = nullptr;
  const ast::ContextDeclaration *context_ = nullptr;
  std::string contextParameter_;
  bool isKernel_ = false;
  std::unordered_map<const ast::CallableDeclaration *, std::string> stagePipelines_;
  std::unordered_set<std::string> signatureLifetimes_;
  std::unordered_set<std::string> declaredLifetimes_;
  std::unordered_set<std::string> autoAwaitLifetimes_;
  std::vector<std::string> lifetimeStack_;
  std::unordered_map<std::string, std::unordered_set<std::string>> outlivesEdges_;
  bool collectingCallBorrows_ = false;
  std::vector<CallBorrowRecord> activeCallBorrows_;
};

void Validator::validateType(const ast::ValueType &type, bool allowVoid) const {
  validateValueType(module_, type, allowVoid);
}

void Validator::validateLifetimeInScope(const ast::ValueType &type) const {
  if (type.lifetime && !declaredLifetimes_.contains(*type.lifetime)) {
    fail("unknown_lifetime",
         "unknown lifetime `@" + *type.lifetime + "` in type `" + type.str() + "`",
         type.location);
  }
}

bool Validator::outlives(const std::string &longer,
                         const std::string &shorter) const {
  if (longer == shorter) return true;
  if (signatureLifetimes_.contains(longer) &&
      !signatureLifetimes_.contains(shorter) &&
      declaredLifetimes_.contains(shorter)) {
    return true;
  }
  std::unordered_set<std::string> visited;
  std::vector<std::string> worklist = {longer};
  visited.insert(longer);
  for (std::size_t i = 0; i < worklist.size(); ++i) {
    const std::string curr = worklist[i];
    if (auto it = outlivesEdges_.find(curr); it != outlivesEdges_.end()) {
      for (const auto &next : it->second) {
        if (next == shorter) return true;
        if (visited.insert(next).second) worklist.push_back(next);
      }
    }
    for (std::size_t s = 0; s < lifetimeStack_.size(); ++s) {
      if (lifetimeStack_[s] == curr) {
        for (std::size_t t = s + 1; t < lifetimeStack_.size(); ++t) {
          if (lifetimeStack_[t] == shorter) return true;
          if (visited.insert(lifetimeStack_[t]).second)
            worklist.push_back(lifetimeStack_[t]);
        }
      }
    }
  }
  return false;
}

std::string Validator::lifetimeArgument(const ast::Expression &arg) {
  if (arg.kind != ast::ExpressionKind::ContextReference ||
      arg.name.components.size() != 1) {
    fail("invalid_lifetime_argument",
         "expected a compile-time lifetime argument `@name`", arg.location);
  }
  const std::string name = arg.name.str();
  if (!declaredLifetimes_.contains(name)) {
    fail("unknown_lifetime", "unknown lifetime `@" + name + "`", arg.location);
  }
  auto &info = analysis_.expressions[&arg];
  info.lifetimeName = name;
  return name;
}

Local *Validator::findLocal(const std::string &name) {
  for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
    auto found = scope->find(name);
    if (found != scope->end()) return &found->second;
  }
  return nullptr;
}

std::string Validator::rootBorrowedLocal(const std::string &name) const {
  std::string current = name;
  for (std::size_t guard = 0; guard < 64; ++guard) {
    const Local *loc = nullptr;
    for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
      auto found = scope->find(current);
      if (found != scope->end()) {
        loc = &found->second;
        break;
      }
    }
    if (!loc || loc->borrowedFrom.empty()) return current;
    current = loc->borrowedFrom;
  }
  return current;
}

void Validator::checkBorrowConflict(const std::string &rootName, bool isMutable,
                                    SourceLocation location) const {
  const Local *root = nullptr;
  for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
    auto found = scope->find(rootName);
    if (found != scope->end()) {
      root = &found->second;
      break;
    }
  }
  if (root) {
    bool hasMutAsync = false;
    bool hasSharedAsync = false;
    for (const auto &loan : root->asyncLoans) {
      if (loan.isMutable) hasMutAsync = true;
      else hasSharedAsync = true;
    }
    if (isMutable) {
      if (root->mutableBorrowed || hasMutAsync) {
        fail("double_mutable_borrow",
             "cannot create a second mutable borrow of `" + rootName +
                 "` while an exclusive borrow or async write loan is active",
             location);
      }
      if (root->sharedBorrows > 0 || hasSharedAsync) {
        fail("mutable_borrow_conflict",
             "cannot mutably borrow `" + rootName +
                 "` while an immutable borrow or async read loan is active",
             location);
      }
    } else {
      if (root->mutableBorrowed || hasMutAsync) {
        fail("mutable_borrow_conflict",
             "cannot borrow `" + rootName +
                 "` while an exclusive mutable borrow or async write loan is active",
             location);
      }
    }
  }
  if (collectingCallBorrows_) {
    for (const auto &existing : activeCallBorrows_) {
      if (existing.rootLocal != rootName) continue;
      if (isMutable && existing.isMutable) {
        fail("double_mutable_borrow",
             "cannot pass multiple mutable views of `" + rootName +
                 "` to the same call",
             location);
      }
      if (isMutable || existing.isMutable) {
        fail("mutable_borrow_conflict",
             "cannot pass both mutable and shared views of `" + rootName +
                 "` to the same call",
             location);
      }
    }
  }
}

void Validator::acquireAsyncLoans(const std::string &loanLifetime,
                                  const std::vector<CallBorrowRecord> &borrows) {
  for (const auto &rec : borrows) {
    if (!outlives(rec.bufferLifetime, loanLifetime)) {
      fail("loan_outlives_buffer",
           "async loan in `@" + loanLifetime + "` outlives buffer `" +
               rec.rootLocal + "` in `@" + rec.bufferLifetime + "`",
           rec.location);
    }
    if (Local *root = findLocal(rec.rootLocal)) {
      root->asyncLoans.push_back(
          AsyncLoan{loanLifetime, rec.isMutable, rec.location});
    }
  }
}

void Validator::releaseAsyncLoans(const std::string &loanLifetime) {
  for (auto &scope : scopes_) {
    for (auto &[name, local] : scope) {
      (void)name;
      std::erase_if(local.asyncLoans, [&](const AsyncLoan &loan) {
        return loanLifetime.empty() || loan.loanLifetime == loanLifetime;
      });
    }
  }
}

void Validator::popScope(const std::optional<std::string> &exitingLifetime) {
  if (scopes_.empty()) return;
  auto exiting = std::move(scopes_.back());
  scopes_.pop_back();
  // Release borrows held by locals leaving scope.
  for (const auto &[name, local] : exiting) {
    (void)name;
    if (!local.borrowedFrom.empty()) {
      if (Local *root = findLocal(local.borrowedFrom)) {
        if (local.type.ownership == ast::OwnershipQualifier::MutView) {
          root->mutableBorrowed = false;
        } else if (local.type.ownership == ast::OwnershipQualifier::View &&
                   root->sharedBorrows > 0) {
          --root->sharedBorrows;
        }
      }
    }
  }
  if (exitingLifetime && autoAwaitLifetimes_.contains(*exitingLifetime)) {
    releaseAsyncLoans(*exitingLifetime);
  }
  // Check for unawaited async loans on buffers leaving this scope.
  for (const auto &[name, local] : exiting) {
    if (!local.asyncLoans.empty()) {
      fail("active_async_loan",
           "buffer `" + name + "` leaves scope while an async loan in `@" +
               local.asyncLoans.front().loanLifetime +
               "` is still active; await before leaving scope",
           local.asyncLoans.front().location);
    }
  }
  if (exitingLifetime) {
    for (const auto &scope : scopes_) {
      for (const auto &[name, local] : scope) {
        for (const auto &loan : local.asyncLoans) {
          if (loan.loanLifetime == *exitingLifetime) {
            fail("active_async_loan",
                 "lifetime `@" + *exitingLifetime +
                     "` exits while async loan on `" + name +
                     "` is still active; await before exiting lifetime",
                 loan.location);
          }
        }
      }
    }
  }
}

void Validator::requireCapabilities(
    const std::vector<ast::TypeReference> &capabilities,
    const ast::ContextDeclaration *context, SourceLocation location) const {
  for (const auto &capability : capabilities) {
    if (!context || std::none_of(context->grants.begin(), context->grants.end(),
                                 [&](const auto &grant) {
                                   return grant.capability.str() == capability.str();
                                 })) {
      fail("missing_capability", "execution context does not grant `" +
                                    capability.str() + "`", location);
    }
  }
}

bool Validator::isDeclaredEffect(const ast::TypeReference &ref) const {
  return effects_.contains(ref.name.str());
}

bool Validator::isHandledEffect(const ast::TypeReference &ref) const {
  const std::string targetStr = ref.str();
  const std::string targetName = ref.name.str();
  for (auto it = handledEffects_.rbegin(); it != handledEffects_.rend(); ++it) {
    if (it->handledEffectRef.str() == targetStr ||
        (ref.arguments.empty() && it->effect->name.str() == targetName)) {
      return true;
    }
  }
  return false;
}

void Validator::requireEffects(const std::vector<ast::TypeReference> &effects,
                               SourceLocation location) const {
  if (contextOnly_) return;
  std::vector<ast::TypeReference> capEffects;
  for (const auto &effect : effects) {
    if (isDeclaredEffect(effect)) {
      if (isHandledEffect(effect)) continue; // Discharged by enclosing handler!
      if (std::none_of(current_->effects.begin(), current_->effects.end(),
                       [&](const auto &declared) {
                         return declared.str() == effect.str() ||
                                (declared.arguments.empty() &&
                                 declared.name.str() == effect.name.str());
                       })) {
        fail("unhandled_effect",
             "unhandled algebraic effect `" + effect.str() +
                 "`; handle it with `handle ... with { ... }` or declare it in `!{...}`",
             location);
      }
      continue;
    }
    if (std::none_of(current_->effects.begin(), current_->effects.end(),
                     [&](const auto &declared) { return declared.str() == effect.str(); })) {
      fail("undeclared_effect", "call requires effect `" + effect.str() +
                                    "` in the enclosing signature", location);
    }
    capEffects.push_back(effect);
  }
  requireCapabilities(capEffects, context_, location);
}

void Validator::validateSignature(const Callable &callable) {
  const auto &declaration = *callable.declaration;
  std::unordered_set<std::string> names;
  std::unordered_set<std::string> sigLifetimes;
  const ast::ContextDeclaration *context = nullptr;
  for (const auto &parameter : declaration.parameters) {
    if (!names.insert(parameter.name).second) {
      fail("duplicate_callable_parameter", "duplicate parameter `" + parameter.name + "`",
           parameter.location);
    }
    if (parameter.isLifetimeEvidence) {
      if (parameter.name == "cx") {
        fail("invalid_lifetime_name", "lifetime parameter cannot be named `@cx`",
             parameter.location);
      }
      if (!sigLifetimes.insert(parameter.name).second) {
        fail("duplicate_lifetime", "duplicate lifetime parameter `@" + parameter.name + "`",
             parameter.location);
      }
      continue;
    }
    if (!parameter.isContextEvidence) {
      validateType(parameter.type);
      continue;
    }
    if (context || parameter.name != "cx" ||
        parameter.type.ownership != ast::OwnershipQualifier::None ||
        !parameter.type.reference.arguments.empty()) {
      fail("invalid_execution_context", "use one `@cx: context_identifier` parameter",
           parameter.location);
    }
    const auto found = contexts_.find(parameter.type.reference.name.str());
    if (found == contexts_.end()) {
      fail("unknown_execution_context", "execution context must select a declared identifier",
           parameter.location);
    }
    context = found->second;
    if (!context->name.components.empty() && context->name.components.back() == "Loop")
      fail("loop_context_as_execution", "loop contexts do not supply callable execution authority", parameter.location);
    if (callable.isKernel && (context->name.components.size() < 2 ||
                              context->name.components.front() != "Gpu")) {
      fail("kernel_execution_context", "a kernel requires a `Gpu::` execution context",
           parameter.location);
    }
  }
  for (const auto &parameter : declaration.parameters) {
    if (!parameter.isCompileTimeEvidence() && parameter.type.lifetime &&
        !sigLifetimes.contains(*parameter.type.lifetime)) {
      fail("unknown_lifetime",
           "unknown lifetime `@" + *parameter.type.lifetime + "` on parameter `" +
               parameter.name + "`",
           parameter.location);
    }
  }
  validateType(declaration.resultType, true);
  if (declaration.resultType.lifetime &&
      !sigLifetimes.contains(*declaration.resultType.lifetime)) {
    fail("unknown_lifetime",
         "unknown lifetime `@" + *declaration.resultType.lifetime + "` on return type",
         declaration.resultType.location);
  }
  std::vector<ast::TypeReference> capabilityEffects;
  for (const auto &eff : declaration.effects) {
    if (!isDeclaredEffect(eff)) capabilityEffects.push_back(eff);
  }
  requireCapabilities(capabilityEffects, context, declaration.location);
  for (const auto &clause : declaration.allowsClauses) {
    if (!context || clause.context.str() != context->identifier) {
      fail("invalid_context_requirement", "where clauses must name the selected execution context",
           clause.location);
    }
    requireCapabilities(clause.capabilities, context, clause.location);
  }
  std::unordered_map<std::string, std::unordered_set<std::string>> edges;
  for (const auto &clause : declaration.outlivesClauses) {
    if (!sigLifetimes.contains(clause.longer)) {
      fail("unknown_lifetime",
           "unknown lifetime `@" + clause.longer + "` in `" + clause.str() + "`",
           clause.location);
    }
    if (!sigLifetimes.contains(clause.shorter)) {
      fail("unknown_lifetime",
           "unknown lifetime `@" + clause.shorter + "` in `" + clause.str() + "`",
           clause.location);
    }
    if (clause.longer != clause.shorter) {
      edges[clause.longer].insert(clause.shorter);
    }
  }
  for (const auto &clause : declaration.outlivesClauses) {
    if (clause.longer == clause.shorter) continue;
    std::unordered_set<std::string> visited = {clause.shorter};
    std::vector<std::string> worklist = {clause.shorter};
    for (std::size_t i = 0; i < worklist.size(); ++i) {
      if (auto it = edges.find(worklist[i]); it != edges.end()) {
        for (const auto &next : it->second) {
          if (next == clause.longer) {
            fail("cyclic_lifetime_outlives",
                 "cyclic outlives constraint involving `@" + clause.longer +
                     "` and `@" + clause.shorter + "`",
                 clause.location);
          }
          if (visited.insert(next).second) worklist.push_back(next);
        }
      }
    }
  }
  analysis_.contexts.emplace(&declaration, context);
}

CallableAnalysis Validator::run() {
  for (const auto &context : module_.contexts) {
    contexts_.emplace(context.identifier, &context);
  }
  // Pre-seed built-in EFF-2 stdlib effects & handlers (user declarations may override).
  for (const auto &eff : getStdlibEffectRegistry().effects) {
    effects_[eff.name.str()] = &eff;
  }
  for (const auto &h : getStdlibEffectRegistry().handlers) {
    handlers_[h.name.str()] = &h;
  }
  for (const auto &eff : module_.effects) {
    effects_[eff.name.str()] = &eff;
  }
  for (const auto &h : module_.handlers) {
    handlers_[h.name.str()] = &h;
  }
  for (const auto &resource : module_.resources) {
    resources_.emplace(resource.name.str(), &resource);
    for (const auto &state : resource.states) {
      states_.emplace(resource.name.str() + "::" + state.name, &resource);
    }
    for (const auto &transition : resource.transitions) {
      const std::string name = resource.name.str() + "::" + transition.name;
      if (!transitions_.emplace(name, Transition{&resource, &transition}).second) {
        fail("duplicate_transition", "duplicate transition `" + name + "`", transition.location);
      }
    }
  }
  for (const auto &pool : module_.resourcePools) {
    resourcePools_.emplace(pool.name, &pool);
  }
  auto add = [&](const auto &declarations, bool isKernel) {
    for (const auto &declaration : declarations) {
      const std::string name = declaration.name.str();
      if (name == "gpu::global_id" || name == "gpu::thread_id" || name == "gpu::block_id" ||
          name == "gpu::block_dim" || name == "gpu::barrier" || name == "gpu::warp_barrier" ||
          name == "gpu::load" || name == "gpu::store" ||
          name.starts_with("channel::send::") || name.starts_with("channel::recv::") ||
          name.starts_with("gpu::launch::") || name == "gpu::alloc" || name == "gpu::free" ||
          name == "gpu::upload" || name == "gpu::download" || name == "gpu::wait" ||
          name == "host::alloc" || name == "host::free" || name == "host::load" ||
          name == "host::store" || name == "host::print_f32")
        fail("reserved_gpu_intrinsic", "GPU intrinsic names cannot be redeclared", declaration.location);
      if (!callables_.emplace(name, Callable{&declaration, isKernel}).second ||
          transitions_.contains(name)) {
        fail(isKernel ? "duplicate_kernel" : "duplicate_callable",
             "duplicate callable `" + name + "`", declaration.location);
      }
    }
  };
  add(module_.kernels, true);
  add(module_.procedures, false);
  for (const auto &pipeline : module_.pipelines) {
    if (callables_.contains(pipeline.name.str()) || transitions_.contains(pipeline.name.str())) {
      fail("duplicate_callable", "duplicate callable or pipeline `" + pipeline.name.str() + "`",
           pipeline.location);
    }
    add(pipeline.stages, false);
    for (const auto &stage : pipeline.stages)
      stagePipelines_.emplace(&stage, pipeline.name.str());
  }
  std::vector<const ast::CallableDeclaration *> declarations;
  for (const auto *items : {&module_.kernels, &module_.procedures}) {
    for (const auto &item : *items) declarations.push_back(&item);
  }
  for (const auto &pipeline : module_.pipelines) {
    for (const auto &stage : pipeline.stages) declarations.push_back(&stage);
  }
  // Index every signature first, including pipeline-scoped stages.
  for (const auto *declaration : declarations)
    validateSignature(callables_.at(declaration->name.str()));
  for (const auto *declaration : declarations) {
    current_ = declaration;
    isKernel_ = callables_.at(declaration->name.str()).isKernel;
    context_ = analysis_.contexts.at(current_);
    contextParameter_ = context_ ? "cx" : "";
    scopes_.clear();
    loops_.clear();
    handledEffects_.clear();
    signatureLifetimes_.clear();
    declaredLifetimes_.clear();
    autoAwaitLifetimes_.clear();
    lifetimeStack_.clear();
    outlivesEdges_.clear();
    for (const auto &parameter : declaration->parameters) {
      if (parameter.isLifetimeEvidence) {
        signatureLifetimes_.insert(parameter.name);
        declaredLifetimes_.insert(parameter.name);
      }
    }
    for (const auto &clause : declaration->outlivesClauses) {
      if (clause.longer != clause.shorter) {
        outlivesEdges_[clause.longer].insert(clause.shorter);
      }
    }
    scopes_.emplace_back();
    for (const auto &parameter : declaration->parameters) {
      if (!parameter.isCompileTimeEvidence())
        scopes_.back().emplace(parameter.name, Local{parameter.type, true});
    }
    const auto flow = block(declaration->body, false);
    if (!isVoid(declaration->resultType) && (flow & Next))
      fail("missing_return", "callable `" + declaration->name.str() +
           "` must return `" + declaration->resultType.str() + "`", declaration->location);
    popScope();
  }
  return std::move(analysis_);
}

Local &Validator::lookup(const ast::Expression &expression) {
  for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
    auto found = scope->find(expression.name.str());
    if (found != scope->end()) {
      if (!found->second.initialized) {
        fail("uninitialized_variable", "use of uninitialized variable `" + expression.name.str() + "`",
             expression.location);
      }
      if (found->second.consumed) {
        fail("consumed_resource", "use of consumed value `" + expression.name.str() + "`",
             expression.location);
      }
      return found->second;
    }
  }
  if (expression.name.str() == contextParameter_ || contexts_.contains(expression.name.str())) {
    fail("runtime_context_value", "context evidence cannot be a runtime value", expression.location);
  }
  if (declaredLifetimes_.contains(expression.name.str())) {
    fail("runtime_lifetime_value", "lifetime evidence cannot be a runtime value", expression.location);
  }
  const std::string refName = expression.name.str();
  if (refName == "resume") {
    fail("escaping_continuation",
         "`resume` continuation cannot be used as a runtime value", expression.location);
  }
  if (effects_.contains(refName) || handlers_.contains(refName) ||
      std::any_of(handledEffects_.begin(), handledEffects_.end(),
                  [&](const ActiveHandlerFrame &f) { return f.alias == refName; })) {
    fail("escaping_handler_capability",
         "handler capability `" + refName +
             "` is second-class and cannot be stored, returned, or passed as a runtime value",
         expression.location);
  }
  fail("unknown_variable", "unknown variable `" + expression.name.str() + "`", expression.location);
}

const ast::ContextDeclaration *
Validator::contextArgument(const ast::Expression &arg) {
  if (arg.kind != ast::ExpressionKind::ContextReference || !context_ ||
      arg.name.str() != contextParameter_) {
    fail("invalid_context_argument", "pass the current `@cx` as context evidence", arg.location);
  }
  ExpressionInfo info;
  info.context = context_;
  analysis_.expressions[&arg] = std::move(info);
  return context_;
}

ast::ValueType Validator::expression(const ast::Expression &expr) {
  ast::ValueType type;
  switch (expr.kind) {
  case ast::ExpressionKind::Literal:
    type = simpleType(expr.literal.kind == ast::LiteralKind::Boolean ? "bool" :
                      expr.literal.kind == ast::LiteralKind::Integer ? "i32" : "f32",
                      expr.location);
    break;
  case ast::ExpressionKind::Reference: {
    Local &local = lookup(expr);
    type = local.type;
    if (type.ownership == ast::OwnershipQualifier::Own) {
      if (local.mutableBorrowed || local.sharedBorrows > 0) {
        fail("move_while_borrowed",
             "cannot move owned value `" + expr.name.str() +
                 "` while it is actively borrowed",
             expr.location);
      }
      if (!local.asyncLoans.empty()) {
        fail("move_while_loaned",
             "cannot move owned value `" + expr.name.str() +
                 "` while an async loan in `@" +
                 local.asyncLoans.front().loanLifetime + "` is active",
             expr.location);
      }
      local.consumed = true;
    }
    break;
  }
  case ast::ExpressionKind::ContextReference:
    if (declaredLifetimes_.contains(expr.name.str())) {
      fail("runtime_lifetime_value",
           "lifetime evidence cannot be stored or returned", expr.location);
    }
    fail("runtime_context_value", "context evidence cannot be stored or returned", expr.location);
  case ast::ExpressionKind::Call:
    type = call(expr);
    break;
  case ast::ExpressionKind::Perform:
    type = performExpr(expr);
    break;
  case ast::ExpressionKind::Range:
    fail("range_outside_for", "ranges are currently supported only as for iterables", expr.location);
  case ast::ExpressionKind::Unary: {
    auto operand = expression(expr.arguments.at(0));
    const auto name = operand.reference.name.str();
    if (operand.ownership != ast::OwnershipQualifier::None ||
        (expr.op == "!" ? name != "bool" : (!isInteger(name) && !isFloating(name))) ||
        (expr.op == "-" && name.starts_with('u')))
      fail("invalid_unary_operand", "invalid operand for unary `" + expr.op + "`", expr.location);
    type = operand;
    break;
  }
  case ast::ExpressionKind::Binary: {
    const auto &left = expr.arguments.at(0), &right = expr.arguments.at(1);
    auto lhs = expression(left);
    const auto incoming = scopes_;
    auto rhs = expression(right);
    if (expr.op == "&&" || expr.op == "||") {
      auto evaluated = scopes_;
      merge({incoming, evaluated});
      if (lhs.str() != "bool" || rhs.str() != "bool")
        fail("invalid_binary_operand", "logical operators require Boolean operands", expr.location);
      type = simpleType("bool", expr.location);
      break;
    }
    if (left.kind == ast::ExpressionKind::Literal && right.kind != ast::ExpressionKind::Literal) {
      match(left, lhs, rhs);
      lhs = rhs;
    } else {
      match(right, rhs, lhs);
      rhs = lhs;
    }
    const auto name = lhs.reference.name.str();
    const bool equality = expr.op == "==" || expr.op == "!=";
    const bool ordering = expr.op == "<" || expr.op == ">" || expr.op == "<=" || expr.op == ">=";
    if (lhs.ownership != ast::OwnershipQualifier::None ||
        (!isInteger(name) && !isFloating(name) && !(equality && name == "bool")) ||
        (expr.op == "%" && !isInteger(name)))
      fail("invalid_binary_operand", "invalid operands for `" + expr.op + "`", expr.location);
    type = (equality || ordering) ? simpleType("bool", expr.location) : lhs;
    break;
  }
  }
  analysis_.expressions[&expr].type = type;
  return type;
}

void Validator::match(const ast::Expression &expr, const ast::ValueType &actual,
                      const ast::ValueType &expected, bool isReturn) {
  bool matches = actual.str() == expected.str();
  if (!matches && isBorrowQualifier(actual.ownership) &&
      actual.ownership == expected.ownership &&
      actual.reference.str() == expected.reference.str() &&
      actual.lifetime && expected.lifetime) {
    if (!outlives(*actual.lifetime, *expected.lifetime)) {
      fail(isReturn ? "escaping_view" : "lifetime_mismatch",
           isReturn
               ? ("borrowed view with lifetime `@" + *actual.lifetime +
                  "` cannot escape into return lifetime `@" +
                  *expected.lifetime + "`")
               : ("lifetime `@" + *actual.lifetime +
                  "` does not outlive required lifetime `@" +
                  *expected.lifetime + "`"),
           expr.location);
    }
    matches = true;
  } else if (!matches && actual.ownership == ast::OwnershipQualifier::Own &&
             expected.ownership == ast::OwnershipQualifier::Own &&
             actual.reference.str() == expected.reference.str() &&
             actual.lifetime && expected.lifetime &&
             *actual.lifetime != *expected.lifetime) {
    fail(isReturn ? "escaping_owned" : "lifetime_mismatch",
         "owned value in lifetime `@" + *actual.lifetime +
             "` does not match required lifetime `@" + *expected.lifetime + "`",
         expr.location);
  }
  if (expr.kind == ast::ExpressionKind::Literal) {
    validateLiteralType(expected, expr.literal);
    matches = true;
  }
  if (!matches) {
    fail("type_mismatch", "expected `" + expected.str() + "`, found `" + actual.str() + "`",
         expr.location);
  }
  analysis_.expressions.at(&expr).type = expected;
}

void Validator::merge(const std::vector<Scopes> &paths) {
  if (paths.empty()) return;
  scopes_ = paths.front();
  for (std::size_t path = 1; path < paths.size(); ++path)
    for (std::size_t depth = 0; depth < scopes_.size(); ++depth)
      for (auto &[name, local] : scopes_[depth]) {
        const auto &other = paths[path].at(depth).at(name);
        local.initialized &= other.initialized;
        local.consumed |= other.consumed;
        local.sharedBorrows = std::max(local.sharedBorrows, other.sharedBorrows);
        local.mutableBorrowed |= other.mutableBorrowed;
        for (const auto &loan : other.asyncLoans) {
          const bool exists = std::any_of(
              local.asyncLoans.begin(), local.asyncLoans.end(),
              [&](const AsyncLoan &curr) {
                return curr.loanLifetime == loan.loanLifetime &&
                       curr.isMutable == loan.isMutable;
              });
          if (!exists) local.asyncLoans.push_back(loan);
        }
      }
}

unsigned Validator::conditional(const ast::Statement &statement) {
  if (expression(*statement.expression).str() != "bool")
    fail("condition_type", "if condition must have Boolean type", statement.location);
  const auto incoming = scopes_;
  unsigned thenFlow = block(statement.statements.at(0), true);
  const auto thenState = scopes_;
  scopes_ = incoming;
  unsigned elseFlow = Next;
  if (!statement.alternative.empty()) {
    const auto &alternative = statement.alternative.front();
    elseFlow = alternative.kind == ast::StatementKind::If
        ? conditional(alternative) : block(alternative, true);
  }
  const auto elseState = scopes_;
  std::vector<Scopes> continuing;
  if (thenFlow & Next) continuing.push_back(thenState);
  if (elseFlow & Next) continuing.push_back(elseState);
  merge(continuing);
  return thenFlow | elseFlow;
}

unsigned Validator::loop(const ast::Statement &statement) {
  const auto found = contexts_.find(statement.loopContext.str());
  if (found == contexts_.end()) fail("unknown_loop_context", "loop requires a declared context identifier", statement.location);
  const auto *loopContext = found->second;
  if (loopContext->name.components.size() != 2 || loopContext->name.components.back() != "Loop" ||
      !loopContext->grants.empty() || loopContext->genericArity())
    fail("invalid_loop_context", "use a grant-free Host::Loop or Gpu::Loop context", statement.location);
  const auto domain = context_ ? context_->name.components.front() : isKernel_ ? "Gpu" : "Host";
  if (loopContext->name.components.front() != domain)
    fail("loop_context_domain", "loop context must match the callable execution domain", statement.location);
  analysis_.loopContexts.emplace(&statement, loopContext);
  const auto beforeCondition = scopes_;
  const bool isFor = statement.kind == ast::StatementKind::For;
  if (isFor) {
    const auto &variable = statement.variable;
    if (variable.name == contextParameter_)
      fail("duplicate_local_variable", "iteration variable cannot shadow the execution-context parameter", variable.location);
    validateType(variable.type);
    if (variable.type.ownership != ast::OwnershipQualifier::None)
      fail("owned_iteration_variable", "iteration variables cannot own resources", variable.location);
    const auto &iterable = *statement.expression;
    if (iterable.kind == ast::ExpressionKind::Range) {
      if (!isInteger(variable.type.reference.name.str())) fail("range_type", "range iteration requires an integer variable", variable.location);
      for (const auto &bound : iterable.arguments) match(bound, expression(bound), variable.type);
    } else {
      auto type = expression(iterable);
      if (type.ownership != ast::OwnershipQualifier::None || type.reference.name.str() != "view" ||
          type.reference.arguments.size() != 2 || type.reference.arguments[0].str() != variable.type.reference.str())
        fail("iterable_type", "for containers must be typed views with a matching element type", iterable.location);
    }
  } else if (statement.expression && expression(*statement.expression).str() != "bool") {
    fail("condition_type", "loop condition must have Boolean type", statement.location);
  }
  const auto conditionState = scopes_;
  const auto entry = isFor ? conditionState : beforeCondition;
  loops_.push_back({entry.size(), lifetimeStack_.size(), {}, {}});
  if (isFor) {
    scopes_.emplace_back();
    scopes_.back().emplace(statement.variable.name, Local{statement.variable.type, true, false, true});
  }
  const auto flow = block(statement.statements.at(0), true);
  if (isFor) scopes_.pop_back();
  auto frame = std::move(loops_.back());
  loops_.pop_back();
  auto backedges = std::move(frame.continues);
  if (flow & Next) backedges.push_back(scopes_);
  for (const auto &state : backedges)
    for (std::size_t depth = 0; depth < entry.size(); ++depth)
      for (const auto &[name, local] : entry[depth])
        if (local.type.ownership == ast::OwnershipQualifier::Own &&
            (local.consumed != state.at(depth).at(name).consumed ||
             local.initialized != state.at(depth).at(name).initialized))
          fail("loop_carried_ownership", "owned value `" + name + "` changes ownership across a loop backedge", statement.location);
  auto exits = std::move(frame.breaks);
  if (statement.kind != ast::StatementKind::Loop) exits.push_back(conditionState);
  merge(exits);
  return (exits.empty() ? 0u : static_cast<unsigned>(Next)) | (flow & Returned);
}

unsigned Validator::block(const ast::Statement &body, bool nested,
                          const std::optional<std::string> &scopeLifetime) {
  if (nested) {
    scopes_.emplace_back();
  }
  unsigned flow = Next;
  for (const auto &statement : body.statements) {
    if (!(flow & Next)) {
      fail("unreachable_statement", "statement follows an unconditional control-flow exit", statement.location);
    }
    unsigned exit = Next;
    switch (statement.kind) {
    case ast::StatementKind::Variable: {
      const auto &variable = statement.variable;
      validateType(variable.type);
      validateLifetimeInScope(variable.type);
      if (scopes_.back().contains(variable.name) || variable.name == contextParameter_ ||
          declaredLifetimes_.contains(variable.name)) {
        fail(isKernel_ ? "duplicate_kernel_variable" : "duplicate_local_variable",
             "duplicate local `" + variable.name + "`", variable.location);
      }
      // Insert before checking the initializer: self-reference must not fall
      // through to an outer binding with the same name.
      scopes_.back().emplace(variable.name, Local{variable.type, false, false, variable.isConstant});
      if (variable.initializer) {
        const auto type = expression(*variable.initializer);
        match(*variable.initializer, type, variable.type);
        auto &varLocal = scopes_.back().at(variable.name);
        varLocal.initialized = true;
        if (const auto initIt = analysis_.expressions.find(&*variable.initializer);
            initIt != analysis_.expressions.end() &&
            initIt->second.borrowSource.has_value()) {
          const std::string &rootName = *initIt->second.borrowSource;
          varLocal.borrowedFrom = rootName;
          if (Local *root = findLocal(rootName)) {
            if (variable.type.ownership == ast::OwnershipQualifier::MutView) {
              root->mutableBorrowed = true;
            } else if (variable.type.ownership == ast::OwnershipQualifier::View) {
              ++root->sharedBorrows;
            }
          }
        }
      } else if (variable.isConstant) {
        fail("uninitialized_const_variable", "const variable requires an initializer", variable.location);
      }
      break;
    }
    case ast::StatementKind::Call: {
      const auto type = expression(*statement.expression);
      if (type.ownership == ast::OwnershipQualifier::Own) {
        fail("discarded_owned_result", "bind or return an owned call result", statement.location);
      }
      break;
    }
    case ast::StatementKind::Block:
      exit = block(statement, true);
      break;
    case ast::StatementKind::LifetimeScope: {
      const std::string &life = statement.lifetimeName;
      if (life == "cx") {
        fail("invalid_lifetime_name", "lifetime scope cannot be named `@cx`",
             statement.location);
      }
      if (!declaredLifetimes_.insert(life).second) {
        fail("duplicate_lifetime", "duplicate lifetime `@" + life + "`",
             statement.location);
      }
      if (statement.autoAwait) {
        if (!statement.expression) {
          fail("invalid_context_argument", "`gpu::scope` requires `(@cx)` context evidence",
               statement.location);
        }
        contextArgument(*statement.expression);
        if (!context_ || context_->name.components.empty() ||
            context_->name.components.front() != "Host" ||
            context_->name.components.back() == "Loop") {
          fail("host_execution_context",
               "`gpu::scope` requires a Host execution context",
               statement.location);
        }
        const auto awaitGrant = simpleType("gpu_await", statement.location).reference;
        requireCapabilities({awaitGrant}, context_, statement.location);
        requireEffects({awaitGrant}, statement.location);
        autoAwaitLifetimes_.insert(life);
      }
      lifetimeStack_.push_back(life);
      exit = block(statement.statements.at(0), true, life);
      lifetimeStack_.pop_back();
      if (statement.autoAwait) {
        autoAwaitLifetimes_.erase(life);
      }
      declaredLifetimes_.erase(life);
      break;
    }
    case ast::StatementKind::Handle:
      exit = handleStmt(statement);
      break;
    case ast::StatementKind::Return:
      if (statement.expression) {
        const auto type = expression(*statement.expression);
        if (isVoid(current_->resultType)) {
          fail("unexpected_return_value", "void callables require a bare return", statement.location);
        }
        match(*statement.expression, type, current_->resultType, /*isReturn=*/true);
      } else if (!isVoid(current_->resultType)) {
        fail("missing_return_value", "return requires a value", statement.location);
      }
      for (const auto &scope : scopes_) {
        for (const auto &[name, local] : scope) {
          for (const auto &loan : local.asyncLoans) {
            if (!autoAwaitLifetimes_.contains(loan.loanLifetime)) {
              fail("active_async_loan",
                   "cannot return while buffer `" + name +
                       "` has an active async loan in unmanaged lifetime `@" +
                       loan.loanLifetime + "`",
                   statement.location);
            }
          }
        }
      }
      exit = Returned;
      break;
    case ast::StatementKind::Assignment: {
      Local *target = nullptr;
      for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
        auto found = scope->find(statement.variable.name);
        if (found != scope->end()) { target = &found->second; break; }
      }
      if (!target) fail("unknown_variable", "assignment to unknown variable `" + statement.variable.name + "`", statement.location);
      if (target->constant) fail("assignment_to_const", "cannot assign a const or iteration variable", statement.location);
      const auto name = target->type.reference.name.str();
      const auto targetType = target->type;
      if (target->type.ownership != ast::OwnershipQualifier::None ||
          (name != "bool" && !isInteger(name) && !isFloating(name)))
        fail("assignment_type", "assignment currently supports unowned scalar locals only", statement.location);
      const auto type = expression(*statement.expression);
      match(*statement.expression, type, targetType);
      for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope) {
        auto found = scope->find(statement.variable.name);
        if (found != scope->end()) { found->second.initialized = true; break; }
      }
      break;
    }
    case ast::StatementKind::If:
      exit = conditional(statement);
      break;
    case ast::StatementKind::Loop: case ast::StatementKind::For:
    case ast::StatementKind::While: case ast::StatementKind::Until:
      exit = loop(statement);
      break;
    case ast::StatementKind::Break: case ast::StatementKind::Continue: {
      if (loops_.empty()) fail("loop_control_outside_loop", "break and continue require an enclosing loop", statement.location);
      auto state = scopes_;
      // Handle lifetimes exited by breaking/continuing out of the loop body.
      for (std::size_t k = loops_.back().lifetimeDepth; k < lifetimeStack_.size(); ++k) {
        const std::string &exitedLife = lifetimeStack_[k];
        const bool isAuto = autoAwaitLifetimes_.contains(exitedLife);
        for (auto &scope : state) {
          for (auto &[name, local] : scope) {
            if (isAuto) {
              std::erase_if(local.asyncLoans, [&](const AsyncLoan &loan) {
                return loan.loanLifetime == exitedLife;
              });
            } else {
              for (const auto &loan : local.asyncLoans) {
                if (loan.loanLifetime == exitedLife) {
                  fail("active_async_loan",
                       "cannot exit unmanaged lifetime `@" + exitedLife +
                           "` via loop control while async loan on `" + name +
                           "` is still active",
                       statement.location);
                }
              }
            }
          }
        }
      }
      state.resize(loops_.back().depth);
      if (statement.kind == ast::StatementKind::Break) loops_.back().breaks.push_back(std::move(state));
      else loops_.back().continues.push_back(std::move(state));
      exit = statement.kind == ast::StatementKind::Break ? Broken : Continued;
      break;
    }
    }
    flow = (flow & ~Next) | exit;
  }
  if (nested) {
    popScope(scopeLifetime);
  }
  return flow;
}

ast::TypeReference Validator::substitute(const ast::TypeReference &type,
                                         const Bindings &bindings) const {
  if (type.arguments.empty()) {
    const auto found = bindings.find(type.name.str());
    if (found != bindings.end()) {
      return found->second;
    }
  }
  auto result = type;
  for (auto &argument : result.arguments) {
    argument = substitute(argument, bindings);
  }
  return result;
}

void Validator::infer(const ast::TypeReference &pattern,
                      const ast::TypeReference &actual,
                      const std::unordered_set<std::string> &generics,
                      Bindings &bindings, SourceLocation location) const {
  const auto name = pattern.name.str();
  if (pattern.arguments.empty() && generics.contains(name)) {
    const auto [found, inserted] = bindings.emplace(name, actual);
    if (!inserted && found->second.str() != actual.str()) {
      fail("type_mismatch", "inconsistent type argument for `" + name + "`", location);
    }
    return;
  }
  if (pattern.name.str() == actual.name.str() &&
      pattern.arguments.size() == actual.arguments.size()) {
    for (std::size_t index = 0; index < pattern.arguments.size(); ++index) {
      infer(pattern.arguments[index], actual.arguments[index], generics, bindings, location);
    }
  }
}

ast::ValueType Validator::borrowBuiltin(const ast::Expression &expr) {
  const std::string name = expr.name.str();
  const bool isMut = (name == "mut_view");
  if (expr.arguments.size() != 1) {
    fail("call_arity", "`" + name + "` requires exactly one buffer or view argument",
         expr.location);
  }
  const auto &arg = expr.arguments[0];
  if (arg.kind != ast::ExpressionKind::Reference || arg.name.components.size() != 1) {
    fail("invalid_borrow_target",
         "`" + name + "` requires a local buffer or view variable", arg.location);
  }
  Local &target = lookup(arg);
  if (target.type.ownership == ast::OwnershipQualifier::None ||
      !target.type.lifetime.has_value()) {
    fail("borrow_requires_lifetime",
         "`" + name + "` requires a lifetime-bound owned buffer or view",
         arg.location);
  }
  if (isMut && target.type.ownership == ast::OwnershipQualifier::View) {
    fail("mut_view_of_immutable_view",
         "cannot create `mut_view` from an immutable `view` `" + arg.name.str() + "`",
         expr.location);
  }
  const std::string rootName = rootBorrowedLocal(arg.name.str());
  checkBorrowConflict(rootName, isMut, expr.location);

  ast::ValueType result;
  result.location = expr.location;
  result.ownership = isMut ? ast::OwnershipQualifier::MutView
                           : ast::OwnershipQualifier::View;
  result.lifetime = target.type.lifetime;
  result.reference = target.type.reference;
  const std::string baseName = target.type.reference.name.str();
  if (baseName == "gpu::buffer") {
    result.reference.name.components = {"gpu", "span"};
  } else if (baseName == "host::buffer") {
    result.reference.name.components = {"host", "span"};
  } else if (baseName == "tpu::hbm_buffer") {
    result.reference.name.components = {"tpu", "hbm_span"};
  } else if (baseName == "tpu::vmem_tile") {
    result.reference.name.components = {"tpu", "vmem_span"};
  }

  analysis_.expressions[&arg].type = target.type;
  auto &info = analysis_.expressions[&expr];
  info.type = result;
  info.calleeKind = "borrow_view";
  info.calleeName = name;
  info.borrowSource = rootName;
  info.isMutableBorrow = isMut;
  info.lifetimeName = result.lifetime;
  if (collectingCallBorrows_) {
    activeCallBorrows_.push_back(
        CallBorrowRecord{rootName, isMut, *result.lifetime, expr.location});
  }
  return result;
}

ast::ValueType Validator::call(const ast::Expression &expr) {
  const auto name = expr.name.str();
  if (name == "resume") {
    fail("resume_outside_handler",
         "`resume(...)` is only allowed inside a handler `op` clause",
         expr.location);
  }
  if (name == "view" || name == "mut_view")
    return borrowBuiltin(expr);
  if (name == "tpu::alloc_hbm" || name == "tpu::alloc_vmem" ||
      name == "tpu::enqueue_dma" || name == "tpu::wait_dma")
    return tpuBuiltin(expr);
  if (name == "resource::construct" || name == "resource::drop" ||
      name.starts_with("resource::extract::") ||
      name.starts_with("resource::update::"))
    return resourceBuiltin(expr);
  if (name == "accumulator::init" || name == "accumulator::update" ||
      name.starts_with("accumulator::finalize::"))
    return accumulatorBuiltin(expr);
  if (name.starts_with("channel::send::") || name.starts_with("channel::recv::"))
    return channelBuiltin(expr);
  if (name.starts_with("gpu::launch::") || name == "gpu::alloc" || name == "gpu::free" ||
      name == "gpu::upload" || name == "gpu::download" ||
      name == "gpu::upload_async" || name == "gpu::download_async" ||
      name == "gpu::wait" || name == "host::alloc" || name == "host::free" ||
      name == "host::load" || name == "host::store" || name == "host::print_f32")
    return hostBuiltin(expr);
  if (expr.name.str() == "gpu::global_id" || expr.name.str() == "gpu::thread_id" ||
      expr.name.str() == "gpu::block_id" || expr.name.str() == "gpu::block_dim" ||
      expr.name.str() == "gpu::barrier" || expr.name.str() == "gpu::warp_barrier" ||
      expr.name.str() == "gpu::load" || expr.name.str() == "gpu::store")
    return gpuBuiltin(expr);
  const auto transition = transitions_.find(expr.name.str());
  if (transition != transitions_.end()) {
    return transitionCall(expr, transition->second);
  }
  auto found = callables_.find(expr.name.str());
  const auto enclosing = stagePipelines_.find(current_);
  if (expr.name.components.size() == 1 && enclosing != stagePipelines_.end()) {
    const auto scoped = callables_.find(enclosing->second + "::" + expr.name.str());
    if (scoped != callables_.end()) found = scoped;
  }
  if (found == callables_.end()) {
    fail("unknown_operation", "unknown operation `" + expr.name.str() + "`", expr.location);
  }
  if (found->second.isKernel) {
    fail("kernel_call", "kernels cannot be invoked as ordinary procedure calls", expr.location);
  }
  const auto &callee = *found->second.declaration;
  const auto stageOwner = stagePipelines_.find(&callee);
  if (stageOwner != stagePipelines_.end() &&
      (enclosing == stagePipelines_.end() || enclosing->second != stageOwner->second))
    fail("stage_call_outside_pipeline", "stage calls must stay within their pipeline", expr.location);
  if (expr.arguments.size() != callee.parameters.size()) {
    fail("call_arity", "wrong argument count for `" + expr.name.str() + "`", expr.location);
  }
  const auto *calleeContext = analysis_.contexts.at(&callee);
  if (calleeContext && calleeContext != context_) {
    fail("execution_context_mismatch", "procedure call changes execution context", expr.location);
  }
  requireEffects(callee.effects, expr.location);

  std::unordered_map<std::string, std::string> lifeBindings;
  for (std::size_t index = 0; index < expr.arguments.size(); ++index) {
    const auto &parameter = callee.parameters[index];
    if (parameter.isLifetimeEvidence) {
      lifeBindings[parameter.name] = lifetimeArgument(expr.arguments[index]);
    }
  }
  for (const auto &clause : callee.outlivesClauses) {
    const std::string actualLonger = lifeBindings.at(clause.longer);
    const std::string actualShorter = lifeBindings.at(clause.shorter);
    if (!outlives(actualLonger, actualShorter)) {
      fail("outlives_constraint_unsatisfied",
           "call to `" + callee.name.str() + "` requires `@" + actualLonger +
               " outlives @" + actualShorter + "`",
           expr.location);
    }
  }
  auto substLifetime = [&](ast::ValueType valueType) {
    if (valueType.lifetime) {
      if (auto it = lifeBindings.find(*valueType.lifetime); it != lifeBindings.end()) {
        valueType.lifetime = it->second;
      }
    }
    return valueType;
  };

  const bool prevCollecting = collectingCallBorrows_;
  auto prevBorrows = std::move(activeCallBorrows_);
  collectingCallBorrows_ = true;
  activeCallBorrows_.clear();
  try {
    for (std::size_t index = 0; index < expr.arguments.size(); ++index) {
      const auto &arg = expr.arguments[index];
      const auto &parameter = callee.parameters[index];
      if (parameter.isContextEvidence) {
        contextArgument(arg);
      } else if (parameter.isLifetimeEvidence) {
        continue;
      } else {
        const auto type = expression(arg);
        match(arg, type, substLifetime(parameter.type));
      }
    }
  } catch (...) {
    collectingCallBorrows_ = prevCollecting;
    activeCallBorrows_ = std::move(prevBorrows);
    throw;
  }
  collectingCallBorrows_ = prevCollecting;
  activeCallBorrows_ = std::move(prevBorrows);

  auto &info = analysis_.expressions[&expr];
  info.calleeName = callee.name.str();
  info.calleeKind = stageOwner == stagePipelines_.end() ? "procedure" : "stage";
  info.context = calleeContext;
  info.effects = callee.effects;
  return substLifetime(callee.resultType);
}

ast::ValueType Validator::gpuBuiltin(const ast::Expression &expr) {
  const auto name = expr.name.str();
  const bool indexQuery =
      name == "gpu::global_id" || name == "gpu::thread_id" ||
      name == "gpu::block_id" || name == "gpu::block_dim";
  const bool syncOp = name == "gpu::barrier" || name == "gpu::warp_barrier";
  const auto arity = (indexQuery || syncOp) ? 1u : name == "gpu::load" ? 3u : 4u;
  if (expr.arguments.size() != arity) fail("call_arity", "wrong argument count for `" + name + "`", expr.location);
  contextArgument(expr.arguments[0]);
  if (!context_ || context_->name.components.empty() || context_->name.components.front() != "Gpu" ||
      context_->name.components.back() == "Loop")
    fail("gpu_execution_context", "GPU intrinsics require a Gpu execution context", expr.location);
  std::vector<ast::TypeReference> effects;
  if (syncOp) {
    const std::string cap = name == "gpu::barrier" ? "gpu_barrier" : "gpu_warp_barrier";
    effects.push_back(simpleType(cap, expr.location).reference);
    requireCapabilities(effects, context_, expr.location);
    requireEffects(effects, expr.location);
  } else if (!indexQuery) {
    const auto span = expression(expr.arguments[1]);
    const std::string baseRef = span.reference.str();
    const bool validGpuSpan =
        (baseRef == "gpu::span<f32>" || baseRef == "gpu::shared_span<f32>") &&
        (span.ownership == ast::OwnershipQualifier::None ||
         span.ownership == ast::OwnershipQualifier::View ||
         span.ownership == ast::OwnershipQualifier::MutView);
    if (!validGpuSpan)
      fail("type_mismatch", "GPU memory intrinsics require gpu::span<f32> or gpu::shared_span<f32>", expr.arguments[1].location);
    if (name == "gpu::store" && span.ownership == ast::OwnershipQualifier::View)
      fail("write_to_immutable_view", "cannot `gpu::store` through an immutable `view`", expr.arguments[1].location);
    match(expr.arguments[2], expression(expr.arguments[2]), simpleType("index", expr.location));
    if (name == "gpu::store") match(expr.arguments[3], expression(expr.arguments[3]), simpleType("f32", expr.location));
    effects.push_back(simpleType(name == "gpu::load" ? "gpu_load" : "gpu_store", expr.location).reference);
    requireCapabilities(effects, context_, expr.location);
    requireEffects(effects, expr.location);
  }
  auto &info = analysis_.expressions[&expr];
  info.context = context_;
  info.calleeKind = "gpu_builtin";
  info.calleeName = name;
  info.effects = std::move(effects);
  return simpleType(indexQuery ? "index" : name == "gpu::load" ? "f32" : "void", expr.location);
}

ast::ValueType Validator::hostBuiltin(const ast::Expression &expr) {
  const auto name = expr.name.str();
  if (expr.arguments.empty()) fail("call_arity", "host intrinsic requires @cx", expr.location);
  contextArgument(expr.arguments[0]);
  if (!context_ || context_->name.components.front() != "Host" || context_->name.components.back() == "Loop")
    fail("host_execution_context", "host intrinsics require a Host execution context", expr.location);
  auto span = [&](const std::string &domain) {
    auto type = simpleType("span", expr.location);
    type.reference.name.components = {domain, "span"};
    type.reference.arguments = {simpleType("f32", expr.location).reference};
    return type;
  };
  const auto hostSpan = span("host"), gpuSpan = span("gpu");
  const auto index = simpleType("index", expr.location), real = simpleType("f32", expr.location);
  auto result = simpleType("void", expr.location);
  std::vector<ast::ValueType> inputs;
  auto grant = simpleType("host_memory", expr.location).reference;
  if (name.starts_with("gpu::launch::")) {
    const auto target = name.substr(std::string("gpu::launch::").size());
    const auto found = callables_.find(target);
    if (found != callables_.end() && found->second.isKernel) {
      const auto *selected = analysis_.contexts.at(found->second.declaration);
      if (!selected) fail("kernel_execution_context", "launched kernel must declare a GPU context", expr.location);
      grant = simpleType("gpu_launch", expr.location).reference;
      grant.arguments = {simpleType(selected->identifier, expr.location).reference};
      inputs = {index, index};
      for (const auto &parameter : found->second.declaration->parameters)
        if (!parameter.isCompileTimeEvidence()) inputs.push_back(parameter.type);
    } else {
      const auto pipeIt = std::find_if(
          module_.pipelines.begin(), module_.pipelines.end(),
          [&](const ast::PipelineDeclaration &p) { return p.name.str() == target; });
      if (pipeIt == module_.pipelines.end())
        fail("unknown_kernel", "GPU launch must name a kernel or GPU pipeline", expr.location);
      if (pipeIt->stages.empty())
        fail("pipeline_execution_context", "launched GPU pipeline requires at least one stage", expr.location);
      const ast::ContextDeclaration *selected = nullptr;
      for (const auto &stage : pipeIt->stages) {
        const auto *stCtx = analysis_.contexts.at(&stage);
        if (!stCtx || stCtx->name.components.size() < 2 ||
            stCtx->name.components.front() != "Gpu" ||
            stCtx->name.components.back() == "Loop")
          fail("pipeline_execution_context",
               "launched GPU pipeline stages must declare a Gpu execution context",
               stage.location);
        if (!selected)
          selected = stCtx;
        else if (selected != stCtx)
          fail("pipeline_execution_context",
               "launched GPU pipeline stages must share the same nominal execution context",
               stage.location);
      }
      std::size_t fusedWorkers = 0;
      std::uint64_t maxWarp = 0;
      for (const auto &sched : pipeIt->schedules) {
        fusedWorkers += sched.kernels.size();
        for (const auto &pl : sched.placements) {
          if (pl.unit == "warp") {
            std::uint64_t wFirst = 0, wLast = 0;
            (void)std::from_chars(pl.first.value.data(),
                                  pl.first.value.data() + pl.first.value.size(),
                                  wFirst);
            wLast = wFirst;
            if (pl.last) {
              (void)std::from_chars(pl.last->value.data(),
                                    pl.last->value.data() + pl.last->value.size(),
                                    wLast);
            }
            maxWarp = std::max(maxWarp, std::max(wFirst, wLast));
          }
        }
      }
      if (fusedWorkers != 1)
        fail("unsupported_pipeline_launch",
             "host GPU pipeline launch requires a single fused workgroup kernel schedule",
             expr.location);
      const std::uint64_t minThreads = (maxWarp + 1) * 32;
      const std::size_t threadsArgIdx =
          (expr.arguments.size() >= 2 &&
           expr.arguments[1].kind == ast::ExpressionKind::ContextReference)
              ? 3
              : 2;
      if (expr.arguments.size() > threadsArgIdx &&
          expr.arguments[threadsArgIdx].kind == ast::ExpressionKind::Literal &&
          expr.arguments[threadsArgIdx].literal.kind == ast::LiteralKind::Integer) {
        std::uint64_t tVal = 0;
        const auto &lit = expr.arguments[threadsArgIdx].literal.value;
        const auto [pEnd, ec] =
            std::from_chars(lit.data(), lit.data() + lit.size(), tVal);
        if (ec == std::errc{} && pEnd == lit.data() + lit.size()) {
          if (tVal < minThreads || tVal > 1024 || (tVal % 32) != 0)
            fail("invalid_pipeline_launch_bounds",
                 "GPU pipeline launch threads-per-block must be a warp multiple in [" +
                     std::to_string(minThreads) + ", 1024]",
                 expr.arguments[threadsArgIdx].location);
        }
      }
      for (const auto &edge : pipeIt->edges) {
        for (const auto &prop : edge.properties) {
          if (prop.name == "storage" && prop.str() != "gpu::shared")
            fail("unsupported_pipeline_launch",
                 "host GPU pipeline launch requires workgroup-shared (`gpu::shared`) channel edges",
                 prop.location);
        }
      }
      grant = simpleType("gpu_launch", expr.location).reference;
      grant.arguments = {simpleType(selected->identifier, expr.location).reference};
      inputs = {index, index};
      for (const auto &param : pipeIt->parameters) {
        const std::string pType = param.type.str();
        if (param.direction == ast::PipelineDirection::Output && pType == "f32") {
          inputs.push_back(gpuSpan);
        } else if (pType == "gpu::span<f32>" || pType == "index" ||
                   pType == "i32" || pType == "i64" || pType == "u64" ||
                   pType == "f32") {
          inputs.push_back(param.type);
        } else {
          fail("unsupported_pipeline_parameter",
               "launched GPU pipeline parameter `" + param.name +
                   "` must be gpu::span<f32>, index, i32, i64, u64 or f32",
               param.location);
        }
      }
    }
  } else if (name == "host::alloc" || name == "gpu::alloc") {
    if (name == "gpu::alloc") grant.name.components = {"gpu_alloc"};
    if (expr.arguments.size() == 3 &&
        expr.arguments[1].kind == ast::ExpressionKind::ContextReference) {
      const std::string life = lifetimeArgument(expr.arguments[1]);
      match(expr.arguments[2], expression(expr.arguments[2]), index);
      requireCapabilities({grant}, context_, expr.location);
      requireEffects({grant}, expr.location);
      ast::ValueType bufType = simpleType("buffer", expr.location);
      bufType.ownership = ast::OwnershipQualifier::Own;
      bufType.lifetime = life;
      bufType.reference.name.components = {
          name == "host::alloc" ? "host" : "gpu", "buffer"};
      bufType.reference.arguments = {real.reference};
      auto &info = analysis_.expressions[&expr];
      info.context = context_;
      info.calleeKind = "alloc_buffer";
      info.calleeName = name;
      info.effects = {grant};
      info.lifetimeName = life;
      return bufType;
    }
    inputs = {index};
    result = name == "host::alloc" ? hostSpan : gpuSpan;
  } else if (name == "host::free" || name == "gpu::free") {
    inputs = {name == "host::free" ? hostSpan : gpuSpan};
    if (name == "gpu::free") grant.name.components = {"gpu_free"};
  } else if (name == "host::load") {
    if (expr.arguments.size() != 3)
      fail("call_arity", "wrong argument count for `host::load`", expr.location);
    const auto spanType = expression(expr.arguments[1]);
    if (spanType.reference.str() != "host::span<f32>" ||
        spanType.ownership == ast::OwnershipQualifier::Own)
      fail("type_mismatch", "expected `host::span<f32>` or `view`/`mut_view` thereof",
           expr.arguments[1].location);
    match(expr.arguments[2], expression(expr.arguments[2]), index);
    requireCapabilities({grant}, context_, expr.location);
    requireEffects({grant}, expr.location);
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "host_builtin";
    info.calleeName = name;
    info.effects = {grant};
    return real;
  } else if (name == "host::store") {
    if (expr.arguments.size() != 4)
      fail("call_arity", "wrong argument count for `host::store`", expr.location);
    const auto spanType = expression(expr.arguments[1]);
    if (spanType.reference.str() != "host::span<f32>" ||
        spanType.ownership == ast::OwnershipQualifier::Own)
      fail("type_mismatch", "expected `host::span<f32>` or `mut_view` thereof",
           expr.arguments[1].location);
    if (spanType.ownership == ast::OwnershipQualifier::View)
      fail("write_to_immutable_view", "cannot `host::store` through an immutable `view`",
           expr.arguments[1].location);
    match(expr.arguments[2], expression(expr.arguments[2]), index);
    match(expr.arguments[3], expression(expr.arguments[3]), real);
    requireCapabilities({grant}, context_, expr.location);
    requireEffects({grant}, expr.location);
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "host_builtin";
    info.calleeName = name;
    info.effects = {grant};
    return result;
  } else if (name == "host::print_f32") {
    inputs = {real}; grant.name.components = {"host_io"};
  } else if (name == "gpu::upload" || name == "gpu::download") {
    inputs = {gpuSpan, hostSpan}; grant.name.components = {"gpu_copy"};
  } else if (name == "gpu::upload_async" || name == "gpu::download_async") {
    grant.name.components = {"gpu_copy"};
    if (expr.arguments.size() != 4)
      fail("call_arity",
           "`" + name + "` requires `(@cx, @exec; dst, src)` arguments",
           expr.location);
    const std::string loanLife = lifetimeArgument(expr.arguments[1]);
    const bool prevCollecting = collectingCallBorrows_;
    auto prevBorrows = std::move(activeCallBorrows_);
    collectingCallBorrows_ = true;
    activeCallBorrows_.clear();
    std::vector<CallBorrowRecord> recorded;
    try {
      const auto a1 = expression(expr.arguments[2]);
      const auto a2 = expression(expr.arguments[3]);
      if (name == "gpu::upload_async") {
        if (a1.ownership != ast::OwnershipQualifier::MutView ||
            a1.reference.str() != "gpu::span<f32>" || !a1.lifetime)
          fail("type_mismatch", "`gpu::upload_async` destination must be `mut_view(@life) gpu::span<f32>`",
               expr.arguments[2].location);
        if (!isBorrowQualifier(a2.ownership) ||
            a2.reference.str() != "host::span<f32>" || !a2.lifetime)
          fail("type_mismatch", "`gpu::upload_async` source must be `view(@life) host::span<f32>`",
               expr.arguments[3].location);
      } else {
        if (!isBorrowQualifier(a1.ownership) ||
            a1.reference.str() != "gpu::span<f32>" || !a1.lifetime)
          fail("type_mismatch", "`gpu::download_async` source must be `view(@life) gpu::span<f32>`",
               expr.arguments[2].location);
        if (a2.ownership != ast::OwnershipQualifier::MutView ||
            a2.reference.str() != "host::span<f32>" || !a2.lifetime)
          fail("type_mismatch", "`gpu::download_async` destination must be `mut_view(@life) host::span<f32>`",
               expr.arguments[3].location);
      }
      // Also record loans when passing pre-bound view variables directly.
      auto addDirectVarLoan = [&](const ast::Expression &argExpr,
                                  const ast::ValueType &argTy, bool isMut) {
        if (argExpr.kind == ast::ExpressionKind::Reference && argTy.lifetime) {
          const std::string rootName = rootBorrowedLocal(argExpr.name.str());
          activeCallBorrows_.push_back(
              CallBorrowRecord{rootName, isMut, *argTy.lifetime, argExpr.location});
        }
      };
      addDirectVarLoan(expr.arguments[2], a1, name == "gpu::upload_async");
      addDirectVarLoan(expr.arguments[3], a2, name == "gpu::download_async");
      recorded = std::move(activeCallBorrows_);
    } catch (...) {
      collectingCallBorrows_ = prevCollecting;
      activeCallBorrows_ = std::move(prevBorrows);
      throw;
    }
    collectingCallBorrows_ = prevCollecting;
    activeCallBorrows_ = std::move(prevBorrows);
    acquireAsyncLoans(loanLife, recorded);
    requireCapabilities({grant}, context_, expr.location);
    requireEffects({grant}, expr.location);
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "loan_acquire";
    info.calleeName = name;
    info.effects = {grant};
    info.loanLifetime = loanLife;
    for (const auto &r : recorded) info.loanedBuffers.push_back(r.rootLocal);
    return result;
  } else if (name == "gpu::wait") {
    grant.name.components = {"gpu_await"};
    if (expr.arguments.size() == 2) {
      const std::string loanLife = lifetimeArgument(expr.arguments[1]);
      releaseAsyncLoans(loanLife);
      requireCapabilities({grant}, context_, expr.location);
      requireEffects({grant}, expr.location);
      auto &info = analysis_.expressions[&expr];
      info.context = context_;
      info.calleeKind = "loan_release";
      info.calleeName = name;
      info.effects = {grant};
      info.loanLifetime = loanLife;
      return result;
    }
    releaseAsyncLoans("");
  }
  if (name.starts_with("gpu::launch::") && expr.arguments.size() >= 2 &&
      expr.arguments[1].kind == ast::ExpressionKind::ContextReference) {
    const std::string loanLife = lifetimeArgument(expr.arguments[1]);
    if (expr.arguments.size() != inputs.size() + 2)
      fail("call_arity", "wrong argument count for `" + name + "`", expr.location);
    const bool prevCollecting = collectingCallBorrows_;
    auto prevBorrows = std::move(activeCallBorrows_);
    collectingCallBorrows_ = true;
    activeCallBorrows_.clear();
    std::vector<CallBorrowRecord> recorded;
    try {
      for (size_t i = 0; i < inputs.size(); ++i) {
        const auto &argExpr = expr.arguments[i + 2];
        const auto actual = expression(argExpr);
        const auto &expected = inputs[i];
        if (isBorrowQualifier(actual.ownership) && actual.lifetime &&
            expected.ownership == ast::OwnershipQualifier::None &&
            actual.reference.str() == expected.reference.str()) {
          if (argExpr.kind == ast::ExpressionKind::Reference) {
            const std::string rootName = rootBorrowedLocal(argExpr.name.str());
            activeCallBorrows_.push_back(CallBorrowRecord{
                rootName, actual.ownership == ast::OwnershipQualifier::MutView,
                *actual.lifetime, argExpr.location});
          }
          analysis_.expressions.at(&argExpr).type = actual;
        } else if (isBorrowQualifier(actual.ownership) && actual.lifetime &&
                   isBorrowQualifier(expected.ownership)) {
          if (actual.ownership != expected.ownership ||
              actual.reference.str() != expected.reference.str()) {
            fail("type_mismatch",
                 "expected `" + expected.str() + "`, found `" + actual.str() + "`",
                 argExpr.location);
          }
          if (argExpr.kind == ast::ExpressionKind::Reference) {
            const std::string rootName = rootBorrowedLocal(argExpr.name.str());
            activeCallBorrows_.push_back(CallBorrowRecord{
                rootName, actual.ownership == ast::OwnershipQualifier::MutView,
                *actual.lifetime, argExpr.location});
          }
          analysis_.expressions.at(&argExpr).type = actual;
        } else {
          match(argExpr, actual, expected);
        }
      }
      recorded = std::move(activeCallBorrows_);
    } catch (...) {
      collectingCallBorrows_ = prevCollecting;
      activeCallBorrows_ = std::move(prevBorrows);
      throw;
    }
    collectingCallBorrows_ = prevCollecting;
    activeCallBorrows_ = std::move(prevBorrows);
    acquireAsyncLoans(loanLife, recorded);
    requireCapabilities({grant}, context_, expr.location);
    requireEffects({grant}, expr.location);
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "loan_acquire";
    info.calleeName = name;
    info.effects = {grant};
    info.loanLifetime = loanLife;
    for (const auto &r : recorded) info.loanedBuffers.push_back(r.rootLocal);
    return result;
  }
  if (expr.arguments.size() != inputs.size() + 1)
    fail("call_arity", "wrong argument count for `" + name + "`", expr.location);
  for (size_t i = 0; i < inputs.size(); ++i)
    match(expr.arguments[i + 1], expression(expr.arguments[i + 1]), inputs[i]);
  requireCapabilities({grant}, context_, expr.location);
  requireEffects({grant}, expr.location);
  auto &info = analysis_.expressions[&expr];
  info.context = context_;
  info.calleeKind = "host_builtin";
  info.calleeName = name;
  info.effects = {grant};
  return result;
}

ast::ValueType Validator::tpuBuiltin(const ast::Expression &expr) {
  const auto name = expr.name.str();
  if (expr.arguments.size() < 2)
    fail("call_arity", "TPU intrinsic `" + name + "` requires `@cx` and `@life`",
         expr.location);
  contextArgument(expr.arguments[0]);
  if (!context_ || context_->name.components.empty() ||
      context_->name.components.front() != "Tpu" ||
      context_->name.components.back() == "Loop")
    fail("tpu_execution_context", "TPU intrinsics require a `Tpu::` execution context",
         expr.location);
  const std::string life = lifetimeArgument(expr.arguments[1]);
  const auto index = simpleType("index", expr.location);
  const auto bf16 = simpleType("bf16", expr.location);
  auto result = simpleType("void", expr.location);
  if (name == "tpu::alloc_hbm" || name == "tpu::alloc_vmem") {
    if (expr.arguments.size() != 3)
      fail("call_arity", "`" + name + "` requires `(@cx, @mem; count)`", expr.location);
    match(expr.arguments[2], expression(expr.arguments[2]), index);
    ast::ValueType bufType = simpleType("buffer", expr.location);
    bufType.ownership = ast::OwnershipQualifier::Own;
    bufType.lifetime = life;
    bufType.reference.name.components = {
        "tpu", name == "tpu::alloc_hbm" ? "hbm_buffer" : "vmem_tile"};
    bufType.reference.arguments = {bf16.reference};
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "alloc_buffer";
    info.calleeName = name;
    info.lifetimeName = life;
    return bufType;
  }
  if (name == "tpu::enqueue_dma") {
    if (expr.arguments.size() != 4)
      fail("call_arity", "`tpu::enqueue_dma` requires `(@cx, @exec; src, dst)`",
           expr.location);
    ast::TypeReference grant = simpleType("dma_copy", expr.location).reference;
    ast::TypeReference hbmSpace = simpleType("hbm", expr.location).reference;
    hbmSpace.name.components = {"tpu", "hbm"};
    ast::TypeReference vmemSpace = simpleType("vmem", expr.location).reference;
    vmemSpace.name.components = {"tpu", "vmem"};
    grant.arguments = {hbmSpace, vmemSpace};

    const bool prevCollecting = collectingCallBorrows_;
    auto prevBorrows = std::move(activeCallBorrows_);
    collectingCallBorrows_ = true;
    activeCallBorrows_.clear();
    std::vector<CallBorrowRecord> recorded;
    try {
      const auto srcTy = expression(expr.arguments[2]);
      const auto dstTy = expression(expr.arguments[3]);
      if (!isBorrowQualifier(srcTy.ownership) || !srcTy.lifetime ||
          srcTy.reference.name.str() != "tpu::hbm_span")
        fail("type_mismatch",
             "`tpu::enqueue_dma` source must be `view(@life) tpu::hbm_span<...>`",
             expr.arguments[2].location);
      if (dstTy.ownership != ast::OwnershipQualifier::MutView || !dstTy.lifetime ||
          dstTy.reference.name.str() != "tpu::vmem_span")
        fail("type_mismatch",
             "`tpu::enqueue_dma` destination must be `mut_view(@life) tpu::vmem_span<...>`",
             expr.arguments[3].location);
      if (expr.arguments[2].kind == ast::ExpressionKind::Reference) {
        activeCallBorrows_.push_back(CallBorrowRecord{
            rootBorrowedLocal(expr.arguments[2].name.str()), false,
            *srcTy.lifetime, expr.arguments[2].location});
      }
      if (expr.arguments[3].kind == ast::ExpressionKind::Reference) {
        activeCallBorrows_.push_back(CallBorrowRecord{
            rootBorrowedLocal(expr.arguments[3].name.str()), true,
            *dstTy.lifetime, expr.arguments[3].location});
      }
      recorded = std::move(activeCallBorrows_);
    } catch (...) {
      collectingCallBorrows_ = prevCollecting;
      activeCallBorrows_ = std::move(prevBorrows);
      throw;
    }
    collectingCallBorrows_ = prevCollecting;
    activeCallBorrows_ = std::move(prevBorrows);
    acquireAsyncLoans(life, recorded);
    requireCapabilities({grant}, context_, expr.location);
    requireEffects({grant}, expr.location);
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "loan_acquire";
    info.calleeName = name;
    info.effects = {grant};
    info.loanLifetime = life;
    for (const auto &r : recorded) info.loanedBuffers.push_back(r.rootLocal);
    return result;
  }
  // tpu::wait_dma(@cx, @exec)
  if (expr.arguments.size() != 2)
    fail("call_arity", "`tpu::wait_dma` requires `(@cx, @exec)`", expr.location);
  ast::TypeReference grant = simpleType("await_completion", expr.location).reference;
  ast::TypeReference localDma = simpleType("LocalDma", expr.location).reference;
  localDma.name.components = {"tpu", "LocalDma"};
  grant.arguments = {localDma};
  releaseAsyncLoans(life);
  requireCapabilities({grant}, context_, expr.location);
  requireEffects({grant}, expr.location);
  auto &info = analysis_.expressions[&expr];
  info.context = context_;
  info.calleeKind = "loan_release";
  info.calleeName = name;
  info.effects = {grant};
  info.loanLifetime = life;
  return result;
}

ast::ValueType Validator::channelBuiltin(const ast::Expression &expr) {
  const auto name = expr.name.str();
  if (!stagePipelines_.contains(current_))
    fail("channel_outside_stage",
         "channel send/recv intrinsics are only valid inside pipeline stages",
         expr.location);
  const bool isSend = name.starts_with("channel::send::");
  const std::string msgName = name.substr(15);
  if (msgName.empty() || msgName.find("::") != std::string::npos)
    fail("invalid_channel_message",
         "expected `channel::send::<message>` or `channel::recv::<message>`",
         expr.location);
  if (expr.arguments.empty() ||
      expr.arguments[0].kind != ast::ExpressionKind::Reference ||
      expr.arguments[0].name.components.size() != 1)
    fail("invalid_channel_endpoint",
         "first argument to `" + name + "` must name a stage protocol endpoint parameter",
         expr.location);
  const std::string epName = expr.arguments[0].name.str();
  decltype(current_->parameters)::const_pointer epParam = nullptr;
  for (const auto &p : current_->parameters) {
    if (!p.isContextEvidence && p.name == epName) {
      epParam = &p;
      break;
    }
  }
  if (!epParam || epParam->type.reference.name.components.size() < 2 ||
      epParam->type.reference.arguments.size() != 1)
    fail("invalid_channel_endpoint",
         "`" + epName + "` is not a stage protocol endpoint parameter",
         expr.arguments[0].location);

  auto protoComps = epParam->type.reference.name.components;
  const std::string role = protoComps.back();
  protoComps.pop_back();
  const std::string protoName =
      ast::QualifiedName{protoComps, epParam->location}.str();
  const auto protoIt = std::find_if(
      module_.protocols.begin(), module_.protocols.end(),
      [&](const ast::ProtocolDeclaration &pr) {
        return pr.name.str() == protoName;
      });
  if (protoIt == module_.protocols.end())
    fail("unknown_channel_protocol",
         "unknown protocol `" + protoName + "` on stage endpoint `" + epName + "`",
         epParam->location);

  // Record endpoint expression info so AST expression map remains complete.
  analysis_.expressions[&expr.arguments[0]].type = epParam->type;

  decltype(protoIt->states.front().messages)::const_pointer matchedMsg = nullptr;
  for (const auto &st : protoIt->states) {
    for (const auto &msg : st.messages) {
      if (msg.name != msgName) continue;
      const std::string &actor = isSend ? msg.sender.name : msg.receiver.name;
      if (actor == role) {
        matchedMsg = &msg;
        break;
      }
    }
    if (matchedMsg) break;
  }
  if (!matchedMsg)
    fail("invalid_channel_message",
         "endpoint `" + epName + "` (`" + protoName + "::" + role +
             "`) has no `" + msgName + "` " + (isSend ? "send" : "receive") +
             " transition",
         expr.location);
  if (matchedMsg->payload.size() > 1)
    fail("channel_payload_arity",
         "GPU channel intrinsics support at most one payload field",
         expr.location);

  ast::ValueType result = simpleType("void", expr.location);
  if (isSend) {
    if (expr.arguments.size() != 1 + matchedMsg->payload.size())
      fail("call_arity", "wrong argument count for `" + name + "`", expr.location);
    if (matchedMsg->payload.size() == 1) {
      if (contextOnly_ && matchedMsg->payload[0].type.str() != "f32")
        fail("channel_payload_type",
             "executable GPU channel payloads must have type `f32`",
             expr.arguments[1].location);
      match(expr.arguments[1], expression(expr.arguments[1]),
            matchedMsg->payload[0].type);
    }
  } else {
    if (expr.arguments.size() != 1)
      fail("call_arity", "wrong argument count for `" + name + "`", expr.location);
    if (matchedMsg->payload.size() == 1) {
      if (contextOnly_ && matchedMsg->payload[0].type.str() != "f32")
        fail("channel_payload_type",
             "executable GPU channel payloads must have type `f32`",
             expr.location);
      result = matchedMsg->payload[0].type;
    }
  }

  auto &info = analysis_.expressions[&expr];
  info.context = context_;
  info.calleeKind = isSend ? "channel_send" : "channel_recv";
  info.calleeName = msgName;
  return result;
}

ast::ValueType Validator::resourceBuiltin(const ast::Expression &expr) {
  const std::string name = expr.name.str();
  if (expr.arguments.empty()) {
    fail("call_arity", "`" + name + "` requires `@cx` context evidence", expr.location);
  }
  contextArgument(expr.arguments[0]);

  auto resolveResourceState = [&](const ast::ValueType &handleType,
                                  SourceLocation loc)
      -> std::pair<const ast::ResourceDeclaration *,
                   const ast::ResourceStateDeclaration *> {
    if (handleType.ownership != ast::OwnershipQualifier::Own) {
      fail("type_mismatch",
           "`" + name + "` requires an owned resource handle", loc);
    }
    const std::string full = handleType.reference.name.str();
    const auto resIt = states_.find(full);
    if (resIt == states_.end()) {
      fail("type_mismatch",
           "`" + full + "` is not a declared resource state", loc);
    }
    const ast::ResourceDeclaration *res = resIt->second;
    const std::string leaf = handleType.reference.name.components.back();
    for (const auto &st : res->states) {
      if (st.name == leaf) return {res, &st};
    }
    fail("type_mismatch", "unknown state `" + leaf + "` on resource `" +
                              res->name.str() + "`",
         loc);
  };

  if (name == "resource::construct") {
    if (expr.arguments.size() < 3) {
      fail("call_arity",
           "`resource::construct` requires `(@cx; pool, slot_idx, field0, ...)`",
           expr.location);
    }
    const auto &poolArg = expr.arguments[1];
    if (poolArg.kind != ast::ExpressionKind::Reference ||
        poolArg.name.components.size() != 1) {
      fail("invalid_resource_pool",
           "`resource::construct` second argument must name a declared `pool`",
           poolArg.location);
    }
    const auto pIt = resourcePools_.find(poolArg.name.str());
    if (pIt == resourcePools_.end()) {
      fail("unknown_resource_pool",
           "unknown resource pool `" + poolArg.name.str() + "`",
           poolArg.location);
    }
    const ast::ResourcePoolDeclaration &pool = *pIt->second;
    const auto rIt = resources_.find(pool.resourceType.name.str());
    if (rIt == resources_.end() || rIt->second->states.empty()) {
      fail("unknown_resource_pool_target",
           "resource pool `" + pool.name + "` targets invalid resource",
           poolArg.location);
    }
    const ast::ResourceDeclaration &res = *rIt->second;
    const ast::ResourceStateDeclaration &entry = res.states.front();
    if (expr.arguments.size() != 3 + entry.fields.size()) {
      fail("call_arity",
           "`resource::construct` for `" + res.name.str() + "::" + entry.name +
               "` requires " + std::to_string(entry.fields.size()) +
               " field initializer(s)",
           expr.location);
    }
    analysis_.expressions[&poolArg].calleeKind = "resource_pool_ref";
    match(expr.arguments[2], expression(expr.arguments[2]),
          simpleType("index", expr.arguments[2].location));
    for (std::size_t i = 0; i < entry.fields.size(); ++i) {
      const auto &field = entry.fields[i];
      const auto &argExpr = expr.arguments[3 + i];
      const ast::ValueType actual = expression(argExpr);
      const std::string fBase = field.type.reference.name.str();
      if (fBase == "buffer" || fBase == "Buffer") {
        // Abstract tile/buffer fields accept an `f32` fill constant or a span.
        const std::string aBase = actual.reference.name.str();
        if (aBase != "f32" && aBase != "gpu::span" && aBase != "host::span" &&
            aBase != "gpu::shared_span") {
          match(argExpr, actual, simpleType("f32", argExpr.location));
        }
      } else {
        match(argExpr, actual, field.type);
      }
    }
    ast::ValueType result;
    result.location = expr.location;
    result.ownership = ast::OwnershipQualifier::Own;
    result.reference.location = expr.location;
    result.reference.name = res.name;
    result.reference.name.components.push_back(entry.name);
    result.reference.arguments = pool.resourceType.arguments;
    validateType(result);

    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "resource_construct";
    info.calleeName = name;
    info.resourcePool = pool.name;
    return result;
  }

  if (name == "resource::drop") {
    if (expr.arguments.size() != 2) {
      fail("call_arity", "`resource::drop` requires `(@cx; handle)`", expr.location);
    }
    const ast::ValueType handleType = expression(expr.arguments[1]);
    const auto [res, st] = resolveResourceState(handleType, expr.arguments[1].location);
    if (st->lifecycle != "droppable" && st->lifecycle != "terminal") {
      fail("undroppable_resource_state",
           "cannot `resource::drop` state `" + res->name.str() + "::" +
               st->name + "` (mark it `droppable state` or `terminal state`)",
           expr.location);
    }
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "resource_drop";
    info.calleeName = name;
    return simpleType("void", expr.location);
  }

  if (name.starts_with("resource::extract::")) {
    const std::string fieldName = name.substr(std::string("resource::extract::").size());
    if (expr.arguments.size() != 2 && expr.arguments.size() != 3) {
      fail("call_arity",
           "`" + name + "` requires `(@cx; handle)` or `(@cx; handle, index)`",
           expr.location);
    }
    ast::ValueType handleType;
    if (expr.arguments[1].kind == ast::ExpressionKind::Reference) {
      // Non-consuming read of the resource handle so it can still be dropped/transitioned.
      Local &local = lookup(expr.arguments[1]);
      handleType = local.type;
      analysis_.expressions[&expr.arguments[1]].type = handleType;
    } else {
      handleType = expression(expr.arguments[1]);
    }
    const auto [res, st] = resolveResourceState(handleType, expr.arguments[1].location);
    const ast::ResourceField *matchedField = nullptr;
    for (const auto &f : st->fields) {
      if (f.name == fieldName) {
        matchedField = &f;
        break;
      }
    }
    if (!matchedField) {
      fail("unknown_resource_field",
           "state `" + res->name.str() + "::" + st->name + "` has no field `" +
               fieldName + "`",
           expr.location);
    }
    if (expr.arguments.size() == 3) {
      match(expr.arguments[2], expression(expr.arguments[2]),
            simpleType("index", expr.arguments[2].location));
    }
    ast::ValueType result = matchedField->type;
    const std::string fBase = matchedField->type.reference.name.str();
    if (fBase == "buffer" || fBase == "Buffer") {
      result = simpleType("f32", expr.location);
    }
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "resource_extract";
    info.calleeName = name;
    info.resourceField = fieldName;
    return result;
  }

  if (name.starts_with("resource::update::")) {
    const std::string fieldName = name.substr(std::string("resource::update::").size());
    if (expr.arguments.size() != 3 && expr.arguments.size() != 4) {
      fail("call_arity",
           "`" + name +
               "` requires `(@cx; handle, value)` or `(@cx; handle, value, index)`",
           expr.location);
    }
    const ast::ValueType handleType = expression(expr.arguments[1]);
    const auto [res, st] = resolveResourceState(handleType, expr.arguments[1].location);
    const ast::ResourceField *matchedField = nullptr;
    for (const auto &f : st->fields) {
      if (f.name == fieldName) {
        matchedField = &f;
        break;
      }
    }
    if (!matchedField) {
      fail("unknown_resource_field",
           "state `" + res->name.str() + "::" + st->name + "` has no field `" +
               fieldName + "`",
           expr.location);
    }
    ast::ValueType expectedVal = matchedField->type;
    const std::string fBase = matchedField->type.reference.name.str();
    if (fBase == "buffer" || fBase == "Buffer") {
      expectedVal = simpleType("f32", expr.arguments[2].location);
    }
    match(expr.arguments[2], expression(expr.arguments[2]), expectedVal);
    if (expr.arguments.size() == 4) {
      match(expr.arguments[3], expression(expr.arguments[3]),
            simpleType("index", expr.arguments[3].location));
    }
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "resource_update";
    info.calleeName = name;
    info.resourceField = fieldName;
    return handleType;
  }

  fail("unknown_operation", "unknown resource operation `" + name + "`", expr.location);
}

ast::ValueType Validator::accumulatorBuiltin(const ast::Expression &expr) {
  const std::string name = expr.name.str();
  if (expr.arguments.empty()) {
    fail("call_arity", "`" + name + "` requires `@cx` context evidence", expr.location);
  }
  contextArgument(expr.arguments[0]);

  auto resolveAccum = [&](const ast::ValueType &handleType, SourceLocation loc)
      -> std::tuple<const ast::ResourceDeclaration *,
                    const ast::ResourceStateDeclaration *,
                    const ast::ResourceAccumulatorDeclaration *> {
    if (handleType.ownership != ast::OwnershipQualifier::Own) {
      fail("type_mismatch",
           "`" + name + "` requires an owned accumulator resource handle", loc);
    }
    const std::string full = handleType.reference.name.str();
    const auto resIt = states_.find(full);
    if (resIt == states_.end()) {
      fail("type_mismatch", "`" + full + "` is not a declared resource state", loc);
    }
    const ast::ResourceDeclaration *res = resIt->second;
    const std::string leaf = handleType.reference.name.components.back();
    const ast::ResourceStateDeclaration *st = nullptr;
    for (const auto &s : res->states) {
      if (s.name == leaf) {
        st = &s;
        break;
      }
    }
    const ast::ResourceAccumulatorDeclaration *acc = nullptr;
    for (const auto &a : res->accumulators) {
      if (a.stateName == leaf) {
        acc = &a;
        break;
      }
    }
    if (!st || !acc) {
      fail("not_an_accumulator_state",
           "state `" + full + "` does not declare an `accumulator` annotation",
           loc);
    }
    return {res, st, acc};
  };

  if (name == "accumulator::init") {
    if (expr.arguments.size() != 2) {
      fail("call_arity", "`accumulator::init` requires `(@cx; handle)`", expr.location);
    }
    const ast::ValueType handleType = expression(expr.arguments[1]);
    const auto [res, st, acc] = resolveAccum(handleType, expr.arguments[1].location);
    (void)res;
    (void)st;
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "accumulator_init";
    info.calleeName = name;
    info.accumulatorScope = acc->scope.str();
    info.accumulatorOp = acc->op.empty() ? "add" : acc->op;
    return handleType;
  }

  if (name == "accumulator::update") {
    if (expr.arguments.size() != 3) {
      fail("call_arity", "`accumulator::update` requires `(@cx; handle, delta)`",
           expr.location);
    }
    const ast::ValueType handleType = expression(expr.arguments[1]);
    const auto [res, st, acc] = resolveAccum(handleType, expr.arguments[1].location);
    (void)res;
    (void)st;
    (void)acc;
    const ast::ValueType deltaType = expression(expr.arguments[2]);
    const std::string dName = deltaType.reference.name.str();
    if (deltaType.ownership != ast::OwnershipQualifier::None ||
        (!isInteger(dName) && !isFloating(dName))) {
      fail("type_mismatch",
           "`accumulator::update` delta must be a scalar numeric value",
           expr.arguments[2].location);
    }
    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "accumulator_update";
    info.calleeName = name;
    return handleType;
  }

  if (name.starts_with("accumulator::finalize::")) {
    const std::string targetState =
        name.substr(std::string("accumulator::finalize::").size());
    if (expr.arguments.size() != 2) {
      fail("call_arity", "`" + name + "` requires `(@cx; handle)`", expr.location);
    }
    const ast::ValueType handleType = expression(expr.arguments[1]);
    const auto [res, st, acc] = resolveAccum(handleType, expr.arguments[1].location);
    (void)st;
    const bool foundTarget = std::any_of(
        res->states.begin(), res->states.end(),
        [&](const ast::ResourceStateDeclaration &s) { return s.name == targetState; });
    if (!foundTarget) {
      fail("unknown_resource_state",
           "resource `" + res->name.str() + "` has no target state `" +
               targetState + "`",
           expr.location);
    }
    ast::ValueType result = handleType;
    result.location = expr.location;
    result.reference.name = res->name;
    result.reference.name.components.push_back(targetState);
    validateType(result);

    auto &info = analysis_.expressions[&expr];
    info.context = context_;
    info.calleeKind = "accumulator_finalize";
    info.calleeName = name;
    info.accumulatorScope = acc->scope.str();
    info.accumulatorOp = acc->op.empty() ? "add" : acc->op;
    return result;
  }

  fail("unknown_operation", "unknown accumulator operation `" + name + "`", expr.location);
}

ast::ValueType Validator::performExpr(const ast::Expression &expr) {
  if (expr.name.components.size() < 2) {
    fail("invalid_perform_target",
         "`perform` requires a qualified `Effect::operation` target",
         expr.location);
  }
  const std::string opName = expr.name.components.back();
  ast::QualifiedName effQName = expr.name;
  effQName.components.pop_back();
  const std::string targetName = effQName.str();

  const ActiveHandlerFrame *activeFrame = nullptr;
  for (auto it = handledEffects_.rbegin(); it != handledEffects_.rend(); ++it) {
    if (it->alias == targetName || it->effect->name.str() == targetName) {
      activeFrame = &*it;
      break;
    }
  }

  const ast::EffectDeclaration *effDecl = nullptr;
  ast::TypeReference effRef;
  effRef.location = expr.location;
  Bindings genericBindings;
  std::unordered_map<std::string, std::string> lifetimeBindings;

  if (activeFrame) {
    effDecl = activeFrame->effect;
    effRef = activeFrame->handledEffectRef;
    lifetimeBindings = activeFrame->lifetimeBindings;
    for (std::size_t i = 0; i < effDecl->genericParameters.size() &&
                            i < effRef.arguments.size(); ++i) {
      genericBindings[effDecl->genericParameters[i].name] = effRef.arguments[i];
    }
  } else {
    const auto it = effects_.find(targetName);
    if (it == effects_.end()) {
      fail("unknown_effect",
           "unknown effect or handler alias `" + targetName + "` in `perform`",
           expr.location);
    }
    effDecl = it->second;
    effRef.name = effDecl->name;
    // Check that this unhandled effect is declared in the enclosing signature's `!{...}` row!
    bool declaredInRow = false;
    for (const auto &declEff : current_->effects) {
      if (declEff.name.str() == effDecl->name.str()) {
        declaredInRow = true;
        effRef = declEff;
        for (std::size_t i = 0; i < effDecl->genericParameters.size() &&
                                i < declEff.arguments.size(); ++i) {
          genericBindings[effDecl->genericParameters[i].name] = declEff.arguments[i];
        }
        break;
      }
    }
    if (!declaredInRow && !contextOnly_) {
      fail("unhandled_effect",
           "unhandled algebraic effect `" + effDecl->name.str() +
               "` performed by `" + expr.name.str() +
               "`; wrap in `handle ... with { ... }` or declare `" +
               effDecl->name.str() + "` in `!{...}`",
           expr.location);
    }
  }

  // Built-in EFF-2 `GpuExec` operations under `StructuredStream`: enforce full
  // MEM-0 async-loan checking (`@mem outlives @exec`), kernel signature matching,
  // and capability grants (`gpu_copy`, `gpu_launch<K>`, `gpu_await`).
  if (activeFrame && activeFrame->isBuiltinStdlib &&
      activeFrame->builtinHandlerName == "StructuredStream" &&
      effDecl->name.str() == "GpuExec") {
    const std::string loanLife = activeFrame->lifetimeBindings.at("exec");
    if (opName == "sync") {
      if (!expr.arguments.empty()) {
        fail("call_arity", "`GpuExec::sync()` takes no arguments", expr.location);
      }
      const auto awaitGrant = simpleType("gpu_await", expr.location).reference;
      releaseAsyncLoans(loanLife);
      requireCapabilities({awaitGrant}, context_, expr.location);
      requireEffects({awaitGrant}, expr.location);
      auto &info = analysis_.expressions[&expr];
      info.context = context_;
      info.calleeKind = "loan_release";
      info.calleeName = "gpu::wait";
      info.effects = {awaitGrant};
      info.loanLifetime = loanLife;
      return simpleType("void", expr.location);
    }
    if (opName == "upload" || opName == "download") {
      if (expr.arguments.size() != 2) {
        fail("call_arity", "`GpuExec::" + opName + "` requires `(dst, src)`", expr.location);
      }
      const auto copyGrant = simpleType("gpu_copy", expr.location).reference;
      const auto f32 = simpleType("f32", expr.location);
      auto gpuSpan = simpleType("span", expr.location);
      gpuSpan.reference.name.components = {"gpu", "span"};
      gpuSpan.reference.arguments = {f32.reference};
      auto hostSpan = simpleType("span", expr.location);
      hostSpan.reference.name.components = {"host", "span"};
      hostSpan.reference.arguments = {f32.reference};

      const bool prevCollecting = collectingCallBorrows_;
      auto prevBorrows = std::move(activeCallBorrows_);
      collectingCallBorrows_ = true;
      activeCallBorrows_.clear();
      std::vector<CallBorrowRecord> recorded;
      try {
        const auto a0 = expression(expr.arguments[0]);
        const auto a1 = expression(expr.arguments[1]);
        auto checkSpanArg = [&](const ast::Expression &argE, const ast::ValueType &act,
                                const ast::ValueType &expSpan, bool mustBeMut) {
          if (!isBorrowQualifier(act.ownership) || !act.lifetime ||
              act.reference.str() != expSpan.reference.str()) {
            fail("type_mismatch",
                 "`GpuExec::" + opName + "` requires lifetime-bound `" +
                     expSpan.reference.str() + "` view",
                 argE.location);
          }
          if (mustBeMut && act.ownership != ast::OwnershipQualifier::MutView) {
            fail("write_to_immutable_view",
                 "`GpuExec::" + opName + "` destination must be `mut_view(...)`",
                 argE.location);
          }
          if (argE.kind == ast::ExpressionKind::Reference) {
            activeCallBorrows_.push_back(CallBorrowRecord{
                rootBorrowedLocal(argE.name.str()),
                act.ownership == ast::OwnershipQualifier::MutView,
                *act.lifetime, argE.location});
          }
          analysis_.expressions.at(&argE).type = act;
        };
        if (opName == "upload") {
          checkSpanArg(expr.arguments[0], a0, gpuSpan, true);
          checkSpanArg(expr.arguments[1], a1, hostSpan, false);
        } else {
          checkSpanArg(expr.arguments[0], a0, gpuSpan, false);
          checkSpanArg(expr.arguments[1], a1, hostSpan, true);
        }
        recorded = std::move(activeCallBorrows_);
      } catch (...) {
        collectingCallBorrows_ = prevCollecting;
        activeCallBorrows_ = std::move(prevBorrows);
        throw;
      }
      collectingCallBorrows_ = prevCollecting;
      activeCallBorrows_ = std::move(prevBorrows);
      acquireAsyncLoans(loanLife, recorded);
      requireCapabilities({copyGrant}, context_, expr.location);
      requireEffects({copyGrant}, expr.location);
      auto &info = analysis_.expressions[&expr];
      info.context = context_;
      info.calleeKind = "loan_acquire";
      info.calleeName = opName == "upload" ? "gpu::upload" : "gpu::download";
      info.effects = {copyGrant};
      info.loanLifetime = loanLife;
      for (const auto &r : recorded) info.loanedBuffers.push_back(r.rootLocal);
      return simpleType("void", expr.location);
    }
    if (opName == "launch") {
      if (expr.typeArguments.size() != 1) {
        fail("type_arity", "`GpuExec::launch<KernelName>(...)` requires one kernel name", expr.location);
      }
      const std::string kernelName = expr.typeArguments.front().str();
      const auto kIt = callables_.find(kernelName);
      const ast::ContextDeclaration *targetContext = nullptr;
      std::vector<ast::ValueType> inputs = {simpleType("index", expr.location),
                                            simpleType("index", expr.location)};
      if (kIt != callables_.end() && kIt->second.isKernel) {
        const auto &target = *kIt->second.declaration;
        targetContext = analysis_.contexts.at(&target);
        if (!targetContext) {
          fail("kernel_execution_context", "launched kernel requires a GPU execution context", expr.location);
        }
        for (const auto &p : target.parameters) {
          if (!p.isCompileTimeEvidence()) inputs.push_back(p.type);
        }
      } else {
        const auto pipeIt = std::find_if(
            module_.pipelines.begin(), module_.pipelines.end(),
            [&](const ast::PipelineDeclaration &p) { return p.name.str() == kernelName; });
        if (pipeIt == module_.pipelines.end()) {
          fail("unknown_launch_target", "unknown kernel or pipeline `" + kernelName + "` in `GpuExec::launch`", expr.location);
        }
        if (pipeIt->stages.empty()) {
          fail("pipeline_execution_context", "launched GPU pipeline requires at least one stage", expr.location);
        }
        for (const auto &stage : pipeIt->stages) {
          const auto *stCtx = analysis_.contexts.at(&stage);
          if (!stCtx || stCtx->name.components.size() < 2 ||
              stCtx->name.components.front() != "Gpu" ||
              stCtx->name.components.back() == "Loop") {
            fail("pipeline_execution_context",
                 "launched GPU pipeline stages must declare a Gpu execution context",
                 stage.location);
          }
          if (!targetContext) {
            targetContext = stCtx;
          } else if (targetContext != stCtx) {
            fail("pipeline_execution_context",
                 "launched GPU pipeline stages must share the same nominal execution context",
                 stage.location);
          }
        }
        std::size_t fusedWorkers = 0;
        std::uint64_t maxWarp = 0;
        for (const auto &sched : pipeIt->schedules) {
          fusedWorkers += sched.kernels.size();
          for (const auto &pl : sched.placements) {
            if (pl.unit == "warp") {
              std::uint64_t wFirst = 0, wLast = 0;
              (void)std::from_chars(pl.first.value.data(),
                                    pl.first.value.data() + pl.first.value.size(),
                                    wFirst);
              wLast = wFirst;
              if (pl.last) {
                (void)std::from_chars(pl.last->value.data(),
                                      pl.last->value.data() + pl.last->value.size(),
                                      wLast);
              }
              maxWarp = std::max(maxWarp, std::max(wFirst, wLast));
            }
          }
        }
        if (fusedWorkers != 1) {
          fail("unsupported_pipeline_launch",
               "host GPU pipeline launch requires a single fused workgroup kernel schedule",
               expr.location);
        }
        const std::uint64_t minThreads = (maxWarp + 1) * 32;
        if (expr.arguments.size() >= 2 &&
            expr.arguments[1].kind == ast::ExpressionKind::Literal &&
            expr.arguments[1].literal.kind == ast::LiteralKind::Integer) {
          std::uint64_t tVal = 0;
          const auto &lit = expr.arguments[1].literal.value;
          const auto [pEnd, ec] =
              std::from_chars(lit.data(), lit.data() + lit.size(), tVal);
          if (ec == std::errc{} && pEnd == lit.data() + lit.size()) {
            if (tVal < minThreads || tVal > 1024 || (tVal % 32) != 0) {
              fail("invalid_pipeline_launch_bounds",
                   "GPU pipeline launch threads-per-block must be a warp multiple in [" +
                       std::to_string(minThreads) + ", 1024]",
                   expr.arguments[1].location);
            }
          }
        }
        for (const auto &edge : pipeIt->edges) {
          for (const auto &prop : edge.properties) {
            if (prop.name == "storage" && prop.str() != "gpu::shared") {
              fail("unsupported_pipeline_launch",
                   "host GPU pipeline launch requires workgroup-shared (`gpu::shared`) channel edges",
                   prop.location);
            }
          }
        }
        auto gpuSpan = simpleType("span", expr.location);
        gpuSpan.reference.name.components = {"gpu", "span"};
        gpuSpan.reference.arguments = {simpleType("f32", expr.location).reference};
        for (const auto &param : pipeIt->parameters) {
          const std::string pType = param.type.str();
          if (param.direction == ast::PipelineDirection::Output && pType == "f32") {
            inputs.push_back(gpuSpan);
          } else if (pType == "gpu::span<f32>" || pType == "index" ||
                     pType == "i32" || pType == "i64" || pType == "u64" ||
                     pType == "f32") {
            inputs.push_back(param.type);
          } else {
            fail("unsupported_pipeline_parameter",
                 "launched GPU pipeline parameter `" + param.name +
                     "` must be gpu::span<f32>, index, i32, i64, u64 or f32",
                 param.location);
          }
        }
      }
      if (expr.arguments.size() != inputs.size()) {
        fail("call_arity", "wrong argument count for `GpuExec::launch<" + kernelName + ">`", expr.location);
      }
      ast::TypeReference launchGrant = simpleType("gpu_launch", expr.location).reference;
      launchGrant.arguments.push_back(simpleType(targetContext->identifier, expr.location).reference);

      const bool prevCollecting = collectingCallBorrows_;
      auto prevBorrows = std::move(activeCallBorrows_);
      collectingCallBorrows_ = true;
      activeCallBorrows_.clear();
      std::vector<CallBorrowRecord> recorded;
      try {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
          const auto &argExpr = expr.arguments[i];
          const auto actual = expression(argExpr);
          const auto &expected = inputs[i];
          if (expected.reference.name.str() == "gpu::span") {
            if (!isBorrowQualifier(actual.ownership) || !actual.lifetime ||
                actual.reference.str() != expected.reference.str()) {
              fail("type_mismatch",
                   "`GpuExec::launch` GPU span arguments must be `view(...)` or `mut_view(...)`",
                   argExpr.location);
            }
            if (argExpr.kind == ast::ExpressionKind::Reference) {
              activeCallBorrows_.push_back(CallBorrowRecord{
                  rootBorrowedLocal(argExpr.name.str()),
                  actual.ownership == ast::OwnershipQualifier::MutView,
                  *actual.lifetime, argExpr.location});
            }
            analysis_.expressions.at(&argExpr).type = actual;
          } else {
            match(argExpr, actual, expected);
          }
        }
        recorded = std::move(activeCallBorrows_);
      } catch (...) {
        collectingCallBorrows_ = prevCollecting;
        activeCallBorrows_ = std::move(prevBorrows);
        throw;
      }
      collectingCallBorrows_ = prevCollecting;
      activeCallBorrows_ = std::move(prevBorrows);
      acquireAsyncLoans(loanLife, recorded);
      requireCapabilities({launchGrant}, context_, expr.location);
      requireEffects({launchGrant}, expr.location);
      auto &info = analysis_.expressions[&expr];
      info.context = context_;
      info.calleeKind = "loan_acquire";
      info.calleeName = "gpu::launch::" + kernelName;
      info.effects = {launchGrant};
      info.loanLifetime = loanLife;
      for (const auto &r : recorded) info.loanedBuffers.push_back(r.rootLocal);
      return simpleType("void", expr.location);
    }
  }

  const ast::EffectOperationDeclaration *opDecl = nullptr;
  for (const auto &candidate : effDecl->operations) {
    if (candidate.name == opName) {
      opDecl = &candidate;
      break;
    }
  }
  if (!opDecl) {
    fail("unknown_effect_operation",
         "effect `" + effDecl->name.str() + "` has no operation `" + opName + "`",
         expr.location);
  }
  if (!expr.typeArguments.empty() &&
      expr.typeArguments.size() != opDecl->genericParameters.size()) {
    fail("type_arity",
         "wrong generic type argument count for `perform " + expr.name.str() + "`",
         expr.location);
  }
  for (std::size_t i = 0; i < expr.typeArguments.size(); ++i) {
    genericBindings[opDecl->genericParameters[i].name] = expr.typeArguments[i];
  }
  if (expr.arguments.size() != opDecl->parameters.size()) {
    fail("call_arity",
         "wrong argument count for `perform " + expr.name.str() + "`",
         expr.location);
  }

  auto resolveType = [&](const ast::ValueType &pattern) {
    ast::ValueType out = pattern;
    out.location = expr.location;
    out.reference = substitute(pattern.reference, genericBindings);
    if (out.lifetime) {
      if (auto lIt = lifetimeBindings.find(*out.lifetime);
          lIt != lifetimeBindings.end()) {
        out.lifetime = lIt->second;
      }
    }
    // Normalize canonical `buffer<T, space>` to concrete buffer types when space is known.
    if (out.reference.name.str() == "buffer" && out.reference.arguments.size() == 2) {
      const std::string sp = out.reference.arguments[1].str();
      if (sp == "gpu::global" || sp == "gpu") {
        out.reference.name.components = {"gpu", "buffer"};
        out.reference.arguments.pop_back();
      } else if (sp == "host" || sp == "host::memory") {
        out.reference.name.components = {"host", "buffer"};
        out.reference.arguments.pop_back();
      } else if (sp == "tpu::hbm") {
        out.reference.name.components = {"tpu", "hbm_buffer"};
        out.reference.arguments.pop_back();
      } else if (sp == "tpu::vmem") {
        out.reference.name.components = {"tpu", "vmem_tile"};
        out.reference.arguments.pop_back();
      }
    }
    return out;
  };

  for (std::size_t i = 0; i < expr.arguments.size(); ++i) {
    const ast::ValueType actual = expression(expr.arguments[i]);
    const ast::ValueType expected = resolveType(opDecl->parameters[i].type);
    if (expected.reference.name.str() != "Type") {
      match(expr.arguments[i], actual, expected);
    }
  }

  const ast::ValueType result = resolveType(opDecl->resultType);
  auto &info = analysis_.expressions[&expr];
  info.context = context_;
  info.calleeKind = "perform";
  info.calleeName = effDecl->name.str() + "::" + opName;
  info.effects = {effRef};
  info.lifetimeName = result.lifetime;
  return result;
}

unsigned Validator::handleStmt(const ast::Statement &statement) {
  if (statement.handlerBindings.empty()) {
    fail("empty_handle_with",
         "`handle ... with { ... }` requires at least one handler binding",
         statement.location);
  }
  const bool hasLifetime = !statement.lifetimeName.empty();
  const std::string &life = statement.lifetimeName;
  if (hasLifetime) {
    if (life == "cx") {
      fail("invalid_lifetime_name", "handle lifetime cannot be named `@cx`",
           statement.location);
    }
    if (!declaredLifetimes_.insert(life).second) {
      fail("duplicate_lifetime", "duplicate lifetime `@" + life + "`",
           statement.location);
    }
    lifetimeStack_.push_back(life);
  }

  const std::size_t savedFrames = handledEffects_.size();
  std::unordered_set<std::string> seenAliases;
  std::vector<std::string> addedAutoAwaits;
  unsigned exit = Next;
  auto isBuiltinHandlerPtr = [](const ast::HandlerDeclaration *ptr) {
    for (const auto &bh : getStdlibEffectRegistry().handlers) {
      if (&bh == ptr) return true;
    }
    return false;
  };
  try {
    for (const ast::HandlerBinding &binding : statement.handlerBindings) {
      if (!seenAliases.insert(binding.effectAlias).second) {
        fail("duplicate_handler_binding",
             "duplicate handler binding for `" + binding.effectAlias + "`",
             binding.location);
      }
      const auto hIt = handlers_.find(binding.handlerName.str());
      if (hIt == handlers_.end()) {
        fail("unknown_handler",
             "unknown handler `" + binding.handlerName.str() + "`",
             binding.location);
      }
      const ast::HandlerDeclaration &handler = *hIt->second;
      const bool builtin = isBuiltinHandlerPtr(&handler);
      const std::string hName = handler.name.str();
      if (binding.arguments.size() != handler.parameters.size()) {
        fail("call_arity",
             "wrong argument count for handler `" + hName + "`",
             binding.location);
      }
      const std::string allocSpace =
          (builtin && isBuiltinAllocatorHandler(hName))
              ? resolveStdlibAllocatorSpace(binding)
              : "";
      std::unordered_map<std::string, std::string> paramLifetimes;
      for (std::size_t i = 0; i < handler.parameters.size(); ++i) {
        const auto &param = handler.parameters[i];
        const auto &arg = binding.arguments[i];
        if (param.isLifetimeEvidence) {
          paramLifetimes[param.name] = lifetimeArgument(arg);
        } else if (param.isContextEvidence) {
          const auto *cx = contextArgument(arg);
          const std::string reqName = param.type.reference.name.str();
          if (reqName != cx->identifier && reqName != cx->name.str() &&
              reqName != "Context") {
            fail("execution_context_mismatch",
                 "handler `" + hName + "` requires context `" +
                     reqName + "`, got `" + cx->identifier + "`",
                 arg.location);
          }
        } else if (builtin && hName == "PreallocatedRingPool") {
          const auto actual = expression(arg);
          const std::string expectedSpan =
              allocSpace == "host" ? "host::span<f32>" : "gpu::span<f32>";
          if (actual.ownership != ast::OwnershipQualifier::MutView ||
              !actual.lifetime || actual.reference.str() != expectedSpan) {
            fail("type_mismatch",
                 "`PreallocatedRingPool` backing argument must be `mut_view(@outer) " +
                     expectedSpan + "`",
                 arg.location);
          }
          const std::string &memLife = paramLifetimes.at("mem");
          if (!outlives(*actual.lifetime, memLife)) {
            fail("lifetime_mismatch",
                 "`PreallocatedRingPool` backing buffer lifetime `@" +
                     *actual.lifetime + "` must outlive pool lifetime `@" +
                     memLife + "`",
                 arg.location);
          }
          analysis_.expressions.at(&arg).type = actual;
        } else if (builtin && isBuiltinComputeOrChannelHandler(hName) &&
                   (param.type.reference.str() == "host::span<f32>" ||
                    param.type.reference.str() == "gpu::span<f32>")) {
          const auto actual = expression(arg);
          if (actual.reference.str() != param.type.reference.str()) {
            fail("type_mismatch",
                 "expected `" + param.type.reference.str() + "`, found `" +
                     actual.str() + "`",
                 arg.location);
          }
          if ((param.name == "dst" || param.name == "buf") &&
              actual.ownership == ast::OwnershipQualifier::View) {
            fail("write_to_immutable_view",
                 "handler `" + hName + "` output parameter `" + param.name +
                     "` requires `mut_view(...)`",
                 arg.location);
          }
          analysis_.expressions.at(&arg).type = actual;
        } else {
          match(arg, expression(arg), param.type);
        }
      }
      for (const auto &clause : handler.outlivesClauses) {
        const std::string &l = paramLifetimes.at(clause.longer);
        const std::string &s = paramLifetimes.at(clause.shorter);
        if (!outlives(l, s)) {
          fail("lifetime_mismatch",
               "handler `" + hName + "` requires `@" + l +
                   " outlives @" + s + "`",
               binding.location);
        }
      }
      if (builtin && isBuiltinAllocatorHandler(hName)) {
        std::vector<ast::TypeReference> caps;
        if (hName == "ScopedDropArena" || hName == "StaticSlabArena") {
          if (allocSpace == "host") {
            caps.push_back(simpleType("host_memory", binding.location).reference);
          } else {
            caps.push_back(simpleType("gpu_alloc", binding.location).reference);
            caps.push_back(simpleType("gpu_free", binding.location).reference);
          }
        } else if (hName == "PreallocatedRingPool") {
          caps.push_back(simpleType(allocSpace == "host" ? "host_memory" : "gpu_alloc",
                                    binding.location)
                             .reference);
        }
        // `PeakMemoryDryRun` intentionally requires zero GPU alloc/free grants!
        if (!caps.empty()) {
          requireCapabilities(caps, context_, binding.location);
          requireEffects(caps, binding.location);
        }
      } else {
        for (const auto &clause : handler.allowsClauses) {
          requireCapabilities(clause.capabilities, context_, binding.location);
          requireEffects(clause.capabilities, binding.location);
        }
      }

      const auto effIt = effects_.find(handler.handledEffect.name.str());
      if (effIt == effects_.end()) {
        fail("unknown_effect",
             "handler `" + hName + "` handles unknown effect `" +
                 handler.handledEffect.name.str() + "`",
             binding.location);
      }
      const ast::EffectDeclaration *effDecl = effIt->second;
      ActiveHandlerFrame frame;
      frame.alias = binding.effectAlias;
      frame.effect = effDecl;
      frame.handledEffectRef = handler.handledEffect;
      frame.isBuiltinStdlib = builtin;
      frame.builtinHandlerName = hName;
      if (builtin && isBuiltinAllocatorHandler(hName)) {
        ast::TypeReference spRef;
        spRef.location = binding.location;
        if (allocSpace == "host") {
          spRef.name = {{"host"}, binding.location};
        } else {
          spRef.name = {{"gpu", "global"}, binding.location};
        }
        frame.handledEffectRef.arguments = {std::move(spRef)};
      }
      for (std::size_t i = 0; i < effDecl->lifetimeParameters.size() &&
                              i < handler.handledLifetimes.size(); ++i) {
        const std::string &handlerLifeParam = handler.handledLifetimes[i];
        if (auto pIt = paramLifetimes.find(handlerLifeParam);
            pIt != paramLifetimes.end()) {
          frame.lifetimeBindings[effDecl->lifetimeParameters[i].name] = pIt->second;
        }
      }
      if (builtin && hName == "StructuredStream") {
        if (auto lIt = frame.lifetimeBindings.find("exec");
            lIt != frame.lifetimeBindings.end()) {
          if (autoAwaitLifetimes_.insert(lIt->second).second) {
            addedAutoAwaits.push_back(lIt->second);
          }
        }
      }
      handledEffects_.push_back(std::move(frame));
    }

    const std::optional<std::string> optLife =
        hasLifetime ? std::optional<std::string>(life) : std::nullopt;
    exit = block(statement.statements.at(0), true, optLife);
  } catch (...) {
    for (const auto &al : addedAutoAwaits) autoAwaitLifetimes_.erase(al);
    handledEffects_.resize(savedFrames);
    if (hasLifetime) {
      lifetimeStack_.pop_back();
      declaredLifetimes_.erase(life);
    }
    throw;
  }

  for (const auto &al : addedAutoAwaits) autoAwaitLifetimes_.erase(al);
  handledEffects_.resize(savedFrames);
  if (hasLifetime) {
    lifetimeStack_.pop_back();
    declaredLifetimes_.erase(life);
  }
  return exit;
}

ast::ValueType Validator::transitionCall(const ast::Expression &expr,
                                         const Transition &operation) {
  const auto &transition = *operation.declaration;
  const auto &resource = *operation.resource;
  if (expr.arguments.size() != transition.parameters.size()) {
    fail("call_arity", "wrong argument count for `" + expr.name.str() + "`", expr.location);
  }
  Bindings bindings;
  std::unordered_set<std::string> generics;
  for (const auto &parameter : resource.parameters) {
    generics.insert(parameter.name);
  }
  for (const auto &parameter : transition.genericParameters) {
    if (!generics.insert(parameter.name).second) {
      fail("ambiguous_generic_parameter", "transition generic shadows resource generic `" +
                                               parameter.name + "`", parameter.location);
    }
  }
  std::vector<ast::ValueType> actualTypes(expr.arguments.size());
  const ast::TypeReference *selfType = nullptr;
  for (std::size_t index = 0; index < expr.arguments.size(); ++index) {
    const auto &arg = expr.arguments[index];
    const auto &parameter = transition.parameters[index];
    if (parameter.isLifetimeEvidence) {
      lifetimeArgument(arg);
      continue;
    }
    if (parameter.isContextEvidence) {
      if (parameter.name == "self" || parameter.type.ownership == ast::OwnershipQualifier::Own) {
        fail("invalid_context_argument", "context evidence cannot be an owned resource", arg.location);
      }
      const auto *context = contextArgument(arg);
      const auto &pattern = parameter.type.reference;
      if (generics.contains(pattern.name.str()) && pattern.arguments.empty()) {
        bool contextConstraint = false;
        for (const auto *parameters : {&resource.parameters, &transition.genericParameters}) {
          for (const auto &generic : *parameters) {
            if (generic.name == pattern.name.str() && generic.constraint.str() == "Context") {
              contextConstraint = true;
            }
          }
        }
        if (!contextConstraint) {
          fail("invalid_context_argument", "context generic requires a `Context` constraint", arg.location);
        }
        infer(pattern, simpleType(context->identifier, arg.location).reference,
              generics, bindings, arg.location);
      } else if (pattern.str() != context->identifier) {
        fail("execution_context_mismatch", "transition requires a different execution context", arg.location);
      }
    } else {
      actualTypes[index] = expression(arg);
      if (parameter.name == "self") {
        selfType = &actualTypes[index].reference;
        const auto state = states_.find(selfType->name.str());
        if (state == states_.end() || state->second != &resource ||
            selfType->arguments.size() != resource.parameters.size()) {
          fail("type_mismatch", "transition requires a state of `" + resource.name.str() + "`", arg.location);
        }
        for (std::size_t argument = 0; argument < resource.parameters.size(); ++argument) {
          auto pattern = simpleType(resource.parameters[argument].name, arg.location).reference;
          infer(pattern, selfType->arguments[argument], generics, bindings, arg.location);
        }
      }
    }
  }
  if (!selfType) {
    fail("missing_transition_self", "transition requires a runtime self argument", expr.location);
  }
  auto isResourceState = [&](const ast::TypeReference &type) {
    return std::any_of(resource.states.begin(), resource.states.end(),
                       [&](const auto &state) {
                         return state.name == type.name.str();
                       });
  };
  for (std::size_t index = 0; index < transition.parameters.size(); ++index) {
    const auto &parameter = transition.parameters[index];
    if (!parameter.isCompileTimeEvidence() && parameter.name != "self") {
      auto pattern = parameter.type.reference;
      if (isResourceState(pattern)) {
        pattern.name.components = resource.name.components;
        pattern.name.components.push_back(parameter.type.reference.name.str());
        if (pattern.arguments.empty()) {
          pattern.arguments = selfType->arguments;
        }
      }
      if (expr.arguments[index].kind == ast::ExpressionKind::Literal) {
        pattern = substitute(pattern, bindings);
      }
      infer(pattern, actualTypes[index].reference,
            generics, bindings, expr.arguments[index].location);
    }
  }
  for (const auto *parameters : {&resource.parameters,
                                 &transition.genericParameters}) {
    for (const auto &parameter : *parameters) {
      const auto binding = bindings.find(parameter.name);
      if (binding == bindings.end()) {
        fail("unresolved_type_argument",
             "cannot infer generic argument `" + parameter.name + "`",
             expr.location);
      }
      if (parameter.constraint.str() == "Context" &&
          !contexts_.contains(binding->second.str())) {
        fail("invalid_context_argument",
             "a `Context` generic must bind to declared context evidence",
             expr.location);
      }
    }
  }
  auto qualifyState = [&](const ast::TypeReference &state) {
    auto result = substitute(state, bindings);
    result.name.components = resource.name.components;
    result.name.components.push_back(state.name.str());
    if (state.arguments.empty()) {
      result.arguments = selfType->arguments;
    }
    return result;
  };
  for (std::size_t index = 0; index < transition.parameters.size(); ++index) {
    const auto &parameter = transition.parameters[index];
    if (parameter.isCompileTimeEvidence()) {
      continue;
    }
    auto expected = parameter.type;
    expected.reference = isResourceState(parameter.type.reference)
                             ? qualifyState(parameter.type.reference)
                             : substitute(parameter.type.reference, bindings);
    validateType(expected);
    match(expr.arguments[index], actualTypes[index], expected);
  }
  std::vector<ast::TypeReference> effects;
  for (const auto &effect : transition.effects) {
    effects.push_back(substitute(effect, bindings));
  }
  requireEffects(effects, expr.location);
  for (const auto &clause : transition.allowsClauses) {
    const auto target = substitute(clause.context, bindings);
    if (!context_ || target.str() != context_->identifier) {
      fail("execution_context_mismatch", "transition where clause requires a different context", expr.location);
    }
    std::vector<ast::TypeReference> capabilities;
    for (const auto &capability : clause.capabilities) {
      capabilities.push_back(substitute(capability, bindings));
    }
    requireCapabilities(capabilities, context_, expr.location);
  }
  ast::ValueType result;
  result.location = expr.location;
  result.ownership = ast::OwnershipQualifier::Own;
  result.reference = qualifyState(transition.resultState);
  validateType(result);
  auto &info = analysis_.expressions[&expr];
  info.calleeKind = "transition";
  info.context = context_;
  info.isAwait = transition.isAwait;
  info.effects = std::move(effects);
  return result;
}

} // namespace

void validateValueType(const ast::Module &module, const ast::ValueType &type,
                       bool allowVoid) {
  const auto &reference = type.reference;
  const auto name = reference.name.str();
  auto declaredContext = [&](const std::string &identifier) {
    return std::any_of(module.contexts.begin(), module.contexts.end(),
                       [&](const auto &cx) { return cx.identifier == identifier; });
  };
  for (const auto &resource : module.resources) {
    for (const auto &state : resource.states) {
      if (resource.name.str() + "::" + state.name != name) continue;
      if (reference.arguments.size() != resource.parameters.size())
        fail("type_arity", "wrong generic arity for resource state `" + name + "`", type.location);
      if (type.ownership != ast::OwnershipQualifier::Own)
        fail("resource_not_owned", "resource state values require `own`", type.location);
      for (std::size_t i = 0; i < reference.arguments.size(); ++i) {
        if (resource.parameters[i].constraint.str() == "Context" &&
            !declaredContext(reference.arguments[i].str()))
          fail("invalid_context_argument", "a resource's `Context` argument must name a declared context", type.location);
      }
      return;
    }
  }
  for (const auto &protocol : module.protocols) {
    auto components = reference.name.components;
    if (components.size() < 2) continue;
    const auto role = components.back();
    components.pop_back();
    if (ast::QualifiedName{components, reference.location}.str() != protocol.name.str()) continue;
    if (std::none_of(protocol.roles.begin(), protocol.roles.end(),
                     [&](const auto &candidate) { return candidate.name == role; }))
      fail("unknown_protocol_role", "unknown protocol endpoint role `" + role + "`", type.location);
    if (reference.arguments.size() != 1 || !reference.arguments[0].arguments.empty() ||
        reference.arguments[0].name.components.size() != 1)
      fail("type_arity", "protocol endpoints require one state argument", type.location);
    const auto stateName = reference.arguments[0].str();
    if (std::none_of(protocol.states.begin(), protocol.states.end(),
                     [&](const auto &state) { return state.name == stateName; }))
      fail("unknown_protocol_state", "unknown endpoint state `" + stateName + "`", type.location);
    return;
  }
  if (name == "Lifetime")
    fail("runtime_lifetime_value", "lifetime evidence cannot be a runtime value", type.location);
  if (std::any_of(module.effects.begin(), module.effects.end(),
                  [&](const auto &eff) { return eff.name.str() == name; }) ||
      std::any_of(module.handlers.begin(), module.handlers.end(),
                  [&](const auto &h) { return h.name.str() == name; }))
    fail("escaping_handler_capability",
         "effect or handler capability `" + name +
             "` is second-class and cannot be used as a runtime value, field, or return type",
         type.location);
  if (declaredContext(name) || name == "Context" ||
      std::any_of(module.contexts.begin(), module.contexts.end(),
                  [&](const auto &cx) { return cx.name.str() == name; }))
    fail("runtime_context_value", "context evidence cannot be a runtime value", type.location);
  if (name == "void") {
    if (!allowVoid || type.ownership != ast::OwnershipQualifier::None ||
        type.lifetime.has_value() || !reference.arguments.empty())
      fail("invalid_void_type", "`void` is only an unowned callable return type", type.location);
    return;
  }
  if (name == "bool" || isInteger(name) || isFloating(name)) {
    if (type.lifetime.has_value() || isBorrowQualifier(type.ownership))
      fail("lifetime_on_scalar", "scalar type `" + name + "` cannot carry a lifetime or view qualifier", type.location);
    if (!reference.arguments.empty()) fail("type_arity", "scalar types do not take generic arguments", type.location);
    return;
  }
  if (name == "buffer" || name == "view" || name == "event") {
    if (reference.arguments.size() != (name == "view" ? 2u : 1u))
      fail("type_arity", "wrong generic arity for `" + name + "`", type.location);
    return;
  }
  if (name == "gpu::buffer" || name == "host::buffer" ||
      name == "tpu::hbm_buffer" || name == "tpu::vmem_tile") {
    if (type.ownership != ast::OwnershipQualifier::Own)
      fail("buffer_not_owned", "buffer type `" + name + "` requires `own` or `own(@life)`", type.location);
    if (reference.arguments.size() != 1)
      fail("type_arity", "buffer type `" + name + "` requires one element type argument", type.location);
    return;
  }
  if (name == "tpu::hbm_span" || name == "tpu::vmem_span") {
    if (!isBorrowQualifier(type.ownership) || !type.lifetime.has_value())
      fail("span_requires_view", "TPU span type `" + name + "` requires `view(@life)` or `mut_view(@life)`", type.location);
    if (reference.arguments.size() != 1)
      fail("type_arity", "TPU span type `" + name + "` requires one element type argument", type.location);
    return;
  }
  if (name == "gpu::span" || name == "gpu::shared_span" || name == "host::span") {
    if (type.ownership == ast::OwnershipQualifier::Own ||
        reference.arguments.size() != 1 || reference.arguments[0].str() != "f32")
      fail("span_type", "executable spans support unowned or view/mut_view f32 elements only", type.location);
    return;
  }
  fail("unknown_value_type", "unknown value type `" + reference.str() + "`", type.location);
}

void validateLiteralType(const ast::ValueType &type,
                         const ast::LiteralInitializer &literal) {
  const auto name = type.reference.name.str();
  const auto kind = literal.kind;
  const bool matches = type.ownership == ast::OwnershipQualifier::None &&
      type.reference.arguments.empty() &&
      ((kind == ast::LiteralKind::Boolean && name == "bool") ||
       (kind == ast::LiteralKind::Integer && isInteger(name) &&
        !(name.front() == 'u' && literal.value.front() == '-')) ||
       ((kind == ast::LiteralKind::Floating || kind == ast::LiteralKind::Infinity) && isFloating(name)));
  if (!matches) fail("type_mismatch", "literal does not match `" + type.str() + "`", literal.location);
}

CallableAnalysis validateCallables(const ast::Module &module, bool contextOnly) {
  return Validator(module, contextOnly).run();
}

} // namespace metreon::sema
