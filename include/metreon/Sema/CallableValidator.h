#pragma once

#include "metreon/AST/Context.h"

#include <string>
#include <unordered_map>

namespace metreon::sema {

// Entries refer to the immutable AST supplied to validateCallables. Lowering
// consumes these resolutions rather than resolving calls a second time.
struct ExpressionInfo {
  ast::ValueType type;
  const ast::ContextDeclaration *context = nullptr;
  std::string calleeKind;
  std::string calleeName;
  bool isAwait = false;
  std::vector<ast::TypeReference> effects;
  // Lifetime, borrow, and async-loan metadata resolved by Sema (MEM-0).
  std::optional<std::string> lifetimeName;
  std::optional<std::string> borrowSource;
  bool isMutableBorrow = false;
  std::optional<std::string> loanLifetime;
  std::vector<std::string> loanedBuffers;
  // Executable resource & accumulator metadata resolved by Sema.
  std::string resourcePool;
  std::string resourceField;
  std::string accumulatorScope;
  std::string accumulatorOp;
  // TPU DMA, tile, compute, and semaphore metadata resolved by Sema (TPU-1).
  std::string dmaSrcSpace;
  std::string dmaDstSpace;
  std::string semaphoreDomain;
  std::string tileShape;
  std::string tpuDtype;
  std::string tpuAccumDtype;
  std::string tpuOpKind;
};

struct CallableAnalysis {
  std::unordered_map<const ast::CallableDeclaration *,
                     const ast::ContextDeclaration *> contexts;
  std::unordered_map<const ast::Expression *, ExpressionInfo> expressions;
  std::unordered_map<const ast::Statement *, const ast::ContextDeclaration *> loopContexts;
};

CallableAnalysis validateCallables(const ast::Module &module, bool contextOnly = false);
void validateValueType(const ast::Module &module, const ast::ValueType &type,
                       bool allowVoid = false);
void validateLiteralType(const ast::ValueType &type,
                         const ast::LiteralInitializer &literal);

} // namespace metreon::sema
