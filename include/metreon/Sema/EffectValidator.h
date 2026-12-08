#pragma once

#include "metreon/AST/Context.h"

#include <unordered_map>

namespace metreon::sema {

// Stratified handler classification (EFF-0):
//   - Class1TailResumptive: every `op` calls `resume` exactly once in strict
//     tail position -> compiles via static monomorphization & inlining (0 overhead).
//   - Class2Abortive: no `op` calls `resume` -> compiles via structured early-exit
//     unwinding with deterministic drop elaboration.
//   - Class3LinearOneShot: at least one `op` calls `resume` at most once in
//     non-tail position -> compiles to a zero-heap stackless state machine.
// Multi-shot `resume` (>= 2 calls or inside any loop) is statically rejected.
enum class HandlerClass {
  Class1TailResumptive,
  Class2Abortive,
  Class3LinearOneShot,
};

const char *handlerClassName(HandlerClass cls);

struct EffectAnalysis {
  std::unordered_map<const ast::HandlerDeclaration *, HandlerClass> handlerClasses;
};

// Validates all `effect` and `handler` declarations in `module`, enforcing:
//   - Unique effect/operation/handler names and valid parameter/return types
//   - Second-class capability discipline (effects/handlers cannot be runtime types)
//   - Complete, well-typed handler operation coverage
//   - Strict linear/affine `resume` stratification (rejects multi-shot `resume`
//     and escaping continuations)
EffectAnalysis validateEffectsAndHandlers(const ast::Module &module);

} // namespace metreon::sema
