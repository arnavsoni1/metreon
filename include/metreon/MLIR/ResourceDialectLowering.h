#pragma once

#include "metreon/GraphIR/Graph.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"

namespace metreon {

// Materializes live `metreon` MLIR dialect operations from GraphIR:
//  1. Inline GraphIR transition bodies -> `metreon.transition_decl` `$body`
//     regions terminated by `metreon.transition_return`.
//  2. GraphIR callable bodies (procedures, kernels, pipeline stages) that
//     construct, read, update, transition, accumulate, or drop resources ->
//     live `func.func` containers linked via `body_ref` using `metreon.*`
//     operations (`state_construct`, `state_extract`, `state_update`,
//     `resource_drop`, `accumulator_init`, `accumulator_update`,
//     `accumulator_finalize`, `transition`, `async_copy`, `async_wait`).
//
// Strictly stays in the `metreon` MLIR dialect: performs NO lowering from
// `metreon` ops into `scf`, `linalg`, `memref` SoA, `gpu`, `nvvm`, `rocdl`,
// or `llvm`.
mlir::LogicalResult materializeMetreonResourceBodies(
    const graphir::Module &source, mlir::ModuleOp module);

// Full GraphIR -> Metreon MLIR dialect lowering pass: imports all GraphIR
// declarations (contexts, resources, states, transitions, accumulators,
// resource pools, protocols, pipelines, callables) via `importGraphIR` and
// then materializes all live `metreon` dialect resource/transition/accumulator
// operations.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
lowerGraphIRResourcesToMetreonDialect(const graphir::Module &source,
                                      mlir::MLIRContext &context);

} // namespace metreon
