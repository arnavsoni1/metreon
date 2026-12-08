#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"

#include <memory>

namespace metreon {

// Phase MEM-1 + MEM-2 (`MetreonDropElaborationPass`):
//   Path-sensitive deterministic drop insertion, structured `gpu::scope`
//   auto-await lowering, and async-loan-aware early last-use reclamation over
//   live Metreon MLIR host CFGs for lifetime-bound `own(@life)` allocations
//   (`gpu::buffer` and `host::buffer`):
//     1. Lowers structured `gpu::scope(@cx) @exec` exits (normal, early return,
//        `break`, `continue`) to `metreon.host_intrinsic "gpu::wait"` strictly
//        before any outer buffer drop (`metreon.auto_await`).
//     2. When `enableEarlyReclamation` is true (MEM-2), computes backward
//        value liveness + forward may-active async loans and reclaims dead
//        statically-live buffers immediately after `max(last_use, last_await)`
//        (`metreon.early_drop`).
//     3. Allocates a 1-bit `memref<i1>` stack drop flag ONLY when an
//        allocation reaches `MaybeLive` at a scope-exit/return drop site.
//     4. Inserts remaining `metreon.host_intrinsic "gpu::free"` / `"host::free"`
//        on every exiting edge and return in reverse allocation order.
//     5. Runs `verifyElaboratedOwnershipAndDrops` immediately after elaboration.
mlir::LogicalResult elaborateMetreonDrops(mlir::ModuleOp module,
                                          bool enableEarlyReclamation = true);

std::unique_ptr<mlir::Pass>
createMetreonDropElaborationPass(bool enableEarlyReclamation = true);

// Independent pre-erasure CompCert-style ownership, drop, and async-loan
// verifier. Certifies over the live MLIR CFG before erasure:
//   1. No memory leaks (every `alloc_id` is Moved or Freed at every return,
//      and no Live allocation is overwritten on a loop backedge).
//   2. No double-frees (no drop on an already Moved/Freed allocation).
//   3. No synchronous use-after-free / use-after-move.
//   4. No asynchronous use-after-free (no drop while any async loan targeting
//      the allocation has not been released by a dominating `loan_release`).
mlir::LogicalResult verifyElaboratedOwnershipAndDrops(mlir::ModuleOp module);

} // namespace metreon
