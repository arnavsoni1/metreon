#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace metreon {

// Physical rank-1 contiguous MemRef bank for one unified field across a
// resource's states (or an auxiliary workgroup scratch / dynamic state tag).
struct SoAFieldBank {
  std::string fieldName;
  mlir::Type elementType;
  std::int64_t tileExtent = 1;
  bool isEventTicket = false;
  bool isDynamicStateTag = false;
  bool isWorkgroupScratch = false;
  std::string globalSymbol;
  mlir::MemRefType memrefType;
  std::int64_t addressSpace = 0;
};

// Complete MemRef Structure-of-Arrays (SoA) physical layout derived for one
// `(resource, pool)` instance during Stage 3A.
struct ResourceSoALayout {
  std::string resourceName;
  std::string poolSymbol;
  std::string soaPolicy;
  std::int64_t addressSpace = 0;
  std::optional<std::int64_t> capacity;
  std::int64_t tileExtent = 1;
  bool usesDynamicStateTag = false;
  std::vector<std::string> stateOrder;
  std::vector<SoAFieldBank> banks;
  std::vector<SoAFieldBank> auxScratchBanks;
};

struct ResourceSoALayoutTable {
  std::vector<ResourceSoALayout> layouts;

  const ResourceSoALayout *findByPool(llvm::StringRef poolSymbol) const;
  const ResourceSoALayout *findByResource(llvm::StringRef resourceName) const;
};

// Stage 3A (`MetreonResourceSoALayoutPass`):
//  1. Unifies identical `(field_name, element_type, tile_extent)` fields across
//     all `metreon.state` declarations of each `metreon.resource` into canonical
//     rank-1 contiguous `memref` SoA banks (zero AoS structs).
//  2. Adds auxiliary `memref<32xT, 3>` workgroup scratch banks for `block` /
//     `workgroup` accumulator-annotated states and optional `state_tag` banks
//     only when dynamic state dispatch is required.
//  3. Materializes storage by address space:
//       - AS-3 (`shared_pool`): private `memref.global` SoA banks
//       - AS-1 (`global_pool`) & AS-0 (host): expanded rank-1 `memref<?xT, AS>`
//         banks carried via 1-to-N `TypeConverter` handle expansion
//       - AS-5 (`local_slot`): function-local `memref.alloca` SoA banks
//  4. Converts `!metreon.resource<@R::@S, ...>` types on `func.func`
//     signatures, block arguments, `func.call`, `func.return`, and
//     `memref.alloca` slots into SoA handles (`index` for AS-3 shared globals;
//     `(memref<?xT0, AS>, ..., index)` for AS-1/AS-0 pools), inserting
//     `builtin.unrealized_conversion_cast` bridges only at boundaries of
//     remaining Stage-3B `metreon.*` operations.
//  5. Attaches structured `metreon.soa_layouts` metadata to `module` for
//     Stage 3B (`MetreonTransitionAndAccumulatorToSCFPass`).
//
// Strictly performs Stage 3A only: does NOT lower transitions, state field ops,
// or accumulators to `scf`/`arith`/`linalg`/`gpu`.
mlir::LogicalResult lowerMetreonResourcesToMemRefSoA(
    mlir::ModuleOp module, ResourceSoALayoutTable *outLayout = nullptr);

std::unique_ptr<mlir::Pass> createMetreonResourceSoALayoutPass();

// Stage 3B (`MetreonTransitionAndAccumulatorToSCFPass`):
//  Consumes a module lowered by Stage 3A (`metreon.soa_layouts`) and lowers:
//   1. `metreon.state_construct`, `metreon.state_extract`,
//      `metreon.state_update`, `metreon.resource_drop` -> `memref.load`/`store`/
//      `subview` + `scf.for` tile loops + optional dynamic `state_tag` writes.
//   2. `metreon.transition` -> cloned inline `$body` regions (rewriting
//      `metreon.transition_return`), `async_copy_issue`/`async_copy_wait`
//      bindings (ticket increment + `metreon.async_copy`/`metreon.async_wait`),
//      explicit `repack` bindings, or `accumulator_commit` bindings; fails
//      closed on signature-only transitions.
//   3. `metreon.accumulator_init`, `metreon.accumulator_update`,
//      `metreon.accumulator_finalize` -> structured `scf.for` + `scf.if` +
//      `arith` + `gpu.shuffle xor` (`warp`), two-stage shared scratch + uniform
//      `gpu.barrier` (`block`), and leader `memref.atomic_rmw` (`device` /
//      `cluster`).
//   4. Eliminates all `builtin.unrealized_conversion_cast` bridges and erases
//      now-lowered `metreon.resource` / `metreon.resource_pool` declarations,
//      leaving zero `!metreon.resource` types and zero `cf` branches.
mlir::LogicalResult lowerMetreonTransitionsAndAccumulatorsToSCF(
    mlir::ModuleOp module);

std::unique_ptr<mlir::Pass> createMetreonTransitionAndAccumulatorToSCFPass();

} // namespace metreon
