#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace metreon {

struct SlabPlanSummary {
  std::string functionName;
  std::string space; // "gpu" or "host"
  int64_t scopeId = 0;
  int64_t slabAllocId = -1;
  bool isSymbolic = false;
  int64_t peakUnits = 0;  // elements (if constant) or multiplier coeff (if symbolic)
  int64_t naiveUnits = 0; // sum of member sizes without reuse
  std::size_t memberCount = 0;
};

// Phase MEM-3 (`MetreonStaticArenaPlannerPass`):
//   Runs AFTER `elaborateMetreonDrops` (so every allocation already has exact
//   auto-await and early-reclamation drop points) and packs non-escaping
//   buffers within each `(scope_id, alloc_space)` into a single static slab:
//     1. Builds a CFG-wide interference graph over loan-extended liveness.
//     2. Assigns non-overlapping slab offsets via greedy first-fit interval
//        coloring (reusing offsets across disjoint phases to reduce peak VRAM).
//     3. Replaces `k >= 2` member `gpu::alloc`/`host::alloc` + `free` pairs
//        with 1 single slab `alloc`, `k` zero-overhead `slab_slice` ops, and
//        1 single slab `free` per scope exit / early return.
//     4. Independently certifies pairwise byte-range disjointness and slab
//        ownership/async-loan safety via `verifyStaticSlabDisjointness` and
//        `verifyElaboratedOwnershipAndDrops`.
mlir::LogicalResult planStaticSlabArenas(
    mlir::ModuleOp module,
    std::vector<SlabPlanSummary> *outSummaries = nullptr);

std::unique_ptr<mlir::Pass> createMetreonStaticArenaPlannerPass();

// Independent pre-erasure CompCert-style verifier certifying that for every
// `gpu::slab_slice` / `host::slab_slice` sharing a parent static slab:
//   1. Every slice satisfies `0 <= offset` and `offset + size <= slab_peak`.
//   2. Any two slices that are simultaneously live OR concurrently under an
//      active async loan at ANY CFG program point have strictly disjoint
//      ranges: `[off_a, off_a + sz_a) ∩ [off_b, off_b + sz_b) == ∅`.
//   3. Optional static byte-capacity ceiling checks (e.g., GPU VRAM / AS-3 /
//      TPU VMEM budget) are satisfied when provided.
mlir::LogicalResult verifyStaticSlabDisjointness(
    mlir::ModuleOp module,
    std::optional<int64_t> maxGpuSlabBytes = std::nullopt,
    std::optional<int64_t> maxHostSlabBytes = std::nullopt,
    std::optional<int64_t> maxTpuVmemBytes = std::nullopt,
    std::optional<int64_t> maxTpuSmemBytes = std::nullopt);

} // namespace metreon
