#pragma once

#include "metreon/Verification/CertifiedWitness.h"

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <optional>
#include <string>

namespace metreon {

// Exports a self-contained `metreon_memory_witness_v1` S-expression from an
// elaborated MLIR module (post `elaborateMetreonDrops` / `planStaticSlabArenas`)
// capturing:
//   1. Static slab declarations with optional capacity budgets (in f32 elements)
//   2. Static slab slice ranges `[offset, offset + size)`
//   3. Proof-carrying CFG block certificates (entry ownership & loan invariants,
//      per-op memory/loan/active-slice event traces, successor edges, returns)
std::string exportCertifiedMemoryWitness(
    mlir::ModuleOp module,
    std::optional<std::int64_t> maxGpuSlabBytes = std::nullopt,
    std::optional<std::int64_t> maxHostSlabBytes = std::nullopt);

// Exports the elaborated MLIR memory-safety witness and validates it through
// the zero-axiom extracted Rocq/OCaml validator (`metreon-rocq-validator`).
verification::RocqCertificationResult certifyMLIRMemoryWithRocq(
    mlir::ModuleOp module,
    std::optional<std::int64_t> maxGpuSlabBytes = std::nullopt,
    std::optional<std::int64_t> maxHostSlabBytes = std::nullopt);

// Mandatory pre-erasure certification gate: throws `std::runtime_error` if the
// zero-axiom extracted Rocq/OCaml validator rejects the module's elaborated
// ownership, async-loan, or static-slab disjointness witness.
void requireRocqMemoryCertification(
    mlir::ModuleOp module,
    std::optional<std::int64_t> maxGpuSlabBytes = std::nullopt,
    std::optional<std::int64_t> maxHostSlabBytes = std::nullopt);

} // namespace metreon
