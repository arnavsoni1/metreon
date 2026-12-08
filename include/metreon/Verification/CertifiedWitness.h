#pragma once

#include "metreon/GraphIR/Graph.h"
#include "metreon/Verification/Behavioral.h"

#include <cstdint>
#include <string>
#include <vector>

namespace metreon::verification {

struct CertifiedWitnessOptions {
  std::int64_t loopLowerBound = 0;
  std::int64_t loopUpperBound = 16;
  bool hasSExtHardwareId = false;
  bool usesPrivateAS5Allocas = true;
  bool preservesSharedAS3 = true;
  std::int64_t launchThreadsPerBlock = 64;
  // Override for negative testing; 0 uses the module's computed ABI count.
  std::size_t overrideHostExpandedArgs = 0;
};

struct RocqCertificationResult {
  bool certified = false;
  std::string validatorOutput;
  std::string witness;
};

// Exports a self-contained S-expression witness (`metreon_gpu_witness_v1`) from
// a checked GraphIR module covering:
// 1. Nominal context, capability, scope, address-space, and async-loan module;
// 2. Structured SIMT barrier-uniformity statement tree;
// 3. Two-level epoch affine memory-access events;
// 4. Bounded-queue CompatibilityCertificates from `verifyGPUBoundedQueueCompatibility`;
// 5. Local translation-validation & expanded rank-1 memref ABI witness.
std::string exportCertifiedGPUWitness(
    const graphir::Module &module,
    const CertifiedWitnessOptions &options = {});

// Executes the compiled, zero-axiom extracted Rocq/OCaml validator
// (`metreon-rocq-validator`) on a `metreon_gpu_witness_v1` S-expression over
// stdin/stdout pipes (zero temporary files created on disk).
RocqCertificationResult certifyGPUWitnessWithRocq(
    const std::string &witnessSexp);

// Executes the compiled, zero-axiom extracted Rocq/OCaml validator
// (`metreon-rocq-validator`) on a `metreon_memory_witness_v1` S-expression
// covering elaborated drops, async loans, and static slab slice disjointness.
RocqCertificationResult certifyMemoryWitnessWithRocq(
    const std::string &witnessSexp);

// Exports the GraphIR GPU witness and runs the extracted Rocq/OCaml validator.
RocqCertificationResult certifyGPUWithRocq(
    const graphir::Module &module,
    const CertifiedWitnessOptions &options = {});

// Mandatory compilation gate: throws `std::runtime_error` if the extracted
// Rocq/OCaml validator does not certify the GPU module.
void requireRocqGPUCertification(
    const graphir::Module &module,
    const CertifiedWitnessOptions &options = {});

} // namespace metreon::verification
