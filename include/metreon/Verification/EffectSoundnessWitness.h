#pragma once

#include "metreon/AST/Context.h"
#include "metreon/GraphIR/Graph.h"
#include "metreon/Verification/CertifiedWitness.h"

#include <string>

namespace metreon::verification {

// EFF-4: Exports a self-contained `metreon_effect_witness_v1` S-expression
// certificate for the zero-axiom Rocq Effect Soundness Validator covering:
// 1. Handler stratification & linear one-shot continuation discipline;
// 2. Lexical effect-row discharge & handler capability grant containment;
// 3. Second-class lexical capability non-escape;
// 4. Complete post-lowering elimination of HandlerRegion / Perform / Resume ops.
std::string exportCertifiedEffectWitness(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering);

// Executes the compiled, zero-axiom extracted Rocq/OCaml validator
// (`metreon-rocq-validator`) on a `metreon_effect_witness_v1` S-expression.
RocqCertificationResult certifyEffectWitnessWithRocq(
    const std::string &witnessSexp);

// Exports the module's effect soundness witness and runs the Rocq validator.
RocqCertificationResult certifyModuleEffectsWithRocq(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering);

// Mandatory compilation gate: throws `std::runtime_error` if the zero-axiom
// Rocq effect soundness validator rejects the witness.
void requireRocqEffectCertification(
    const ast::Module &astModule,
    const graphir::Module &beforeLowering,
    const graphir::Module &afterLowering);

} // namespace metreon::verification
