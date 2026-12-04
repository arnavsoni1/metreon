# Metreon Certified Proof-Assistant Validators (`formal/rocq/`)

This decoupled workspace holds Metreon's mechanized Rocq/Coq proofs and extracted OCaml witness validators. Interactive proof search never runs inside `metreonc`; instead, proofs are compiled automatically at build time with zero `Admitted` axioms and extracted into a standalone dependency-free validator (`metreon-rocq-validator`) that `metreonc` and `AOT` invoke mandatorily on every GPU compilation over stdin/stdout pipes.

All temporary Rocq/Coq compilation outputs (`.vo`, `.glob`, `.aux`, `.lia.cache`, `.nia.cache`), extracted OCaml artifacts (`validator_core.ml*`, `.cmi`, `.cmx`, `.o`, `metreon-rocq-validator`), `axiom_audit.log`, and exported `.sexp` witnesses are staged under gitignored `compiler/tmp/formal-rocq/<build-dir>/` so `formal/rocq/` stays clean.

## Modules

### Shared Behavioral Protocol (`protocol/`)
- `protocol/BoundedQueueValidator.v`: Explicit capacity-`C` bounded-queue compatibility certificate validator (credit conservation `free + reserved + queued = C`, transition closure, deadlock freedom, clean queue drain, residency & acquire/release publication scope sufficiency) with mechanized soundness proofs.

### GPU Certification (`gpu/`)
- `gpu/ContextTypestate.v`: Nominal `ContextKey` unforgeability, grant-free loop-context disjointness, `ContextRegion` hoisting equivalence, host-to-device `gpu_launch` & address-space isolation, path-sensitive linear/affine ownership typestate, and `(AllocationId, SlotId, Generation)` async-copy loan soundness.
- `gpu/SIMTUniformity.v`: 3-point uniformity/participation lattice (`WorkgroupUniform <= SubgroupUniform <= LaneDivergent`) and structured `scf`/`affine` two-level workgroup/subgroup barrier-uniformity soundness.
- `gpu/MemoryAccessProtocol.v`: Two-level `(wgEpoch, sgEpoch)` affine memory-access protocol semantics and pairwise thread data-race-freedom (W-W and R-W) witness checker soundness.
- `gpu/AtomicRingBuffer.v`: Concurrent ownership-transfer and release-acquire visibility proof of Metreon's concrete SPSC bounded ring-buffer adapter (`head`/`tail` atomics, disjoint slot ownership, and FIFO refinement to the abstract bounded queue actor).
- `gpu/TranslationValidation.v`: Local MLIR/LLVM rewrite soundness lemmas (`promoteCountedLoop` signed `<`/`+1` promotion, AMDGPU 32-bit unsigned hardware ID `ZExt`, private AS-5 `memref.alloca` disjointness, and host/device expanded rank-1 `memref` ABI conformance).
- `gpu/AxiomAudit.v`: `Print Assumptions` audit confirming every core theorem is `Closed under the global context` (zero `Admitted` axioms).
- `gpu/ExtractValidator.v` + `gpu/validator_main.ml`: OCaml extraction and standalone CLI witness checker returning `rocq-certified` on valid witnesses and failing on injected context, divergence, race, queue-credit, or ABI violations.
