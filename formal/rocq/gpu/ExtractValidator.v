(* Metreon Unified Certified GPU Witness Validator & OCaml Extraction *)
From Coq Require Import Bool List Extraction ExtrOcamlBasic ExtrOcamlNatInt ExtrOcamlZInt.
From Metreon.protocol Require Import BoundedQueueValidator.
From Metreon.memory Require Import MemorySafetyValidator.
From Metreon.effects Require Import EffectSoundnessValidator.
From Metreon.gpu Require Import
  ContextTypestate
  SIMTUniformity
  MemoryAccessProtocol
  TranslationValidation.

Set Implicit Arguments.

Record FullGPUWitness : Type := mkFullGPUWitness {
  fgw_context : CtxModule;
  fgw_simt : SIMTStmt;
  fgw_accesses : list AccessEvent;
  fgw_queues : list CompatibilityCertificate;
  fgw_translation : TranslationWitness
}.

Definition validate_full_gpu_witness (w : FullGPUWitness) : bool :=
  check_context_module (fgw_context w) &&
  check_simt_kernel (fgw_simt w) &&
  check_access_protocol (fgw_accesses w) &&
  forallb validate_certificate (fgw_queues w) &&
  check_translation_witness (fgw_translation w).

Theorem validate_full_gpu_witness_sound :
  forall w,
    validate_full_gpu_witness w = true ->
    check_context_module (fgw_context w) = true /\
    check_simt_kernel (fgw_simt w) = true /\
    check_access_protocol (fgw_accesses w) = true /\
    (forall c, In c (fgw_queues w) -> validate_certificate c = true) /\
    check_translation_witness (fgw_translation w) = true.
Proof.
  intros w H. unfold validate_full_gpu_witness in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[H1 H2] H3] H4] H5].
  rewrite forallb_forall in H4.
  repeat split; auto.
Qed.

Print Assumptions validate_full_gpu_witness_sound.

Extraction Language OCaml.
Extraction "validator_core.ml"
  check_context_module
  check_simt_kernel
  check_access_protocol
  validate_certificate
  check_translation_witness
  validate_full_gpu_witness
  check_memory_slabs
  check_memory_slices
  check_memory_cfg
  check_memory_safety_witness
  check_effect_handlers
  check_effect_rows
  check_effect_elimination
  check_effect_soundness_witness.
