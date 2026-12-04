(* Metreon Local MLIR/LLVM GPU Codegen Translation-Validation Lemmas *)
From Coq Require Import ZArith Bool List PeanoNat Lia.
Import ListNotations.
Open Scope Z_scope.

Set Implicit Arguments.

(* ========================================================================= *)
(* 1. `GPULowering::promoteCountedLoop` Soundness (`scf.while` -> `scf.for`) *)
(* ========================================================================= *)
Definition INT64_MIN : Z := -9223372036854775808.
Definition INT64_MAX : Z :=  9223372036854775807.

Definition in_i64 (x : Z) : Prop := INT64_MIN <= x <= INT64_MAX.

(* Unbounded signed `< / +1` while-loop trip counter with fuel *)
Fixpoint while_trips (fuel : nat) (cur ub : Z) : nat :=
  match fuel with
  | 0%nat => 0%nat
  | S f' =>
      if Z.ltb cur ub then S (while_trips f' (cur + 1) ub) else 0%nat
  end.

(* Theorem 1a: Signed `< / +1` loop step never overflows INT64_MAX *)
Theorem promote_counted_loop_no_overflow :
  forall cur ub,
    in_i64 cur ->
    in_i64 ub ->
    cur < ub ->
    in_i64 (cur + 1).
Proof.
  intros cur ub [Hc1 Hc2] [Hu1 Hu2] Hlt.
  unfold in_i64, INT64_MIN, INT64_MAX in *. lia.
Qed.

(* Theorem 1b: Exact trip count equivalence between `scf.while (cur < ub; cur += 1)`
   and `scf.for (lb .. ub step 1)` *)
Theorem promote_counted_loop_exact_trips :
  forall n cur ub,
    ub - cur <= Z.of_nat n ->
    Z.of_nat (while_trips n cur ub) = Z.max 0 (ub - cur).
Proof.
  induction n as [|n' IH]; intros cur ub Hbound; simpl.
  - lia.
  - destruct (Z.ltb cur ub) eqn:Hlt.
    + apply Z.ltb_lt in Hlt.
      assert (Hb' : ub - (cur + 1) <= Z.of_nat n') by lia.
      rewrite Nat2Z.inj_succ, (IH (cur + 1) ub Hb'). lia.
    + apply Z.ltb_ge in Hlt. lia.
Qed.

(* ========================================================================= *)
(* 2. `ROCDLBackend` Unsigned 32-bit Hardware ID `SExt -> ZExt` Lemma       *)
(* ========================================================================= *)
Definition TWO31 : Z := 2147483648.
Definition TWO32 : Z := 4294967296.

Definition zext32_to_64 (u : Z) : Z := Z.modulo u TWO32.
Definition sext32_to_64 (u : Z) : Z :=
  let m := Z.modulo u TWO32 in
  if Z.ltb m TWO31 then m else m - TWO32.

(* Theorem 2a: `ZExt32to64` preserves exact unsigned 32-bit hardware IDs *)
Theorem rocdl_zext32_exact :
  forall u, 0 <= u < TWO32 -> zext32_to_64 u = u.
Proof.
  intros u Hu. unfold zext32_to_64. apply Z.mod_small. exact Hu.
Qed.

(* Theorem 2b: `SExt32to64` corrupts unsigned 32-bit IDs >= 2^31 to negative values,
   justifying `ROCDLBackend`'s mandatory `LLVM::SExtOp -> LLVM::ZExtOp` rewrite *)
Theorem rocdl_sext32_corrupts_high_bit :
  forall u, TWO31 <= u < TWO32 -> sext32_to_64 u < 0 /\ zext32_to_64 u = u.
Proof.
  intros u Hu. unfold sext32_to_64, zext32_to_64, TWO31, TWO32 in *.
  rewrite Z.mod_small by lia.
  destruct (Z.ltb u 2147483648) eqn:Hlt; [apply Z.ltb_lt in Hlt; lia | lia].
Qed.

(* ========================================================================= *)
(* 3. `ROCDLBackend` Private Address-Space-5 (`alloca`) Disjointness Lemma  *)
(* ========================================================================= *)
Definition private_as5_addr (bdim frame_bytes bid tid off : Z) : Z :=
  ((bid * bdim + tid) * frame_bytes) + off.

Theorem rocdl_private_as5_disjoint :
  forall bdim frame_bytes b1 t1 o1 b2 t2 o2,
    0 < bdim ->
    0 < frame_bytes ->
    0 <= t1 < bdim ->
    0 <= t2 < bdim ->
    0 <= o1 < frame_bytes ->
    0 <= o2 < frame_bytes ->
    (b1 <> b2 \/ t1 <> t2) ->
    private_as5_addr bdim frame_bytes b1 t1 o1 <>
    private_as5_addr bdim frame_bytes b2 t2 o2.
Proof.
  intros bdim fb b1 t1 o1 b2 t2 o2 Hbd Hfb Ht1 Ht2 Ho1 Ho2 Hneq Heq.
  unfold private_as5_addr in Heq.
  assert (Hgne : b1 * bdim + t1 <> b2 * bdim + t2).
  { intro Hg.
    assert (Hb : b1 = b2).
    { destruct (Z_lt_ge_dec b1 b2); [nia|].
      destruct (Z_lt_ge_dec b2 b1); [nia|lia]. }
    subst. destruct Hneq; [contradiction|lia]. }
  destruct (Z_lt_ge_dec (b1 * bdim + t1) (b2 * bdim + t2)); [nia|].
  destruct (Z_lt_ge_dec (b2 * bdim + t2) (b1 * bdim + t1)); [nia|lia].
Qed.

(* ========================================================================= *)
(* 4. `AOT::HostABIEmitter` Expanded Rank-1 MemRef ABI Conformance Witness  *)
(* ========================================================================= *)
Inductive LaunchParamKind : Type :=
| LPSpanF32
| LPScalarIndex
| LPScalarI32
| LPScalarI64
| LPScalarF32.

Definition expanded_abi_slots (k : LaunchParamKind) : nat :=
  match k with
  | LPSpanF32 => 5%nat (* allocated_ptr, aligned_ptr, offset=0, size, stride=1 *)
  | _ => 1%nat
  end.

Fixpoint total_expanded_args (params : list LaunchParamKind) : nat :=
  match params with
  | nil => 0%nat
  | k :: rest => (expanded_abi_slots k + total_expanded_args rest)%nat
  end.

Definition is_span_param (k : LaunchParamKind) : bool :=
  match k with LPSpanF32 => true | _ => false end.

(* Theorem 4a: Expanded argument count equals `5 * num_spans + num_scalars` *)
Theorem expanded_memref_abi_count :
  forall params,
    total_expanded_args params =
    (5 * length (filter is_span_param params) +
     length (filter (fun k => negb (is_span_param k)) params))%nat.
Proof.
  induction params as [|k rest IH]; simpl; [reflexivity|].
  destruct k; simpl; rewrite IH; lia.
Qed.

(* Executable translation-validation witness check for extracted validator *)
Definition WITNESS_BOUND_MIN : Z := -1073741824.
Definition WITNESS_BOUND_MAX : Z :=  1073741823.

Record TranslationWitness : Type := mkTransWitness {
  tw_loop_lb : Z;
  tw_loop_ub : Z;
  tw_has_sext_hw_id : bool;
  tw_uses_private_as5_for_allocas : bool;
  tw_preserves_shared_as3 : bool;
  tw_manifest_params : list LaunchParamKind;
  tw_host_expanded_args : nat;
  tw_min_threads_per_block : Z;
  tw_launch_threads_per_block : Z
}.

Definition check_translation_witness (w : TranslationWitness) : bool :=
  Z.leb WITNESS_BOUND_MIN (tw_loop_lb w) &&
  Z.leb (tw_loop_lb w) WITNESS_BOUND_MAX &&
  Z.leb WITNESS_BOUND_MIN (tw_loop_ub w) &&
  Z.leb (tw_loop_ub w) WITNESS_BOUND_MAX &&
  negb (tw_has_sext_hw_id w) &&
  tw_uses_private_as5_for_allocas w &&
  tw_preserves_shared_as3 w &&
  Nat.eqb (tw_host_expanded_args w) (2 + total_expanded_args (tw_manifest_params w))%nat &&
  Z.leb 1 (tw_min_threads_per_block w) &&
  Z.leb (tw_min_threads_per_block w) (tw_launch_threads_per_block w) &&
  Z.leb (tw_launch_threads_per_block w) 1024.

Theorem check_translation_witness_sound :
  forall w,
    check_translation_witness w = true ->
    in_i64 (tw_loop_lb w) /\
    in_i64 (tw_loop_ub w) /\
    tw_has_sext_hw_id w = false /\
    tw_uses_private_as5_for_allocas w = true /\
    tw_preserves_shared_as3 w = true /\
    tw_host_expanded_args w = (2 + total_expanded_args (tw_manifest_params w))%nat /\
    1 <= tw_min_threads_per_block w /\
    tw_min_threads_per_block w <= tw_launch_threads_per_block w <= 1024.
Proof.
  intros w H. unfold check_translation_witness in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[[[[[[[H1 H2] H3] H4] H5] H6] H7] H8] H9] H10] H11].
  apply Z.leb_le in H1, H2, H3, H4, H9, H10, H11.
  apply negb_true_iff in H5.
  apply Nat.eqb_eq in H8.
  unfold in_i64, INT64_MIN, INT64_MAX, WITNESS_BOUND_MIN, WITNESS_BOUND_MAX in *.
  repeat split; try lia; assumption.
Qed.
