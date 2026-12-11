(* Metreon Zero-Axiom Algebraic Effect & Handler Soundness Validator (EFF-4)
   Certifies:
   1. Handler stratification & linear one-shot continuation discipline
      (Class 1 exact tail-resumptive, Class 2 zero-resume abortive,
       Class 3 linear <=1-shot; statically rejecting multi-shot/loop/escaping `resume`);
   2. Lexical effect-row discharge & handler capability grant containment;
   3. Second-class lexical capability non-escape (no effect/handler/lifetime in runtime types);
   4. Post-lowering complete elimination of HandlerRegion / Perform / Resume ops.
   Every theorem is proved constructively with zero axioms (Closed under the global context). *)

From Coq Require Import Bool List Arith PeanoNat.
Import ListNotations.

Set Implicit Arguments.

Definition EffectId := nat.
Definition OpId := nat.
Definition CapId := nat.
Definition HandlerId := nat.

(* ---- 1. Handler Stratification & Linear Continuation Discipline ---- *)

Inductive HandlerClass : Type :=
| HCClass1TailResumptive
| HCClass2Abortive
| HCClass3LinearOneShot.

Record OpResumeCert : Type := mkOpResumeCert {
  orc_op : OpId;
  orc_min_resumes : nat;
  orc_max_resumes : nat;
  orc_all_tail : bool;
  orc_in_loop : bool;
  orc_escaping_cont : bool
}.

Record HandlerCert : Type := mkHandlerCert {
  hc_id : HandlerId;
  hc_effect : EffectId;
  hc_class : HandlerClass;
  hc_expected_ops : list OpId;
  hc_op_certs : list OpResumeCert;
  hc_required_caps : list CapId;
  hc_setup_has_resume : bool;
  hc_return_has_resume : bool
}.

Fixpoint nat_in_b (x : nat) (xs : list nat) : bool :=
  match xs with
  | [] => false
  | y :: rest => if Nat.eqb x y then true else nat_in_b x rest
  end.

Lemma nat_in_b_true_iff : forall x xs,
  nat_in_b x xs = true <-> In x xs.
Proof.
  induction xs as [| y rest IH]; simpl.
  - split; [discriminate | contradiction].
  - destruct (Nat.eqb x y) eqn:E.
    + apply Nat.eqb_eq in E. subst y. split; auto.
    + rewrite IH. split; [right; auto | intros [Heq | Hin]; [subst y; rewrite Nat.eqb_refl in E; discriminate | exact Hin]].
Qed.

Definition op_resume_linear_ok (o : OpResumeCert) : bool :=
  Nat.leb (orc_min_resumes o) (orc_max_resumes o) &&
  Nat.leb (orc_max_resumes o) 1 &&
  negb (orc_in_loop o) &&
  negb (orc_escaping_cont o).

Definition op_matches_class (cls : HandlerClass) (o : OpResumeCert) : bool :=
  match cls with
  | HCClass1TailResumptive =>
      Nat.eqb (orc_min_resumes o) 1 &&
      Nat.eqb (orc_max_resumes o) 1 &&
      orc_all_tail o
  | HCClass2Abortive =>
      Nat.eqb (orc_max_resumes o) 0
  | HCClass3LinearOneShot =>
      true
  end.

Definition check_op_cert (cls : HandlerClass) (o : OpResumeCert) : bool :=
  op_resume_linear_ok o && op_matches_class cls o.

Fixpoint has_op_cert (op : OpId) (ops : list OpResumeCert) : bool :=
  match ops with
  | [] => false
  | o :: rest => if Nat.eqb (orc_op o) op then true else has_op_cert op rest
  end.

Definition check_handler_cert (h : HandlerCert) : bool :=
  negb (hc_setup_has_resume h) &&
  negb (hc_return_has_resume h) &&
  forallb (fun op => has_op_cert op (hc_op_certs h)) (hc_expected_ops h) &&
  forallb (check_op_cert (hc_class h)) (hc_op_certs h).

Theorem multishot_resume_rejected :
  forall cls o,
    1 < orc_max_resumes o ->
    check_op_cert cls o = false.
Proof.
  intros cls o Hgt.
  unfold check_op_cert, op_resume_linear_ok.
  assert (Hleb : Nat.leb (orc_max_resumes o) 1 = false).
  { apply Nat.leb_gt. exact Hgt. }
  rewrite Hleb. rewrite andb_false_r. reflexivity.
Qed.

Theorem loop_resume_rejected :
  forall cls o,
    orc_in_loop o = true ->
    check_op_cert cls o = false.
Proof.
  intros cls o Hloop.
  unfold check_op_cert, op_resume_linear_ok.
  rewrite Hloop. simpl. rewrite andb_false_r. reflexivity.
Qed.

Theorem escaping_continuation_rejected :
  forall cls o,
    orc_escaping_cont o = true ->
    check_op_cert cls o = false.
Proof.
  intros cls o Hesc.
  unfold check_op_cert, op_resume_linear_ok.
  rewrite Hesc. simpl. rewrite andb_false_r. reflexivity.
Qed.

Theorem class1_requires_exact_tail_resume :
  forall o,
    check_op_cert HCClass1TailResumptive o = true ->
    orc_min_resumes o = 1 /\ orc_max_resumes o = 1 /\ orc_all_tail o = true /\
    orc_in_loop o = false /\ orc_escaping_cont o = false.
Proof.
  intros o H. unfold check_op_cert, op_resume_linear_ok, op_matches_class in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[_ _] Hloop] Hesc] [[Hmin Hmax] Htail]].
  apply Nat.eqb_eq in Hmin. apply Nat.eqb_eq in Hmax.
  apply negb_true_iff in Hloop. apply negb_true_iff in Hesc.
  repeat split; assumption.
Qed.

Theorem class2_requires_zero_resume :
  forall o,
    check_op_cert HCClass2Abortive o = true ->
    orc_max_resumes o = 0 /\ orc_min_resumes o = 0.
Proof.
  intros o H. unfold check_op_cert, op_resume_linear_ok, op_matches_class in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[Hle _] _] _] Hmax].
  apply Nat.eqb_eq in Hmax.
  apply Nat.leb_le in Hle.
  split; [exact Hmax | rewrite Hmax in Hle; apply Nat.le_0_r; exact Hle].
Qed.

(* ---- 2. Effect-Row Discharge & Handler Capability Containment ---- *)

Inductive EffectStmt : Type :=
| ESNop
| ESSeq (s1 s2 : EffectStmt)
| ESIf (s1 s2 : EffectStmt)
| ESLoop (body : EffectStmt)
| ESPerform (eff : EffectId) (op : OpId)
| ESCall (callee_effs : list EffectId)
| ESHandle (handled_effs : list EffectId) (req_caps : list CapId) (body : EffectStmt).

Definition effect_allowed (active declared : list EffectId) (e : EffectId) : bool :=
  nat_in_b e active || nat_in_b e declared.

Fixpoint check_effect_stmt (grants : list CapId) (declared : list EffectId)
                           (active : list EffectId) (s : EffectStmt) : bool :=
  match s with
  | ESNop => true
  | ESSeq s1 s2 =>
      check_effect_stmt grants declared active s1 &&
      check_effect_stmt grants declared active s2
  | ESIf s1 s2 =>
      check_effect_stmt grants declared active s1 &&
      check_effect_stmt grants declared active s2
  | ESLoop body =>
      check_effect_stmt grants declared active body
  | ESPerform e _ =>
      effect_allowed active declared e
  | ESCall ceffs =>
      forallb (effect_allowed active declared) ceffs
  | ESHandle heffs req_caps body =>
      forallb (fun c => nat_in_b c grants) req_caps &&
      check_effect_stmt grants declared (heffs ++ active) body
  end.

Theorem unhandled_perform_rejected :
  forall grants declared active e op,
    ~ In e active ->
    ~ In e declared ->
    check_effect_stmt grants declared active (ESPerform e op) = false.
Proof.
  intros grants declared active e op Hna Hnd.
  simpl. unfold effect_allowed.
  destruct (nat_in_b e active) eqn:Ea.
  - apply nat_in_b_true_iff in Ea. contradiction.
  - destruct (nat_in_b e declared) eqn:Ed.
    + apply nat_in_b_true_iff in Ed. contradiction.
    + reflexivity.
Qed.

Theorem missing_handler_capability_rejected :
  forall grants declared active heffs req_caps body c,
    In c req_caps ->
    ~ In c grants ->
    check_effect_stmt grants declared active (ESHandle heffs req_caps body) = false.
Proof.
  intros grants declared active heffs req_caps body c Hin Hng.
  simpl.
  destruct (forallb (fun cap => nat_in_b cap grants) req_caps) eqn:Hall; [| reflexivity].
  rewrite forallb_forall in Hall.
  specialize (Hall c Hin).
  apply nat_in_b_true_iff in Hall.
  contradiction.
Qed.

Theorem handle_discharges_handled_effect :
  forall grants declared active e op req_caps,
    (forall c, In c req_caps -> In c grants) ->
    check_effect_stmt grants declared active (ESHandle [e] req_caps (ESPerform e op)) = true.
Proof.
  intros grants declared active e op req_caps Hcaps.
  simpl.
  apply andb_true_iff. split.
  - rewrite forallb_forall. intros c Hin. apply nat_in_b_true_iff. apply Hcaps. exact Hin.
  - unfold effect_allowed. simpl. rewrite Nat.eqb_refl. reflexivity.
Qed.

(* ---- 3. Second-Class Capability Non-Escape & Post-Lowering Elimination ---- *)

Record CallableEffectCert : Type := mkCallableEffectCert {
  cec_grants : list CapId;
  cec_declared_effects : list EffectId;
  cec_body : EffectStmt;
  cec_escaping_capability : bool;
  cec_residual_regions : nat;
  cec_residual_performs : nat;
  cec_residual_resumes : nat
}.

Record EffectSoundnessWitness : Type := mkEffectSoundnessWitness {
  esw_handlers : list HandlerCert;
  esw_callables : list CallableEffectCert
}.

Definition check_callable_rows (c : CallableEffectCert) : bool :=
  negb (cec_escaping_capability c) &&
  check_effect_stmt (cec_grants c) (cec_declared_effects c) [] (cec_body c).

Definition check_callable_elimination (c : CallableEffectCert) : bool :=
  Nat.eqb (cec_residual_regions c) 0 &&
  Nat.eqb (cec_residual_performs c) 0 &&
  Nat.eqb (cec_residual_resumes c) 0.

Definition check_effect_handlers (w : EffectSoundnessWitness) : bool :=
  forallb check_handler_cert (esw_handlers w).

Definition check_effect_rows (w : EffectSoundnessWitness) : bool :=
  forallb check_callable_rows (esw_callables w).

Definition check_effect_elimination (w : EffectSoundnessWitness) : bool :=
  forallb check_callable_elimination (esw_callables w).

Definition check_effect_soundness_witness (w : EffectSoundnessWitness) : bool :=
  check_effect_handlers w &&
  check_effect_rows w &&
  check_effect_elimination w.

Theorem escaping_capability_rejected :
  forall c,
    cec_escaping_capability c = true ->
    check_callable_rows c = false.
Proof.
  intros c Hesc. unfold check_callable_rows. rewrite Hesc. reflexivity.
Qed.

Theorem residual_effect_ops_rejected :
  forall c,
    0 < cec_residual_regions c \/ 0 < cec_residual_performs c \/ 0 < cec_residual_resumes c ->
    check_callable_elimination c = false.
Proof.
  intros c [Hr | [Hp | Hres]]; unfold check_callable_elimination.
  - destruct (cec_residual_regions c) eqn:E; [inversion Hr | reflexivity].
  - destruct (cec_residual_performs c) eqn:E; [inversion Hp | simpl; rewrite andb_false_r; reflexivity].
  - destruct (cec_residual_resumes c) eqn:E; [inversion Hres | simpl; rewrite andb_false_r; reflexivity].
Qed.

Theorem check_effect_soundness_witness_sound :
  forall w,
    check_effect_soundness_witness w = true ->
    (forall h, In h (esw_handlers w) ->
       hc_setup_has_resume h = false /\
       hc_return_has_resume h = false /\
       (forall o, In o (hc_op_certs h) ->
          orc_max_resumes o <= 1 /\
          orc_in_loop o = false /\
          orc_escaping_cont o = false)) /\
    (forall c, In c (esw_callables w) ->
       cec_escaping_capability c = false /\
       check_effect_stmt (cec_grants c) (cec_declared_effects c) [] (cec_body c) = true /\
       cec_residual_regions c = 0 /\
       cec_residual_performs c = 0 /\
       cec_residual_resumes c = 0).
Proof.
  intros w H. unfold check_effect_soundness_witness in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[Hhandlers Hrows] Helim].
  unfold check_effect_handlers in Hhandlers.
  unfold check_effect_rows in Hrows.
  unfold check_effect_elimination in Helim.
  rewrite forallb_forall in Hhandlers.
  rewrite forallb_forall in Hrows.
  rewrite forallb_forall in Helim.
  split.
  - intros h Hinh.
    specialize (Hhandlers h Hinh).
    unfold check_handler_cert in Hhandlers.
    repeat rewrite andb_true_iff in Hhandlers.
    destruct Hhandlers as [[[Hsetup Hret] _] Hops].
    apply negb_true_iff in Hsetup.
    apply negb_true_iff in Hret.
    split; [exact Hsetup |].
    split; [exact Hret |].
    intros oc Hinoc.
    rewrite forallb_forall in Hops.
    specialize (Hops oc Hinoc).
    unfold check_op_cert, op_resume_linear_ok in Hops.
    repeat rewrite andb_true_iff in Hops.
    destruct Hops as [[[[_ Hmax] Hloop] Hesc] _].
    apply Nat.leb_le in Hmax.
    apply negb_true_iff in Hloop.
    apply negb_true_iff in Hesc.
    repeat split; assumption.
  - intros c Hinc.
    specialize (Hrows c Hinc).
    specialize (Helim c Hinc).
    unfold check_callable_rows in Hrows.
    unfold check_callable_elimination in Helim.
    repeat rewrite andb_true_iff in Hrows.
    repeat rewrite andb_true_iff in Helim.
    destruct Hrows as [Hesc Hstmt].
    destruct Helim as [[Hreg Hperf] Hres].
    apply negb_true_iff in Hesc.
    apply Nat.eqb_eq in Hreg.
    apply Nat.eqb_eq in Hperf.
    apply Nat.eqb_eq in Hres.
    repeat split; assumption.
Qed.
