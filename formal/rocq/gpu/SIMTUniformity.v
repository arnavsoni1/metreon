(* Metreon Structured SCF/Affine SIMT Barrier-Uniformity & Warp-Participation Verifier *)
From Coq Require Import Arith Bool List PeanoNat Lia.
Import ListNotations.

Set Implicit Arguments.

Inductive Uniformity : Type :=
| UWorkgroup
| USubgroup
| ULane.

Definition u_le (a b : Uniformity) : bool :=
  match a, b with
  | UWorkgroup, _ => true
  | USubgroup, USubgroup => true
  | USubgroup, ULane => true
  | ULane, ULane => true
  | _, _ => false
  end.

Definition u_join (a b : Uniformity) : Uniformity :=
  match a, b with
  | ULane, _ | _, ULane => ULane
  | USubgroup, _ | _, USubgroup => USubgroup
  | UWorkgroup, UWorkgroup => UWorkgroup
  end.

Lemma u_le_refl : forall a, u_le a a = true.
Proof. destruct a; reflexivity. Qed.

Lemma u_le_trans : forall a b c, u_le a b = true -> u_le b c = true -> u_le a c = true.
Proof. destruct a, b, c; simpl; auto; discriminate. Qed.

Lemma u_join_comm : forall a b, u_join a b = u_join b a.
Proof. destruct a, b; reflexivity. Qed.

Lemma u_join_assoc : forall a b c, u_join (u_join a b) c = u_join a (u_join b c).
Proof. destruct a, b, c; reflexivity. Qed.

Lemma u_join_idem : forall a, u_join a a = a.
Proof. destruct a; reflexivity. Qed.

Lemma u_join_le_l : forall a b, u_le a (u_join a b) = true.
Proof. destruct a, b; reflexivity. Qed.

Lemma u_join_le_r : forall a b, u_le b (u_join a b) = true.
Proof. destruct a, b; reflexivity. Qed.

Lemma u_join_lub : forall a b c, u_le a c = true -> u_le b c = true -> u_le (u_join a b) c = true.
Proof. destruct a, b, c; simpl; auto; discriminate. Qed.

(* Structured SCF/Affine SIMT Statement AST *)
Inductive SIMTStmt : Type :=
| SNop
| SSeq (s1 s2 : SIMTStmt)
| SWgBarrier (bar_id : nat)
| SSgCollective (coll_id : nat)
| SIf (pred_id : nat) (cond_u : Uniformity) (t_branch e_branch : SIMTStmt)
| SLoop (pred_id : nat) (cond_u : Uniformity) (body : SIMTStmt).

Fixpoint check_simt_stmt (pc : Uniformity) (s : SIMTStmt) : bool :=
  match s with
  | SNop => true
  | SSeq s1 s2 => check_simt_stmt pc s1 && check_simt_stmt pc s2
  | SWgBarrier _ =>
      match pc with
      | UWorkgroup => true
      | _ => false
      end
  | SSgCollective _ =>
      match pc with
      | ULane => false
      | _ => true
      end
  | SIf _ cu t e =>
      let pc' := u_join pc cu in
      check_simt_stmt pc' t && check_simt_stmt pc' e
  | SLoop _ cu body =>
      check_simt_stmt (u_join pc cu) body
  end.

Definition check_simt_kernel (s : SIMTStmt) : bool :=
  check_simt_stmt UWorkgroup s.

Lemma check_simt_monotone :
  forall s pc1 pc2,
    u_le pc1 pc2 = true ->
    check_simt_stmt pc2 s = true ->
    check_simt_stmt pc1 s = true.
Proof.
  induction s; intros pc1 pc2 Hle Hc; simpl in *; auto.
  - apply andb_true_iff in Hc. destruct Hc as [H1 H2].
    apply andb_true_iff. split; [eapply IHs1|eapply IHs2]; eauto.
  - destruct pc1, pc2; simpl in *; try discriminate; reflexivity.
  - destruct pc1, pc2; simpl in *; try discriminate; reflexivity.
  - apply andb_true_iff in Hc. destruct Hc as [H1 H2].
    assert (Hj : u_le (u_join pc1 cond_u) (u_join pc2 cond_u) = true).
    { destruct pc1, pc2, cond_u; simpl in *; try discriminate; reflexivity. }
    apply andb_true_iff. split; [eapply IHs1|eapply IHs2]; eauto.
  - assert (Hj : u_le (u_join pc1 cond_u) (u_join pc2 cond_u) = true).
    { destruct pc1, pc2, cond_u; simpl in *; try discriminate; reflexivity. }
    eapply IHs; eauto.
Qed.

(* Two-level Dynamic Synchronization Trace Semantics *)
Inductive SyncEvent : Type :=
| EvWgBarrier (bar_id : nat)
| EvSgCollective (coll_id : nat).

Definition is_wg_event (e : SyncEvent) : bool :=
  match e with
  | EvWgBarrier _ => true
  | EvSgCollective _ => false
  end.

(* Predicate oracle: given (pred_id, iteration, block_id, thread_id) -> bool *)
Definition PredOracle := nat -> nat -> nat -> nat -> bool.

Definition oracle_respects (oracle : PredOracle) (pred_id : nat) (u : Uniformity) : Prop :=
  match u with
  | UWorkgroup =>
      forall iter b t1 t2, oracle pred_id iter b t1 = oracle pred_id iter b t2
  | USubgroup =>
      forall iter b t1 t2, Nat.div t1 32 = Nat.div t2 32 ->
                           oracle pred_id iter b t1 = oracle pred_id iter b t2
  | ULane => True
  end.

Fixpoint stmt_oracle_valid (oracle : PredOracle) (s : SIMTStmt) : Prop :=
  match s with
  | SNop | SWgBarrier _ | SSgCollective _ => True
  | SSeq s1 s2 => stmt_oracle_valid oracle s1 /\ stmt_oracle_valid oracle s2
  | SIf pid cu t e =>
      oracle_respects oracle pid cu /\
      stmt_oracle_valid oracle t /\
      stmt_oracle_valid oracle e
  | SLoop pid cu body =>
      oracle_respects oracle pid cu /\
      stmt_oracle_valid oracle body
  end.

Fixpoint eval_loop (oracle : PredOracle) (fuel : nat) (pid : nat)
                   (step_eval : nat -> list SyncEvent) (iter b t : nat) : list SyncEvent :=
  match fuel with
  | 0 => nil
  | S f' =>
      if oracle pid iter b t
      then step_eval f' ++ eval_loop oracle f' pid step_eval (S iter) b t
      else nil
  end.

Fixpoint eval_simt (oracle : PredOracle) (fuel : nat) (b t : nat) (s : SIMTStmt) : list SyncEvent :=
  match s with
  | SNop => nil
  | SSeq s1 s2 => eval_simt oracle fuel b t s1 ++ eval_simt oracle fuel b t s2
  | SWgBarrier id => EvWgBarrier id :: nil
  | SSgCollective id => EvSgCollective id :: nil
  | SIf pid _ t_br e_br =>
      if oracle pid 0 b t
      then eval_simt oracle fuel b t t_br
      else eval_simt oracle fuel b t e_br
  | SLoop pid _ body =>
      eval_loop oracle fuel pid (fun f' => eval_simt oracle f' b t body) 0 b t
  end.

Lemma filter_app_eq : forall (A : Type) (f : A -> bool) (l1 l2 : list A),
  filter f (l1 ++ l2) = filter f l1 ++ filter f l2.
Proof.
  intros A f l1 l2. induction l1 as [|x xs IH]; simpl; [reflexivity|].
  destruct (f x); simpl; rewrite IH; reflexivity.
Qed.

Lemma no_wg_barriers_when_non_wg_pc :
  forall s oracle fuel b t pc,
    pc <> UWorkgroup ->
    check_simt_stmt pc s = true ->
    filter is_wg_event (eval_simt oracle fuel b t s) = nil.
Proof.
  induction s; intros oracle fuel b t pc Hpc Hchk; simpl in *.
  - reflexivity.
  - apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    rewrite filter_app_eq, (IHs1 oracle fuel b t pc Hpc H1), (IHs2 oracle fuel b t pc Hpc H2).
    reflexivity.
  - destruct pc; [contradiction|discriminate|discriminate].
  - reflexivity.
  - apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    assert (Hj : u_join pc cond_u <> UWorkgroup) by (destruct pc, cond_u; try contradiction; discriminate).
    destruct (oracle pred_id 0 b t); [eapply IHs1|eapply IHs2]; eauto.
  - assert (Hj : u_join pc cond_u <> UWorkgroup) by (destruct pc, cond_u; try contradiction; discriminate).
    generalize 0 as iter.
    induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
    destruct (oracle pred_id iter b t); [|reflexivity].
    rewrite filter_app_eq, (IHs oracle f' b t (u_join pc cond_u) Hj Hchk), IHf.
    reflexivity.
Qed.

Lemma no_events_when_lane_pc :
  forall s oracle fuel b t,
    check_simt_stmt ULane s = true ->
    eval_simt oracle fuel b t s = nil.
Proof.
  induction s; intros oracle fuel b t Hchk; simpl in *; try reflexivity; try discriminate.
  - apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    rewrite (IHs1 oracle fuel b t H1), (IHs2 oracle fuel b t H2). reflexivity.
  - apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    destruct (oracle pred_id 0 b t); [eapply IHs1|eapply IHs2]; eauto.
  - generalize 0 as iter.
    induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
    destruct (oracle pred_id iter b t); [|reflexivity].
    rewrite (IHs oracle f' b t Hchk), IHf. reflexivity.
Qed.

(* Theorem 1: Unambiguous Workgroup Barrier Participation *)
Theorem check_simt_wg_barrier_agreement :
  forall s oracle fuel b t1 t2,
    stmt_oracle_valid oracle s ->
    check_simt_kernel s = true ->
    filter is_wg_event (eval_simt oracle fuel b t1 s) =
    filter is_wg_event (eval_simt oracle fuel b t2 s).
Proof.
  unfold check_simt_kernel.
  induction s; intros oracle fuel b t1 t2 Hval Hchk; simpl in *.
  - reflexivity.
  - destruct Hval as [Hv1 Hv2]. apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    rewrite !filter_app_eq, (IHs1 oracle fuel b t1 t2 Hv1 H1), (IHs2 oracle fuel b t1 t2 Hv2 H2).
    reflexivity.
  - reflexivity.
  - reflexivity.
  - destruct Hval as [Hor [Hv1 Hv2]]. apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    destruct cond_u.
    + rewrite (Hor 0 b t1 t2).
      destruct (oracle pred_id 0 b t2); [apply IHs1|apply IHs2]; auto.
    + assert (Hne : USubgroup <> UWorkgroup) by discriminate.
      destruct (oracle pred_id 0 b t1), (oracle pred_id 0 b t2);
        rewrite ?(@no_wg_barriers_when_non_wg_pc s1 oracle fuel b t1 USubgroup Hne H1),
                ?(@no_wg_barriers_when_non_wg_pc s1 oracle fuel b t2 USubgroup Hne H1),
                ?(@no_wg_barriers_when_non_wg_pc s2 oracle fuel b t1 USubgroup Hne H2),
                ?(@no_wg_barriers_when_non_wg_pc s2 oracle fuel b t2 USubgroup Hne H2);
        reflexivity.
    + assert (Hne : ULane <> UWorkgroup) by discriminate.
      destruct (oracle pred_id 0 b t1), (oracle pred_id 0 b t2);
        rewrite ?(@no_wg_barriers_when_non_wg_pc s1 oracle fuel b t1 ULane Hne H1),
                ?(@no_wg_barriers_when_non_wg_pc s1 oracle fuel b t2 ULane Hne H1),
                ?(@no_wg_barriers_when_non_wg_pc s2 oracle fuel b t1 ULane Hne H2),
                ?(@no_wg_barriers_when_non_wg_pc s2 oracle fuel b t2 ULane Hne H2);
        reflexivity.
  - destruct Hval as [Hor Hv].
    destruct cond_u.
    + generalize 0 as iter.
      induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
      rewrite (Hor iter b t1 t2).
      destruct (oracle pred_id iter b t2); [|reflexivity].
      rewrite !filter_app_eq, (IHs oracle f' b t1 t2 Hv Hchk), IHf. reflexivity.
    + assert (Hne : USubgroup <> UWorkgroup) by discriminate.
      assert (Hnil : forall x, filter is_wg_event (eval_loop oracle fuel pred_id (fun f' => eval_simt oracle f' b x s) 0 b x) = nil).
      { intro x. generalize 0 as iter. induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
        destruct (oracle pred_id iter b x); [|reflexivity].
        rewrite filter_app_eq, (@no_wg_barriers_when_non_wg_pc s oracle f' b x USubgroup Hne Hchk), IHf. reflexivity. }
      rewrite (Hnil t1), (Hnil t2). reflexivity.
    + assert (Hne : ULane <> UWorkgroup) by discriminate.
      assert (Hnil : forall x, filter is_wg_event (eval_loop oracle fuel pred_id (fun f' => eval_simt oracle f' b x s) 0 b x) = nil).
      { intro x. generalize 0 as iter. induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
        destruct (oracle pred_id iter b x); [|reflexivity].
        rewrite filter_app_eq, (@no_wg_barriers_when_non_wg_pc s oracle f' b x ULane Hne Hchk), IHf. reflexivity. }
      rewrite (Hnil t1), (Hnil t2). reflexivity.
Qed.

(* Theorem 2: Unambiguous Subgroup / Warp Collective Participation *)
Theorem check_simt_sg_collective_agreement :
  forall s oracle fuel b t1 t2 pc,
    u_le pc USubgroup = true ->
    Nat.div t1 32 = Nat.div t2 32 ->
    stmt_oracle_valid oracle s ->
    check_simt_stmt pc s = true ->
    eval_simt oracle fuel b t1 s = eval_simt oracle fuel b t2 s.
Proof.
  induction s; intros oracle fuel b t1 t2 pc Hpc Hwarp Hval Hchk; simpl in *.
  - reflexivity.
  - destruct Hval as [Hv1 Hv2]. apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    rewrite (IHs1 oracle fuel b t1 t2 pc Hpc Hwarp Hv1 H1),
            (IHs2 oracle fuel b t1 t2 pc Hpc Hwarp Hv2 H2).
    reflexivity.
  - reflexivity.
  - reflexivity.
  - destruct Hval as [Hor [Hv1 Hv2]]. apply andb_true_iff in Hchk. destruct Hchk as [H1 H2].
    destruct cond_u.
    + rewrite (Hor 0 b t1 t2).
      assert (Hle' : u_le (u_join pc UWorkgroup) USubgroup = true)
        by (destruct pc; simpl in *; try discriminate; reflexivity).
      destruct (oracle pred_id 0 b t2); [eapply IHs1|eapply IHs2]; eauto.
    + rewrite (Hor 0 b t1 t2 Hwarp).
      assert (Hle' : u_le (u_join pc USubgroup) USubgroup = true)
        by (destruct pc; simpl in *; try discriminate; reflexivity).
      destruct (oracle pred_id 0 b t2); [eapply IHs1|eapply IHs2]; eauto.
    + assert (Hj : u_join pc ULane = ULane) by (destruct pc; reflexivity).
      rewrite Hj in H1, H2.
      destruct (oracle pred_id 0 b t1), (oracle pred_id 0 b t2);
        rewrite ?(@no_events_when_lane_pc s1 oracle fuel b t1 H1),
                ?(@no_events_when_lane_pc s1 oracle fuel b t2 H1),
                ?(@no_events_when_lane_pc s2 oracle fuel b t1 H2),
                ?(@no_events_when_lane_pc s2 oracle fuel b t2 H2);
        reflexivity.
  - destruct Hval as [Hor Hv].
    destruct cond_u.
    + assert (Hle' : u_le (u_join pc UWorkgroup) USubgroup = true)
        by (destruct pc; simpl in *; try discriminate; reflexivity).
      generalize 0 as iter.
      induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
      rewrite (Hor iter b t1 t2).
      destruct (oracle pred_id iter b t2); [|reflexivity].
      rewrite (IHs oracle f' b t1 t2 (u_join pc UWorkgroup) Hle' Hwarp Hv Hchk), IHf.
      reflexivity.
    + assert (Hle' : u_le (u_join pc USubgroup) USubgroup = true)
        by (destruct pc; simpl in *; try discriminate; reflexivity).
      generalize 0 as iter.
      induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
      rewrite (Hor iter b t1 t2 Hwarp).
      destruct (oracle pred_id iter b t2); [|reflexivity].
      rewrite (IHs oracle f' b t1 t2 (u_join pc USubgroup) Hle' Hwarp Hv Hchk), IHf.
      reflexivity.
    + assert (Hj : u_join pc ULane = ULane) by (destruct pc; reflexivity).
      rewrite Hj in Hchk.
      assert (Hnil : forall x, eval_loop oracle fuel pred_id (fun f' => eval_simt oracle f' b x s) 0 b x = nil).
      { intro x. generalize 0 as iter. induction fuel as [|f' IHf]; intro iter; simpl; [reflexivity|].
        destruct (oracle pred_id iter b x); [|reflexivity].
        rewrite (@no_events_when_lane_pc s oracle f' b x Hchk), IHf. reflexivity. }
      rewrite (Hnil t1), (Hnil t2). reflexivity.
Qed.
