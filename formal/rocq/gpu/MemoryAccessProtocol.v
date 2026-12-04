(* Metreon Two-Level Epoch Affine Memory-Access Protocol & DRF Witness Checker *)
From Coq Require Import ZArith Bool List PeanoNat Lia.
Import ListNotations.
Open Scope Z_scope.

Set Implicit Arguments.

Inductive MemSpace : Type :=
| MSGlobal1
| MSShared3.

Definition mem_space_eqb (a b : MemSpace) : bool :=
  match a, b with
  | MSGlobal1, MSGlobal1 | MSShared3, MSShared3 => true
  | _, _ => false
  end.

Inductive AccessMode : Type :=
| MRead
| MWrite.

Definition is_write (m : AccessMode) : bool :=
  match m with
  | MRead => false
  | MWrite => true
  end.

Record ThreadCoord : Type := mkCoord {
  tc_bid : Z;
  tc_tid : Z;
  tc_bdim : Z
}.

Definition valid_coord (c : ThreadCoord) : Prop :=
  0 <= tc_bid c /\ 0 <= tc_tid c < tc_bdim c /\ 0 < tc_bdim c.

Definition warp_of (c : ThreadCoord) : Z :=
  Z.div (tc_tid c) 32.

(* Symbolic affine index: c0 + c_bid * bid + c_tid * tid + c_gid * (bid * bdim) + c_iv * iv *)
Record AffineExpr : Type := mkAff {
  ae_c0 : Z;
  ae_bid : Z;
  ae_tid : Z;
  ae_gid : Z;
  ae_iv : Z
}.

Definition eval_affine (e : AffineExpr) (c : ThreadCoord) (iv : Z) : Z :=
  ae_c0 e + ae_bid e * tc_bid c + ae_tid e * tc_tid c +
  ae_gid e * (tc_bid c * tc_bdim c) + ae_iv e * iv.

Record AccessGuard : Type := mkGuard {
  g_eq_bid : option Z;
  g_eq_tid : option Z;
  g_eq_warp : option Z
}.

Definition opt_z_holds (o : option Z) (v : Z) : Prop :=
  match o with
  | None => True
  | Some k => v = k
  end.

Definition guard_holds (g : AccessGuard) (c : ThreadCoord) : Prop :=
  opt_z_holds (g_eq_bid g) (tc_bid c) /\
  opt_z_holds (g_eq_tid g) (tc_tid c) /\
  opt_z_holds (g_eq_warp g) (warp_of c).

Record AccessEvent : Type := mkAccess {
  ev_buf : nat;
  ev_space : MemSpace;
  ev_mode : AccessMode;
  ev_wg_epoch : nat;
  ev_sg_epoch : nat;
  ev_guard : AccessGuard;
  ev_index : AffineExpr
}.

Definition epochs_ordered (e1 e2 : AccessEvent) (c1 c2 : ThreadCoord) : Prop :=
  (tc_bid c1 = tc_bid c2 /\ ev_wg_epoch e1 <> ev_wg_epoch e2) \/
  (tc_bid c1 = tc_bid c2 /\ warp_of c1 = warp_of c2 /\ ev_sg_epoch e1 <> ev_sg_epoch e2).

Definition same_memory_domain (sp : MemSpace) (c1 c2 : ThreadCoord) : Prop :=
  match sp with
  | MSGlobal1 => True
  | MSShared3 => tc_bid c1 = tc_bid c2
  end.

Definition pair_drf (e1 e2 : AccessEvent) : Prop :=
  forall c1 c2 iv1 iv2,
    valid_coord c1 ->
    valid_coord c2 ->
    tc_bdim c1 = tc_bdim c2 ->
    (tc_bid c1 <> tc_bid c2 \/ tc_tid c1 <> tc_tid c2) ->
    ev_buf e1 = ev_buf e2 ->
    ev_space e1 = ev_space e2 ->
    (ev_mode e1 = MWrite \/ ev_mode e2 = MWrite) ->
    same_memory_domain (ev_space e1) c1 c2 ->
    guard_holds (ev_guard e1) c1 ->
    guard_holds (ev_guard e2) c2 ->
    ~ epochs_ordered e1 e2 c1 c2 ->
    eval_affine (ev_index e1) c1 iv1 <> eval_affine (ev_index e2) c2 iv2.

Definition opt_z_disjoint (o1 o2 : option Z) : bool :=
  match o1, o2 with
  | Some k1, Some k2 => negb (Z.eqb k1 k2)
  | _, _ => false
  end.

Definition opt_z_same (o1 o2 : option Z) : bool :=
  match o1, o2 with
  | Some k1, Some k2 => Z.eqb k1 k2
  | _, _ => false
  end.

Definition same_block_implied (e1 e2 : AccessEvent) : bool :=
  mem_space_eqb (ev_space e1) MSShared3 ||
  opt_z_same (g_eq_bid (ev_guard e1)) (g_eq_bid (ev_guard e2)).

Definition same_warp_implied (e1 e2 : AccessEvent) : bool :=
  opt_z_same (g_eq_warp (ev_guard e1)) (g_eq_warp (ev_guard e2)).

Definition affine_disjoint_dec (e1 e2 : AccessEvent) : bool :=
  let a1 := ev_index e1 in
  let a2 := ev_index e2 in
  (* Case A: constant disjoint offsets *)
  (Z.eqb (ae_bid a1) 0 && Z.eqb (ae_tid a1) 0 && Z.eqb (ae_gid a1) 0 && Z.eqb (ae_iv a1) 0 &&
   Z.eqb (ae_bid a2) 0 && Z.eqb (ae_tid a2) 0 && Z.eqb (ae_gid a2) 0 && Z.eqb (ae_iv a2) 0 &&
   negb (Z.eqb (ae_c0 a1) (ae_c0 a2)))
  ||
  (* Case B: exact linear global thread ID `c0 + bid * bdim + tid` *)
  (Z.eqb (ae_c0 a1) (ae_c0 a2) &&
   Z.eqb (ae_bid a1) 0 && Z.eqb (ae_bid a2) 0 &&
   Z.eqb (ae_tid a1) 1 && Z.eqb (ae_tid a2) 1 &&
   Z.eqb (ae_gid a1) 1 && Z.eqb (ae_gid a2) 1 &&
   Z.eqb (ae_iv a1) 0 && Z.eqb (ae_iv a2) 0)
  ||
  (* Case C: shared-memory or same-block injective thread stride `c0 + k * tid` (k <> 0) *)
  (same_block_implied e1 e2 &&
   Z.eqb (ae_c0 a1) (ae_c0 a2) &&
   Z.eqb (ae_bid a1) 0 && Z.eqb (ae_bid a2) 0 &&
   Z.eqb (ae_gid a1) 0 && Z.eqb (ae_gid a2) 0 &&
   Z.eqb (ae_iv a1) 0 && Z.eqb (ae_iv a2) 0 &&
   Z.eqb (ae_tid a1) (ae_tid a2) &&
   negb (Z.eqb (ae_tid a1) 0)).

Definition pair_drf_dec (e1 e2 : AccessEvent) : bool :=
  negb (Nat.eqb (ev_buf e1) (ev_buf e2)) ||
  negb (mem_space_eqb (ev_space e1) (ev_space e2)) ||
  negb (is_write (ev_mode e1) || is_write (ev_mode e2)) ||
  (* Shared memory is per-block, so distinct block guards cannot access the same shared bank *)
  (mem_space_eqb (ev_space e1) MSShared3 &&
   opt_z_disjoint (g_eq_bid (ev_guard e1)) (g_eq_bid (ev_guard e2))) ||
  (* Same block + distinct workgroup epoch *)
  (same_block_implied e1 e2 && negb (Nat.eqb (ev_wg_epoch e1) (ev_wg_epoch e2))) ||
  (* Same block + same fixed thread guard -> impossible for two distinct threads! *)
  (same_block_implied e1 e2 && opt_z_same (g_eq_tid (ev_guard e1)) (g_eq_tid (ev_guard e2))) ||
  (* Same block + same warp + distinct subgroup epoch *)
  (same_block_implied e1 e2 && same_warp_implied e1 e2 &&
   negb (Nat.eqb (ev_sg_epoch e1) (ev_sg_epoch e2))) ||
  (* Affine injective / constant-disjoint index proof *)
  affine_disjoint_dec e1 e2.

Fixpoint check_access_pairs (e : AccessEvent) (rest : list AccessEvent) : bool :=
  match rest with
  | nil => true
  | e2 :: tl => pair_drf_dec e e2 && pair_drf_dec e2 e && check_access_pairs e tl
  end.

Fixpoint check_access_protocol (events : list AccessEvent) : bool :=
  match events with
  | nil => true
  | e :: rest => pair_drf_dec e e && check_access_pairs e rest && check_access_protocol rest
  end.

Lemma linear_gid_injective :
  forall b1 t1 b2 t2 d,
    0 <= t1 < d ->
    0 <= t2 < d ->
    b1 * d + t1 = b2 * d + t2 ->
    b1 = b2 /\ t1 = t2.
Proof.
  intros b1 t1 b2 t2 d Ht1 Ht2 Heq.
  assert (Hb : b1 = b2).
  { destruct (Z_lt_ge_dec b1 b2); [nia|].
    destruct (Z_lt_ge_dec b2 b1); [nia|lia]. }
  subst. split; [reflexivity|lia].
Qed.

Lemma same_block_implied_sound :
  forall e1 e2 c1 c2,
    same_block_implied e1 e2 = true ->
    same_memory_domain (ev_space e1) c1 c2 ->
    guard_holds (ev_guard e1) c1 ->
    guard_holds (ev_guard e2) c2 ->
    tc_bid c1 = tc_bid c2.
Proof.
  intros e1 e2 c1 c2 Hsb Hdom Hg1 Hg2.
  unfold same_block_implied in Hsb.
  apply orb_true_iff in Hsb. destruct Hsb as [Hsh|Hb].
  - destruct (ev_space e1); simpl in *; [discriminate|exact Hdom].
  - unfold opt_z_same in Hb.
    destruct Hg1 as [Hb1 _]. destruct Hg2 as [Hb2 _].
    destruct (g_eq_bid (ev_guard e1)), (g_eq_bid (ev_guard e2)); try discriminate.
    apply Z.eqb_eq in Hb. simpl in *. lia.
Qed.

Lemma same_warp_implied_sound :
  forall e1 e2 c1 c2,
    same_warp_implied e1 e2 = true ->
    guard_holds (ev_guard e1) c1 ->
    guard_holds (ev_guard e2) c2 ->
    warp_of c1 = warp_of c2.
Proof.
  intros e1 e2 c1 c2 Hsw Hg1 Hg2.
  unfold same_warp_implied, opt_z_same in Hsw.
  destruct Hg1 as [_ [_ Hw1]]. destruct Hg2 as [_ [_ Hw2]].
  destruct (g_eq_warp (ev_guard e1)), (g_eq_warp (ev_guard e2)); try discriminate.
  apply Z.eqb_eq in Hsw. simpl in *. lia.
Qed.

Theorem pair_drf_dec_sound :
  forall e1 e2, pair_drf_dec e1 e2 = true -> pair_drf e1 e2.
Proof.
  intros e1 e2 Hdec c1 c2 iv1 iv2 Hvc1 Hvc2 Hbd Hneq Hbuf Hsp Hwr Hdom Hg1 Hg2 Hnoord.
  unfold pair_drf_dec in Hdec.
  repeat rewrite orb_true_iff in Hdec.
  destruct Hdec as [[[[[[[H1|H2]|H3]|H4]|H5]|H6]|H7]|H8].
  - apply negb_true_iff in H1. apply Nat.eqb_neq in H1. contradiction.
  - apply negb_true_iff in H2. rewrite Hsp in H2.
    destruct (ev_space e2); discriminate.
  - apply negb_true_iff in H3. destruct Hwr as [Hw|Hw]; rewrite Hw in H3; simpl in H3;
      [discriminate | rewrite orb_true_r in H3; discriminate].
  - apply andb_true_iff in H4. destruct H4 as [Hsh Hdisj].
    assert (Hb : tc_bid c1 = tc_bid c2).
    { destruct (ev_space e1); simpl in *; [discriminate|exact Hdom]. }
    unfold opt_z_disjoint in Hdisj.
    destruct Hg1 as [Hb1 _]. destruct Hg2 as [Hb2 _].
    destruct (g_eq_bid (ev_guard e1)), (g_eq_bid (ev_guard e2)); try discriminate.
    apply negb_true_iff in Hdisj. apply Z.eqb_neq in Hdisj. simpl in *. lia.
  - apply andb_true_iff in H5. destruct H5 as [Hsb Hwg].
    apply negb_true_iff in Hwg. apply Nat.eqb_neq in Hwg.
    exfalso. apply Hnoord. left. split; [eapply same_block_implied_sound; eauto | exact Hwg].
  - apply andb_true_iff in H6. destruct H6 as [Hsb Hst].
    assert (Hb : tc_bid c1 = tc_bid c2) by (eapply same_block_implied_sound; eauto).
    unfold opt_z_same in Hst.
    destruct Hg1 as [_ [Ht1 _]]. destruct Hg2 as [_ [Ht2 _]].
    destruct (g_eq_tid (ev_guard e1)), (g_eq_tid (ev_guard e2)); try discriminate.
    apply Z.eqb_eq in Hst. simpl in *. lia.
  - apply andb_true_iff in H7. destruct H7 as [Hbw Hsg].
    apply andb_true_iff in Hbw. destruct Hbw as [Hsb Hsw].
    apply negb_true_iff in Hsg. apply Nat.eqb_neq in Hsg.
    exfalso. apply Hnoord. right. repeat split.
    + eapply same_block_implied_sound; eauto.
    + eapply same_warp_implied_sound; eauto.
    + exact Hsg.
  - unfold affine_disjoint_dec in H8.
    repeat rewrite orb_true_iff in H8.
    unfold eval_affine.
    destruct H8 as [[HcA|HcB]|HcC].
    + repeat rewrite andb_true_iff in HcA.
      destruct HcA as [[[[[[[[Hb1 Ht1] Hg1a] Hi1] Hb2] Ht2] Hg2a] Hi2] Hc0].
      apply Z.eqb_eq in Hb1, Ht1, Hg1a, Hi1, Hb2, Ht2, Hg2a, Hi2.
      apply negb_true_iff in Hc0. apply Z.eqb_neq in Hc0.
      rewrite Hb1, Ht1, Hg1a, Hi1, Hb2, Ht2, Hg2a, Hi2. lia.
    + repeat rewrite andb_true_iff in HcB.
      destruct HcB as [[[[[[[[Hc0 Hb1] Hb2] Ht1] Ht2] Hg1a] Hg2a] Hi1] Hi2].
      apply Z.eqb_eq in Hc0, Hb1, Hb2, Ht1, Ht2, Hg1a, Hg2a, Hi1, Hi2.
      rewrite Hc0, Hb1, Hb2, Ht1, Ht2, Hg1a, Hg2a, Hi1, Hi2.
      intro Hcol.
      destruct Hvc1 as [_ [Hrt1 _]]. destruct Hvc2 as [_ [Hrt2 _]].
      assert (Hlin : tc_bid c1 * tc_bdim c2 + tc_tid c1 = tc_bid c2 * tc_bdim c2 + tc_tid c2) by lia.
      assert (Hrt1' : 0 <= tc_tid c1 < tc_bdim c2) by lia.
      pose proof (@linear_gid_injective _ _ _ _ _ Hrt1' Hrt2 Hlin) as [Heb Het].
      destruct Hneq; contradiction.
    + repeat rewrite andb_true_iff in HcC.
      destruct HcC as [[[[[[[[[Hsb Hc0] Hb1] Hb2] Hg1a] Hg2a] Hi1] Hi2] Hteq] Htnz].
      assert (Hb : tc_bid c1 = tc_bid c2) by (eapply same_block_implied_sound; eauto).
      apply Z.eqb_eq in Hc0, Hb1, Hb2, Hg1a, Hg2a, Hi1, Hi2, Hteq.
      apply negb_true_iff in Htnz. apply Z.eqb_neq in Htnz.
      rewrite Hc0, Hb1, Hb2, Hg1a, Hg2a, Hi1, Hi2, Hteq.
      intro Hcol.
      assert (Hmul : ae_tid (ev_index e2) * tc_tid c1 = ae_tid (ev_index e2) * tc_tid c2) by lia.
      assert (Hte : tc_tid c1 = tc_tid c2) by nia.
      destruct Hneq; contradiction.
Qed.

Lemma check_access_pairs_sound :
  forall e rest,
    check_access_pairs e rest = true ->
    forall e2, In e2 rest -> pair_drf e e2 /\ pair_drf e2 e.
Proof.
  intros e rest. induction rest as [|x xs IH]; simpl; intros H e2 Hin.
  - contradiction.
  - apply andb_true_iff in H. destruct H as [Hx Htl].
    apply andb_true_iff in Hx. destruct Hx as [H1 H2].
    destruct Hin as [Heq|HtlIn].
    + subst. split; apply pair_drf_dec_sound; assumption.
    + apply IH; assumption.
Qed.

Theorem check_access_protocol_sound :
  forall events,
    check_access_protocol events = true ->
    forall e1 e2, In e1 events -> In e2 events -> pair_drf e1 e2.
Proof.
  induction events as [|e rest IH]; simpl; intros H e1 e2 Hin1 Hin2.
  - contradiction.
  - apply andb_true_iff in H. destruct H as [Hhead Hrest].
    apply andb_true_iff in Hhead. destruct Hhead as [Hself Hpairs].
    destruct Hin1 as [He1|Hr1]; destruct Hin2 as [He2|Hr2]; subst.
    + apply pair_drf_dec_sound. exact Hself.
    + apply (proj1 (@check_access_pairs_sound e1 rest Hpairs e2 Hr2)).
    + apply (proj2 (@check_access_pairs_sound e2 rest Hpairs e1 Hr1)).
    + apply IH; assumption.
Qed.
