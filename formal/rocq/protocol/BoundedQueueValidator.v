(* Metreon Shared Bounded-Queue Protocol Strategy & Certificate Validator *)
From Coq Require Import Arith Bool List PeanoNat Lia.
Import ListNotations.

Set Implicit Arguments.

Inductive ResidencyKind : Type :=
| ResWorkgroupLocal
| ResCooperativeGrid
| ResUnscheduledGrid.

Inductive PublicationOrder : Type :=
| PubRelaxed
| PubAcquireWG
| PubReleaseWG
| PubAcqRelWG
| PubAcquireDev
| PubReleaseDev
| PubAcqRelDev.

Definition pub_sufficient (r : ResidencyKind) (p : PublicationOrder) : bool :=
  match r, p with
  | ResWorkgroupLocal, PubAcqRelWG => true
  | ResWorkgroupLocal, PubAcqRelDev => true
  | ResCooperativeGrid, PubAcqRelDev => true
  | _, _ => false
  end.

Record QueueSpec : Type := mkQueueSpec {
  qs_capacity : nat;
  qs_seeded : nat;
  qs_residency : ResidencyKind;
  qs_publication : PublicationOrder;
  qs_blocking : bool
}.

Record QueueState : Type := mkQueueState {
  q_free : nat;
  q_reserved : nat;
  q_queued : nat
}.

Definition queue_conserves (cap : nat) (qs : QueueState) : bool :=
  Nat.eqb (q_free qs + q_reserved qs + q_queued qs) cap.

Inductive StepKind : Type :=
| StepInternal
| StepSend (q_idx : nat)
| StepRecv (q_idx : nat).

Record CertState : Type := mkCertState {
  cs_id : nat;
  cs_terminal : bool;
  cs_queues : list QueueState
}.

Record CertEdge : Type := mkCertEdge {
  ce_from : nat;
  ce_to : nat;
  ce_kind : StepKind
}.

Record CompatibilityCertificate : Type := mkCertificate {
  cert_queues : list QueueSpec;
  cert_initial : nat;
  cert_states : list CertState;
  cert_edges : list CertEdge
}.

Definition queue_spec_valid (spec : QueueSpec) : bool :=
  Nat.leb 1 (qs_capacity spec) &&
  Nat.leb (qs_capacity spec) 2 &&
  Nat.leb (qs_seeded spec) (qs_capacity spec) &&
  (if qs_blocking spec then
     match qs_residency spec with
     | ResUnscheduledGrid => false
     | _ => pub_sufficient (qs_residency spec) (qs_publication spec)
     end
   else true).

Fixpoint check_queues_conserve (specs : list QueueSpec) (qss : list QueueState) : bool :=
  match specs, qss with
  | nil, nil => true
  | sp :: sps, qs :: qrest =>
      queue_conserves (qs_capacity sp) qs && check_queues_conserve sps qrest
  | _, _ => false
  end.

Fixpoint queues_match_seed (specs : list QueueSpec) (qss : list QueueState) : bool :=
  match specs, qss with
  | nil, nil => true
  | sp :: sps, qs :: qrest =>
      Nat.eqb (q_queued qs) (qs_seeded sp) &&
      Nat.eqb (q_reserved qs) 0 &&
      Nat.eqb (q_free qs) (qs_capacity sp - qs_seeded sp) &&
      queues_match_seed sps qrest
  | _, _ => false
  end.

Fixpoint find_state (sts : list CertState) (sid : nat) : option CertState :=
  match sts with
  | nil => None
  | st :: rest => if Nat.eqb (cs_id st) sid then Some st else find_state rest sid
  end.

Definition queue_step_consistent (kind : StepKind) (idx : nat) (q1 q2 : QueueState) : bool :=
  match kind with
  | StepInternal =>
      Nat.eqb (q_free q1) (q_free q2) &&
      Nat.eqb (q_reserved q1) (q_reserved q2) &&
      Nat.eqb (q_queued q1) (q_queued q2)
  | StepSend q_idx =>
      if Nat.eqb idx q_idx then
        Nat.ltb 0 (q_free q1) &&
        Nat.eqb (q_free q2 + 1) (q_free q1) &&
        Nat.eqb (q_reserved q2) (q_reserved q1) &&
        Nat.eqb (q_queued q2) (q_queued q1 + 1)
      else
        Nat.eqb (q_free q1) (q_free q2) &&
        Nat.eqb (q_reserved q1) (q_reserved q2) &&
        Nat.eqb (q_queued q1) (q_queued q2)
  | StepRecv q_idx =>
      if Nat.eqb idx q_idx then
        Nat.ltb 0 (q_queued q1) &&
        Nat.eqb (q_free q2) (q_free q1 + 1) &&
        Nat.eqb (q_reserved q2) (q_reserved q1) &&
        Nat.eqb (q_queued q2 + 1) (q_queued q1)
      else
        Nat.eqb (q_free q1) (q_free q2) &&
        Nat.eqb (q_reserved q1) (q_reserved q2) &&
        Nat.eqb (q_queued q1) (q_queued q2)
  end.

Fixpoint check_queue_step_list (kind : StepKind) (idx : nat)
                               (qs1 qs2 : list QueueState) : bool :=
  match qs1, qs2 with
  | nil, nil => true
  | a :: r1, b :: r2 =>
      queue_step_consistent kind idx a b && check_queue_step_list kind (S idx) r1 r2
  | _, _ => false
  end.

Definition edge_valid (sts : list CertState) (e : CertEdge) : bool :=
  match find_state sts (ce_from e), find_state sts (ce_to e) with
  | Some s1, Some s2 => check_queue_step_list (ce_kind e) 0 (cs_queues s1) (cs_queues s2)
  | _, _ => false
  end.

Definition state_has_outgoing (edges : list CertEdge) (sid : nat) : bool :=
  existsb (fun e => Nat.eqb (ce_from e) sid) edges.

Definition state_valid (specs : list QueueSpec) (edges : list CertEdge) (st : CertState) : bool :=
  check_queues_conserve specs (cs_queues st) &&
  if cs_terminal st then queues_match_seed specs (cs_queues st)
  else state_has_outgoing edges (cs_id st).

Definition validate_certificate (cert : CompatibilityCertificate) : bool :=
  forallb queue_spec_valid (cert_queues cert) &&
  match find_state (cert_states cert) (cert_initial cert) with
  | None => false
  | Some init_st =>
      queues_match_seed (cert_queues cert) (cs_queues init_st) &&
      forallb (state_valid (cert_queues cert) (cert_edges cert)) (cert_states cert) &&
      forallb (edge_valid (cert_states cert)) (cert_edges cert)
  end.

(* --- Mechanized Invariant & Trace Soundness Proofs (Zero Admitted) --- *)

Lemma queue_step_preserves_sum :
  forall kind idx q1 q2,
    queue_step_consistent kind idx q1 q2 = true ->
    q_free q2 + q_reserved q2 + q_queued q2 = q_free q1 + q_reserved q1 + q_queued q1.
Proof.
  intros kind idx q1 q2 H.
  destruct kind; simpl in H.
  - repeat rewrite andb_true_iff in H. destruct H as [[Hf Hr] Hq].
    apply Nat.eqb_eq in Hf, Hr, Hq. lia.
  - destruct (Nat.eqb idx q_idx).
    + repeat rewrite andb_true_iff in H. destruct H as [[[Hlt Hf] Hr] Hq].
      apply Nat.ltb_lt in Hlt. apply Nat.eqb_eq in Hf, Hr, Hq. lia.
    + repeat rewrite andb_true_iff in H. destruct H as [[Hf Hr] Hq].
      apply Nat.eqb_eq in Hf, Hr, Hq. lia.
  - destruct (Nat.eqb idx q_idx).
    + repeat rewrite andb_true_iff in H. destruct H as [[[Hlt Hf] Hr] Hq].
      apply Nat.ltb_lt in Hlt. apply Nat.eqb_eq in Hf, Hr, Hq. lia.
    + repeat rewrite andb_true_iff in H. destruct H as [[Hf Hr] Hq].
      apply Nat.eqb_eq in Hf, Hr, Hq. lia.
Qed.

Lemma find_state_In :
  forall sts sid st, find_state sts sid = Some st -> In st sts /\ cs_id st = sid.
Proof.
  induction sts as [|x xs IH]; simpl; intros sid st H; [discriminate|].
  destruct (Nat.eqb (cs_id x) sid) eqn:Heq.
  - inversion H; subst. apply Nat.eqb_eq in Heq. split; [left; reflexivity | exact Heq].
  - apply IH in H. destruct H as [Hin Hid]. split; [right; exact Hin | exact Hid].
Qed.

Lemma check_queues_conserve_nth :
  forall specs qss,
    check_queues_conserve specs qss = true ->
    length specs = length qss /\
    forall i sp qs,
      nth_error specs i = Some sp ->
      nth_error qss i = Some qs ->
      q_free qs + q_reserved qs + q_queued qs = qs_capacity sp.
Proof.
  induction specs as [|sp sps IH]; intros qss H; destruct qss as [|qs qrest];
    simpl in H; try discriminate.
  - split; [reflexivity|]. intros i sp0 qs0 Hn. destruct i; discriminate.
  - apply andb_true_iff in H. destruct H as [Hc Hrest].
    apply IH in Hrest. destruct Hrest as [Hlen Hnth].
    split; [simpl; f_equal; exact Hlen|].
    intros i sp0 qs0 H1 H2. destruct i as [|i']; simpl in *.
    + inversion H1; inversion H2; subst. unfold queue_conserves in Hc.
      apply Nat.eqb_eq in Hc. exact Hc.
    + eapply Hnth; eauto.
Qed.

Lemma queues_match_seed_nth :
  forall specs qss,
    queues_match_seed specs qss = true ->
    length specs = length qss /\
    forall i sp qs,
      nth_error specs i = Some sp ->
      nth_error qss i = Some qs ->
      q_queued qs = qs_seeded sp /\
      q_reserved qs = 0 /\
      q_free qs = qs_capacity sp - qs_seeded sp.
Proof.
  induction specs as [|sp sps IH]; intros qss H; destruct qss as [|qs qrest];
    simpl in H; try discriminate.
  - split; [reflexivity|]. intros i sp0 qs0 Hn. destruct i; discriminate.
  - repeat rewrite andb_true_iff in H. destruct H as [[[Hq Hr] Hf] Hrest].
    apply IH in Hrest. destruct Hrest as [Hlen Hnth].
    split; [simpl; f_equal; exact Hlen|].
    intros i sp0 qs0 H1 H2. destruct i as [|i']; simpl in *.
    + inversion H1; inversion H2; subst.
      apply Nat.eqb_eq in Hq, Hr, Hf. repeat split; assumption.
    + eapply Hnth; eauto.
Qed.

Inductive Reachable (cert : CompatibilityCertificate) : CertState -> Prop :=
| ReachInit : forall st,
    find_state (cert_states cert) (cert_initial cert) = Some st ->
    Reachable cert st
| ReachStep : forall s1 s2 e,
    Reachable cert s1 ->
    In e (cert_edges cert) ->
    ce_from e = cs_id s1 ->
    find_state (cert_states cert) (ce_to e) = Some s2 ->
    Reachable cert s2.

Lemma reachable_in_states :
  forall cert st, Reachable cert st -> In st (cert_states cert).
Proof.
  intros cert st Hr. destruct Hr as [st0 Hinit | s1 s2 e Hr1 HinE Hfrom Hto].
  - apply find_state_In in Hinit. exact (proj1 Hinit).
  - apply find_state_In in Hto. exact (proj1 Hto).
Qed.

Theorem validate_certificate_sound :
  forall cert,
    validate_certificate cert = true ->
    (* 1. Every queue specification respects capacity bounds and residency/publication scope *)
    (forall sp, In sp (cert_queues cert) ->
       1 <= qs_capacity sp <= 2 /\
       qs_seeded sp <= qs_capacity sp /\
       (qs_blocking sp = true ->
          qs_residency sp <> ResUnscheduledGrid /\
          pub_sufficient (qs_residency sp) (qs_publication sp) = true)) /\
    (* 2. Every reachable state conserves all queue credits, returns cleanly to
          initial quiescent/seeded counts if terminal, and is deadlock-free
          (has an outgoing valid transition) if non-terminal *)
    (forall st, Reachable cert st ->
       (forall i sp qs,
          nth_error (cert_queues cert) i = Some sp ->
          nth_error (cs_queues st) i = Some qs ->
          q_free qs + q_reserved qs + q_queued qs = qs_capacity sp) /\
       (cs_terminal st = true ->
          forall i sp qs,
            nth_error (cert_queues cert) i = Some sp ->
            nth_error (cs_queues st) i = Some qs ->
            q_queued qs = qs_seeded sp /\
            q_reserved qs = 0 /\
            q_free qs = qs_capacity sp - qs_seeded sp) /\
       (cs_terminal st = false ->
          exists e s2,
            In e (cert_edges cert) /\
            ce_from e = cs_id st /\
            find_state (cert_states cert) (ce_to e) = Some s2 /\
            Reachable cert s2)).
Proof.
  intros cert Hval.
  unfold validate_certificate in Hval.
  apply andb_true_iff in Hval. destruct Hval as [Hspecs Hrest].
  destruct (find_state (cert_states cert) (cert_initial cert)) eqn:Hinit; [|discriminate].
  apply andb_true_iff in Hrest. destruct Hrest as [Hse Hedge].
  apply andb_true_iff in Hse. destruct Hse as [Hseed Hstates].
  rewrite forallb_forall in Hspecs, Hstates, Hedge.
  split.
  - intros sp Hin. apply Hspecs in Hin. unfold queue_spec_valid in Hin.
    repeat rewrite andb_true_iff in Hin. destruct Hin as [[[Hc1 Hc2] Hsd] Hblk].
    apply Nat.leb_le in Hc1. apply Nat.leb_le in Hc2. apply Nat.leb_le in Hsd.
    split; [lia | split; [lia | ]].
    intro Hb. rewrite Hb in Hblk.
    destruct (qs_residency sp).
    + split; [discriminate | exact Hblk].
    + split; [discriminate | exact Hblk].
    + discriminate.
  - intros st Hreach.
    pose proof (reachable_in_states Hreach) as HinSt.
    apply Hstates in HinSt. unfold state_valid in HinSt.
    apply andb_true_iff in HinSt. destruct HinSt as [Hcons Hterm].
    split; [ | split].
    + intros i sp qs H1 H2.
      eapply (proj2 (@check_queues_conserve_nth _ _ Hcons)); eauto.
    + intros Ht i sp qs H1 H2. rewrite Ht in Hterm.
      eapply (proj2 (@queues_match_seed_nth _ _ Hterm)); eauto.
    + intro Hnt. rewrite Hnt in Hterm. unfold state_has_outgoing in Hterm.
      apply existsb_exists in Hterm. destruct Hterm as [e [HinE Hfrom]].
      apply Nat.eqb_eq in Hfrom.
      pose proof (Hedge e HinE) as Hev. unfold edge_valid in Hev.
      destruct (find_state (cert_states cert) (ce_from e)) eqn:Hf1; [|discriminate].
      destruct (find_state (cert_states cert) (ce_to e)) eqn:Hf2; [|discriminate].
      exists e, c1. split; [exact HinE | split; [exact Hfrom | split; [exact Hf2 | eapply ReachStep; eauto]]].
Qed.
