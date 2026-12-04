(* Metreon Concrete SPSC Atomic Ring-Buffer Ownership, DRF & FIFO Refinement Proof *)
From Coq Require Import Arith Bool List PeanoNat Lia.
Import ListNotations.

Set Implicit Arguments.

(* Concrete GPU shared-memory SPSC ring buffer matching NVVMBackend / ROCDLBackend:
   - `rb_cap`     : queue capacity C >= 1
   - `rb_head`    : monotonically increasing consumer dequeue counter (`ctrl[0]`)
   - `rb_tail`    : monotonically increasing producer enqueue counter (`ctrl[1]`)
   - `rb_data`    : slot payload memory (`slot -> payload`, indexed modulo C)
   - `rb_pub_tail`: consumer's acquired view of `tail` (via acquire load / `.cta` fence)
   - `rb_pub_head`: producer's acquired view of `head` (via acquire load / `.cta` fence)
*)
Record RingBuffer (A : Type) : Type := mkRB {
  rb_cap : nat;
  rb_head : nat;
  rb_tail : nat;
  rb_pub_head : nat;
  rb_pub_tail : nat;
  rb_data : nat -> A
}.

(* Separation-style slot ownership discipline:
   - Slots `k` with `head <= k < tail` (modulo C) are `QueueOwned` (published by producer
     via release store to `tail`, readable only by consumer once `k < pub_tail`).
   - All other slots are `ProducerWritable` (reclaimed by producer once consumer advances
     `head` with release store and producer observes `tail - pub_head < C` via acquire load).
*)
Inductive SlotOwner : Type :=
| OwnerProducer
| OwnerQueue.

Definition slot_owner (cap head tail slot : nat) : SlotOwner :=
  if existsb (fun k => Nat.eqb (Nat.modulo k cap) slot) (seq head (tail - head))
  then OwnerQueue
  else OwnerProducer.

Definition rb_inv (A : Type) (rb : RingBuffer A) : Prop :=
  rb_cap rb >= 1 /\
  rb_pub_head rb <= rb_head rb /\
  rb_head rb <= rb_pub_tail rb /\
  rb_pub_tail rb <= rb_tail rb /\
  rb_tail rb - rb_head rb <= rb_cap rb.

(* Abstract FIFO queue projection directly from `[rb_head .. rb_tail - 1]` *)
Definition abstract_queue (A : Type) (rb : RingBuffer A) : list A :=
  map (fun k => rb_data rb (Nat.modulo k (rb_cap rb)))
      (seq (rb_head rb) (rb_tail rb - rb_head rb)).

Definition update_slot (A : Type) (mem : nat -> A) (slot : nat) (v : A) : nat -> A :=
  fun s => if Nat.eqb s slot then v else mem s.

(* Acquire synchronization steps (modeling acquire load + workgroup fence) *)
Definition prod_acquire_head (A : Type) (rb : RingBuffer A) : RingBuffer A :=
  mkRB (rb_cap rb) (rb_head rb) (rb_tail rb) (rb_head rb) (rb_pub_tail rb) (rb_data rb).

Definition cons_acquire_tail (A : Type) (rb : RingBuffer A) : RingBuffer A :=
  mkRB (rb_cap rb) (rb_head rb) (rb_tail rb) (rb_pub_head rb) (rb_tail rb) (rb_data rb).

(* Producer enqueue: requires `tail - pub_head < cap`, writes `data[tail mod cap] := v`,
   then release-stores `tail := tail + 1`. *)
Definition prod_enqueue (A : Type) (rb : RingBuffer A) (v : A) : RingBuffer A :=
  mkRB (rb_cap rb) (rb_head rb) (S (rb_tail rb)) (rb_pub_head rb) (rb_pub_tail rb)
       (update_slot (rb_data rb) (Nat.modulo (rb_tail rb) (rb_cap rb)) v).

(* Consumer dequeue: requires `head < pub_tail`, reads `data[head mod cap]`,
   then release-stores `head := head + 1`. *)
Definition cons_dequeue (A : Type) (rb : RingBuffer A) : A * RingBuffer A :=
  (rb_data rb (Nat.modulo (rb_head rb) (rb_cap rb)),
   mkRB (rb_cap rb) (S (rb_head rb)) (rb_tail rb) (rb_pub_head rb) (rb_pub_tail rb) (rb_data rb)).

(* --- Modular Disjointness Lemma --- *)

Lemma mod_distinct_within_cap :
  forall c k1 k2,
    c >= 1 ->
    k1 < k2 ->
    k2 - k1 < c ->
    Nat.modulo k1 c <> Nat.modulo k2 c.
Proof.
  intros c k1 k2 Hc Hlt Hdiff Heq.
  assert (Hnz : c <> 0) by lia.
  pose proof (Nat.div_mod k1 c Hnz) as Hd1.
  pose proof (Nat.div_mod k2 c Hnz) as Hd2.
  assert (Hq : k1 / c <= k2 / c) by (apply Nat.Div0.div_le_mono; lia).
  destruct (Nat.eq_dec (k1 / c) (k2 / c)) as [Hqeq|Hqne].
  - lia.
  - assert (Hstep : k2 / c >= k1 / c + 1) by lia.
    nia.
Qed.

(* Theorem 1: Producer enqueue slot `tail mod C` is strictly disjoint from every
   currently queued slot `[head .. tail - 1]` (Ownership Separation / Slot DRF) *)
Theorem prod_enqueue_slot_disjoint :
  forall A (rb : RingBuffer A),
    rb_inv rb ->
    rb_tail rb - rb_pub_head rb < rb_cap rb ->
    slot_owner (rb_cap rb) (rb_head rb) (rb_tail rb) (Nat.modulo (rb_tail rb) (rb_cap rb)) = OwnerProducer.
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]] Hspace.
  unfold slot_owner.
  destruct (existsb (fun k => Nat.eqb (k mod rb_cap rb) (rb_tail rb mod rb_cap rb))
                    (seq (rb_head rb) (rb_tail rb - rb_head rb))) eqn:Hex; [|reflexivity].
  exfalso. apply existsb_exists in Hex. destruct Hex as [k [Hin Heq]].
  apply in_seq in Hin. apply Nat.eqb_eq in Heq.
  assert (Hlt : k < rb_tail rb) by lia.
  assert (Hdiff : rb_tail rb - k < rb_cap rb) by lia.
  apply (mod_distinct_within_cap Hcap Hlt Hdiff). exact Heq.
Qed.

(* Theorem 2: Consumer dequeue slot `head mod C` is strictly `OwnerQueue` whenever `head < pub_tail` *)
Theorem cons_dequeue_slot_owned :
  forall A (rb : RingBuffer A),
    rb_inv rb ->
    rb_head rb < rb_pub_tail rb ->
    slot_owner (rb_cap rb) (rb_head rb) (rb_tail rb) (Nat.modulo (rb_head rb) (rb_cap rb)) = OwnerQueue.
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]] Hnonempty.
  unfold slot_owner.
  assert (Hex : existsb (fun k => Nat.eqb (k mod rb_cap rb) (rb_head rb mod rb_cap rb))
                        (seq (rb_head rb) (rb_tail rb - rb_head rb)) = true).
  { apply existsb_exists. exists (rb_head rb). split.
    - apply in_seq. lia.
    - apply Nat.eqb_refl. }
  rewrite Hex. reflexivity.
Qed.

(* Theorem 3: Acquire, Enqueue, and Dequeue preserve `rb_inv` and credit conservation *)
Theorem prod_acquire_preserves_inv :
  forall A (rb : RingBuffer A), rb_inv rb -> rb_inv (prod_acquire_head rb).
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]]. unfold rb_inv; simpl; lia.
Qed.

Theorem cons_acquire_preserves_inv :
  forall A (rb : RingBuffer A), rb_inv rb -> rb_inv (cons_acquire_tail rb).
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]]. unfold rb_inv; simpl; lia.
Qed.

Theorem prod_enqueue_preserves_inv :
  forall A (rb : RingBuffer A) (v : A),
    rb_inv rb ->
    rb_tail rb - rb_pub_head rb < rb_cap rb ->
    rb_inv (prod_enqueue rb v).
Proof.
  intros A rb v [Hcap [Hph [Hhp [Hpt Hocc]]]] Hspace.
  unfold rb_inv, prod_enqueue; cbn [rb_cap rb_head rb_tail rb_pub_head rb_pub_tail]; lia.
Qed.

Theorem cons_dequeue_preserves_inv :
  forall A (rb : RingBuffer A),
    rb_inv rb ->
    rb_head rb < rb_pub_tail rb ->
    rb_inv (snd (cons_dequeue rb)).
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]] Hnonempty.
  unfold rb_inv, cons_dequeue; cbn [rb_cap rb_head rb_tail rb_pub_head rb_pub_tail snd]; lia.
Qed.

(* Theorem 4: Exact FIFO Queue Refinement — concrete atomic ring-buffer enqueue/dequeue
   simulates the abstract bounded FIFO queue bit-for-bit! *)
Lemma map_ext_in_seq :
  forall A (f g : nat -> A) start len,
    (forall k, start <= k < start + len -> f k = g k) ->
    map f (seq start len) = map g (seq start len).
Proof.
  intros A f g start len H.
  apply map_ext_in. intros k Hin. apply in_seq in Hin. apply H. exact Hin.
Qed.

Theorem prod_enqueue_refines_fifo :
  forall A (rb : RingBuffer A) (v : A),
    rb_inv rb ->
    rb_tail rb - rb_pub_head rb < rb_cap rb ->
    abstract_queue (prod_enqueue rb v) = abstract_queue rb ++ [v].
Proof.
  intros A rb v [Hcap [Hph [Hhp [Hpt Hocc]]]] Hspace.
  unfold abstract_queue, prod_enqueue; cbn [rb_cap rb_head rb_tail rb_data].
  assert (Hlen : S (rb_tail rb) - rb_head rb = (rb_tail rb - rb_head rb) + 1) by lia.
  rewrite Hlen, seq_app, map_app. simpl.
  assert (Hend : rb_head rb + (rb_tail rb - rb_head rb) = rb_tail rb) by lia.
  rewrite Hend. unfold update_slot. rewrite Nat.eqb_refl.
  f_equal.
  apply map_ext_in_seq. intros k Hk.
  assert (Hdiff : rb_tail rb - k < rb_cap rb) by lia.
  assert (Hlt : k < rb_tail rb) by lia.
  pose proof (mod_distinct_within_cap Hcap Hlt Hdiff) as Hne.
  apply Nat.eqb_neq in Hne. rewrite Hne. reflexivity.
Qed.

Theorem cons_dequeue_refines_fifo :
  forall A (rb : RingBuffer A),
    rb_inv rb ->
    rb_head rb < rb_pub_tail rb ->
    abstract_queue rb = fst (cons_dequeue rb) :: abstract_queue (snd (cons_dequeue rb)).
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]] Hnonempty.
  unfold abstract_queue, cons_dequeue; cbn [rb_cap rb_head rb_tail rb_data fst snd].
  assert (Hlen : rb_tail rb - rb_head rb = S (rb_tail rb - S (rb_head rb))) by lia.
  rewrite Hlen. simpl. reflexivity.
Qed.

(* Corollary: Credit conservation holds for abstract queue length *)
Theorem ring_buffer_credit_conservation :
  forall A (rb : RingBuffer A),
    rb_inv rb ->
    let queued := length (abstract_queue rb) in
    let free := rb_cap rb - queued in
    queued <= rb_cap rb /\ free + queued = rb_cap rb.
Proof.
  intros A rb [Hcap [Hph [Hhp [Hpt Hocc]]]].
  unfold abstract_queue. rewrite map_length, seq_length. lia.
Qed.
