(* Metreon Certified Memory-Safety Witness Validator (MEM-4)
   Zero-axiom Rocq/Coq formalization certifying:
     1. Static slab bounds and optional capacity budgets (GPU VRAM / TPU VMEM)
     2. Pairwise byte/element-range disjointness for all co-live or concurrently
        async-loaned static slab slices
     3. Path-sensitive drop elaboration soundness across arbitrary CFGs:
        - Leak freedom on every return path
        - Overwrite-leak freedom on re-allocation
        - Double-free freedom
        - Synchronous use-after-free freedom
        - Async-loan safety (no free or move while an async loan is active) *)
From Coq Require Import Arith Bool List PeanoNat Lia.
Import ListNotations.

Set Implicit Arguments.

Definition AllocId := nat.
Definition BlockId := nat.
Definition LoanLifeId := nat.
Definition SliceId := nat.

Inductive OwnState : Type :=
| OSUnborn
| OSLive
| OSMoved
| OSFreed
| OSMaybeLive.

Definition own_state_eqb (a b : OwnState) : bool :=
  match a, b with
  | OSUnborn, OSUnborn
  | OSLive, OSLive
  | OSMoved, OSMoved
  | OSFreed, OSFreed
  | OSMaybeLive, OSMaybeLive => true
  | _, _ => false
  end.

Lemma own_state_eqb_eq : forall a b, own_state_eqb a b = true <-> a = b.
Proof.
  destruct a, b; simpl; split; intro H; try reflexivity; try discriminate; auto.
Qed.

(* Partial order for CFG join verification: out_st <= target_in_st.
   Live/MaybeLive can NEVER weaken to a dead state (OSUnborn/OSMoved/OSFreed)
   without an explicit drop/move, and dead states can NEVER strengthen to OSLive.
   Dead states (OSUnborn, OSMoved, OSFreed) may join to OSFreed at loop headers
   or post-branch merges because all three forbid use/free/move and permit fresh
   allocation on the next loop iteration. *)
Definition own_state_le (a b : OwnState) : bool :=
  match a, b with
  | OSUnborn, OSUnborn => true
  | OSUnborn, OSFreed => true
  | OSMoved, OSMoved => true
  | OSMoved, OSFreed => true
  | OSFreed, OSFreed => true
  | OSLive, OSLive => true
  | _, OSMaybeLive => true
  | _, _ => false
  end.

Definition OwnEnv := list (AllocId * OwnState).
Definition LoanSet := list (AllocId * LoanLifeId).

Fixpoint lookup_own (env : OwnEnv) (aid : AllocId) : OwnState :=
  match env with
  | [] => OSUnborn
  | (k, st) :: rest => if Nat.eqb k aid then st else lookup_own rest aid
  end.

Fixpoint set_own (env : OwnEnv) (aid : AllocId) (st : OwnState) : OwnEnv :=
  match env with
  | [] => [(aid, st)]
  | (k, old) :: rest =>
      if Nat.eqb k aid then (k, st) :: rest else (k, old) :: set_own rest aid st
  end.

Lemma lookup_own_set_eq : forall env aid st,
  lookup_own (set_own env aid st) aid = st.
Proof.
  induction env as [| [k old] rest IH]; intros aid st; simpl.
  - rewrite Nat.eqb_refl. reflexivity.
  - destruct (Nat.eqb k aid) eqn:E; simpl.
    + rewrite E. reflexivity.
    + rewrite E. apply IH.
Qed.

Lemma lookup_own_set_neq : forall env aid aid' st,
  aid <> aid' ->
  lookup_own (set_own env aid st) aid' = lookup_own env aid'.
Proof.
  induction env as [| [k old] rest IH]; intros aid aid' st Hneq; simpl.
  - destruct (Nat.eqb aid aid') eqn:E.
    + apply Nat.eqb_eq in E. contradiction.
    + reflexivity.
  - destruct (Nat.eqb k aid) eqn:E1; simpl.
    + apply Nat.eqb_eq in E1. subst k.
      destruct (Nat.eqb aid aid') eqn:E2.
      * apply Nat.eqb_eq in E2. contradiction.
      * reflexivity.
    + destruct (Nat.eqb k aid') eqn:E2.
      * reflexivity.
      * apply IH; assumption.
Qed.

Fixpoint has_active_loan (loans : LoanSet) (aid : AllocId) : bool :=
  match loans with
  | [] => false
  | (k, _) :: rest => if Nat.eqb k aid then true else has_active_loan rest aid
  end.

Fixpoint loan_mem (loans : LoanSet) (aid : AllocId) (life : LoanLifeId) : bool :=
  match loans with
  | [] => false
  | (k, l) :: rest =>
      if (Nat.eqb k aid && Nat.eqb l life) then true else loan_mem rest aid life
  end.

Definition add_loan (loans : LoanSet) (aid : AllocId) (life : LoanLifeId) : LoanSet :=
  if loan_mem loans aid life then loans else (aid, life) :: loans.

Fixpoint release_loan_life (loans : LoanSet) (life : LoanLifeId) : LoanSet :=
  if Nat.eqb life 0 then []
  else match loans with
       | [] => []
       | (k, l) :: rest =>
           if Nat.eqb l life then release_loan_life rest life
           else (k, l) :: release_loan_life rest life
       end.

(* ---- Static Slab & Pairwise Range Disjointness ---- *)

Record SlabDecl : Type := mkSlabDecl {
  sd_id : AllocId;
  sd_peak : nat;
  sd_max_budget : option nat
}.

Record SliceDecl : Type := mkSliceDecl {
  sl_id : SliceId;
  sl_parent : AllocId;
  sl_offset : nat;
  sl_size : nat
}.

Fixpoint find_slab (slabs : list SlabDecl) (sid : AllocId) : option SlabDecl :=
  match slabs with
  | [] => None
  | sd :: rest => if Nat.eqb (sd_id sd) sid then Some sd else find_slab rest sid
  end.

Fixpoint find_slice (slices : list SliceDecl) (sid : SliceId) : option SliceDecl :=
  match slices with
  | [] => None
  | sl :: rest => if Nat.eqb (sl_id sl) sid then Some sl else find_slice rest sid
  end.

Lemma find_slab_in : forall slabs sid sd,
  find_slab slabs sid = Some sd -> In sd slabs /\ sd_id sd = sid.
Proof.
  induction slabs as [| x rest IH]; intros sid sd H; simpl in H.
  - discriminate.
  - destruct (Nat.eqb (sd_id x) sid) eqn:E.
    + inversion H; subst. apply Nat.eqb_eq in E. split; [left; reflexivity | exact E].
    + destruct (IH sid sd H) as [Hin Heq]. split; [right; exact Hin | exact Heq].
Qed.

Lemma find_slice_in : forall slices sid sl,
  find_slice slices sid = Some sl -> In sl slices /\ sl_id sl = sid.
Proof.
  induction slices as [| x rest IH]; intros sid sl H; simpl in H.
  - discriminate.
  - destruct (Nat.eqb (sl_id x) sid) eqn:E.
    + inversion H; subst. apply Nat.eqb_eq in E. split; [left; reflexivity | exact E].
    + destruct (IH sid sl H) as [Hin Heq]. split; [right; exact Hin | exact Heq].
Qed.

Definition check_slab_budget (sd : SlabDecl) : bool :=
  Nat.ltb 0 (sd_peak sd) &&
  match sd_max_budget sd with
  | None => true
  | Some cap => Nat.leb (sd_peak sd) cap
  end.

Definition check_all_slabs_budget (slabs : list SlabDecl) : bool :=
  forallb check_slab_budget slabs.

Definition check_slice_bounds (slabs : list SlabDecl) (sl : SliceDecl) : bool :=
  match find_slab slabs (sl_parent sl) with
  | None => false
  | Some sd =>
      Nat.ltb 0 (sl_size sl) &&
      Nat.leb (sl_offset sl + sl_size sl) (sd_peak sd)
  end.

Definition check_all_slices_in_bounds (slabs : list SlabDecl) (slices : list SliceDecl) : bool :=
  forallb (check_slice_bounds slabs) slices.

Definition in_slice_range (addr : nat) (sl : SliceDecl) : Prop :=
  sl_offset sl <= addr /\ addr < sl_offset sl + sl_size sl.

(* Two slices sharing the same parent slab are disjoint iff one ends at or before
   the other begins. Slices on different parent slabs are trivially disjoint. *)
Definition slices_disjoint_b (s1 s2 : SliceDecl) : bool :=
  if negb (Nat.eqb (sl_parent s1) (sl_parent s2)) then true
  else Nat.leb (sl_offset s1 + sl_size s1) (sl_offset s2) ||
       Nat.leb (sl_offset s2 + sl_size s2) (sl_offset s1).

Theorem slice_disjoint_no_shared_byte :
  forall s1 s2 addr,
    sl_parent s1 = sl_parent s2 ->
    slices_disjoint_b s1 s2 = true ->
    ~(in_slice_range addr s1 /\ in_slice_range addr s2).
Proof.
  intros s1 s2 addr Hpar Hdisj [[H1l H1u] [H2l H2u]].
  unfold slices_disjoint_b in Hdisj.
  rewrite Hpar, Nat.eqb_refl in Hdisj. simpl in Hdisj.
  apply orb_true_iff in Hdisj. destruct Hdisj as [Hle | Hle];
  apply Nat.leb_le in Hle; lia.
Qed.

Theorem slice_in_bounds_sound :
  forall slabs sl,
    check_slice_bounds slabs sl = true ->
    exists sd,
      In sd slabs /\
      sd_id sd = sl_parent sl /\
      0 < sl_size sl /\
      sl_offset sl + sl_size sl <= sd_peak sd.
Proof.
  intros slabs sl H. unfold check_slice_bounds in H.
  destruct (find_slab slabs (sl_parent sl)) as [sd|] eqn:E; [| discriminate].
  apply andb_true_iff in H. destruct H as [Hpos Hle].
  apply Nat.ltb_lt in Hpos. apply Nat.leb_le in Hle.
  apply find_slab_in in E. destruct E as [Hin Hid].
  exists sd. repeat split; assumption.
Qed.

Fixpoint check_slice_against_rest (slices : list SliceDecl) (s1 : SliceDecl) (rest : list SliceId) : bool :=
  match rest with
  | [] => true
  | id2 :: tl =>
      match find_slice slices id2 with
      | None => false
      | Some s2 =>
          (Nat.eqb (sl_id s1) (sl_id s2) || slices_disjoint_b s1 s2) &&
          check_slice_against_rest slices s1 tl
      end
  end.

Fixpoint check_active_slices_disjoint (slices : list SliceDecl) (active : list SliceId) : bool :=
  match active with
  | [] => true
  | id1 :: rest =>
      match find_slice slices id1 with
      | None => false
      | Some s1 =>
          check_slice_against_rest slices s1 rest &&
          check_active_slices_disjoint slices rest
      end
  end.

Lemma check_slice_against_rest_sound :
  forall slices s1 rest id2 s2,
    check_slice_against_rest slices s1 rest = true ->
    In id2 rest ->
    find_slice slices id2 = Some s2 ->
    sl_id s1 <> sl_id s2 ->
    slices_disjoint_b s1 s2 = true.
Proof.
  induction rest as [| hd tl IH]; intros id2 s2 Hchk Hin Hfind Hneq.
  - inversion Hin.
  - simpl in Hchk. destruct (find_slice slices hd) as [shd|] eqn:Ehd; [| discriminate].
    apply andb_true_iff in Hchk. destruct Hchk as [Hpair Htl].
    destruct Hin as [Heq | Hin'].
    + subst hd. rewrite Hfind in Ehd. inversion Ehd; subst shd.
      apply orb_true_iff in Hpair. destruct Hpair as [Hid | Hdisj].
      * apply Nat.eqb_eq in Hid. contradiction.
      * exact Hdisj.
    + exact (IH id2 s2 Htl Hin' Hfind Hneq).
Qed.

(* ---- CFG Memory Events & Symbolic Execution ---- *)

Inductive MemEvent : Type :=
| MEAlloc (aid : AllocId)
| MEUse (aid : AllocId)
| MEMove (aid : AllocId)
| MEFree (aid : AllocId)
| MECondFree (aid : AllocId)
| MELoanAcq (aid : AllocId) (life : LoanLifeId)
| MELoanRel (life : LoanLifeId)
| MESliceActive (active : list SliceId).

Definition MemState := (OwnEnv * LoanSet)%type.

Definition step_mem_event (slices : list SliceDecl) (st : MemState) (ev : MemEvent) : option MemState :=
  let '(own, loans) := st in
  match ev with
  | MEAlloc aid =>
      match lookup_own own aid with
      | OSLive | OSMaybeLive => None (* overwrite leak *)
      | _ => Some (set_own own aid OSLive, loans)
      end
  | MEUse aid =>
      match lookup_own own aid with
      | OSLive => Some (own, loans)
      | _ => None (* sync UAF or uninitialized use *)
      end
  | MEMove aid =>
      if has_active_loan loans aid then None (* move while async loan active *)
      else match lookup_own own aid with
           | OSLive => Some (set_own own aid OSMoved, loans)
           | _ => None
           end
  | MEFree aid =>
      if has_active_loan loans aid then None (* pre-await async UAF *)
      else match lookup_own own aid with
           | OSLive => Some (set_own own aid OSFreed, loans)
           | _ => None (* double-free or free of non-live alloc *)
           end
  | MECondFree aid =>
      if has_active_loan loans aid then None (* pre-await async UAF *)
      else match lookup_own own aid with
           | OSLive | OSMaybeLive => Some (set_own own aid OSFreed, loans)
           | _ => None
           end
  | MELoanAcq aid life =>
      match lookup_own own aid with
      | OSLive => Some (own, add_loan loans aid life)
      | _ => None
      end
  | MELoanRel life =>
      Some (own, release_loan_life loans life)
  | MESliceActive active =>
      if check_active_slices_disjoint slices active then Some (own, loans)
      else None
  end.

Theorem step_free_rejects_active_loan :
  forall slices own loans aid,
    has_active_loan loans aid = true ->
    step_mem_event slices (own, loans) (MEFree aid) = None.
Proof.
  intros slices own loans aid Hloan. simpl. rewrite Hloan. reflexivity.
Qed.

Theorem step_cond_free_rejects_active_loan :
  forall slices own loans aid,
    has_active_loan loans aid = true ->
    step_mem_event slices (own, loans) (MECondFree aid) = None.
Proof.
  intros slices own loans aid Hloan. simpl. rewrite Hloan. reflexivity.
Qed.

Theorem step_free_rejects_double_free :
  forall slices own loans aid,
    lookup_own own aid = OSFreed ->
    step_mem_event slices (own, loans) (MEFree aid) = None.
Proof.
  intros slices own loans aid Hfreed. simpl.
  destruct (has_active_loan loans aid); [reflexivity | rewrite Hfreed; reflexivity].
Qed.

Theorem step_use_rejects_freed :
  forall slices own loans aid,
    lookup_own own aid = OSFreed ->
    step_mem_event slices (own, loans) (MEUse aid) = None.
Proof.
  intros slices own loans aid Hfreed. simpl. rewrite Hfreed. reflexivity.
Qed.

Theorem step_alloc_rejects_overwrite_leak :
  forall slices own loans aid,
    lookup_own own aid = OSLive ->
    step_mem_event slices (own, loans) (MEAlloc aid) = None.
Proof.
  intros slices own loans aid Hlive. simpl. rewrite Hlive. reflexivity.
Qed.

Fixpoint step_mem_events (slices : list SliceDecl) (st : MemState) (evs : list MemEvent) : option MemState :=
  match evs with
  | [] => Some st
  | ev :: rest =>
      match step_mem_event slices st ev with
      | None => None
      | Some st' => step_mem_events slices st' rest
      end
  end.

Definition check_no_leaks_env (own : OwnEnv) : bool :=
  forallb (fun kv =>
    match snd kv with
    | OSLive | OSMaybeLive => false
    | OSUnborn | OSMoved | OSFreed => true
    end) own.

Theorem return_rejects_live_leak :
  forall own aid,
    In (aid, OSLive) own ->
    check_no_leaks_env own = false.
Proof.
  intros own aid Hin.
  destruct (check_no_leaks_env own) eqn:E; [| reflexivity].
  unfold check_no_leaks_env in E.
  rewrite forallb_forall in E.
  specialize (E (aid, OSLive) Hin). simpl in E. discriminate.
Qed.

Definition own_env_le (out_env in_env : OwnEnv) : bool :=
  forallb (fun kv => own_state_le (snd kv) (lookup_own in_env (fst kv))) out_env &&
  forallb (fun kv => own_state_le (lookup_own out_env (fst kv)) (snd kv)) in_env.

Definition loans_subset (out_loans in_loans : LoanSet) : bool :=
  forallb (fun kl => loan_mem in_loans (fst kl) (snd kl)) out_loans.

(* ---- Proof-Carrying CFG Block Certificates ---- *)

Record BlockCert : Type := mkBlockCert {
  bc_id : BlockId;
  bc_in_own : OwnEnv;
  bc_in_loans : LoanSet;
  bc_events : list MemEvent;
  bc_succs : list BlockId;
  bc_is_return : bool
}.

Record FunctionMemoryCert : Type := mkFunctionMemoryCert {
  fmc_entry : BlockId;
  fmc_init_live : list AllocId;
  fmc_slabs : list SlabDecl;
  fmc_slices : list SliceDecl;
  fmc_blocks : list BlockCert
}.

Record MemorySafetyWitness : Type := mkMemorySafetyWitness {
  msw_functions : list FunctionMemoryCert
}.

Fixpoint find_block (blocks : list BlockCert) (bid : BlockId) : option BlockCert :=
  match blocks with
  | [] => None
  | b :: rest => if Nat.eqb (bc_id b) bid then Some b else find_block rest bid
  end.

Definition init_own_env (init_live : list AllocId) : OwnEnv :=
  map (fun aid => (aid, OSLive)) init_live.

Definition own_env_eq (e1 e2 : OwnEnv) : bool :=
  forallb (fun kv => own_state_eqb (snd kv) (lookup_own e2 (fst kv))) e1 &&
  forallb (fun kv => own_state_eqb (lookup_own e1 (fst kv)) (snd kv)) e2.

Definition check_entry_block (fmc : FunctionMemoryCert) : bool :=
  match find_block (fmc_blocks fmc) (fmc_entry fmc) with
  | None => false
  | Some entry =>
      own_env_eq (init_own_env (fmc_init_live fmc)) (bc_in_own entry) &&
      match bc_in_loans entry with
      | [] => true
      | _ => false
      end
  end.

Definition check_block_and_edges (fmc : FunctionMemoryCert) (b : BlockCert) : bool :=
  match step_mem_events (fmc_slices fmc) (bc_in_own b, bc_in_loans b) (bc_events b) with
  | None => false
  | Some (out_own, out_loans) =>
      let ret_ok :=
        if bc_is_return b then
          check_no_leaks_env out_own &&
          match out_loans with
          | [] => true
          | _ => false
          end
        else true in
      let edges_ok :=
        forallb (fun sid =>
          match find_block (fmc_blocks fmc) sid with
          | None => false
          | Some succ =>
              own_env_le out_own (bc_in_own succ) &&
              loans_subset out_loans (bc_in_loans succ)
          end) (bc_succs b) in
      ret_ok && edges_ok
  end.

Definition check_function_slabs (fmc : FunctionMemoryCert) : bool :=
  check_all_slabs_budget (fmc_slabs fmc).

Definition check_function_slices (fmc : FunctionMemoryCert) : bool :=
  check_all_slices_in_bounds (fmc_slabs fmc) (fmc_slices fmc).

Definition check_function_cfg (fmc : FunctionMemoryCert) : bool :=
  check_entry_block fmc &&
  forallb (check_block_and_edges fmc) (fmc_blocks fmc).

Definition check_function_memory_cert (fmc : FunctionMemoryCert) : bool :=
  check_function_slabs fmc &&
  check_function_slices fmc &&
  check_function_cfg fmc.

Definition check_memory_slabs (w : MemorySafetyWitness) : bool :=
  forallb check_function_slabs (msw_functions w).

Definition check_memory_slices (w : MemorySafetyWitness) : bool :=
  forallb check_function_slices (msw_functions w).

Definition check_memory_cfg (w : MemorySafetyWitness) : bool :=
  forallb check_function_cfg (msw_functions w).

Definition check_memory_safety_witness (w : MemorySafetyWitness) : bool :=
  check_memory_slabs w &&
  check_memory_slices w &&
  check_memory_cfg w.

Theorem check_memory_safety_witness_sound :
  forall w,
    check_memory_safety_witness w = true ->
    forall fmc, In fmc (msw_functions w) ->
      (forall sd, In sd (fmc_slabs fmc) -> check_slab_budget sd = true) /\
      (forall sl, In sl (fmc_slices fmc) ->
        exists sd, In sd (fmc_slabs fmc) /\
                   sd_id sd = sl_parent sl /\
                   0 < sl_size sl /\
                   sl_offset sl + sl_size sl <= sd_peak sd) /\
      check_entry_block fmc = true /\
      (forall b, In b (fmc_blocks fmc) -> check_block_and_edges fmc b = true).
Proof.
  intros w H fmc Hin.
  unfold check_memory_safety_witness in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[Hslabs Hslices] Hcfg].
  unfold check_memory_slabs in Hslabs. rewrite forallb_forall in Hslabs.
  unfold check_memory_slices in Hslices. rewrite forallb_forall in Hslices.
  unfold check_memory_cfg in Hcfg. rewrite forallb_forall in Hcfg.
  specialize (Hslabs fmc Hin).
  specialize (Hslices fmc Hin).
  specialize (Hcfg fmc Hin).
  unfold check_function_slabs, check_all_slabs_budget in Hslabs.
  rewrite forallb_forall in Hslabs.
  unfold check_function_slices, check_all_slices_in_bounds in Hslices.
  rewrite forallb_forall in Hslices.
  unfold check_function_cfg in Hcfg.
  apply andb_true_iff in Hcfg. destruct Hcfg as [Hentry Hblocks].
  rewrite forallb_forall in Hblocks.
  repeat split.
  - intros sd Hsd. exact (Hslabs sd Hsd).
  - intros sl Hsl. apply slice_in_bounds_sound. exact (Hslices sl Hsl).
  - exact Hentry.
  - intros b Hb. exact (Hblocks b Hb).
Qed.
