(* Metreon GPU Context, Capability, Address-Space, Ownership & Async-Loan Validator *)
From Coq Require Import Arith Bool List PeanoNat Lia.
Import ListNotations.

Set Implicit Arguments.

Definition ContextKey := nat.
Definition HandleId := nat.
Definition AllocId := nat.
Definition SlotId := nat.
Definition GenId := nat.

Inductive ExecScope : Type :=
| ScopeHost
| ScopeGpuGrid
| ScopeGpuBlock
| ScopeGpuWarp
| ScopeGpuThread
| ScopeHostLoop
| ScopeGpuLoop.

Definition exec_scope_eqb (a b : ExecScope) : bool :=
  match a, b with
  | ScopeHost, ScopeHost
  | ScopeGpuGrid, ScopeGpuGrid
  | ScopeGpuBlock, ScopeGpuBlock
  | ScopeGpuWarp, ScopeGpuWarp
  | ScopeGpuThread, ScopeGpuThread
  | ScopeHostLoop, ScopeHostLoop
  | ScopeGpuLoop, ScopeGpuLoop => true
  | _, _ => false
  end.

Lemma exec_scope_eqb_eq : forall a b, exec_scope_eqb a b = true <-> a = b.
Proof.
  destruct a, b; simpl; split; intro H; try reflexivity; try discriminate; auto.
Qed.

Definition is_loop_scope (s : ExecScope) : bool :=
  match s with
  | ScopeHostLoop | ScopeGpuLoop => true
  | _ => false
  end.

Definition is_gpu_exec_scope (s : ExecScope) : bool :=
  match s with
  | ScopeGpuGrid | ScopeGpuBlock | ScopeGpuWarp | ScopeGpuThread => true
  | _ => false
  end.

Inductive AddrSpace : Type :=
| ASHost0
| ASGlobal1
| ASShared3
| ASConst4
| ASPrivate5.

Definition addr_space_eqb (a b : AddrSpace) : bool :=
  match a, b with
  | ASHost0, ASHost0
  | ASGlobal1, ASGlobal1
  | ASShared3, ASShared3
  | ASConst4, ASConst4
  | ASPrivate5, ASPrivate5 => true
  | _, _ => false
  end.

Definition addr_space_accessible (s : ExecScope) (a : AddrSpace) : bool :=
  match s, a with
  | ScopeHost, ASHost0 => true
  | ScopeHost, _ => false
  | ScopeGpuGrid, ASGlobal1 | ScopeGpuGrid, ASConst4 | ScopeGpuGrid, ASPrivate5 => true
  | ScopeGpuBlock, ASGlobal1 | ScopeGpuBlock, ASShared3 | ScopeGpuBlock, ASConst4 | ScopeGpuBlock, ASPrivate5 => true
  | ScopeGpuWarp, ASGlobal1 | ScopeGpuWarp, ASShared3 | ScopeGpuWarp, ASConst4 | ScopeGpuWarp, ASPrivate5 => true
  | ScopeGpuThread, ASGlobal1 | ScopeGpuThread, ASShared3 | ScopeGpuThread, ASConst4 | ScopeGpuThread, ASPrivate5 => true
  | _, _ => false
  end.

Inductive Capability : Type :=
| CapHostMem
| CapHostIO
| CapGpuAlloc
| CapGpuFree
| CapGpuCopy
| CapGpuAwait
| CapGpuLoad
| CapGpuStore
| CapGpuBarrier
| CapGpuWarpBarrier
| CapGpuGridSync
| CapGpuAsyncCopy
| CapGpuLaunch (target : ContextKey).

Definition cap_eqb (a b : Capability) : bool :=
  match a, b with
  | CapHostMem, CapHostMem
  | CapHostIO, CapHostIO
  | CapGpuAlloc, CapGpuAlloc
  | CapGpuFree, CapGpuFree
  | CapGpuCopy, CapGpuCopy
  | CapGpuAwait, CapGpuAwait
  | CapGpuLoad, CapGpuLoad
  | CapGpuStore, CapGpuStore
  | CapGpuBarrier, CapGpuBarrier
  | CapGpuWarpBarrier, CapGpuWarpBarrier
  | CapGpuGridSync, CapGpuGridSync
  | CapGpuAsyncCopy, CapGpuAsyncCopy => true
  | CapGpuLaunch t1, CapGpuLaunch t2 => Nat.eqb t1 t2
  | _, _ => false
  end.

Lemma cap_eqb_eq : forall a b, cap_eqb a b = true <-> a = b.
Proof.
  destruct a, b; simpl; split; intro H; try reflexivity; try discriminate.
  - apply Nat.eqb_eq in H. subst. reflexivity.
  - inversion H. apply Nat.eqb_refl.
Qed.

Definition scope_allows_cap (s : ExecScope) (c : Capability) : bool :=
  match s, c with
  | ScopeHost, CapHostMem
  | ScopeHost, CapHostIO
  | ScopeHost, CapGpuAlloc
  | ScopeHost, CapGpuFree
  | ScopeHost, CapGpuCopy
  | ScopeHost, CapGpuAwait
  | ScopeHost, CapGpuLaunch _ => true
  | ScopeHost, _ => false
  | ScopeGpuGrid, CapGpuLoad
  | ScopeGpuGrid, CapGpuStore
  | ScopeGpuGrid, CapGpuGridSync
  | ScopeGpuGrid, CapGpuAwait => true
  | ScopeGpuBlock, CapGpuLoad
  | ScopeGpuBlock, CapGpuStore
  | ScopeGpuBlock, CapGpuBarrier
  | ScopeGpuBlock, CapGpuWarpBarrier
  | ScopeGpuBlock, CapGpuAsyncCopy
  | ScopeGpuBlock, CapGpuAwait => true
  | ScopeGpuWarp, CapGpuLoad
  | ScopeGpuWarp, CapGpuStore
  | ScopeGpuWarp, CapGpuWarpBarrier
  | ScopeGpuWarp, CapGpuAsyncCopy
  | ScopeGpuWarp, CapGpuAwait => true
  | ScopeGpuThread, CapGpuLoad
  | ScopeGpuThread, CapGpuStore => true
  | _, _ => false
  end.

Record ContextDecl : Type := mkCtx {
  ctx_key : ContextKey;
  ctx_scope : ExecScope;
  ctx_grants : list Capability;
  ctx_generic_arity : nat
}.

Definition ctx_decl_wf (d : ContextDecl) : bool :=
  if is_loop_scope (ctx_scope d) then
    match ctx_grants d, ctx_generic_arity d with
    | nil, 0 => true
    | _, _ => false
    end
  else
    forallb (scope_allows_cap (ctx_scope d)) (ctx_grants d).

Fixpoint lookup_ctx (env : list ContextDecl) (k : ContextKey) : option ContextDecl :=
  match env with
  | nil => None
  | d :: rest => if Nat.eqb (ctx_key d) k then Some d else lookup_ctx rest k
  end.

Definition has_cap (d : ContextDecl) (c : Capability) : bool :=
  existsb (cap_eqb c) (ctx_grants d).

Inductive LoanMode : Type :=
| LoanRead
| LoanWrite.

Record AsyncLoan : Type := mkLoan {
  loan_alloc : AllocId;
  loan_slot : SlotId;
  loan_gen : GenId;
  loan_mode : LoanMode
}.

Inductive HandleState : Type :=
| HLive
| HConsumed
| HMaybeConsumed.

Definition handle_state_eqb (a b : HandleState) : bool :=
  match a, b with
  | HLive, HLive
  | HConsumed, HConsumed
  | HMaybeConsumed, HMaybeConsumed => true
  | _, _ => false
  end.

Record HandleEntry : Type := mkHandle {
  h_id : HandleId;
  h_must_complete : bool;
  h_state : HandleState
}.

Inductive GenStatus : Type :=
| GenInFlight
| GenCompleted.

Definition gen_status_eqb (a b : GenStatus) : bool :=
  match a, b with
  | GenInFlight, GenInFlight
  | GenCompleted, GenCompleted => true
  | _, _ => false
  end.

Record GenEntry : Type := mkGen {
  g_slot : SlotId;
  g_gen : GenId;
  g_status : GenStatus
}.

Record Typestate : Type := mkTS {
  ts_handles : list HandleEntry;
  ts_loans : list AsyncLoan;
  ts_gens : list GenEntry
}.

Fixpoint lookup_handle (hs : list HandleEntry) (hid : HandleId) : option HandleEntry :=
  match hs with
  | nil => None
  | h :: rest => if Nat.eqb (h_id h) hid then Some h else lookup_handle rest hid
  end.

Fixpoint update_handle (hs : list HandleEntry) (hid : HandleId) (st : HandleState) : list HandleEntry :=
  match hs with
  | nil => nil
  | h :: rest =>
      if Nat.eqb (h_id h) hid
      then mkHandle (h_id h) (h_must_complete h) st :: rest
      else h :: update_handle rest hid st
  end.

Fixpoint lookup_gen (gs : list GenEntry) (s : SlotId) (g : GenId) : option GenStatus :=
  match gs with
  | nil => None
  | e :: rest =>
      if Nat.eqb (g_slot e) s && Nat.eqb (g_gen e) g
      then Some (g_status e)
      else lookup_gen rest s g
  end.

Fixpoint set_gen (gs : list GenEntry) (s : SlotId) (g : GenId) (st : GenStatus) : list GenEntry :=
  match gs with
  | nil => mkGen s g st :: nil
  | e :: rest =>
      if Nat.eqb (g_slot e) s && Nat.eqb (g_gen e) g
      then mkGen s g st :: rest
      else e :: set_gen rest s g st
  end.

Definition loan_conflicts (a : AllocId) (is_write : bool) (l : AsyncLoan) : bool :=
  Nat.eqb (loan_alloc l) a &&
  match loan_mode l with
  | LoanWrite => true
  | LoanRead => is_write
  end.

Definition no_conflicting_loan (loans : list AsyncLoan) (a : AllocId) (is_write : bool) : bool :=
  negb (existsb (loan_conflicts a is_write) loans).

Definition release_loans (loans : list AsyncLoan) (s : SlotId) (g : GenId) : list AsyncLoan :=
  filter (fun l => negb (Nat.eqb (loan_slot l) s && Nat.eqb (loan_gen l) g)) loans.

Definition merge_handle_state (s1 s2 : HandleState) : HandleState :=
  match s1, s2 with
  | HLive, HLive => HLive
  | HConsumed, HConsumed => HConsumed
  | _, _ => HMaybeConsumed
  end.

Definition merge_handles (hs1 hs2 : list HandleEntry) : list HandleEntry :=
  map (fun h1 =>
         match lookup_handle hs2 (h_id h1) with
         | Some h2 => mkHandle (h_id h1) (h_must_complete h1) (merge_handle_state (h_state h1) (h_state h2))
         | None => h1
         end) hs1.

Definition handles_eqb (hs1 hs2 : list HandleEntry) : bool :=
  Nat.eqb (length hs1) (length hs2) &&
  forallb (fun h1 =>
             match lookup_handle hs2 (h_id h1) with
             | Some h2 => Bool.eqb (h_must_complete h1) (h_must_complete h2) &&
                          handle_state_eqb (h_state h1) (h_state h2)
             | None => false
             end) hs1.

Definition loan_eqb (l1 l2 : AsyncLoan) : bool :=
  Nat.eqb (loan_alloc l1) (loan_alloc l2) &&
  Nat.eqb (loan_slot l1) (loan_slot l2) &&
  Nat.eqb (loan_gen l1) (loan_gen l2) &&
  match loan_mode l1, loan_mode l2 with
  | LoanRead, LoanRead | LoanWrite, LoanWrite => true
  | _, _ => false
  end.

Definition loans_subset (ls1 ls2 : list AsyncLoan) : bool :=
  forallb (fun l1 => existsb (loan_eqb l1) ls2) ls1.

Definition loans_eqb (ls1 ls2 : list AsyncLoan) : bool :=
  loans_subset ls1 ls2 && loans_subset ls2 ls1.

Inductive CtxOp : Type :=
| OpNop
| OpContextRegion (region_ctx : ContextKey) (body : CtxOp)
| OpLoad (op_ctx : ContextKey) (space : AddrSpace) (alloc : AllocId)
| OpStore (op_ctx : ContextKey) (space : AddrSpace) (alloc : AllocId)
| OpBarrier (op_ctx : ContextKey)
| OpWarpBarrier (op_ctx : ContextKey)
| OpHostLaunch (op_ctx : ContextKey) (target_ctx : ContextKey)
| OpAsyncIssue (op_ctx : ContextKey) (src_space dst_space : AddrSpace)
               (src_alloc dst_alloc : AllocId) (slot : SlotId) (gen : GenId)
| OpAsyncWait (op_ctx : ContextKey) (slot : SlotId) (gen : GenId)
| OpConsumeHandle (hid : HandleId)
| OpFreeAlloc (op_ctx : ContextKey) (space : AddrSpace) (alloc : AllocId)
| OpSeq (s1 s2 : CtxOp)
| OpIf (t e : CtxOp)
| OpLoop (loop_ctx : ContextKey) (body : CtxOp).

Definition check_op_authority (env : list ContextDecl) (ambient op_ctx : ContextKey)
                              (req : Capability) : option ContextDecl :=
  if negb (Nat.eqb op_ctx ambient) then None
  else
    match lookup_ctx env ambient with
    | None => None
    | Some d =>
        if ctx_decl_wf d && has_cap d req && scope_allows_cap (ctx_scope d) req
        then Some d
        else None
    end.

Definition check_loop_evidence (env : list ContextDecl) (ambient loop_k : ContextKey) : bool :=
  match lookup_ctx env ambient, lookup_ctx env loop_k with
  | Some da, Some dl =>
      ctx_decl_wf dl &&
      match ctx_scope da, ctx_scope dl with
      | ScopeHost, ScopeHostLoop => true
      | ScopeGpuGrid, ScopeGpuLoop
      | ScopeGpuBlock, ScopeGpuLoop
      | ScopeGpuWarp, ScopeGpuLoop
      | ScopeGpuThread, ScopeGpuLoop => true
      | _, _ => false
      end
  | _, _ => false
  end.

Fixpoint check_stmt (env : list ContextDecl) (ambient : ContextKey)
                    (ts : Typestate) (s : CtxOp) : option Typestate :=
  match s with
  | OpNop => Some ts
  | OpContextRegion rk body =>
      if Nat.eqb rk ambient then check_stmt env ambient ts body else None
  | OpLoad k sp a =>
      match check_op_authority env ambient k (match sp with ASHost0 => CapHostMem | _ => CapGpuLoad end) with
      | None => None
      | Some d =>
          if addr_space_accessible (ctx_scope d) sp && no_conflicting_loan (ts_loans ts) a false
          then Some ts
          else None
      end
  | OpStore k sp a =>
      match check_op_authority env ambient k (match sp with ASHost0 => CapHostMem | _ => CapGpuStore end) with
      | None => None
      | Some d =>
          if addr_space_accessible (ctx_scope d) sp && no_conflicting_loan (ts_loans ts) a true
          then Some ts
          else None
      end
  | OpBarrier k =>
      match check_op_authority env ambient k CapGpuBarrier with
      | Some _ => Some ts
      | None => None
      end
  | OpWarpBarrier k =>
      match check_op_authority env ambient k CapGpuWarpBarrier with
      | Some _ => Some ts
      | None => None
      end
  | OpHostLaunch k target_k =>
      match check_op_authority env ambient k (CapGpuLaunch target_k), lookup_ctx env target_k with
      | Some _, Some td =>
          if ctx_decl_wf td && is_gpu_exec_scope (ctx_scope td) then Some ts else None
      | _, _ => None
      end
  | OpAsyncIssue k src_sp dst_sp src_a dst_a sl g =>
      match check_op_authority env ambient k CapGpuAsyncCopy with
      | None => None
      | Some d =>
          if addr_space_accessible (ctx_scope d) src_sp &&
             addr_space_accessible (ctx_scope d) dst_sp &&
             no_conflicting_loan (ts_loans ts) src_a false &&
             no_conflicting_loan (ts_loans ts) dst_a true
          then
            match lookup_gen (ts_gens ts) sl g with
            | Some _ => None
            | None =>
                let loans' := mkLoan src_a sl g LoanRead :: mkLoan dst_a sl g LoanWrite :: ts_loans ts in
                let gens' := set_gen (ts_gens ts) sl g GenInFlight in
                Some (mkTS (ts_handles ts) loans' gens')
            end
          else None
      end
  | OpAsyncWait k sl g =>
      match check_op_authority env ambient k CapGpuAwait with
      | None => None
      | Some _ =>
          match lookup_gen (ts_gens ts) sl g with
          | Some GenInFlight =>
              let loans' := release_loans (ts_loans ts) sl g in
              let gens' := set_gen (ts_gens ts) sl g GenCompleted in
              Some (mkTS (ts_handles ts) loans' gens')
          | _ => None
          end
      end
  | OpConsumeHandle hid =>
      match lookup_handle (ts_handles ts) hid with
      | Some h =>
          match h_state h with
          | HLive => Some (mkTS (update_handle (ts_handles ts) hid HConsumed) (ts_loans ts) (ts_gens ts))
          | _ => None
          end
      | None => None
      end
  | OpFreeAlloc k sp a =>
      match check_op_authority env ambient k (match sp with ASHost0 => CapHostMem | _ => CapGpuFree end) with
      | None => None
      | Some _ =>
          if no_conflicting_loan (ts_loans ts) a true then Some ts else None
      end
  | OpSeq s1 s2 =>
      match check_stmt env ambient ts s1 with
      | Some ts1 => check_stmt env ambient ts1 s2
      | None => None
      end
  | OpIf t e =>
      match check_stmt env ambient ts t, check_stmt env ambient ts e with
      | Some ts1, Some ts2 =>
          if loans_eqb (ts_loans ts1) (ts_loans ts2)
          then Some (mkTS (merge_handles (ts_handles ts1) (ts_handles ts2)) (ts_loans ts1) (ts_gens ts1))
          else None
      | _, _ => None
      end
  | OpLoop lk body =>
      if check_loop_evidence env ambient lk then
        match check_stmt env ambient ts body with
        | Some ts_end =>
            if handles_eqb (ts_handles ts) (ts_handles ts_end) &&
               loans_eqb (ts_loans ts) (ts_loans ts_end)
            then Some ts
            else None
        | None => None
        end
      else None
  end.

Definition exit_obligations_met (ts : Typestate) : bool :=
  match ts_loans ts with
  | nil =>
      forallb (fun h =>
                 if h_must_complete h
                 then handle_state_eqb (h_state h) HConsumed
                 else true) (ts_handles ts)
  | _ => false
  end.

Record CallableWitness : Type := mkCallableWitness {
  cw_ambient : ContextKey;
  cw_initial_handles : list HandleEntry;
  cw_body : CtxOp
}.

Record CtxModule : Type := mkCtxModule {
  cm_contexts : list ContextDecl;
  cm_callables : list CallableWitness
}.

Definition check_callable (env : list ContextDecl) (cw : CallableWitness) : bool :=
  match lookup_ctx env (cw_ambient cw) with
  | None => false
  | Some d =>
      if ctx_decl_wf d && negb (is_loop_scope (ctx_scope d)) then
        match check_stmt env (cw_ambient cw) (mkTS (cw_initial_handles cw) nil nil) (cw_body cw) with
        | Some ts_exit => exit_obligations_met ts_exit
        | None => false
        end
      else false
  end.

Definition check_context_module (m : CtxModule) : bool :=
  forallb ctx_decl_wf (cm_contexts m) &&
  forallb (check_callable (cm_contexts m)) (cm_callables m).

(* --- Mechanized Safety & Soundness Theorems (Zero Admitted) --- *)

Theorem loop_context_never_grants :
  forall d, ctx_decl_wf d = true -> is_loop_scope (ctx_scope d) = true ->
            ctx_grants d = nil /\ ctx_generic_arity d = 0.
Proof.
  intros d Hwf Hloop.
  unfold ctx_decl_wf in Hwf. rewrite Hloop in Hwf.
  destruct (ctx_grants d), (ctx_generic_arity d); try discriminate; auto.
Qed.

Theorem nominal_context_isolation :
  forall k1 k2, k1 <> k2 -> cap_eqb (CapGpuLaunch k1) (CapGpuLaunch k2) = false.
Proof.
  intros k1 k2 Hneq. simpl. apply Nat.eqb_neq. exact Hneq.
Qed.

Theorem context_region_hoisting_equiv :
  forall env ambient ts body,
    check_stmt env ambient ts (OpContextRegion ambient body) =
    check_stmt env ambient ts body.
Proof.
  intros env ambient ts body. simpl. rewrite Nat.eqb_refl. reflexivity.
Qed.

Theorem address_space_isolation_sound :
  addr_space_accessible ScopeHost ASGlobal1 = false /\
  addr_space_accessible ScopeHost ASShared3 = false /\
  (forall s, is_gpu_exec_scope s = true -> addr_space_accessible s ASHost0 = false).
Proof.
  repeat split; try reflexivity.
  intros s Hg. destruct s; simpl in *; try discriminate; reflexivity.
Qed.

Theorem pre_wait_loan_rejection :
  forall env ambient ts k sp a sl g,
    In (mkLoan a sl g LoanWrite) (ts_loans ts) ->
    check_stmt env ambient ts (OpLoad k sp a) = None /\
    check_stmt env ambient ts (OpStore k sp a) = None /\
    check_stmt env ambient ts (OpFreeAlloc k sp a) = None.
Proof.
  intros env ambient ts k sp a sl g Hin.
  assert (Hconf : forall w, no_conflicting_loan (ts_loans ts) a w = false).
  { intro w. unfold no_conflicting_loan.
    assert (Hex : existsb (loan_conflicts a w) (ts_loans ts) = true).
    { apply existsb_exists. exists (mkLoan a sl g LoanWrite). split; [exact Hin|].
      unfold loan_conflicts. simpl. rewrite Nat.eqb_refl. reflexivity. }
    rewrite Hex. reflexivity. }
  repeat split; simpl.
  - destruct (check_op_authority _ _ _ _); [|reflexivity].
    rewrite (Hconf false), andb_false_r. reflexivity.
  - destruct (check_op_authority _ _ _ _); [|reflexivity].
    rewrite (Hconf true), andb_false_r. reflexivity.
  - destruct (check_op_authority _ _ _ _); [|reflexivity].
    rewrite (Hconf true). reflexivity.
Qed.

Theorem stale_generation_rejection :
  forall env ambient ts k src_sp dst_sp src_a dst_a sl g,
    lookup_gen (ts_gens ts) sl g = Some GenCompleted ->
    check_stmt env ambient ts (OpAsyncWait k sl g) = None /\
    check_stmt env ambient ts (OpAsyncIssue k src_sp dst_sp src_a dst_a sl g) = None.
Proof.
  intros env ambient ts k src_sp dst_sp src_a dst_a sl g Hgen.
  split; simpl.
  - destruct (check_op_authority _ _ _ _); [|reflexivity].
    rewrite Hgen. reflexivity.
  - destruct (check_op_authority _ _ _ _); [|reflexivity].
    destruct (addr_space_accessible _ _ && _ && _ && _); [|reflexivity].
    rewrite Hgen. reflexivity.
Qed.

Theorem double_consumption_rejection :
  forall env ambient ts hid mc st,
    lookup_handle (ts_handles ts) hid = Some (mkHandle hid mc st) ->
    st <> HLive ->
    check_stmt env ambient ts (OpConsumeHandle hid) = None.
Proof.
  intros env ambient ts hid mc st Hlook Hneq.
  simpl. rewrite Hlook. destruct st; [contradiction|reflexivity|reflexivity].
Qed.

Inductive SafeStmt (env : list ContextDecl) (ambient : ContextKey)
  : Typestate -> CtxOp -> Typestate -> Prop :=
| SafeNop : forall ts, SafeStmt env ambient ts OpNop ts
| SafeRegion : forall ts ts' body,
    SafeStmt env ambient ts body ts' ->
    SafeStmt env ambient ts (OpContextRegion ambient body) ts'
| SafeLoad : forall ts d sp a,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d (match sp with ASHost0 => CapHostMem | _ => CapGpuLoad end) = true ->
    scope_allows_cap (ctx_scope d) (match sp with ASHost0 => CapHostMem | _ => CapGpuLoad end) = true ->
    addr_space_accessible (ctx_scope d) sp = true ->
    no_conflicting_loan (ts_loans ts) a false = true ->
    SafeStmt env ambient ts (OpLoad ambient sp a) ts
| SafeStore : forall ts d sp a,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d (match sp with ASHost0 => CapHostMem | _ => CapGpuStore end) = true ->
    scope_allows_cap (ctx_scope d) (match sp with ASHost0 => CapHostMem | _ => CapGpuStore end) = true ->
    addr_space_accessible (ctx_scope d) sp = true ->
    no_conflicting_loan (ts_loans ts) a true = true ->
    SafeStmt env ambient ts (OpStore ambient sp a) ts
| SafeBarrier : forall ts d,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d CapGpuBarrier = true ->
    scope_allows_cap (ctx_scope d) CapGpuBarrier = true ->
    SafeStmt env ambient ts (OpBarrier ambient) ts
| SafeWarpBarrier : forall ts d,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d CapGpuWarpBarrier = true ->
    scope_allows_cap (ctx_scope d) CapGpuWarpBarrier = true ->
    SafeStmt env ambient ts (OpWarpBarrier ambient) ts
| SafeLaunch : forall ts d td tk,
    lookup_ctx env ambient = Some d ->
    lookup_ctx env tk = Some td ->
    ctx_decl_wf d = true ->
    ctx_decl_wf td = true ->
    has_cap d (CapGpuLaunch tk) = true ->
    scope_allows_cap (ctx_scope d) (CapGpuLaunch tk) = true ->
    is_gpu_exec_scope (ctx_scope td) = true ->
    SafeStmt env ambient ts (OpHostLaunch ambient tk) ts
| SafeAsyncIssue : forall ts d src_sp dst_sp src_a dst_a sl g,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d CapGpuAsyncCopy = true ->
    scope_allows_cap (ctx_scope d) CapGpuAsyncCopy = true ->
    addr_space_accessible (ctx_scope d) src_sp = true ->
    addr_space_accessible (ctx_scope d) dst_sp = true ->
    no_conflicting_loan (ts_loans ts) src_a false = true ->
    no_conflicting_loan (ts_loans ts) dst_a true = true ->
    lookup_gen (ts_gens ts) sl g = None ->
    SafeStmt env ambient ts (OpAsyncIssue ambient src_sp dst_sp src_a dst_a sl g)
      (mkTS (ts_handles ts)
            (mkLoan src_a sl g LoanRead :: mkLoan dst_a sl g LoanWrite :: ts_loans ts)
            (set_gen (ts_gens ts) sl g GenInFlight))
| SafeAsyncWait : forall ts d sl g,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d CapGpuAwait = true ->
    scope_allows_cap (ctx_scope d) CapGpuAwait = true ->
    lookup_gen (ts_gens ts) sl g = Some GenInFlight ->
    SafeStmt env ambient ts (OpAsyncWait ambient sl g)
      (mkTS (ts_handles ts) (release_loans (ts_loans ts) sl g)
            (set_gen (ts_gens ts) sl g GenCompleted))
| SafeConsume : forall ts hid mc,
    lookup_handle (ts_handles ts) hid = Some (mkHandle hid mc HLive) ->
    SafeStmt env ambient ts (OpConsumeHandle hid)
      (mkTS (update_handle (ts_handles ts) hid HConsumed) (ts_loans ts) (ts_gens ts))
| SafeFree : forall ts d sp a,
    lookup_ctx env ambient = Some d ->
    ctx_decl_wf d = true ->
    has_cap d (match sp with ASHost0 => CapHostMem | _ => CapGpuFree end) = true ->
    scope_allows_cap (ctx_scope d) (match sp with ASHost0 => CapHostMem | _ => CapGpuFree end) = true ->
    no_conflicting_loan (ts_loans ts) a true = true ->
    SafeStmt env ambient ts (OpFreeAlloc ambient sp a) ts
| SafeSeq : forall ts ts1 ts2 s1 s2,
    SafeStmt env ambient ts s1 ts1 ->
    SafeStmt env ambient ts1 s2 ts2 ->
    SafeStmt env ambient ts (OpSeq s1 s2) ts2
| SafeIf : forall ts ts1 ts2 t e,
    SafeStmt env ambient ts t ts1 ->
    SafeStmt env ambient ts e ts2 ->
    loans_eqb (ts_loans ts1) (ts_loans ts2) = true ->
    SafeStmt env ambient ts (OpIf t e)
      (mkTS (merge_handles (ts_handles ts1) (ts_handles ts2)) (ts_loans ts1) (ts_gens ts1))
| SafeLoop : forall ts ts_end lk body,
    check_loop_evidence env ambient lk = true ->
    SafeStmt env ambient ts body ts_end ->
    handles_eqb (ts_handles ts) (ts_handles ts_end) = true ->
    loans_eqb (ts_loans ts) (ts_loans ts_end) = true ->
    SafeStmt env ambient ts (OpLoop lk body) ts.

Lemma check_op_authority_inv :
  forall env ambient k req d,
    check_op_authority env ambient k req = Some d ->
    k = ambient /\
    lookup_ctx env ambient = Some d /\
    ctx_decl_wf d = true /\
    has_cap d req = true /\
    scope_allows_cap (ctx_scope d) req = true.
Proof.
  intros env ambient k req d H.
  unfold check_op_authority in H.
  destruct (Nat.eqb k ambient) eqn:Heq; [|discriminate].
  apply Nat.eqb_eq in Heq. subst. simpl in H.
  destruct (lookup_ctx env ambient) eqn:Hl; [|discriminate].
  destruct (ctx_decl_wf c) eqn:Hwf; [|discriminate].
  destruct (has_cap c req) eqn:Hcap; [|discriminate].
  destruct (scope_allows_cap (ctx_scope c) req) eqn:Hsc; [|discriminate].
  inversion H; subst. repeat split; auto.
Qed.

Theorem check_stmt_sound :
  forall env ambient s ts ts',
    check_stmt env ambient ts s = Some ts' ->
    SafeStmt env ambient ts s ts'.
Proof.
  intros env ambient s.
  induction s; intros ts ts' H; simpl in H.
  - inversion H; subst. constructor.
  - destruct (Nat.eqb region_ctx ambient) eqn:Heq; [|discriminate].
    apply Nat.eqb_eq in Heq. subst. constructor. apply IHs. exact H.
  - destruct (check_op_authority env ambient op_ctx _) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. destruct (addr_space_accessible (ctx_scope c) space) eqn:Has; [|discriminate].
    destruct (no_conflicting_loan (ts_loans ts) alloc false) eqn:Hln; [|discriminate].
    inversion H; subst. eapply SafeLoad; eauto.
  - destruct (check_op_authority env ambient op_ctx _) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. destruct (addr_space_accessible (ctx_scope c) space) eqn:Has; [|discriminate].
    destruct (no_conflicting_loan (ts_loans ts) alloc true) eqn:Hln; [|discriminate].
    inversion H; subst. eapply SafeStore; eauto.
  - destruct (check_op_authority env ambient op_ctx CapGpuBarrier) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. inversion H; subst. eapply SafeBarrier; eauto.
  - destruct (check_op_authority env ambient op_ctx CapGpuWarpBarrier) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. inversion H; subst. eapply SafeWarpBarrier; eauto.
  - destruct (check_op_authority env ambient op_ctx (CapGpuLaunch target_ctx)) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. destruct (lookup_ctx env target_ctx) eqn:Htd; [|discriminate].
    destruct (ctx_decl_wf c0) eqn:Hwf0; [|discriminate].
    destruct (is_gpu_exec_scope (ctx_scope c0)) eqn:Hg0; [|discriminate].
    inversion H; subst. eapply SafeLaunch; eauto.
  - destruct (check_op_authority env ambient op_ctx CapGpuAsyncCopy) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst.
    destruct (addr_space_accessible (ctx_scope c) src_space) eqn:Hs1; [|discriminate].
    destruct (addr_space_accessible (ctx_scope c) dst_space) eqn:Hs2; [|discriminate].
    destruct (no_conflicting_loan (ts_loans ts) src_alloc false) eqn:Hl1; [|discriminate].
    destruct (no_conflicting_loan (ts_loans ts) dst_alloc true) eqn:Hl2; [|discriminate].
    simpl in H. destruct (lookup_gen (ts_gens ts) slot gen) eqn:Hg; [discriminate|].
    inversion H; subst. eapply SafeAsyncIssue; eauto.
  - destruct (check_op_authority env ambient op_ctx CapGpuAwait) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. destruct (lookup_gen (ts_gens ts) slot gen) eqn:Hg; [|discriminate].
    destruct g; [|discriminate].
    inversion H; subst. eapply SafeAsyncWait; eauto.
  - destruct (lookup_handle (ts_handles ts) hid) eqn:Hh; [|discriminate].
    destruct h as [hid0 mc st]. simpl in H.
    destruct st; [|discriminate|discriminate].
    inversion H; subst.
    assert (Hhid : hid0 = hid).
    { clear H. induction (ts_handles ts) as [|x xs IH]; simpl in Hh; [discriminate|].
      destruct (Nat.eqb (h_id x) hid) eqn:Heq.
      - inversion Hh; subst. apply Nat.eqb_eq in Heq. exact Heq.
      - apply IH. exact Hh. }
    subst. eapply SafeConsume; eauto.
  - destruct (check_op_authority env ambient op_ctx _) eqn:Ha; [|discriminate].
    apply check_op_authority_inv in Ha. destruct Ha as [Hk [Hl [Hwf [Hcap Hsc]]]].
    subst. destruct (no_conflicting_loan (ts_loans ts) alloc true) eqn:Hln; [|discriminate].
    inversion H; subst. eapply SafeFree; eauto.
  - destruct (check_stmt env ambient ts s1) eqn:H1; [|discriminate].
    eapply SafeSeq; [apply IHs1; exact H1 | apply IHs2; exact H].
  - destruct (check_stmt env ambient ts s1) eqn:H1; [|discriminate].
    destruct (check_stmt env ambient ts s2) eqn:H2; [|discriminate].
    destruct (loans_eqb (ts_loans t) (ts_loans t0)) eqn:Hlq; [|discriminate].
    inversion H; subst. eapply SafeIf; [apply IHs1; exact H1 | apply IHs2; exact H2 | exact Hlq].
  - destruct (check_loop_evidence env ambient loop_ctx) eqn:Hle; [|discriminate].
    destruct (check_stmt env ambient ts s) eqn:Hb; [|discriminate].
    destruct (handles_eqb (ts_handles ts) (ts_handles t)) eqn:Hhe; [|discriminate].
    destruct (loans_eqb (ts_loans ts) (ts_loans t)) eqn:Hle2; [|discriminate].
    inversion H; subst. eapply SafeLoop; [exact Hle | apply IHs; exact Hb | exact Hhe | exact Hle2].
Qed.

Theorem check_context_module_sound :
  forall m,
    check_context_module m = true ->
    (forall d, In d (cm_contexts m) -> ctx_decl_wf d = true) /\
    (forall cw, In cw (cm_callables m) ->
       exists d ts_exit,
         lookup_ctx (cm_contexts m) (cw_ambient cw) = Some d /\
         ctx_decl_wf d = true /\
         is_loop_scope (ctx_scope d) = false /\
         SafeStmt (cm_contexts m) (cw_ambient cw)
                  (mkTS (cw_initial_handles cw) nil nil) (cw_body cw) ts_exit /\
         exit_obligations_met ts_exit = true).
Proof.
  intros m H.
  unfold check_context_module in H.
  apply andb_true_iff in H. destruct H as [Hctx Hcal].
  rewrite forallb_forall in Hctx, Hcal.
  split; [exact Hctx|].
  intros cw Hin. apply Hcal in Hin. unfold check_callable in Hin.
  destruct (lookup_ctx (cm_contexts m) (cw_ambient cw)) eqn:Hl; [|discriminate].
  destruct (ctx_decl_wf c) eqn:Hwf; [|discriminate].
  destruct (is_loop_scope (ctx_scope c)) eqn:Hlp; [discriminate|].
  simpl in Hin.
  destruct (check_stmt (cm_contexts m) (cw_ambient cw)
              (mkTS (cw_initial_handles cw) nil nil) (cw_body cw)) eqn:Hs; [|discriminate].
  exists c, t. repeat split; auto.
  apply check_stmt_sound. exact Hs.
Qed.
