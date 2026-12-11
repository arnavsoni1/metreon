(* Standalone CLI driver for the extracted Metreon Rocq GPU validator *)
open Validator_core

type sexp =
  | Atom of string
  | List of sexp list

let tokenize (src : string) : string list =
  let n = String.length src in
  let rec skip_comment i =
    if i >= n then i
    else if src.[i] = '\n' then i + 1
    else skip_comment (i + 1)
  in
  let is_ws c = c = ' ' || c = '\t' || c = '\r' || c = '\n' in
  let rec read_atom i buf =
    if i >= n then (Buffer.contents buf, i)
    else
      let c = src.[i] in
      if is_ws c || c = '(' || c = ')' || c = ';' then
        (Buffer.contents buf, i)
      else (Buffer.add_char buf c; read_atom (i + 1) buf)
  in
  let rec loop i acc =
    if i >= n then List.rev acc
    else
      let c = src.[i] in
      if is_ws c then loop (i + 1) acc
      else if c = ';' then loop (skip_comment (i + 1)) acc
      else if c = '(' then loop (i + 1) ("(" :: acc)
      else if c = ')' then loop (i + 1) (")" :: acc)
      else
        let (tok, next_i) = read_atom i (Buffer.create 16) in
        loop next_i (tok :: acc)
  in
  loop 0 []

let rec parse_sexp (toks : string list) : sexp * string list =
  match toks with
  | [] -> failwith "unexpected end of witness"
  | ")" :: _ -> failwith "unexpected ')'"
  | "(" :: rest -> parse_list rest []
  | a :: rest -> (Atom a, rest)

and parse_list (toks : string list) (acc : sexp list) : sexp * string list =
  match toks with
  | [] -> failwith "unclosed '(' in witness"
  | ")" :: rest -> (List (List.rev acc), rest)
  | _ ->
      let (item, rest) = parse_sexp toks in
      parse_list rest (item :: acc)

let as_atom = function
  | Atom s -> s
  | List _ -> failwith "expected atom"

let as_int s = int_of_string (as_atom s)

let as_bool s =
  match as_atom s with
  | "true" -> true
  | "false" -> false
  | x -> failwith ("invalid bool: " ^ x)

let as_opt_int = function
  | Atom "none" -> None
  | List [Atom "some"; v] -> Some (as_int v)
  | _ -> failwith "expected none or (some <int>)"

let parse_scope s =
  match as_atom s with
  | "Host" -> ScopeHost
  | "GpuGrid" -> ScopeGpuGrid
  | "GpuBlock" -> ScopeGpuBlock
  | "GpuWarp" -> ScopeGpuWarp
  | "GpuThread" -> ScopeGpuThread
  | "HostLoop" -> ScopeHostLoop
  | "GpuLoop" -> ScopeGpuLoop
  | x -> failwith ("unknown scope: " ^ x)

let parse_addr_space s =
  match as_atom s with
  | "Host0" -> ASHost0
  | "Global1" -> ASGlobal1
  | "Shared3" -> ASShared3
  | "Const4" -> ASConst4
  | "Private5" -> ASPrivate5
  | x -> failwith ("unknown addr_space: " ^ x)

let parse_cap = function
  | Atom "host_memory" -> CapHostMem
  | Atom "host_io" -> CapHostIO
  | Atom "gpu_alloc" -> CapGpuAlloc
  | Atom "gpu_free" -> CapGpuFree
  | Atom "gpu_copy" -> CapGpuCopy
  | Atom "gpu_await" -> CapGpuAwait
  | Atom "gpu_load" -> CapGpuLoad
  | Atom "gpu_store" -> CapGpuStore
  | Atom "gpu_barrier" -> CapGpuBarrier
  | Atom "gpu_warp_barrier" -> CapGpuWarpBarrier
  | Atom "gpu_grid_sync" -> CapGpuGridSync
  | Atom "gpu_async_copy" -> CapGpuAsyncCopy
  | List [Atom "gpu_launch"; k] -> CapGpuLaunch (as_int k)
  | _ -> failwith "unknown capability"

let parse_ctx_decl = function
  | List [Atom "ctx"; k; sc; List grants; arity] ->
      { ctx_key = as_int k;
        ctx_scope = parse_scope sc;
        ctx_grants = List.map parse_cap grants;
        ctx_generic_arity = as_int arity }
  | _ -> failwith "invalid ctx declaration"

let parse_handle_state s =
  match as_atom s with
  | "live" -> HLive
  | "consumed" -> HConsumed
  | "maybe" -> HMaybeConsumed
  | x -> failwith ("unknown handle state: " ^ x)

let parse_handle = function
  | List [Atom "handle"; hid; mc; st] ->
      { h_id = as_int hid; h_must_complete = as_bool mc; h_state = parse_handle_state st }
  | _ -> failwith "invalid handle entry"

let rec parse_ctx_op = function
  | Atom "nop" -> OpNop
  | List [Atom "region"; rk; body] -> OpContextRegion (as_int rk, parse_ctx_op body)
  | List [Atom "load"; k; sp; a] -> OpLoad (as_int k, parse_addr_space sp, as_int a)
  | List [Atom "store"; k; sp; a] -> OpStore (as_int k, parse_addr_space sp, as_int a)
  | List [Atom "barrier"; k] -> OpBarrier (as_int k)
  | List [Atom "warp_barrier"; k] -> OpWarpBarrier (as_int k)
  | List [Atom "launch"; k; tk] -> OpHostLaunch (as_int k, as_int tk)
  | List [Atom "async_issue"; k; s1; s2; a1; a2; sl; g] ->
      OpAsyncIssue (as_int k, parse_addr_space s1, parse_addr_space s2,
                    as_int a1, as_int a2, as_int sl, as_int g)
  | List [Atom "async_wait"; k; sl; g] -> OpAsyncWait (as_int k, as_int sl, as_int g)
  | List [Atom "consume"; hid] -> OpConsumeHandle (as_int hid)
  | List [Atom "free"; k; sp; a] -> OpFreeAlloc (as_int k, parse_addr_space sp, as_int a)
  | List [Atom "seq"; s1; s2] -> OpSeq (parse_ctx_op s1, parse_ctx_op s2)
  | List [Atom "if"; t; e] -> OpIf (parse_ctx_op t, parse_ctx_op e)
  | List [Atom "loop"; lk; body] -> OpLoop (as_int lk, parse_ctx_op body)
  | _ -> failwith "invalid ctx op"

let parse_callable = function
  | List [Atom "callable"; amb; List handles; body] ->
      { cw_ambient = as_int amb;
        cw_initial_handles = List.map parse_handle handles;
        cw_body = parse_ctx_op body }
  | _ -> failwith "invalid callable witness"

let parse_ctx_module = function
  | List [Atom "context_module"; List ctxs; List cals] ->
      { cm_contexts = List.map parse_ctx_decl ctxs;
        cm_callables = List.map parse_callable cals }
  | _ -> failwith "invalid context_module"

let parse_unif s =
  match as_atom s with
  | "wg" -> UWorkgroup
  | "sg" -> USubgroup
  | "lane" -> ULane
  | x -> failwith ("unknown uniformity: " ^ x)

let rec parse_simt = function
  | Atom "nop" -> SNop
  | List [Atom "seq"; s1; s2] -> SSeq (parse_simt s1, parse_simt s2)
  | List [Atom "wg_barrier"; id] -> SWgBarrier (as_int id)
  | List [Atom "sg_collective"; id] -> SSgCollective (as_int id)
  | List [Atom "if"; pid; u; t; e] -> SIf (as_int pid, parse_unif u, parse_simt t, parse_simt e)
  | List [Atom "loop"; pid; u; b] -> SLoop (as_int pid, parse_unif u, parse_simt b)
  | _ -> failwith "invalid simt stmt"

let parse_mem_space s =
  match as_atom s with
  | "Global1" -> MSGlobal1
  | "Shared3" -> MSShared3
  | x -> failwith ("unknown mem_space: " ^ x)

let parse_access_mode s =
  match as_atom s with
  | "read" -> MRead
  | "write" -> MWrite
  | x -> failwith ("unknown access_mode: " ^ x)

let parse_access = function
  | List [Atom "access"; buf; sp; mode; wge; sge;
          List [Atom "guard"; gb; gt; gw];
          List [Atom "aff"; c0; cbid; ctid; cgid; civ]] ->
      { ev_buf = as_int buf;
        ev_space = parse_mem_space sp;
        ev_mode = parse_access_mode mode;
        ev_wg_epoch = as_int wge;
        ev_sg_epoch = as_int sge;
        ev_guard = { g_eq_bid = as_opt_int gb; g_eq_tid = as_opt_int gt; g_eq_warp = as_opt_int gw };
        ev_index = { ae_c0 = as_int c0; ae_bid = as_int cbid; ae_tid = as_int ctid;
                     ae_gid = as_int cgid; ae_iv = as_int civ } }
  | _ -> failwith "invalid access event"

let parse_residency s =
  match as_atom s with
  | "workgroup_local" -> ResWorkgroupLocal
  | "cooperative_grid" -> ResCooperativeGrid
  | "unscheduled_grid" -> ResUnscheduledGrid
  | x -> failwith ("unknown residency: " ^ x)

let parse_pub s =
  match as_atom s with
  | "relaxed" -> PubRelaxed
  | "acquire_wg" -> PubAcquireWG
  | "release_wg" -> PubReleaseWG
  | "acq_rel_wg" -> PubAcqRelWG
  | "acquire_dev" -> PubAcquireDev
  | "release_dev" -> PubReleaseDev
  | "acq_rel_dev" -> PubAcqRelDev
  | x -> failwith ("unknown publication: " ^ x)

let parse_qspec = function
  | List [Atom "qspec"; cap; seed; res; pub; blk] ->
      { qs_capacity = as_int cap; qs_seeded = as_int seed;
        qs_residency = parse_residency res;
        qs_publication = parse_pub pub;
        qs_blocking = as_bool blk }
  | _ -> failwith "invalid qspec"

let parse_qstate = function
  | List [Atom "qs"; f; r; q] -> { q_free = as_int f; q_reserved = as_int r; q_queued = as_int q }
  | _ -> failwith "invalid qs"

let parse_cstate = function
  | List [Atom "state"; sid; term; List qss] ->
      { cs_id = as_int sid; cs_terminal = as_bool term; cs_queues = List.map parse_qstate qss }
  | _ -> failwith "invalid cert state"

let parse_step_kind = function
  | Atom "internal" -> StepInternal
  | List [Atom "send"; qi] -> StepSend (as_int qi)
  | List [Atom "recv"; qi] -> StepRecv (as_int qi)
  | _ -> failwith "invalid step kind"

let parse_cedge = function
  | List [Atom "edge"; f; t; k] -> { ce_from = as_int f; ce_to = as_int t; ce_kind = parse_step_kind k }
  | _ -> failwith "invalid cert edge"

let parse_cert = function
  | List [Atom "queue_cert"; List qspecs; init_id; List states; List edges] ->
      { cert_queues = List.map parse_qspec qspecs;
        cert_initial = as_int init_id;
        cert_states = List.map parse_cstate states;
        cert_edges = List.map parse_cedge edges }
  | _ -> failwith "invalid queue_cert"

let parse_param_kind s =
  match as_atom s with
  | "span_f32" -> LPSpanF32
  | "index" -> LPScalarIndex
  | "i32" -> LPScalarI32
  | "i64" -> LPScalarI64
  | "f32" -> LPScalarF32
  | x -> failwith ("unknown param kind: " ^ x)

let parse_translation = function
  | List [Atom "translation"; lb; ub; sext; as5; as3; List params; host_args; min_t; launch_t] ->
      { tw_loop_lb = as_int lb;
        tw_loop_ub = as_int ub;
        tw_has_sext_hw_id = as_bool sext;
        tw_uses_private_as5_for_allocas = as_bool as5;
        tw_preserves_shared_as3 = as_bool as3;
        tw_manifest_params = List.map parse_param_kind params;
        tw_host_expanded_args = as_int host_args;
        tw_min_threads_per_block = as_int min_t;
        tw_launch_threads_per_block = as_int launch_t }
  | _ -> failwith "invalid translation witness"

let parse_full_witness = function
  | List [Atom "metreon_gpu_witness_v1"; ctx_m; List [Atom "simt"; simt];
          List [Atom "accesses"; List accs]; List [Atom "queues"; List certs]; trans] ->
      { fgw_context = parse_ctx_module ctx_m;
        fgw_simt = parse_simt simt;
        fgw_accesses = List.map parse_access accs;
        fgw_queues = List.map parse_cert certs;
        fgw_translation = parse_translation trans }
  | _ -> failwith "invalid metreon_gpu_witness_v1 top-level form"

let parse_own_state s =
  match as_atom s with
  | "unborn" -> OSUnborn
  | "live" -> OSLive
  | "moved" -> OSMoved
  | "freed" -> OSFreed
  | "maybe" -> OSMaybeLive
  | x -> failwith ("unknown own_state: " ^ x)

let parse_own_entry = function
  | List [aid; st] -> (as_int aid, parse_own_state st)
  | _ -> failwith "invalid own_env entry"

let parse_loan_entry = function
  | List [aid; life] -> (as_int aid, as_int life)
  | _ -> failwith "invalid loan entry"

let parse_slab_decl = function
  | List [Atom "slab"; sid; peak; budget] ->
      { sd_id = as_int sid;
        sd_peak = as_int peak;
        sd_max_budget = as_opt_int budget }
  | _ -> failwith "invalid slab declaration"

let parse_slice_decl = function
  | List [Atom "slice"; sid; parent; off; sz] ->
      { sl_id = as_int sid;
        sl_parent = as_int parent;
        sl_offset = as_int off;
        sl_size = as_int sz }
  | _ -> failwith "invalid slice declaration"

let parse_mem_event = function
  | List [Atom "alloc"; aid] -> MEAlloc (as_int aid)
  | List [Atom "use"; aid] -> MEUse (as_int aid)
  | List [Atom "move"; aid] -> MEMove (as_int aid)
  | List [Atom "free"; aid] -> MEFree (as_int aid)
  | List [Atom "cond_free"; aid] -> MECondFree (as_int aid)
  | List [Atom "loan_acq"; aid; life] -> MELoanAcq (as_int aid, as_int life)
  | List [Atom "loan_rel"; life] -> MELoanRel (as_int life)
  | List [Atom "slice_active"; List sids] -> MESliceActive (List.map as_int sids)
  | _ -> failwith "invalid mem_event"

let parse_block_cert = function
  | List [Atom "block"; bid; List in_own; List in_loans; List evs; List succs; is_ret] ->
      { bc_id = as_int bid;
        bc_in_own = List.map parse_own_entry in_own;
        bc_in_loans = List.map parse_loan_entry in_loans;
        bc_events = List.map parse_mem_event evs;
        bc_succs = List.map as_int succs;
        bc_is_return = as_bool is_ret }
  | _ -> failwith "invalid block certificate"

let parse_func_mem_cert = function
  | List [Atom "function"; entry; List init_live;
          List [Atom "slabs"; List slabs];
          List [Atom "slices"; List slices];
          List [Atom "blocks"; List blocks]] ->
      { fmc_entry = as_int entry;
        fmc_init_live = List.map as_int init_live;
        fmc_slabs = List.map parse_slab_decl slabs;
        fmc_slices = List.map parse_slice_decl slices;
        fmc_blocks = List.map parse_block_cert blocks }
  | _ -> failwith "invalid function memory certificate"

let parse_memory_witness = function
  | List [Atom "metreon_memory_witness_v1"; List funcs] ->
      List.map parse_func_mem_cert funcs
  | _ -> failwith "invalid metreon_memory_witness_v1 top-level form"

let parse_handler_class = function
  | Atom "class1_tail_resumptive" -> HCClass1TailResumptive
  | Atom "class2_abortive" -> HCClass2Abortive
  | Atom "class3_linear_one_shot" -> HCClass3LinearOneShot
  | Atom x -> failwith ("unknown handler class: " ^ x)
  | _ -> failwith "expected handler class atom"

let parse_op_resume_cert = function
  | List [Atom "op"; op_id; min_r; max_r; all_tail; in_loop; esc_cont] ->
      { orc_op = as_int op_id;
        orc_min_resumes = as_int min_r;
        orc_max_resumes = as_int max_r;
        orc_all_tail = as_bool all_tail;
        orc_in_loop = as_bool in_loop;
        orc_escaping_cont = as_bool esc_cont }
  | _ -> failwith "invalid op_resume_cert"

let parse_handler_cert = function
  | List [Atom "handler"; hid; eff; cls; List exp_ops; List op_certs;
          List req_caps; setup_res; ret_res] ->
      { hc_id = as_int hid;
        hc_effect = as_int eff;
        hc_class = parse_handler_class cls;
        hc_expected_ops = List.map as_int exp_ops;
        hc_op_certs = List.map parse_op_resume_cert op_certs;
        hc_required_caps = List.map as_int req_caps;
        hc_setup_has_resume = as_bool setup_res;
        hc_return_has_resume = as_bool ret_res }
  | _ -> failwith "invalid handler_cert"

let rec parse_effect_stmt = function
  | List [Atom "nop"] -> ESNop
  | List [Atom "seq"; s1; s2] ->
      ESSeq (parse_effect_stmt s1, parse_effect_stmt s2)
  | List [Atom "if"; s1; s2] ->
      ESIf (parse_effect_stmt s1, parse_effect_stmt s2)
  | List [Atom "loop"; body] ->
      ESLoop (parse_effect_stmt body)
  | List [Atom "perform"; eff; op] ->
      ESPerform (as_int eff, as_int op)
  | List [Atom "call"; List ceffs] ->
      ESCall (List.map as_int ceffs)
  | List [Atom "handle"; List heffs; List caps; body] ->
      ESHandle (List.map as_int heffs, List.map as_int caps, parse_effect_stmt body)
  | _ -> failwith "invalid effect_stmt"

let parse_callable_effect_cert = function
  | List [Atom "callable"; List grants; List decl_effs; body; esc_cap;
          res_reg; res_perf; res_res] ->
      { cec_grants = List.map as_int grants;
        cec_declared_effects = List.map as_int decl_effs;
        cec_body = parse_effect_stmt body;
        cec_escaping_capability = as_bool esc_cap;
        cec_residual_regions = as_int res_reg;
        cec_residual_performs = as_int res_perf;
        cec_residual_resumes = as_int res_res }
  | _ -> failwith "invalid callable_effect_cert"

let parse_effect_witness = function
  | List [Atom "metreon_effect_witness_v1";
          List [Atom "handlers"; List hs];
          List [Atom "callables"; List cs]] ->
      { esw_handlers = List.map parse_handler_cert hs;
        esw_callables = List.map parse_callable_effect_cert cs }
  | _ -> failwith "invalid metreon_effect_witness_v1 top-level form"

let read_stdin () =
  let buf = Buffer.create 4096 in
  (try
     while true do
       Buffer.add_string buf (input_line stdin);
       Buffer.add_char buf '\n'
     done
   with End_of_file -> ());
  Buffer.contents buf

let read_file path =
  if path = "-" then read_stdin ()
  else
    let ic = open_in path in
    let len = in_channel_length ic in
    let s = really_input_string ic len in
    close_in ic;
    s

let () =
  if Array.length Sys.argv <> 2 then (
    prerr_endline "usage: metreon-rocq-validator <witness.sexp | ->";
    exit 2
  );
  let src = read_file Sys.argv.(1) in
  let (sexp, rest) = parse_sexp (tokenize src) in
  if rest <> [] then (
    prerr_endline "error: trailing tokens after witness";
    exit 2
  );
  match sexp with
  | List (Atom "metreon_memory_witness_v1" :: _) ->
      let mw = parse_memory_witness sexp in
      let ok_slabs = check_memory_slabs mw in
      let ok_slices = check_memory_slices mw in
      let ok_cfg = check_memory_cfg mw in
      let ok_all = check_memory_safety_witness mw in
      Printf.printf "slabs=%b slices=%b cfg=%b status=%s\n"
        ok_slabs ok_slices ok_cfg
        (if ok_all then "rocq-certified" else "rejected");
      exit (if ok_all then 0 else 1)
  | List (Atom "metreon_effect_witness_v1" :: _) ->
      let ew = parse_effect_witness sexp in
      let ok_h = check_effect_handlers ew in
      let ok_r = check_effect_rows ew in
      let ok_e = check_effect_elimination ew in
      let ok_all = check_effect_soundness_witness ew in
      Printf.printf "handlers=%b rows=%b elim=%b status=%s\n"
        ok_h ok_r ok_e
        (if ok_all then "rocq-certified" else "rejected");
      exit (if ok_all then 0 else 1)
  | _ ->
      let w = parse_full_witness sexp in
      let ok_ctx = check_context_module w.fgw_context in
      let ok_simt = check_simt_kernel w.fgw_simt in
      let ok_drf = check_access_protocol w.fgw_accesses in
      let ok_q = List.for_all validate_certificate w.fgw_queues in
      let ok_tr = check_translation_witness w.fgw_translation in
      let ok_all = validate_full_gpu_witness w in
      Printf.printf "context=%b simt=%b drf=%b queues=%b translation=%b status=%s\n"
        ok_ctx ok_simt ok_drf ok_q ok_tr
        (if ok_all then "rocq-certified" else "rejected");
      exit (if ok_all then 0 else 1)
