#ifndef METREON_RESOURCE_OPS_TD
#define METREON_RESOURCE_OPS_TD

include "MetreonOpBase.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Metreon_ResourceLifecycleAttr : StringBasedAttr<And<[
  StrAttr.predicate,
  CPred<"::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"unspecified\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"must_complete\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"terminal\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"droppable\"">
]>, "resource lifecycle ('unspecified', 'must_complete', 'terminal' or 'droppable')">;

def Metreon_SoAPolicyAttr : StringBasedAttr<And<[
  StrAttr.predicate,
  CPred<"::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"shared_pool\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"global_pool\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"local_slot\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu_hbm_pool\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu_vmem_pool\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu_smem_pool\"">
]>, "resource SoA layout policy ('shared_pool', 'global_pool', 'local_slot', 'tpu_hbm_pool', 'tpu_vmem_pool' or 'tpu_smem_pool')">;

def Metreon_AccumulatorScopeAttr : StringBasedAttr<And<[
  StrAttr.predicate,
  CPred<"::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"warp\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"block\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"cluster\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"device\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu::mxu\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu::vreg\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu::vmem\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"tpu::smem\"">
]>, "accumulator reduction scope ('warp', 'block', 'cluster', 'device', 'tpu::mxu', 'tpu::vreg', 'tpu::vmem' or 'tpu::smem')">;

def Metreon_AccumulatorOpAttr : StringBasedAttr<And<[
  StrAttr.predicate,
  CPred<"::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"add\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"mul\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"max\" || "
        "::llvm::cast<::mlir::StringAttr>($_self).getValue() == \"min\"">
]>, "accumulator reduction operator ('add', 'mul', 'max' or 'min')">;

def Metreon_ResourceOp : Metreon_Op<"resource", [
  Symbol, SymbolTable, IsolatedFromAbove, GraphRegionNoTerminator,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Declare a nominal resource and its state machine";
  let description = [{
    Imports an ordinary GraphIR ResourceGraph as a symbol table containing
    `metreon.state` and `metreon.transition_decl` symbols. Protocol/pipeline
    membership containers are not ordinary resource declarations.

    `generic_parameters` is an ordered array of parameter dictionaries with
    names and structured constraints. `entry_states` contains references to
    direct state members, relative to this resource's symbol table. The body
    is one declaration block with no arguments or terminator. Collapsed
    GraphIR state containers must be expanded by the importer into their
    original logical states and internal transitions before constructing it.

    The declared verifier hooks require parameter checks, declaration-only
    contents, and an argument-free body. Symbol-use verification must require
    distinct entry references that resolve to states owned by this resource.
    Structural C++ checks accompany the importer.

    This operation produces no runtime value. Physical lowering specializes
    ordered state payloads, converts every resource use and callable signature
    consistently, then erases the declaration once no symbolic uses remain.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    DictArrayAttr:$generic_parameters,
    FlatSymbolRefArrayAttr:$entry_states,
    OptionalAttr<Metreon_SoAPolicyAttr>:$soa_policy
  );
  let regions = (region SizedRegion<1>:$body);

  let hasVerifier = 1;
}

def Metreon_StateOp : Metreon_Op<"state", [
  Symbol, HasParent<"ResourceOp">,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Declare an ordered resource-state payload and lifecycle";
  let description = [{
    Imports a logical ResourceStateNode as a resource-local symbol. Each entry
    in `fields` is a dictionary containing `name`, an actual MLIR `type`
    attribute, an `ownership` mode, and structured `source_type` information
    retaining facts such as source integer signedness. Field order determines
    the specialized payload layout and must not be sorted as a set.

    `accumulator_scope`, when present, preserves the structured scope of a
    GraphIR accumulator. `lifecycle` records an explicit completion/drop policy.
    The default `unspecified` preserves declarations whose lifecycle is not
    defined yet; it does not grant permission to drop the resource. A graph
    sink alone is not evidence of terminal or droppable status.

    The declared verifier hook requires field-name, type and ownership checks,
    recursive exclusion of context evidence from payloads, and scope/lifecycle
    validation. Structural C++ checks accompany the importer; full lifecycle
    analysis remains a separate pass.
    This declaration has no runtime operands, results, or region. Lowering
    uses its ordered payload and lifecycle contract; it emits no instruction
    merely because the declaration exists.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    DictArrayAttr:$fields,
    OptionalAttr<DictionaryAttr>:$accumulator_scope,
    DefaultValuedAttr<Metreon_ResourceLifecycleAttr, "\"unspecified\"">:$lifecycle
  );

  let hasVerifier = 1;
}

def Metreon_TransitionDeclOp : Metreon_Op<"transition_decl", [
  Symbol, IsolatedFromAbove, HasParent<"ResourceOp">,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Declare a resource transition contract and implementation";
  let description = [{
    Imports a ResourceTransitionEdge as a declaration distinct from an
    executable `metreon.transition`. `source_state` and `target_state` refer
    to sibling state symbols in the enclosing resource.

    `function_type` contains only runtime parameters and one successor resource
    result. Runtime parameters retain source order, with context evidence
    excluded. `self_index` identifies the consumed source resource in that
    signature; self need not be the first source parameter. `parameter_attrs`
    and `result_attrs` contain ordered ownership and structured `source_type`
    metadata with one dictionary per runtime parameter/result.

    `generic_parameters`, `context_requirements`, and `effects` are structured
    dictionary arrays. Context requirements refer to context symbols or generic
    context parameters, never runtime inputs. Effects form a canonical set.
    `is_await` retains the source modifier. Optional `completion` metadata
    supplies a resolved completion kind/domain and failure contract; the await
    modifier alone does not select a wait implementation.

    The body region is empty for an unimplemented declaration or one using a
    versioned `implementation` binding. A checked implementation body, when
    supplied, is an isolated SSACFG region with explicit terminators and entry
    arguments matching the runtime signature. A binding and a body are mutually
    exclusive. Import may retain a signature-only declaration; executable
    conversion must reject it until a verified implementation is available.

    The declared verifier hooks require signature, self-index/consume-mode,
    successor-type, metadata-length/structure, and implementation/body checks.
    Symbol-use verification must resolve state and context contracts and check
    resource ownership. Structural signature and symbol checks accompany the
    importer; whole-callable ownership analysis remains separate.
    Lowering invokes the verified transition implementation
    and constructs only the declared successor payload; a signature is never
    permission to reinterpret states or discard completion work.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    FlatSymbolRefAttr:$source_state,
    FlatSymbolRefAttr:$target_state,
    TypeAttrOf<FunctionType>:$function_type,
    ConfinedAttr<I64Attr, [IntNonNegative]>:$self_index,
    DictArrayAttr:$parameter_attrs,
    DictArrayAttr:$result_attrs,
    DictArrayAttr:$generic_parameters,
    DictArrayAttr:$context_requirements,
    DictArrayAttr:$effects,
    BoolAttr:$is_await,
    OptionalAttr<DictionaryAttr>:$completion,
    OptionalAttr<DictionaryAttr>:$implementation
  );
  let regions = (region AnyRegion:$body);

  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def Metreon_TransitionOp : Metreon_Op<"transition", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead, MemWrite, MemAlloc, MemFree]>
]> {
  let summary = "Consume a resource state and invoke its declared transition";
  let description = [{
    Imports a GraphIR call with `callee_kind=transition`. `callee` identifies a
    `metreon.transition_decl`, for example @CopySlot::@complete. `arguments`
    contains runtime operands in declaration order, including the consumed
    self operand at the declaration's self index. `successor` is the single
    instantiated target resource state, which is intrinsically owned.

    `type_arguments` preserves ordered generic substitutions as type or
    structured parameter attributes, including compile-time context references.
    Optional `context` is the effective ambient context symbol after resolving
    direct, hoisted-region, and callable context metadata. It is not an SSA
    operand. Effects, ownership modes, and completion behavior come from the
    resolved declaration, not untrusted copies at the call site.

    The declared verifier hooks require substitution and local resource-type
    checks. Symbol-use verification must resolve the declaration and context,
    instantiate the signature, and check operand/result compatibility. Whole-callable
    ownership/effect/async passes must additionally prove legal consumption,
    capabilities, and completion. These C++ checks accompany later chunks.

    Conservative read/write/allocate/free effects on the default MLIR resource
    prevent treating an unknown transition as memory-effect-free. This can be
    refined to a shared abstract protocol resource and concrete storage effects
    once alias/provenance analysis exists. The operation is not speculatable.

    Executable lowering requires a checked body or implementation binding and
    converts the complete resource ABI consistently. Representation-preserving
    erasure needs an explicit pure implementation contract; matching payload
    types alone are insufficient.
  }];

  let arguments = (ins
    SymbolRefAttr:$callee,
    Variadic<AnyType>:$arguments,
    ArrayAttr:$type_arguments,
    OptionalAttr<SymbolRefAttr>:$context
  );
  let results = (outs AnyType:$successor);

  let hasVerifier = 1;
}

def Metreon_AsyncCopyOp : Metreon_Op<"async_copy", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Issue a context-authorized, generation-tracked asynchronous buffer transfer";
  let description = [{
    Models an asynchronous host-device or device-shared memory transfer keyed by
    an explicit `(slot, generation)` token. While in flight, `source` is held
    under an immutable read loan and `destination` is held under an exclusive
    write loan until a dominating `metreon.async_wait` completes the exact
    matching `(slot, generation)` pair.
  }];
  let arguments = (ins
    StrAttr:$slot,
    StrAttr:$generation,
    SymbolRefAttr:$context,
    AnyMemRef:$source,
    AnyMemRef:$destination
  );
  let hasVerifier = 1;
}

def Metreon_AsyncWaitOp : Metreon_Op<"async_wait", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Complete an in-flight asynchronous transfer for an exact slot and generation";
  let description = [{
    Completes the in-flight asynchronous transfer identified by `(slot, generation)`
    and releases its associated source and destination buffer loans. Waiting on
    an unissued or already-completed generation is rejected by GPU loan analysis.
  }];
  let arguments = (ins
    StrAttr:$slot,
    StrAttr:$generation,
    SymbolRefAttr:$context
  );
  let hasVerifier = 1;
}

def Metreon_TransitionReturnOp : Metreon_Op<"transition_return", [
  Terminator, HasParent<"TransitionDeclOp">, Pure
]> {
  let summary = "Return the successor resource state from a transition implementation body";
  let description = [{
    Terminates a block inside a `metreon.transition_decl` implementation region
    by yielding the single owned successor `!metreon.resource<...>` value whose
    type matches the enclosing transition declaration's result signature.
  }];
  let arguments = (ins AnyType:$successor);
  let hasVerifier = 1;
}

def Metreon_ResourcePoolOp : Metreon_Op<"resource_pool", [
  Symbol, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Declare a MemRef Structure-of-Arrays (SoA) backing pool for a resource";
  let description = [{
    Declares a module-level or pipeline-level SoA backing pool for instances of
    `resource` in `address_space` (`0` host, `1` global, `3` workgroup shared,
    `5` private), with optional fixed slot `capacity` and fixed `tile_extent`.
    Physical lowering converts this pool into one contiguous `memref` bank per
    unified resource state field.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    SymbolRefAttr:$resource,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$capacity,
    ConfinedAttr<I64Attr, [IntNonNegative]>:$address_space,
    OptionalAttr<ConfinedAttr<I64Attr, [IntPositive]>>:$tile_extent,
    OptionalAttr<StrAttr>:$memory_space,
    OptionalAttr<DenseI64ArrayAttr>:$tile_shape
  );
  let hasVerifier = 1;
}

def Metreon_StateConstructOp : Metreon_Op<"state_construct", [
  AttrSizedOperandSegments,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemWrite, MemAlloc]>
]> {
  let summary = "Materialize an owned entry state for a resource";
  let description = [{
    Constructs an owned `!metreon.resource<@R::@S, ...>` handle in a declared
    entry state of `@R`, optionally bound to a `metreon.resource_pool` and
    `slot_index`, initializing the ordered state fields from `field_values`.
  }];
  let arguments = (ins
    OptionalAttr<SymbolRefAttr>:$pool,
    Optional<Index>:$slot_index,
    Variadic<AnyType>:$field_values,
    OptionalAttr<SymbolRefAttr>:$execution_context
  );
  let results = (outs AnyType:$result);
  let hasVerifier = 1;
}

def Metreon_StateExtractOp : Metreon_Op<"state_extract", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead]>
]> {
  let summary = "Read a named field or tile element from a live resource state";
  let description = [{
    Projects `field_name` (and optional `element_index` for tiled fields) from
    a live `!metreon.resource<@R::@S, ...>` handle without consuming it. Loan
    verification rejects reads on fields held under an active exclusive async
    write loan.
  }];
  let arguments = (ins
    AnyType:$handle,
    StrAttr:$field_name,
    Optional<Index>:$element_index,
    OptionalAttr<SymbolRefAttr>:$context
  );
  let results = (outs AnyType:$value);
  let hasVerifier = 1;
}

def Metreon_StateUpdateOp : Metreon_Op<"state_update", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemWrite]>
]> {
  let summary = "Update a named field or tile element while preserving resource state";
  let description = [{
    Consumes `handle` and produces an updated handle of the identical
    `!metreon.resource<@R::@S, ...>` type after writing `value` to `field_name`
    (optionally at `element_index` for tiled fields).
  }];
  let arguments = (ins
    AnyType:$handle,
    StrAttr:$field_name,
    AnyType:$value,
    Optional<Index>:$element_index,
    OptionalAttr<SymbolRefAttr>:$context
  );
  let results = (outs AnyType:$updated);
  let hasVerifier = 1;
}

def Metreon_ResourceDropOp : Metreon_Op<"resource_drop", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemFree]>
]> {
  let summary = "Explicitly drop an owned droppable or terminal resource handle";
  let description = [{
    Consumes and releases an owned `!metreon.resource<@R::@S, ...>` handle
    whose target `metreon.state` declares lifecycle `droppable` or `terminal`.
    Dropping `must_complete` or `unspecified` states is rejected by verification.
  }];
  let arguments = (ins
    AnyType:$handle,
    OptionalAttr<SymbolRefAttr>:$context
  );
  let hasVerifier = 1;
}

def Metreon_AccumulatorInitOp : Metreon_Op<"accumulator_init", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemWrite]>
]> {
  let summary = "Initialize an accumulator-scoped resource state to its identity value";
  let description = [{
    Consumes an accumulator-annotated resource state handle and initializes its
    reduction storage to the identity element of `op` under `scope` and the
    compile-time execution `context`.
  }];
  let arguments = (ins
    AnyType:$handle,
    Metreon_AccumulatorScopeAttr:$scope,
    Metreon_AccumulatorOpAttr:$op,
    SymbolRefAttr:$context
  );
  let results = (outs AnyType:$updated);
  let hasVerifier = 1;
}

def Metreon_AccumulatorUpdateOp : Metreon_Op<"accumulator_update", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Contribute a partial scalar value into an accumulator resource state";
  let description = [{
    Consumes an accumulator-annotated resource state handle and folds a
    per-thread or per-lane scalar `delta` into the accumulator under `context`,
    returning the updated resource state handle.
  }];
  let arguments = (ins
    AnyType:$handle,
    AnyType:$delta,
    SymbolRefAttr:$context
  );
  let results = (outs AnyType:$updated);
  let hasVerifier = 1;
}

def Metreon_AccumulatorFinalizeOp : Metreon_Op<"accumulator_finalize", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Execute a scoped reduction and commit an accumulator resource state";
  let description = [{
    Consumes an accumulator-annotated resource state handle, performs the
    scoped reduction (`warp`, `block`, `cluster`, or `device`) for operator `op`
    under `context`, and returns a handle of either the same state or a sibling
    finalized state of the same resource.
  }];
  let arguments = (ins
    AnyType:$handle,
    Metreon_AccumulatorScopeAttr:$scope,
    Metreon_AccumulatorOpAttr:$op,
    SymbolRefAttr:$context
  );
  let results = (outs AnyType:$finalized);
  let hasVerifier = 1;
}

#endif // METREON_RESOURCE_OPS_TD
