#include "metreon/MLIR/Dialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include <set>
#include <functional>
#include <string>

// LLVM 18 TableGen emits unused parameters in generated builders/verifiers.
// Keep project warnings strict while limiting this suppression to generated code.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "MetreonDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "MetreonTypes.cpp.inc"
#define GET_OP_CLASSES
#include "MetreonOps.cpp.inc"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

using namespace mlir;

namespace metreon {

void MetreonDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "MetreonTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "MetreonOps.cpp.inc"
      >();
}

namespace {
bool application(Attribute value) {
  auto dict = dyn_cast_or_null<DictionaryAttr>(value);
  if (!dict) return false;
  auto name = dict.getAs<StringAttr>("name");
  auto args = dict.getAs<ArrayAttr>("arguments");
  if (!name || name.getValue().empty() || !args) return false;
  return llvm::all_of(args, [](Attribute arg) { return application(arg); });
}

LogicalResult applications(Operation *op, ArrayAttr values, StringRef label,
                           bool canonical = false) {
  std::set<std::string> seen;
  std::string previous;
  for (auto value : values) {
    if (!application(value)) return op->emitOpError() << "invalid " << label;
    std::string key;
    llvm::raw_string_ostream out(key);
    value.print(out);
    if (!seen.insert(key).second || (canonical && !previous.empty() && key < previous))
      return op->emitOpError() << label << " must be unique and canonical";
    previous = key;
  }
  return success();
}

LogicalResult generics(Operation *op, ArrayAttr values) {
  std::set<std::string> seen;
  for (auto value : values) {
    auto dict = dyn_cast<DictionaryAttr>(value);
    auto name = dict ? dict.getAs<StringAttr>("name") : StringAttr{};
    if (!name || !seen.insert(name.str()).second || !application(dict.get("constraint")))
      return op->emitOpError("invalid or duplicate generic parameter");
  }
  return success();
}

bool payloadType(Type type) {
  if (auto owned = dyn_cast<OwnedType>(type))
    return !isa<ResourceType, OwnedType, ViewType>(owned.getValueType()) &&
           payloadType(owned.getValueType());
  if (auto view = dyn_cast<ViewType>(type))
    return view.getLifetime() && !view.getLifetime().getValue().empty() &&
           !isa<ResourceType, OwnedType, ViewType>(view.getValueType()) &&
           payloadType(view.getValueType());
  if (auto unresolved = dyn_cast<UnresolvedType>(type)) {
    auto source = unresolved.getSourceType();
    if (!application(source)) return false;
    auto name = source.getAs<StringAttr>("name").getValue();
    // Contexts and lifetimes are compile-time evidence, never runtime payloads.
    if (name == "Context" || name == "Lifetime" || name.starts_with("Host::") ||
        name.starts_with("Gpu::") || name.starts_with("Tpu::") ||
        source.get("context")) return false;
  }
  return !isa<NoneType>(type);
}

LogicalResult fields(Operation *op, ArrayAttr values, bool named) {
  std::set<std::string> seen;
  for (auto value : values) {
    auto dict = dyn_cast<DictionaryAttr>(value);
    if (!dict) return op->emitOpError("expected field/parameter dictionary");
    auto type = dict.getAs<TypeAttr>("type");
    auto ownership = dict.getAs<StringAttr>("ownership");
    if (!type || !payloadType(type.getValue()) || !ownership ||
        (ownership != "own" && ownership != "none" &&
         ownership != "view" && ownership != "mut_view") ||
        !application(dict.get("source_type")))
      return op->emitOpError("invalid payload type, ownership or source type");
    if (named) {
      auto name = dict.getAs<StringAttr>("name");
      if (!name || !seen.insert(name.str()).second)
        return op->emitOpError("missing or duplicate field/parameter name");
    }
  }
  return success();
}

Operation *resolve(Operation *op, SymbolRefAttr ref, SymbolTableCollection &tables) {
  // A parser/inspector can temporarily wrap the source module in another
  // module. Search enclosing symbol tables rather than assuming the outermost
  // operation is the module that owns a fully qualified type reference.
  for (auto *scope = op; scope; scope = scope->getParentOp())
    if (scope->hasTrait<OpTrait::SymbolTable>())
      if (auto *found = tables.lookupSymbolIn(scope, ref)) return found;
  return nullptr;
}

LogicalResult references(Operation *op, SymbolTableCollection &tables) {
  LogicalResult result = success();
  std::function<void(Attribute)> visit;
  std::function<void(Type)> visitType = [&](Type type) {
    if (auto resource = dyn_cast<ResourceType>(type)) {
      auto *state = resolve(op, resource.getState(), tables);
      if (!state || !isa<StateOp>(state)) {
        op->emitOpError("resource type must reference a resource state declaration");
        result = failure();
      }
      visit(resource.getState());
      visit(resource.getArguments());
    } else if (auto owned = dyn_cast<OwnedType>(type)) visitType(owned.getValueType());
    else if (auto unresolved = dyn_cast<UnresolvedType>(type)) visit(unresolved.getSourceType());
    else if (auto function = dyn_cast<FunctionType>(type)) {
      for (auto item : function.getInputs()) visitType(item);
      for (auto item : function.getResults()) visitType(item);
    }
  };
  visit = [&](Attribute value) {
    if (auto ref = dyn_cast<SymbolRefAttr>(value)) {
      if (!resolve(op, ref, tables)) {
        op->emitOpError() << "unresolved symbol " << ref;
        result = failure();
      }
    } else if (auto array = dyn_cast<ArrayAttr>(value)) {
      for (auto item : array) visit(item);
    } else if (auto dict = dyn_cast<DictionaryAttr>(value)) {
      for (auto item : dict) visit(item.getValue());
    } else if (auto type = dyn_cast<TypeAttr>(value)) visitType(type.getValue());
  };
  for (auto attr : op->getAttrs()) visit(attr.getValue());
  return result;
}

LogicalResult signature(Operation *op, FunctionType type, ArrayAttr params, ArrayAttr results) {
  if (params.size() != type.getNumInputs() || results.size() != type.getNumResults())
    return op->emitOpError("signature metadata length mismatch");
  if (failed(fields(op, params, true)) || failed(fields(op, results, false))) return failure();
  for (auto [index, metadata] : llvm::enumerate(params))
    if (cast<DictionaryAttr>(metadata).getAs<TypeAttr>("type").getValue() != type.getInput(index))
      return op->emitOpError("parameter type disagrees with signature");
  for (auto [index, metadata] : llvm::enumerate(results))
    if (cast<DictionaryAttr>(metadata).getAs<TypeAttr>("type").getValue() != type.getResult(index))
      return op->emitOpError("result type disagrees with signature");
  return success();
}

LogicalResult callable(Operation *op, FunctionType type, ArrayAttr params, ArrayAttr results,
                       ArrayAttr effects, StringRef domain) {
  if (domain != "Host" && domain != "Gpu" && domain != "Tpu" &&
      domain != "context_independent")
    return op->emitOpError("only host, GPU, and TPU callable domains are supported");
  if (failed(signature(op, type, params, results))) return failure();
  return applications(op, effects, "effects", true);
}

LogicalResult declarationGroup(Operation *op, Region &body) {
  if (!body.hasOneBlock() || body.front().getNumArguments())
    return op->emitOpError("requires one argument-free declaration block");
  for (auto &child : body.front()) {
    const bool allowed = isa<ProtocolOp>(op) ? isa<ProtocolStateOp>(child)
        : isa<ProtocolStateOp>(op) ? isa<MessageDeclOp>(child)
        : isa<PipelineStateOp, EdgeOp, TopologyOp, ScheduleOp, StageOp,
              ResourcePoolOp>(child);
    if (!allowed)
      return op->emitOpError("contains a non-declaration operation");
  }
  return success();
}
} // namespace

LogicalResult ContextOp::verify() {
  if (!application(getNominalType())) return emitOpError("invalid nominal type application");
  if (failed(generics(*this, getGenericParameters()))) return failure();
  return applications(*this, getGrants(), "grants", true);
}
LogicalResult ContextOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}
LogicalResult ResourceOp::verify() {
  if (failed(generics(*this, getGenericParameters()))) return failure();
  if (!getBody().hasOneBlock() || getBody().front().getNumArguments())
    return emitOpError("requires one argument-free declaration block");
  for (auto &child : getBody().front())
    if (!isa<StateOp, TransitionDeclOp>(child)) return emitOpError("contains a non-resource declaration");
  return success();
}
LogicalResult ResourceOp::verifySymbolUses(SymbolTableCollection &tables) {
  std::set<StringRef> seen;
  for (auto ref : getEntryStates()) {
    auto symbol = cast<FlatSymbolRefAttr>(ref);
    auto *target = tables.lookupSymbolIn(*this, symbol);
    if (!target || !isa<StateOp>(target) || !seen.insert(symbol.getValue()).second)
      return emitOpError("entry states must reference distinct direct state members");
  }
  return success();
}
LogicalResult StateOp::verify() {
  if (auto scope = getAccumulatorScope()) {
    if (!application(*scope))
      return emitOpError("invalid accumulator scope application");
    if (auto opAttr = scope->get("op")) {
      auto opStr = dyn_cast<StringAttr>(opAttr);
      if (!opStr || (opStr.getValue() != "add" && opStr.getValue() != "mul" &&
                     opStr.getValue() != "max" && opStr.getValue() != "min"))
        return emitOpError("accumulator scope `op` must be add, mul, max or min");
    }
  }
  return fields(*this, getFields(), true);
}
LogicalResult StateOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}
LogicalResult TransitionDeclOp::verify() {
  auto type = getFunctionType();
  if (failed(signature(*this, type, getParameterAttrs(), getResultAttrs())) ||
      failed(generics(*this, getGenericParameters())) ||
      failed(applications(*this, getEffects(), "effects", true))) return failure();
  if (getSelfIndex() >= type.getNumInputs() || type.getNumResults() != 1 ||
      !isa<ResourceType>(type.getInput(getSelfIndex())) || !isa<ResourceType>(type.getResult(0)))
    return emitOpError("requires consumed self and exactly one resource successor");
  if (cast<DictionaryAttr>(getParameterAttrs()[getSelfIndex()]).getAs<StringAttr>("ownership") != "own")
    return emitOpError("self must be owned");
  if (auto impl = getImplementation()) {
    auto kind = impl->getAs<StringAttr>("kind");
    if (!kind || kind.getValue().empty())
      return emitOpError("implementation binding requires a non-empty `kind`");
  }
  return success();
}
LogicalResult TransitionDeclOp::verifyRegions() {
  if (getBody().empty()) return success();
  if (getImplementation())
    return emitOpError("implementation binding and inline body are mutually exclusive");
  Block &entry = getBody().front();
  if (entry.getArgumentTypes() != getFunctionType().getInputs())
    return emitOpError("inline transition body entry arguments disagree with signature");
  bool sawReturn = false;
  for (Block &block : getBody()) {
    if (block.empty() || !block.back().hasTrait<OpTrait::IsTerminator>())
      return emitOpError("inline transition body blocks require explicit terminators");
    if (auto ret = dyn_cast<TransitionReturnOp>(block.getTerminator())) {
      sawReturn = true;
      if (ret.getSuccessor().getType() != getFunctionType().getResult(0))
        return ret.emitOpError("successor type disagrees with enclosing transition_decl");
    }
  }
  if (!sawReturn)
    return emitOpError("inline transition body requires at least one metreon.transition_return");
  return success();
}
LogicalResult TransitionDeclOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto signature = getFunctionType();
  if (getSelfIndex() >= signature.getNumInputs() || signature.getNumResults() != 1 ||
      !isa<ResourceType>(signature.getInput(getSelfIndex())) ||
      !isa<ResourceType>(signature.getResult(0)))
    return emitOpError("invalid resource transition signature");
  auto parent = (*this)->getParentOfType<ResourceOp>();
  auto *source = tables.lookupSymbolIn(parent, getSourceStateAttr());
  auto *target = tables.lookupSymbolIn(parent, getTargetStateAttr());
  if (!source || !target || !isa<StateOp>(source) || !isa<StateOp>(target))
    return emitOpError("transition endpoints must be sibling states");
  auto selfType = cast<ResourceType>(getFunctionType().getInput(getSelfIndex()));
  auto resultType = cast<ResourceType>(getFunctionType().getResult(0));
  if (resolve(*this, selfType.getState(), tables) != source ||
      resolve(*this, resultType.getState(), tables) != target)
    return emitOpError("signature resource types disagree with transition endpoints");
  return references(*this, tables);
}
LogicalResult TransitionOp::verify() {
  return isa<ResourceType>(getSuccessor().getType()) ? success()
      : emitOpError("successor must be an owned resource state");
}
LogicalResult TransitionOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto *decl = resolve(*this, getCallee(), tables);
  if (!decl || !isa<TransitionDeclOp>(decl)) return emitOpError("callee must be a transition declaration");
  auto signature = cast<TransitionDeclOp>(decl).getFunctionType();
  if (signature.getNumResults() != 1)
    return emitOpError("callee has an invalid transition result signature");
  if (!getTypeArguments().empty())
    return emitOpError("executable generic transition substitution is not implemented");
  auto typesMatch = [](Type actual, Type expected) {
    if (actual == expected) return true;
    if (auto ar = dyn_cast<ResourceType>(actual), er = dyn_cast<ResourceType>(expected);
        ar && er) {
      return ar.getState() == er.getState() &&
             ar.getArguments().size() == er.getArguments().size();
    }
    if (auto am = dyn_cast<MemRefType>(actual)) {
      Type unwrappedExpected = expected;
      while (true) {
        if (auto ow = dyn_cast<OwnedType>(unwrappedExpected)) {
          unwrappedExpected = ow.getValueType();
        } else if (auto vw = dyn_cast<ViewType>(unwrappedExpected)) {
          unwrappedExpected = vw.getValueType();
        } else {
          break;
        }
      }
      if (auto eu = dyn_cast<UnresolvedType>(unwrappedExpected)) {
        DictionaryAttr dict = eu.getSourceType();
        if (auto n = dict.getAs<StringAttr>("name")) {
          const StringRef name = n.getValue();
          if (name == "gpu::span" || name == "gpu::shared_span" ||
              name == "host::span") {
            return am.getRank() == 1 && am.getElementType().isF32();
          }
          if (name == "tpu::hbm_span" || name == "tpu::vmem_span" ||
              name == "tpu::smem_span" || name == "tpu::remote_hbm_span" ||
              name == "tpu::vmem_tile" || name == "tpu::smem_tile" ||
              name == "tpu::hbm_buffer") {
            if (am.getRank() < 1) return false;
            if (auto args = dict.getAs<ArrayAttr>("arguments");
                args && !args.empty()) {
              if (auto elemDict = dyn_cast<DictionaryAttr>(args[0])) {
                if (auto en = elemDict.getAs<StringAttr>("name")) {
                  const StringRef e = en.getValue();
                  Type et = am.getElementType();
                  if (e == "bf16") return et.isBF16();
                  if (e == "f16") return et.isF16();
                  if (e == "f32") return et.isF32();
                  if (e == "f64") return et.isF64();
                  if (e == "i8" || e == "u8") return et.isInteger(8);
                  if (e == "i16" || e == "u16") return et.isInteger(16);
                  if (e == "i32" || e == "u32") return et.isInteger(32);
                  if (e == "i64" || e == "u64") return et.isInteger(64);
                }
              }
            }
            return true;
          }
        }
      }
    }
    return false;
  };
  bool ok = (getArguments().size() == signature.getNumInputs()) &&
            typesMatch(getSuccessor().getType(), signature.getResult(0));
  for (std::size_t i = 0; ok && i < getArguments().size(); ++i) {
    ok = typesMatch(getArguments()[i].getType(), signature.getInput(i));
  }
  if (!ok)
    return emitOpError("transition operands/result disagree with the declaration");
  return references(*this, tables);
}
LogicalResult AsyncCopyOp::verify() {
  if (getSlot().empty() || getGeneration().empty())
    return emitOpError("async_copy requires non-empty slot and generation");
  auto srcType = cast<MemRefType>(getSource().getType());
  auto dstType = cast<MemRefType>(getDestination().getType());
  if (srcType.getElementType() != dstType.getElementType())
    return emitOpError("async_copy source and destination element types must match");
  return success();
}
LogicalResult AsyncCopyOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}
LogicalResult AsyncWaitOp::verify() {
  if (getSlot().empty() || getGeneration().empty())
    return emitOpError("async_wait requires non-empty slot and generation");
  return success();
}
LogicalResult AsyncWaitOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}

namespace {
StateOp resolveResourceState(Operation *op, Type type,
                             SymbolTableCollection &tables,
                             StringRef label) {
  auto resTy = dyn_cast<ResourceType>(type);
  if (!resTy) {
    op->emitOpError() << label << " must have !metreon.resource type";
    return {};
  }
  auto *sym = resolve(op, resTy.getState(), tables);
  auto state = dyn_cast_or_null<StateOp>(sym);
  if (!state) {
    op->emitOpError() << label << " must reference a declared metreon.state";
    return {};
  }
  return state;
}

bool stateHasField(StateOp state, StringRef fieldName) {
  for (Attribute attr : state.getFields()) {
    auto dict = dyn_cast<DictionaryAttr>(attr);
    if (dict && dict.getAs<StringAttr>("name").getValue() == fieldName)
      return true;
  }
  return false;
}

LogicalResult verifyOptionalContext(Operation *op, SymbolRefAttr ctxRef,
                                    SymbolTableCollection &tables) {
  if (!ctxRef) return success();
  if (!dyn_cast_or_null<ContextOp>(resolve(op, ctxRef, tables)))
    return op->emitOpError("context attribute must reference a metreon.context");
  return success();
}
} // namespace

LogicalResult TransitionReturnOp::verify() {
  auto resTy = dyn_cast<ResourceType>(getSuccessor().getType());
  if (!resTy)
    return emitOpError("successor must be an owned !metreon.resource state");
  auto parent = (*this)->getParentOfType<TransitionDeclOp>();
  auto sig = parent.getFunctionType();
  if (sig.getNumResults() != 1 || resTy != sig.getResult(0))
    return emitOpError("successor type disagrees with enclosing transition_decl result");
  return success();
}

LogicalResult ResourcePoolOp::verify() {
  const int64_t space = getAddressSpace();
  if (space != 0 && space != 1 && space != 3 && space != 5)
    return emitOpError("address_space must be 0 (host), 1 (global), 3 (shared), or 5 (private)");
  if (auto memSpace = getMemorySpace()) {
    const StringRef sp = *memSpace;
    if (sp != "host" && sp != "gpu::global" && sp != "gpu::shared" &&
        sp != "gpu::private" && sp != "tpu::hbm" && sp != "tpu::vmem" &&
        sp != "tpu::smem" && sp != "tpu::semaphore_mem") {
      return emitOpError("unsupported named memory_space `") << sp << "`";
    }
  }
  if (auto shape = getTileShape()) {
    if (shape->empty())
      return emitOpError("tile_shape must contain at least one positive dimension");
    for (int64_t dim : *shape) {
      if (dim <= 0)
        return emitOpError("tile_shape dimensions must be positive");
    }
  }
  return success();
}
LogicalResult ResourcePoolOp::verifySymbolUses(SymbolTableCollection &tables) {
  if (!dyn_cast_or_null<ResourceOp>(resolve(*this, getResource(), tables)))
    return emitOpError("resource attribute must reference a metreon.resource");
  return references(*this, tables);
}

LogicalResult StateConstructOp::verify() {
  if (!isa<ResourceType>(getResult().getType()))
    return emitOpError("result must be an owned !metreon.resource state");
  if (getSlotIndex() && !getPool())
    return emitOpError("slot_index requires a resource_pool reference");
  for (Type t : getFieldValues().getTypes()) {
    if (!payloadType(t))
      return emitOpError("field_values must have valid payload types");
  }
  return success();
}
LogicalResult StateConstructOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getResult().getType(), tables, "result");
  if (!state) return failure();
  auto owner = state->getParentOfType<ResourceOp>();
  bool isEntry = false;
  for (Attribute ref : owner.getEntryStates()) {
    if (cast<FlatSymbolRefAttr>(ref).getValue() == state.getSymName()) {
      isEntry = true;
      break;
    }
  }
  if (!isEntry)
    return emitOpError("state_construct target must be a declared entry state of its resource");
  if (getFieldValues().size() != state.getFields().size())
    return emitOpError("field_values count disagrees with state field count");
  if (auto poolRef = getPoolAttr()) {
    auto pool = dyn_cast_or_null<ResourcePoolOp>(resolve(*this, poolRef, tables));
    if (!pool)
      return emitOpError("pool attribute must reference a metreon.resource_pool");
    if (resolve(pool, pool.getResource(), tables) != owner)
      return emitOpError("resource_pool targets a different resource");
  }
  if (failed(verifyOptionalContext(*this, getExecutionContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult StateExtractOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()))
    return emitOpError("handle must be an owned !metreon.resource state");
  if (getFieldName().empty())
    return emitOpError("field_name must be non-empty");
  if (!payloadType(getValue().getType()))
    return emitOpError("extracted value must have a valid payload type");
  return success();
}
LogicalResult StateExtractOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!state) return failure();
  if (!stateHasField(state, getFieldName()))
    return emitOpError("field_name is not declared on the resource state");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult StateUpdateOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()))
    return emitOpError("handle must be an owned !metreon.resource state");
  if (getUpdated().getType() != getHandle().getType())
    return emitOpError("updated result must preserve the exact resource state type");
  if (getFieldName().empty())
    return emitOpError("field_name must be non-empty");
  if (!payloadType(getValue().getType()))
    return emitOpError("updated field value must have a valid payload type");
  return success();
}
LogicalResult StateUpdateOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!state) return failure();
  if (!stateHasField(state, getFieldName()))
    return emitOpError("field_name is not declared on the resource state");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult ResourceDropOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()))
    return emitOpError("handle must be an owned !metreon.resource state");
  return success();
}
LogicalResult ResourceDropOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!state) return failure();
  const StringRef life = state.getLifecycle();
  if (life != "droppable" && life != "terminal")
    return emitOpError("resource_drop requires a state with droppable or terminal lifecycle");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult AccumulatorInitOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()))
    return emitOpError("handle must be an owned !metreon.resource state");
  if (getUpdated().getType() != getHandle().getType())
    return emitOpError("updated result must preserve the exact resource state type");
  return success();
}
LogicalResult AccumulatorInitOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!state) return failure();
  if (!state.getAccumulatorScope())
    return emitOpError("accumulator_init requires an accumulator-annotated resource state");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult AccumulatorUpdateOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()))
    return emitOpError("handle must be an owned !metreon.resource state");
  if (getUpdated().getType() != getHandle().getType())
    return emitOpError("updated result must preserve the exact resource state type");
  if (!isa<IntegerType, FloatType>(getDelta().getType()))
    return emitOpError("delta must be a scalar integer or floating-point value");
  return success();
}
LogicalResult AccumulatorUpdateOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto state = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!state) return failure();
  if (!state.getAccumulatorScope())
    return emitOpError("accumulator_update requires an accumulator-annotated resource state");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

LogicalResult AccumulatorFinalizeOp::verify() {
  if (!isa<ResourceType>(getHandle().getType()) ||
      !isa<ResourceType>(getFinalized().getType()))
    return emitOpError("handle and finalized result must be owned !metreon.resource states");
  return success();
}
LogicalResult AccumulatorFinalizeOp::verifySymbolUses(SymbolTableCollection &tables) {
  auto srcState = resolveResourceState(*this, getHandle().getType(), tables, "handle");
  if (!srcState) return failure();
  if (!srcState.getAccumulatorScope())
    return emitOpError("accumulator_finalize requires an accumulator-annotated source state");
  auto dstState = resolveResourceState(*this, getFinalized().getType(), tables, "finalized");
  if (!dstState) return failure();
  if (srcState->getParentOfType<ResourceOp>() != dstState->getParentOfType<ResourceOp>())
    return emitOpError("accumulator_finalize source and target states must belong to the same resource");
  if (failed(verifyOptionalContext(*this, getContextAttr(), tables)))
    return failure();
  return references(*this, tables);
}

#define METREON_CALLABLE_VERIFY(NAME) \
  LogicalResult NAME::verify() { \
    return callable(*this, getFunctionType(), getParameterAttrs(), getResultAttrs(), \
                    getEffects(), getExecutionDomain()); \
  } \
  LogicalResult NAME::verifySymbolUses(SymbolTableCollection &tables) { \
    return references(*this, tables); \
  }
METREON_CALLABLE_VERIFY(ProcedureOp)
METREON_CALLABLE_VERIFY(KernelOp)
METREON_CALLABLE_VERIFY(StageOp)
#undef METREON_CALLABLE_VERIFY

LogicalResult DeviceIntrinsicOp::verify() {
  const auto kind = getKind();
  if (kind == "global_id" || kind == "thread_id" || kind == "block_id" ||
      kind == "block_dim") {
    if (getNumOperands() || getNumResults() != 1 || !getResult(0).getType().isIndex())
      return emitOpError("index query intrinsic requires no runtime operands and one index result");
    return success();
  }
  if (kind == "barrier" || kind == "warp_barrier" || kind == "grid_barrier") {
    if (getNumOperands() || getNumResults())
      return emitOpError("device barrier intrinsic takes no operands and returns no results");
    return success();
  }
  if (kind != "load" && kind != "store") return emitOpError("unsupported device intrinsic");
  if (getNumOperands() != (kind == "load" ? 2u : 3u)) return emitOpError("invalid memory intrinsic arity");
  auto span = dyn_cast<MemRefType>(getOperand(0).getType());
  auto space = span ? dyn_cast_or_null<IntegerAttr>(span.getMemorySpace()) : IntegerAttr{};
  if (!span || span.getRank() != 1 || !span.getElementType().isF32() || !span.getLayout().isIdentity() ||
      !space || space.getInt() != 1 || !getOperand(1).getType().isIndex())
    return emitOpError("requires an index and contiguous rank-one f32 global span");
  if (kind == "load") {
    if (getNumResults() != 1 || !getResult(0).getType().isF32()) return emitOpError("load returns f32");
  } else if (getNumResults() || !getOperand(2).getType().isF32()) return emitOpError("store takes f32 and returns no value");
  return success();
}
LogicalResult DeviceIntrinsicOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}

LogicalResult HostIntrinsicOp::verify() {
  const auto kind = getKind();
  auto span = [](Type type, bool device) {
    auto memory = dyn_cast<MemRefType>(type);
    if (!memory || memory.getRank() != 1 || !memory.isDynamicDim(0) ||
        !memory.getElementType().isF32() || !memory.getLayout().isIdentity()) return false;
    auto space = dyn_cast_or_null<IntegerAttr>(memory.getMemorySpace());
    return device ? space && space.getInt() == 1 : !memory.getMemorySpace();
  };
  auto args = getInputs();
  auto noResult = [&] { return getNumResults() == 0; };
  bool valid = false;
  if (kind == "host::alloc" || kind == "gpu::alloc")
    valid = args.size() == 1 && args[0].getType().isIndex() && getNumResults() == 1 && span(getResult(0).getType(), kind == "gpu::alloc");
  else if (kind == "host::slab_slice" || kind == "gpu::slab_slice")
    valid = args.size() == 3 && span(args[0].getType(), kind == "gpu::slab_slice") &&
            args[1].getType().isIndex() && args[2].getType().isIndex() &&
            getNumResults() == 1 && span(getResult(0).getType(), kind == "gpu::slab_slice");
  else if (kind == "host::free" || kind == "gpu::free")
    valid = args.size() == 1 && span(args[0].getType(), kind == "gpu::free") && noResult();
  else if (kind == "host::load")
    valid = args.size() == 2 && span(args[0].getType(), false) && args[1].getType().isIndex() && getNumResults() == 1 && getResult(0).getType().isF32();
  else if (kind == "host::store")
    valid = args.size() == 3 && span(args[0].getType(), false) && args[1].getType().isIndex() && args[2].getType().isF32() && noResult();
  else if (kind == "host::print_f32") valid = args.size() == 1 && args[0].getType().isF32() && noResult();
  else if (kind == "gpu::upload" || kind == "gpu::download")
    valid = args.size() == 2 && span(args[0].getType(), true) && span(args[1].getType(), false) && noResult();
  else if (kind == "gpu::wait") valid = args.empty() && noResult();
  else if (kind == "gpu::launch")
    valid = args.size() >= 2 && args[0].getType().isIndex() && args[1].getType().isIndex() && getCalleeAttr() && noResult();
  if (!valid) return emitOpError("unsupported host intrinsic or invalid signature");
  return success();
}
LogicalResult HostIntrinsicOp::verifySymbolUses(SymbolTableCollection &tables) {
  if (failed(references(*this, tables))) return failure();
  if (getKind() == "gpu::launch") {
    auto kernel = dyn_cast_or_null<KernelOp>(resolve(*this, getCalleeAttr(), tables));
    if (!kernel || getInputs().drop_front(2).getTypes() != kernel.getFunctionType().getInputs())
      return emitOpError("launch arguments disagree with the kernel declaration");
  }
  return success();
}

LogicalResult TpuIntrinsicOp::verify() {
  if (!getKind().starts_with("tpu::"))
    return emitOpError("unsupported TPU intrinsic kind");
  return success();
}
LogicalResult TpuIntrinsicOp::verifySymbolUses(SymbolTableCollection &tables) {
  return references(*this, tables);
}

#define METREON_GROUP_VERIFY(NAME) \
  LogicalResult NAME::verify() { return declarationGroup(*this, getBody()); } \
  LogicalResult NAME::verifySymbolUses(SymbolTableCollection &tables) { \
    return references(*this, tables); \
  }
METREON_GROUP_VERIFY(ProtocolOp)
METREON_GROUP_VERIFY(PipelineOp)
METREON_GROUP_VERIFY(ProtocolStateOp)
#undef METREON_GROUP_VERIFY

#define METREON_COMPOSITION_VERIFY(NAME) \
  LogicalResult NAME::verify() { \
    for (auto value : getRecords()) { \
      auto record = dyn_cast<DictionaryAttr>(value); \
      if (!record || !record.getAs<StringAttr>("kind") || \
          !record.getAs<DictionaryAttr>("properties") || \
          !record.getAs<ArrayAttr>("references")) \
        return emitOpError("invalid composition record schema"); \
    } \
    return success(); \
  } \
  LogicalResult NAME::verifySymbolUses(SymbolTableCollection &tables) { \
    return references(*this, tables); \
  }
METREON_COMPOSITION_VERIFY(MessageDeclOp)
METREON_COMPOSITION_VERIFY(PipelineStateOp)
METREON_COMPOSITION_VERIFY(EdgeOp)
METREON_COMPOSITION_VERIFY(TopologyOp)
METREON_COMPOSITION_VERIFY(ScheduleOp)
#undef METREON_COMPOSITION_VERIFY

} // namespace metreon
