#include "ScalarLowering.h"
#include "CanonicalSyntax.h"
#include "metreon/GraphIR/Composition.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/GraphIR/ControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

using namespace mlir;
namespace metreon::detail {
namespace {
using Attributes = std::map<std::string, std::string>;
using Syntax = parser::CanonicalSyntax;
using Id = graphir::CallableValueId;
std::string required(const Attributes &attrs, const std::string &name) {
  auto value = attrs.find(name);
  if (value == attrs.end()) throw std::runtime_error("missing GraphIR attribute `" + name + "`");
  return value->second;
}
class ScalarCFGBuilder {
  const graphir::Module &source;
  ArrayRef<const graphir::CallableGraph *> graphs;
  MLIRContext &context;
  unsigned indexBits;
  bool deviceExecution;
  bool hostExecution;
  OpBuilder builder;
  OwningOpRef<ModuleOp> output;
  SourceLocation current;
  std::map<std::string, func::FuncOp> functions;
  [[noreturn]] void fail(const std::string &message) { throw std::runtime_error(message); }
  Location location(SourceLocation loc) {
    return FileLineColLoc::get(&context, source.sourceName(), loc.line, loc.column);
  }
  static bool isLifetimeBufferType(const ast::ValueType &type, bool hostExecution,
                                   bool deviceExecution) {
    const std::string name = type.reference.name.str();
    if (type.reference.arguments.size() != 1 ||
        type.reference.arguments[0].str() != "f32")
      return false;
    if (type.ownership == ast::OwnershipQualifier::Own) {
      return hostExecution && (name == "gpu::buffer" || name == "host::buffer");
    }
    if (type.ownership == ast::OwnershipQualifier::View ||
        type.ownership == ast::OwnershipQualifier::MutView) {
      if ((deviceExecution || hostExecution) && name == "gpu::span") return true;
      if (deviceExecution && name == "gpu::shared_span") return true;
      if (hostExecution && name == "host::span") return true;
    }
    return false;
  }

  static bool compatibleSourceTypes(const std::string &actualStr,
                                    const std::string &expectedStr) {
    if (actualStr == expectedStr) return true;
    const auto a = Syntax::valueType(actualStr);
    const auto e = Syntax::valueType(expectedStr);
    if (a.reference.str() != e.reference.str()) return false;
    if ((a.ownership == ast::OwnershipQualifier::View ||
         a.ownership == ast::OwnershipQualifier::MutView) &&
        a.ownership == e.ownership)
      return true;
    if (a.ownership == ast::OwnershipQualifier::Own &&
        e.ownership == ast::OwnershipQualifier::Own)
      return true;
    return false;
  }

  Type scalar(const std::string &text, bool allowVoid = false) {
    auto type = Syntax::valueType(text);
    auto name = type.reference.name.str();
    if (isLifetimeBufferType(type, hostExecution, deviceExecution)) {
      if (name == "gpu::buffer" || name == "gpu::span")
        return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(),
                               MemRefLayoutAttrInterface{},
                               builder.getI64IntegerAttr(1));
      if (name == "gpu::shared_span")
        return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(),
                               MemRefLayoutAttrInterface{},
                               builder.getI64IntegerAttr(3));
      if (name == "host::buffer" || name == "host::span")
        return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type());
    }
    if (type.ownership != ast::OwnershipQualifier::None)
      fail("scalar lowering does not erase ownership/resource obligations");
    if ((deviceExecution || hostExecution) && text == "gpu::span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(), MemRefLayoutAttrInterface{}, builder.getI64IntegerAttr(1));
    if (deviceExecution && text == "gpu::shared_span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(), MemRefLayoutAttrInterface{}, builder.getI64IntegerAttr(3));
    if (hostExecution && text == "host::span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type());
    if (name == "view" || name == "buffer")
      fail("scalar view/buffer lowering requires an explicit extent, layout and access contract");
    if (!type.reference.arguments.empty()) fail("scalar lowering requires a concrete scalar type");
    if (name == "void" && allowVoid) return builder.getNoneType();
    if (name == "bool") return builder.getI1Type();
    if (name == "index") return builder.getIndexType();
    if (name == "f16") return builder.getF16Type();
    if (name == "f32") return builder.getF32Type();
    if (name == "f64") return builder.getF64Type();
    if (name == "i8" || name == "u8") return builder.getIntegerType(8);
    if (name == "i16" || name == "u16") return builder.getIntegerType(16);
    if (name == "i32" || name == "u32") return builder.getIntegerType(32);
    if (name == "i64" || name == "u64") return builder.getIntegerType(64);
    fail("unsupported scalar type `" + text + "`");
  }
  bool unsignedType(const std::string &text) {
    return Syntax::valueType(text).reference.name.str().starts_with('u');
  }
  bool slot(const graphir::CallableOperation &op) const {
    const auto found = op.attributes.find("mutable_local");
    return op.kind == graphir::CallableOperationKind::Variable &&
        found != op.attributes.end() && found->second == "true";
  }
  Value constant(const std::string &sourceType, const std::string &kind,
                 const std::string &text, Location loc) {
    auto type = scalar(sourceType);
    if (type.isInteger(1)) {
      if (kind != "boolean" || (text != "true" && text != "false")) fail("invalid Boolean constant");
      return builder.create<arith::ConstantOp>(loc, type, builder.getBoolAttr(text == "true"));
    }
    if (isa<IntegerType, IndexType>(type)) {
      if (kind != "integer" || text.empty()) fail("invalid integer constant");
      const bool negative = text.front() == '-';
      auto magnitude = StringRef(text).drop_front(negative ? 1 : 0);
      llvm::APInt value;
      if (magnitude.empty() || magnitude.getAsInteger(10, value)) fail("invalid integer literal");
      const auto bits = isa<IndexType>(type) ? indexBits : cast<IntegerType>(type).getWidth();
      const bool isUnsigned = unsignedType(sourceType);
      if ((negative && isUnsigned) || value.getActiveBits() > bits) fail("integer literal is outside its source type range");
      auto extended = value.zextOrTrunc(bits + 1);
      auto boundary = llvm::APInt::getOneBitSet(bits + 1, bits - 1);
      if (!isUnsigned && (negative ? extended.ugt(boundary) : extended.uge(boundary)))
        fail("integer literal is outside its source type range");
      value = value.zextOrTrunc(bits);
      if (negative) value = -value;
      return builder.create<arith::ConstantOp>(loc, type, IntegerAttr::get(type, value));
    }
    auto floating = cast<FloatType>(type);
    llvm::APFloat value(floating.getFloatSemantics());
    if (kind == "infinity") {
      if (text != "infinity" && text != "-infinity") fail("invalid infinity literal");
      value = llvm::APFloat::getInf(floating.getFloatSemantics(), text.front() == '-');
    } else {
      if (kind != "floating") fail("invalid floating-point constant");
      auto status = value.convertFromString(text, llvm::APFloat::rmNearestTiesToEven);
      if (!status) { llvm::consumeError(status.takeError()); fail("invalid floating-point literal"); }
      if (*status & llvm::APFloat::opOverflow) fail("floating-point literal overflows its destination type");
    }
    return builder.create<arith::ConstantOp>(loc, type, FloatAttr::get(type, value));
  }

  Value binary(const graphir::CallableOperation &op, Value left, Value right,
               const std::string &sourceType, Location loc) {
    if (left.getType() != right.getType()) fail("GraphIR binary operand types disagree");
    const auto kind = required(op.attributes, "operator");
    const bool floating = isa<FloatType>(left.getType());
    const bool isUnsigned = unsignedType(sourceType);
    if (left.getType().isInteger(1) && kind != "==" && kind != "!=")
      fail("Boolean GraphIR values support equality comparisons only");
    if (floating) {
      if (kind == "+") return builder.create<arith::AddFOp>(loc, left, right);
      if (kind == "-") return builder.create<arith::SubFOp>(loc, left, right);
      if (kind == "*") return builder.create<arith::MulFOp>(loc, left, right);
      if (kind == "/") return builder.create<arith::DivFOp>(loc, left, right);
      arith::CmpFPredicate predicate;
      if (kind == "==") predicate = arith::CmpFPredicate::OEQ;
      else if (kind == "!=") predicate = arith::CmpFPredicate::UNE;
      else if (kind == "<") predicate = arith::CmpFPredicate::OLT;
      else if (kind == "<=") predicate = arith::CmpFPredicate::OLE;
      else if (kind == ">") predicate = arith::CmpFPredicate::OGT;
      else if (kind == ">=") predicate = arith::CmpFPredicate::OGE;
      else fail("unsupported floating-point GraphIR operator");
      return builder.create<arith::CmpFOp>(loc, predicate, left, right);
    }
    if (kind == "+") return builder.create<arith::AddIOp>(loc, left, right);
    if (kind == "-") return builder.create<arith::SubIOp>(loc, left, right);
    if (kind == "*") return builder.create<arith::MulIOp>(loc, left, right);
    if (kind == "/") {
      if (isUnsigned) return builder.create<arith::DivUIOp>(loc, left, right);
      return builder.create<arith::DivSIOp>(loc, left, right);
    }
    if (kind == "%") {
      if (isUnsigned) return builder.create<arith::RemUIOp>(loc, left, right);
      return builder.create<arith::RemSIOp>(loc, left, right);
    }
    arith::CmpIPredicate predicate;
    if (kind == "==") predicate = arith::CmpIPredicate::eq;
    else if (kind == "!=") predicate = arith::CmpIPredicate::ne;
    else if (kind == "<") predicate = isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt;
    else if (kind == "<=") predicate = isUnsigned ? arith::CmpIPredicate::ule : arith::CmpIPredicate::sle;
    else if (kind == ">") predicate = isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt;
    else if (kind == ">=") predicate = isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge;
    else fail("unsupported integer GraphIR operator");
    return builder.create<arith::CmpIOp>(loc, predicate, left, right);
  }

  void declareFunctions() {
    for (const auto *graphPointer : graphs) {
      const auto &graph = *graphPointer;
      current = graph.location();
      SmallVector<Type> parameters, results;
      for (const auto &param : graph.parameters())
        if (!param.context && !param.isLifetimeEvidence)
          parameters.push_back(scalar(param.type));
      auto result = scalar(required(graph.attributes(), "return_type"), true);
      if (!isa<NoneType>(result)) results.push_back(result);
      builder.setInsertionPointToEnd(output->getBody());
      auto function = builder.create<func::FuncOp>(location(current), graph.name(), builder.getFunctionType(parameters, results));
      if (deviceExecution || hostExecution) {
        if (hostExecution && graph.context())
          function->setAttr("metreon.context", FlatSymbolRefAttr::get(&context, graph.context()->identifier()));
        SmallVector<Attribute> loopContexts;
        graphir::walkCallableOperations(graph.body(), [&](const auto &op) {
          if (op.loopContext)
            loopContexts.push_back(FlatSymbolRefAttr::get(&context, op.loopContext->identifier()));
        });
        function->setAttr("metreon.loop_contexts", builder.getArrayAttr(loopContexts));
      }
      functions.emplace(graph.name(), function);
    }
  }

  DictionaryAttr sourceType(const ast::TypeReference &type) {
    SmallVector<Attribute> arguments;
    for (const auto &argument : type.arguments) arguments.push_back(sourceType(argument));
    return builder.getDictionaryAttr({builder.getNamedAttr("name", builder.getStringAttr(type.name.str())),
        builder.getNamedAttr("arguments", builder.getArrayAttr(arguments))});
  }
  void declareKernels() {
    for (const auto &graph : source.kernelGraphs()) {
      SmallVector<Type> types;
      SmallVector<Attribute> parameters;
      for (const auto &parameter : graph.parameters()) if (!parameter.context && !parameter.isLifetimeEvidence) {
        auto type = scalar(parameter.type);
        types.push_back(type);
        parameters.push_back(builder.getDictionaryAttr({
            builder.getNamedAttr("name", builder.getStringAttr(parameter.name)),
            builder.getNamedAttr("type", TypeAttr::get(type)),
            builder.getNamedAttr("ownership", builder.getStringAttr("none")),
            builder.getNamedAttr("source_type", sourceType(Syntax::valueType(parameter.type).reference))}));
      }
      OperationState state(location(graph.location()), KernelOp::getOperationName());
      state.addAttribute("sym_name", builder.getStringAttr(graph.name()));
      state.addAttribute("function_type", TypeAttr::get(builder.getFunctionType(types, {})));
      state.addAttribute("parameter_attrs", builder.getArrayAttr(parameters));
      for (const auto *key : {"result_attrs", "effects", "context_requirements", "deferred_body", "deferred_cfg"})
        state.addAttribute(key, builder.getArrayAttr({}));
      state.addAttribute("execution_domain", builder.getStringAttr("Gpu"));
      if (graph.context()) {
        source.requireContextUse(graph.context(), graphir::ContextUse::MetadataAttachment);
        state.addAttribute("context", FlatSymbolRefAttr::get(&context, graph.context()->identifier()));
      }
      builder.setInsertionPointToEnd(output->getBody());
      builder.create(state);
    }

    for (const auto &pipe : source.pipelineGraphs()) {
      SmallVector<const graphir::StageGraph *> pipeStages;
      SmallVector<const graphir::CompositionDefinition *> pipeEdges, pipeSchedules;
      for (const auto &member : pipe.members) {
        const auto target =
            source.resourceGraphs().at(member.graph).references().at(member.member).target;
        if (target.kind == graphir::DefinitionKind::Stage) {
          pipeStages.push_back(&source.stageGraphs().at(target.index));
        } else if (target.kind == graphir::DefinitionKind::PipelineEdge) {
          pipeEdges.push_back(&source.compositionDefinitions().at(target.index));
        } else if (target.kind == graphir::DefinitionKind::Schedule) {
          pipeSchedules.push_back(&source.compositionDefinitions().at(target.index));
        }
      }
      if (pipeStages.empty()) continue;

      graphir::ContextMetadataRef stageCtx = pipeStages.front()->context();
      bool launchable = static_cast<bool>(stageCtx) && stageCtx->hasIdentifier();
      if (launchable) {
        const auto ctxName = Syntax::type(stageCtx->name()).name.str();
        launchable = ctxName.starts_with("Gpu::") && ctxName != "Gpu::Loop";
      }
      for (const auto *st : pipeStages) {
        if (!launchable || !st->context() || !stageCtx->hasSameIdentity(*st->context())) {
          launchable = false;
          break;
        }
      }
      for (const auto *edgeDef : pipeEdges) {
        if (const auto stIt = edgeDef->attributes.find("storage");
            stIt != edgeDef->attributes.end() && stIt->second != "gpu::shared") {
          launchable = false;
          break;
        }
      }
      std::size_t fusedWorkers = 0;
      std::uint64_t maxWarp = 0;
      for (const auto *schedDef : pipeSchedules) {
        for (const auto &rec : schedDef->records) {
          if (rec.kind == "fused_kernel") {
            ++fusedWorkers;
          } else if (rec.kind == "placement") {
            if (const auto uIt = rec.attributes.find("unit");
                uIt != rec.attributes.end() && uIt->second == "warp") {
              std::uint64_t wFirst = 0, wLast = 0;
              if (const auto iIt = rec.attributes.find("index");
                  iIt != rec.attributes.end()) {
                (void)std::from_chars(iIt->second.data(),
                                      iIt->second.data() + iIt->second.size(),
                                      wFirst);
              }
              wLast = wFirst;
              if (const auto eIt = rec.attributes.find("end");
                  eIt != rec.attributes.end()) {
                (void)std::from_chars(eIt->second.data(),
                                      eIt->second.data() + eIt->second.size(),
                                      wLast);
              }
              maxWarp = std::max(maxWarp, std::max(wFirst, wLast));
            }
          }
        }
      }
      if (!launchable || fusedWorkers != 1) continue;

      SmallVector<Type> types;
      SmallVector<Attribute> parameters;
      bool validParams = true;
      for (const auto &pRec : pipe.parameters) {
        const std::string rawType = pRec.attributes.at("type");
        const bool isOut = pRec.attributes.at("direction") == "output";
        const std::string effType =
            (isOut && rawType == "f32") ? std::string("gpu::span<f32>") : rawType;
        if (effType != "gpu::span<f32>" && effType != "index" &&
            effType != "i32" && effType != "i64" && effType != "u64" &&
            effType != "f32") {
          validParams = false;
          break;
        }
        Type mTy = scalar(effType);
        types.push_back(mTy);
        parameters.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("name", builder.getStringAttr(pRec.name)),
             builder.getNamedAttr("type", TypeAttr::get(mTy)),
             builder.getNamedAttr("ownership", builder.getStringAttr("none")),
             builder.getNamedAttr(
                 "source_type",
                 sourceType(Syntax::valueType(effType).reference))}));
      }
      if (!validParams) continue;

      source.requireContextUse(stageCtx, graphir::ContextUse::MetadataAttachment);
      OperationState state(location(pipe.location), KernelOp::getOperationName());
      state.addAttribute("sym_name", builder.getStringAttr(pipe.name));
      state.addAttribute("function_type",
                         TypeAttr::get(builder.getFunctionType(types, {})));
      state.addAttribute("parameter_attrs", builder.getArrayAttr(parameters));
      for (const auto *key :
           {"result_attrs", "effects", "context_requirements", "deferred_body",
            "deferred_cfg"})
        state.addAttribute(key, builder.getArrayAttr({}));
      state.addAttribute("execution_domain", builder.getStringAttr("Gpu"));
      state.addAttribute(
          "context", FlatSymbolRefAttr::get(&context, stageCtx->identifier()));
      state.addAttribute(
          "metreon.min_threads_per_block",
          builder.getI64IntegerAttr(static_cast<int64_t>((maxWarp + 1) * 32)));
      state.addAttribute("metreon.max_threads_per_block",
                         builder.getI64IntegerAttr(1024));
      builder.setInsertionPointToEnd(output->getBody());
      builder.create(state);
    }
  }

  void lowerFunction(const graphir::CallableGraph &graph) {
    const auto cfg = graphir::buildControlFlow(graph);
    auto function = functions.at(graph.name());
    auto *entry = function.addEntryBlock();
    std::map<graphir::ControlFlowBlockId, Block *> blocks{{cfg.entry, entry}};
    std::map<graphir::ControlFlowBlockId, const graphir::ControlFlowBlock *> sourceBlocks;
    std::map<Id, const graphir::CallableOperation *> operations;
    std::map<Id, graphir::ContextMetadataRef> inheritedContexts;
    std::map<Id, Value> values, locals;
    std::map<Id, std::string> types;
    std::map<Id, int64_t> valueAllocId;
    std::map<Id, int64_t> valueRingPoolMemberId;
    int64_t nextAllocId = 1;
    SmallVector<Attribute> ownedParamAllocs;
    unsigned parameterIndex = 0;
    for (const auto &param : graph.parameters()) if (param.id) {
      Value argVal = entry->getArgument(parameterIndex);
      values.emplace(*param.id, argVal);
      types.emplace(*param.id, param.type);
      if (hostExecution) {
        auto parsedTy = Syntax::valueType(param.type);
        if (parsedTy.ownership == ast::OwnershipQualifier::Own &&
            (parsedTy.reference.name.str() == "gpu::buffer" ||
             parsedTy.reference.name.str() == "host::buffer")) {
          const int64_t aid = nextAllocId++;
          valueAllocId.emplace(*param.id, aid);
          SmallVector<NamedAttribute> d{
              builder.getNamedAttr("alloc_id", builder.getI64IntegerAttr(aid)),
              builder.getNamedAttr("arg_index", builder.getI64IntegerAttr(parameterIndex)),
              builder.getNamedAttr("space", builder.getStringAttr(
                  parsedTy.reference.name.str() == "gpu::buffer" ? "gpu" : "host"))};
          if (parsedTy.lifetime)
            d.push_back(builder.getNamedAttr("lifetime", builder.getStringAttr(*parsedTy.lifetime)));
          ownedParamAllocs.push_back(builder.getDictionaryAttr(d));
        }
      }
      ++parameterIndex;
    }
    if (!ownedParamAllocs.empty()) {
      function->setAttr("metreon.owned_param_allocs",
                        builder.getArrayAttr(ownedParamAllocs));
    }
    SmallVector<Attribute> autoAwaitScopes;
    graphir::walkCallableOperationsWithContext(
        graph.body(), {},
        [&](const auto &op, const auto &effective) {
          operations.emplace(op.id, &op);
          inheritedContexts.emplace(op.id, effective);
          if (auto type = op.attributes.find("type"); type != op.attributes.end())
            types.emplace(op.id, type->second);
          if (hostExecution && op.kind == graphir::CallableOperationKind::LifetimeScope) {
            auto aa = op.attributes.find("auto_await");
            if (aa != op.attributes.end() && aa->second == "true") {
              auto ctxRef = op.context ? op.context : (effective ? effective : graph.context());
              if (!ctxRef || !ctxRef->hasIdentifier())
                fail("structured gpu::scope has no nominal host context");
              auto lifeIt = op.attributes.find("lifetime");
              const std::string life = lifeIt != op.attributes.end() ? lifeIt->second : op.name;
              autoAwaitScopes.push_back(builder.getDictionaryAttr({
                  builder.getNamedAttr("scope_id", builder.getI64IntegerAttr(static_cast<int64_t>(op.id))),
                  builder.getNamedAttr("lifetime", builder.getStringAttr(life)),
                  builder.getNamedAttr("context", FlatSymbolRefAttr::get(&context, ctxRef->identifier()))}));
            }
          }
        });
    if (!autoAwaitScopes.empty()) {
      function->setAttr("metreon.auto_await_scopes", builder.getArrayAttr(autoAwaitScopes));
    }
    for (const auto &block : cfg.blocks) {
      sourceBlocks.emplace(block.id, &block);
      if (block.id != cfg.entry) {
        auto *target = new Block;
        function.getBody().push_back(target);
        blocks.emplace(block.id, target);
      }
    }
    builder.setInsertionPointToStart(entry);
    // Scalar slot allocation is hoisted once per invocation, while each source
    // declaration's initialization remains at its original CFG execution point.
    // Unrefined source buffers/views are never converted to these rank-0 slots.
    for (const auto &block : cfg.blocks)
      for (auto id : block.operations) {
        const auto &op = *operations.at(id);
        if (slot(op)) {
          auto alloca = builder.create<memref::AllocaOp>(
              location(op.location), MemRefType::get({}, scalar(types.at(id))));
          if (op.name == "$range_index")
            alloca->setAttr("metreon.synthetic_iv", builder.getUnitAttr());
          locals.emplace(id, alloca);
        }
      }

    std::set<graphir::ControlFlowBlockId> visited;
    std::vector<graphir::ControlFlowBlockId> order;
    std::function<void(graphir::ControlFlowBlockId)> visit = [&](auto id) {
      if (!visited.insert(id).second) return;
      const auto &term = sourceBlocks.at(id)->terminator;
      if (term.successor) visit(*term.successor);
      if (term.falseSuccessor) visit(*term.falseSuccessor);
      order.push_back(id);
    };
    visit(cfg.entry);
    std::reverse(order.begin(), order.end());
    for (auto blockId : order) {
      const auto &block = *sourceBlocks.at(blockId);
      builder.setInsertionPointToEnd(blocks.at(blockId));
      for (auto id : block.operations) {
        const auto &op = *operations.at(id);
        current = op.location;
        auto loc = location(current);
        auto operand = [&](std::size_t index) {
          if (index >= op.operands.size()) fail("missing GraphIR operand");
          auto found = values.find(op.operands[index]);
          if (found == values.end()) fail("GraphIR operand has no dominating scalar value");
          return found->second;
        };
        Value result;
        switch (op.kind) {
        case graphir::CallableOperationKind::Literal:
          result = constant(types.at(id), required(op.attributes, "kind"), required(op.attributes, "value"), loc);
          break;
        case graphir::CallableOperationKind::Variable: {
          Value initial;
          if (!op.operands.empty()) initial = operand(0);
          else if (required(op.attributes, "initialized") == "true")
            initial = constant(types.at(id), required(op.attributes, "initializer.kind"), required(op.attributes, "initializer.value"), loc);
          if (initial && !op.operands.empty() && !compatibleSourceTypes(types.at(op.operands[0]), types.at(id)))
            fail("GraphIR local initializer source types disagree");
          if (slot(op)) {
            if (initial) builder.create<memref::StoreOp>(loc, initial, locals.at(id), ValueRange{});
          } else {
            result = initial;
            if (!op.operands.empty()) {
              if (auto aIt = valueAllocId.find(op.operands[0]); aIt != valueAllocId.end())
                valueAllocId[id] = aIt->second;
              if (auto rIt = valueRingPoolMemberId.find(op.operands[0]);
                  rIt != valueRingPoolMemberId.end())
                valueRingPoolMemberId[id] = rIt->second;
            }
          }
          break;
        }
        case graphir::CallableOperationKind::Load:
          if (op.operands.size() != 1 || !locals.contains(op.operands[0])) fail("invalid GraphIR local read");
          if (types.at(id) != types.at(op.operands[0])) fail("GraphIR local read source types disagree");
          result = builder.create<memref::LoadOp>(loc, locals.at(op.operands[0]), ValueRange{});
          break;
        case graphir::CallableOperationKind::Assign:
          if (op.operands.size() != 2 || !locals.contains(op.operands[0])) fail("invalid GraphIR local write");
          if (types.at(op.operands[0]) != types.at(op.operands[1])) fail("GraphIR assignment source types disagree");
          builder.create<memref::StoreOp>(loc, operand(1), locals.at(op.operands[0]), ValueRange{});
          break;
        case graphir::CallableOperationKind::Binary:
          if (op.operands.size() != 2) fail("binary GraphIR operation requires two operands");
          if (types.at(op.operands[0]) != types.at(op.operands[1])) fail("GraphIR binary source types disagree");
          {
            const auto kind = required(op.attributes, "operator");
            const bool comparison = kind == "==" || kind == "!=" || kind == "<" || kind == "<=" || kind == ">" || kind == ">=";
            if (types.at(id) != (comparison ? "bool" : types.at(op.operands[0])))
              fail("GraphIR binary result source type disagrees");
          }
          result = binary(op, operand(0), operand(1), types.at(op.operands[0]), loc);
          break;
        case graphir::CallableOperationKind::Unary: {
          if (op.operands.size() != 1) fail("unary GraphIR operation requires one operand");
          auto value = operand(0);
          const auto kind = required(op.attributes, "operator");
          if (types.at(id) != types.at(op.operands[0])) fail("GraphIR unary source types disagree");
          if (kind != "!" && (value.getType().isInteger(1) || (kind == "-" && unsignedType(types.at(id)))))
            fail("invalid GraphIR unary operand type");
          if (kind == "+") result = value;
          else if (kind == "!" && value.getType().isInteger(1))
            result = builder.create<arith::XOrIOp>(loc, value, constant("bool", "boolean", "true", loc));
          else if (kind == "-" && isa<FloatType>(value.getType())) result = builder.create<arith::NegFOp>(loc, value);
          else if (kind == "-") result = builder.create<arith::SubIOp>(loc,
              constant(types.at(id), "integer", "0", loc), value);
          else fail("unsupported GraphIR unary operator");
          break;
        }
        case graphir::CallableOperationKind::Call: {
          const auto inherited = inheritedContexts.at(id);
          if (hostExecution && required(op.attributes, "callee_kind") == "host_builtin") {
            OperationState state(loc, HostIntrinsicOp::getOperationName());
            const StringRef prefix = "gpu::launch::";
            const bool launch = StringRef(op.name).starts_with(prefix);
            state.addAttribute("kind", builder.getStringAttr(launch ? "gpu::launch" : op.name));
            if (launch) state.addAttribute("callee", FlatSymbolRefAttr::get(&context, StringRef(op.name).drop_front(prefix.size())));
            if (!inherited || !inherited->hasIdentifier()) fail("host intrinsic has no nominal context");
            state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
            for (size_t index = 0; index < op.operands.size(); ++index) state.addOperands(operand(index));
            auto type = scalar(types.at(id), true);
            if (!isa<NoneType>(type)) state.addTypes(type);
            auto *intrinsic = builder.create(state);
            if (intrinsic->getNumResults()) result = intrinsic->getResult(0);
            break;
          }
          if (deviceExecution && required(op.attributes, "callee_kind") == "gpu_builtin") {
            if (!inherited || !inherited->hasIdentifier()) fail("device intrinsic has no declared nominal context");
            OperationState state(loc, DeviceIntrinsicOp::getOperationName());
            state.addAttribute("kind", builder.getStringAttr(StringRef(op.name).drop_front(5)));
            state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
            for (std::size_t index = 0; index < op.operands.size(); ++index) state.addOperands(operand(index));
            auto type = scalar(types.at(id), true);
            if (!isa<NoneType>(type)) state.addTypes(type);
            auto *intrinsic = builder.create(state);
            if (intrinsic->getNumResults()) result = intrinsic->getResult(0);
            break;
          }
          auto found = functions.find(op.name);
          if (found == functions.end()) fail("scalar call has no declared procedure");
          SmallVector<Value> arguments;
          for (std::size_t arg = 0; arg < op.operands.size(); ++arg) arguments.push_back(operand(arg));
          const auto declaration = std::find_if(graphs.begin(), graphs.end(),
              [&](const auto *item) { return item->name() == op.name; });
          std::size_t runtimeIndex = 0;
          SmallVector<Attribute> movedAllocIds;
          for (const auto &param : (*declaration)->parameters()) if (!param.context && !param.isLifetimeEvidence) {
            if (runtimeIndex >= op.operands.size() || !compatibleSourceTypes(types.at(op.operands[runtimeIndex]), param.type))
              fail("GraphIR call argument source types disagree");
            if (hostExecution && Syntax::valueType(param.type).ownership == ast::OwnershipQualifier::Own) {
              if (auto aIt = valueAllocId.find(op.operands[runtimeIndex]); aIt != valueAllocId.end())
                movedAllocIds.push_back(builder.getI64IntegerAttr(aIt->second));
            }
            ++runtimeIndex;
          }
          if (runtimeIndex != arguments.size() || !compatibleSourceTypes(types.at(id), required((*declaration)->attributes(), "return_type")))
            fail("GraphIR call source signature mismatch");
          auto call = builder.create<func::CallOp>(loc, op.name, found->second.getResultTypes(), arguments);
          const auto callContext = op.context ? op.context : ((*declaration)->context() ? inherited : graphir::ContextMetadataRef{});
          if ((deviceExecution || hostExecution) && callContext)
            call->setAttr("metreon.context", FlatSymbolRefAttr::get(&context, callContext->identifier()));
          if (!movedAllocIds.empty())
            call->setAttr("metreon.moved_alloc_ids", builder.getArrayAttr(movedAllocIds));
          if (call.getNumResults()) {
            result = call.getResult(0);
            if (hostExecution) {
              auto resTy = Syntax::valueType(types.at(id));
              if (resTy.ownership == ast::OwnershipQualifier::Own &&
                  (resTy.reference.name.str() == "gpu::buffer" ||
                   resTy.reference.name.str() == "host::buffer")) {
                const int64_t aid = nextAllocId++;
                valueAllocId[id] = aid;
                call->setAttr("metreon.alloc_id", builder.getI64IntegerAttr(aid));
                call->setAttr("metreon.alloc_space", builder.getStringAttr(
                    resTy.reference.name.str() == "gpu::buffer" ? "gpu" : "host"));
                if (resTy.lifetime)
                  call->setAttr("metreon.lifetime", builder.getStringAttr(*resTy.lifetime));
                const int64_t scopeId = block.scopes.empty() ? 0 : static_cast<int64_t>(block.scopes.back());
                call->setAttr("metreon.scope_id", builder.getI64IntegerAttr(scopeId));
              }
            }
          }
          break;
        }
        case graphir::CallableOperationKind::Alloc: {
          if (!hostExecution) fail("buffer alloc lowering requires host execution profile");
          const auto inherited = inheritedContexts.at(id);
          if (!inherited || !inherited->hasIdentifier()) fail("alloc has no nominal host context");
          const std::string policy =
              op.attributes.contains("alloc_policy") ? op.attributes.at("alloc_policy") : "";
          const std::string space = op.name == "gpu::alloc" ? "gpu" : "host";
          const int64_t scopeId = block.scopes.empty() ? 0 : static_cast<int64_t>(block.scopes.back());

          if (policy == "ring_pool" && op.operands.size() == 2) {
            // PreallocatedRingPool: emit zero-alloc `slab_slice(backing, 0, count)`
            // whose offset is assigned by `StaticArenaPlanner` via interval coloring.
            Value countVal = operand(0);
            Value backingVal = operand(1);
            Value cZero = builder.create<arith::ConstantOp>(
                loc, builder.getIndexType(), builder.getIndexAttr(0));
            OperationState state(loc, HostIntrinsicOp::getOperationName());
            state.addAttribute("kind", builder.getStringAttr(
                space == "gpu" ? "gpu::slab_slice" : "host::slab_slice"));
            state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
            state.addOperands(ValueRange{backingVal, cZero, countVal});
            state.addTypes(scalar(types.at(id)));
            auto *sliceOp = builder.create(state);
            const int64_t memberId = nextAllocId++;
            sliceOp->setAttr("metreon.ring_pool_scope_id", builder.getI64IntegerAttr(scopeId));
            sliceOp->setAttr("metreon.ring_pool_member_id", builder.getI64IntegerAttr(memberId));
            sliceOp->setAttr("metreon.alloc_space", builder.getStringAttr(space));
            if (auto lIt = op.attributes.find("lifetime"); lIt != op.attributes.end())
              sliceOp->setAttr("metreon.lifetime", builder.getStringAttr(lIt->second));
            valueRingPoolMemberId[id] = memberId;
            // Inherit backing buffer's alloc_id so async launches on this slice
            // keep the outer backing buffer safely loaned!
            if (auto aIt = valueAllocId.find(op.operands[1]); aIt != valueAllocId.end())
              valueAllocId[id] = aIt->second;
            result = sliceOp->getResult(0);
            break;
          }

          OperationState state(loc, HostIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr(op.name));
          state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
          for (std::size_t index = 0; index < op.operands.size(); ++index) state.addOperands(operand(index));
          auto type = scalar(types.at(id));
          state.addTypes(type);
          auto *intrinsic = builder.create(state);
          const int64_t aid = nextAllocId++;
          valueAllocId[id] = aid;
          intrinsic->setAttr("metreon.alloc_id", builder.getI64IntegerAttr(aid));
          intrinsic->setAttr("metreon.alloc_space", builder.getStringAttr(space));
          if (!policy.empty())
            intrinsic->setAttr("metreon.alloc_policy", builder.getStringAttr(policy));
          if (auto lIt = op.attributes.find("lifetime"); lIt != op.attributes.end())
            intrinsic->setAttr("metreon.lifetime", builder.getStringAttr(lIt->second));
          intrinsic->setAttr("metreon.scope_id", builder.getI64IntegerAttr(scopeId));
          result = intrinsic->getResult(0);
          break;
        }
        case graphir::CallableOperationKind::BorrowView: {
          if (op.operands.size() != 1) fail("borrow_view requires one buffer operand");
          result = operand(0);
          if (auto aIt = valueAllocId.find(op.operands[0]); aIt != valueAllocId.end())
            valueAllocId[id] = aIt->second;
          if (auto rIt = valueRingPoolMemberId.find(op.operands[0]);
              rIt != valueRingPoolMemberId.end())
            valueRingPoolMemberId[id] = rIt->second;
          break;
        }
        case graphir::CallableOperationKind::LoanAcquire: {
          if (!hostExecution) fail("loan_acquire lowering requires host execution profile");
          const auto inherited = inheritedContexts.at(id);
          if (!inherited || !inherited->hasIdentifier()) fail("loan_acquire has no nominal host context");
          OperationState state(loc, HostIntrinsicOp::getOperationName());
          const StringRef launchPrefix = "gpu::launch::";
          const bool isLaunch = StringRef(op.name).starts_with(launchPrefix);
          StringRef intrinsicKind = op.name;
          if (isLaunch) {
            intrinsicKind = "gpu::launch";
            state.addAttribute("callee", FlatSymbolRefAttr::get(&context, StringRef(op.name).drop_front(launchPrefix.size())));
          } else if (op.name == "gpu::upload_async") {
            intrinsicKind = "gpu::upload";
          } else if (op.name == "gpu::download_async") {
            intrinsicKind = "gpu::download";
          }
          state.addAttribute("kind", builder.getStringAttr(intrinsicKind));
          state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
          SmallVector<Attribute> loanedIds;
          SmallVector<Attribute> loanedRingIds;
          for (std::size_t index = 0; index < op.operands.size(); ++index) {
            state.addOperands(operand(index));
            if (auto aIt = valueAllocId.find(op.operands[index]); aIt != valueAllocId.end())
              loanedIds.push_back(builder.getI64IntegerAttr(aIt->second));
            if (auto rIt = valueRingPoolMemberId.find(op.operands[index]);
                rIt != valueRingPoolMemberId.end())
              loanedRingIds.push_back(builder.getI64IntegerAttr(rIt->second));
          }
          auto *intrinsic = builder.create(state);
          if (auto lIt = op.attributes.find("loan_lifetime"); lIt != op.attributes.end())
            intrinsic->setAttr("metreon.loan_acquire_lifetime", builder.getStringAttr(lIt->second));
          if (!loanedIds.empty())
            intrinsic->setAttr("metreon.loan_alloc_ids", builder.getArrayAttr(loanedIds));
          if (!loanedRingIds.empty())
            intrinsic->setAttr("metreon.ring_pool_loan_member_ids", builder.getArrayAttr(loanedRingIds));
          break;
        }
        case graphir::CallableOperationKind::LoanRelease: {
          if (!hostExecution) fail("loan_release lowering requires host execution profile");
          const auto inherited = inheritedContexts.at(id);
          if (!inherited || !inherited->hasIdentifier()) fail("loan_release has no nominal host context");
          OperationState state(loc, HostIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr("gpu::wait"));
          state.addAttribute("context", FlatSymbolRefAttr::get(&context, inherited->identifier()));
          auto *intrinsic = builder.create(state);
          if (auto lIt = op.attributes.find("loan_lifetime"); lIt != op.attributes.end())
            intrinsic->setAttr("metreon.loan_release_lifetime", builder.getStringAttr(lIt->second));
          break;
        }
        case graphir::CallableOperationKind::AsyncIssue: {
          if (!deviceExecution) fail("scalar CFG async_issue requires device execution lowering");
          const auto inherited = inheritedContexts.at(id);
          if (!inherited || !inherited->hasIdentifier()) fail("device async_issue has no declared nominal context");
          if (op.operands.size() != 2) fail("device async_issue requires source and destination buffer operands");
          builder.create<AsyncCopyOp>(
              loc, builder.getStringAttr(required(op.attributes, "slot")),
              builder.getStringAttr(required(op.attributes, "generation")),
              FlatSymbolRefAttr::get(&context, inherited->identifier()),
              operand(0), operand(1));
          break;
        }
        case graphir::CallableOperationKind::AsyncWait: {
          if (!deviceExecution) fail("scalar CFG async_wait requires device execution lowering");
          const auto inherited = inheritedContexts.at(id);
          if (!inherited || !inherited->hasIdentifier()) fail("device async_wait has no declared nominal context");
          if (!op.operands.empty()) fail("device async_wait takes no runtime buffer operands");
          builder.create<AsyncWaitOp>(
              loc, builder.getStringAttr(required(op.attributes, "slot")),
              builder.getStringAttr(required(op.attributes, "generation")),
              FlatSymbolRefAttr::get(&context, inherited->identifier()));
          break;
        }
        default: fail("unsupported executable GraphIR operation in scalar CFG");
        }
        if (result) {
          if (result.getType() != scalar(types.at(id))) fail("scalar operation result disagrees with its GraphIR type");
          values.emplace(id, result);
        }
      }
      const auto &term = block.terminator;
      current = term.location;
      auto loc = location(current);
      Operation *termOp = nullptr;
      if (term.kind == graphir::ControlFlowTerminatorKind::Branch) {
        termOp = builder.create<cf::BranchOp>(loc, blocks.at(term.successor.value()));
      } else if (term.kind == graphir::ControlFlowTerminatorKind::ConditionalBranch) {
        termOp = builder.create<cf::CondBranchOp>(loc, values.at(term.operands.at(0)),
            blocks.at(term.successor.value()), ValueRange{}, blocks.at(term.falseSuccessor.value()), ValueRange{});
      } else {
        SmallVector<Value> results;
        SmallVector<Attribute> movedOnReturn;
        const auto retTypeStr = required(graph.attributes(), "return_type");
        const bool retIsOwned =
            Syntax::valueType(retTypeStr).ownership == ast::OwnershipQualifier::Own;
        for (auto id : term.operands) {
          if (!compatibleSourceTypes(types.at(id), retTypeStr))
            fail("GraphIR return source types disagree");
          if (hostExecution && retIsOwned) {
            if (auto aIt = valueAllocId.find(id); aIt != valueAllocId.end())
              movedOnReturn.push_back(builder.getI64IntegerAttr(aIt->second));
          }
          results.push_back(values.at(id));
        }
        termOp = builder.create<func::ReturnOp>(loc, results);
        if (!movedOnReturn.empty())
          termOp->setAttr("metreon.moved_alloc_ids", builder.getArrayAttr(movedOnReturn));
      }
      if (hostExecution && termOp) {
        SmallVector<Attribute> scopeAttrs;
        for (auto sc : block.scopes)
          scopeAttrs.push_back(builder.getI64IntegerAttr(static_cast<int64_t>(sc)));
        termOp->setAttr("metreon.block_scopes", builder.getArrayAttr(scopeAttrs));
      }
    }
  }

public:
  ScalarCFGBuilder(const graphir::Module &source, ArrayRef<const graphir::CallableGraph *> graphs,
                   MLIRContext &context, unsigned indexBits, bool deviceExecution, bool hostExecution)
      : source(source), graphs(graphs), context(context), indexBits(indexBits), deviceExecution(deviceExecution), hostExecution(hostExecution), builder(&context) {
    if (deviceExecution || hostExecution) context.getOrLoadDialect<MetreonDialect>();
    context.getOrLoadDialect<arith::ArithDialect>();
    context.getOrLoadDialect<cf::ControlFlowDialect>();
    context.getOrLoadDialect<func::FuncDialect>();
    context.getOrLoadDialect<memref::MemRefDialect>();
    if (deviceExecution || hostExecution) {
      auto declarations = importGraphIRContexts(source, context);
      if (succeeded(declarations)) output = std::move(*declarations);
    } else output = ModuleOp::create(location({}));
  }
  FailureOr<OwningOpRef<ModuleOp>> run() {
    try {
      if (!output) return failure();
      if (hostExecution) declareKernels();
      declareFunctions();
      for (const auto *graph : graphs) {
        graphir::walkCallableOperations(graph->body(), [&](const auto &op) {
          current = op.location;
          if (auto type = op.attributes.find("type"); type != op.attributes.end())
            (void)scalar(type->second, true);
        });
        lowerFunction(*graph);
      }
      if (failed(verify(*output))) return failure();
      return std::move(output);
    } catch (const std::exception &error) {
      emitError(location(current)) << "GraphIR scalar CFG lowering: " << error.what();
      return failure();
    }
  }
};
} // namespace
FailureOr<OwningOpRef<ModuleOp>> lowerScalarCFG(const graphir::Module &source,
    ArrayRef<const graphir::CallableGraph *> graphs, MLIRContext &context, unsigned indexBits, bool deviceExecution, bool hostExecution) {
  return ScalarCFGBuilder(source, graphs, context, indexBits, deviceExecution, hostExecution).run();
}
} // namespace metreon::detail
