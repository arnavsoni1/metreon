#include "metreon/MLIR/ResourceDialectLowering.h"

#include "CanonicalSyntax.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/Import.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

using Syntax = parser::CanonicalSyntax;
using Attributes = std::map<std::string, std::string>;

std::string requiredAttr(const Attributes &attrs, const std::string &key) {
  auto it = attrs.find(key);
  if (it == attrs.end())
    throw std::runtime_error("missing GraphIR attribute `" + key + "`");
  return it->second;
}

bool isResourceOrAccumulatorOp(graphir::CallableOperationKind kind,
                               const Attributes &attrs) {
  switch (kind) {
  case graphir::CallableOperationKind::ResourceConstruct:
  case graphir::CallableOperationKind::ResourceFieldRead:
  case graphir::CallableOperationKind::ResourceFieldWrite:
  case graphir::CallableOperationKind::ResourceDrop:
  case graphir::CallableOperationKind::AccumulatorInit:
  case graphir::CallableOperationKind::AccumulatorUpdate:
  case graphir::CallableOperationKind::AccumulatorFinalize:
  case graphir::CallableOperationKind::AsyncIssue:
  case graphir::CallableOperationKind::AsyncWait:
    return true;
  case graphir::CallableOperationKind::Call: {
    auto it = attrs.find("callee_kind");
    return it != attrs.end() && it->second == "transition";
  }
  default:
    return false;
  }
}

bool bodyUsesResourceDialectOps(
    const std::vector<graphir::CallableOperation> &body) {
  bool found = false;
  graphir::walkCallableOperations(body, [&](const auto &op) {
    if (isResourceOrAccumulatorOp(op.kind, op.attributes)) found = true;
  });
  return found;
}

class ResourceDialectLowerer {
  const graphir::Module &source;
  ModuleOp module;
  MLIRContext *context;
  OpBuilder builder;
  SourceLocation current{};

  std::map<std::string, ResourceOp> resourceOps;
  std::map<std::string, StateOp> stateOps;
  std::map<std::string, std::string> stateOwners;
  std::map<std::string, TransitionDeclOp> transitionDecls;
  std::map<std::string, SymbolRefAttr> poolRefs;
  std::vector<SymbolRefAttr> contextRefs;

  [[noreturn]] void fail(const std::string &msg) const {
    throw std::runtime_error(msg);
  }

  Location loc(SourceLocation sl) const {
    return FileLineColLoc::get(context, source.sourceName(), sl.line,
                               sl.column);
  }

  DictionaryAttr application(const ast::TypeReference &type) {
    SmallVector<Attribute> args;
    for (const auto &arg : type.arguments) args.push_back(application(arg));
    return builder.getDictionaryAttr(
        {builder.getNamedAttr("name", builder.getStringAttr(type.name.str())),
         builder.getNamedAttr("arguments", builder.getArrayAttr(args))});
  }

  SymbolRefAttr contextRef(const graphir::ContextMetadataRef &ctx) {
    if (!ctx) return {};
    source.requireContextUse(ctx, graphir::ContextUse::MetadataAttachment);
    return contextRefs.at(source.contextOrdinal(ctx));
  }

  SymbolRefAttr stateSymbolRef(const std::string &fullStateName) {
    auto it = stateOwners.find(fullStateName);
    if (it == stateOwners.end())
      fail("unknown resource state `" + fullStateName + "`");
    const std::string &owner = it->second;
    const std::string leaf = fullStateName.substr(owner.size() + 2);
    return SymbolRefAttr::get(
        context, owner, {FlatSymbolRefAttr::get(context, leaf)});
  }

  SymbolRefAttr transitionSymbolRef(const std::string &fullName) {
    auto sep = fullName.rfind("::");
    if (sep == std::string::npos)
      fail("transition callee must be qualified as Resource::transition: `" +
           fullName + "`");
    const std::string owner = fullName.substr(0, sep);
    const std::string leaf = fullName.substr(sep + 2);
    if (!transitionDecls.contains(fullName))
      fail("unknown transition declaration `" + fullName + "`");
    return SymbolRefAttr::get(
        context, owner, {FlatSymbolRefAttr::get(context, leaf)});
  }

  Type resolveType(const std::string &typeText,
                   const std::string &ownerResource = {}) {
    auto value = Syntax::valueType(typeText);
    const std::string name = value.reference.name.str();
    std::string stateName = name;
    if (!ownerResource.empty() &&
        stateOps.contains(ownerResource + "::" + name)) {
      stateName = ownerResource + "::" + name;
    }
    if (stateOps.contains(stateName)) {
      SmallVector<Attribute> args;
      for (const auto &arg : value.reference.arguments)
        args.push_back(application(arg));
      if (args.empty() && !ownerResource.empty()) {
        auto rOp = resourceOps.at(ownerResource);
        for (Attribute pAttr : rOp.getGenericParameters()) {
          auto pDict = cast<DictionaryAttr>(pAttr);
          args.push_back(builder.getDictionaryAttr(
              {builder.getNamedAttr("name", pDict.getAs<StringAttr>("name")),
               builder.getNamedAttr("arguments", builder.getArrayAttr({}))}));
        }
      }
      return ResourceType::get(context, stateSymbolRef(stateName),
                               builder.getArrayAttr(args));
    }
    if (typeText == "gpu::span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(),
                             MemRefLayoutAttrInterface{},
                             builder.getI64IntegerAttr(1));
    if (typeText == "gpu::shared_span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type(),
                             MemRefLayoutAttrInterface{},
                             builder.getI64IntegerAttr(3));
    if (typeText == "host::span<f32>")
      return MemRefType::get({ShapedType::kDynamic}, builder.getF32Type());

    Type base;
    if (name == "void")
      base = builder.getNoneType();
    else if (name == "bool")
      base = builder.getI1Type();
    else if (name == "index")
      base = builder.getIndexType();
    else if (name == "f16")
      base = builder.getF16Type();
    else if (name == "bf16")
      base = builder.getBF16Type();
    else if (name == "f32")
      base = builder.getF32Type();
    else if (name == "f64")
      base = builder.getF64Type();
    else if ((name.starts_with('i') || name.starts_with('u')) &&
             name.size() > 1 &&
             std::all_of(name.begin() + 1, name.end(),
                         [](char c) { return c >= '0' && c <= '9'; })) {
      const auto width = std::stoul(name.substr(1));
      if (!width || width > 65536) fail("unsupported integer width");
      base = builder.getIntegerType(width);
    } else {
      base = UnresolvedType::get(context, application(value.reference));
    }
    if (value.ownership == ast::OwnershipQualifier::Own &&
        !isa<ResourceType>(base)) {
      base = OwnedType::get(context, base);
    }
    return base;
  }

  Value emitConstant(const std::string &typeText, const std::string &kind,
                     const std::string &text, Location location) {
    Type ty = resolveType(typeText);
    if (ty.isInteger(1)) {
      return builder.create<arith::ConstantOp>(
          location, ty, builder.getBoolAttr(text == "true"));
    }
    if (isa<IntegerType, IndexType>(ty)) {
      const bool negative = !text.empty() && text.front() == '-';
      StringRef mag = StringRef(text).drop_front(negative ? 1 : 0);
      llvm::APInt val;
      if (mag.empty() || mag.getAsInteger(10, val))
        fail("invalid integer literal `" + text + "`");
      const unsigned bits =
          isa<IndexType>(ty) ? 64u : cast<IntegerType>(ty).getWidth();
      val = val.zextOrTrunc(bits);
      if (negative) val = -val;
      return builder.create<arith::ConstantOp>(location, ty,
                                               IntegerAttr::get(ty, val));
    }
    if (auto fltTy = dyn_cast<FloatType>(ty)) {
      llvm::APFloat val(fltTy.getFloatSemantics());
      auto status =
          val.convertFromString(text, llvm::APFloat::rmNearestTiesToEven);
      if (!status) {
        llvm::consumeError(status.takeError());
        fail("invalid floating literal `" + text + "`");
      }
      return builder.create<arith::ConstantOp>(location, ty,
                                               FloatAttr::get(fltTy, val));
    }
    fail("unsupported literal type `" + typeText + "` (kind=" + kind + ")");
  }

  void indexModuleSymbols() {
    for (std::size_t i = 0; i < source.contexts().size(); ++i) {
      const auto &cx = source.contexts()[i];
      const std::string sym = cx->hasIdentifier()
                                  ? cx->identifier()
                                  : ("__context_" + std::to_string(i));
      contextRefs.push_back(SymbolRefAttr::get(context, sym));
    }
    for (ResourceOp res : module.getOps<ResourceOp>()) {
      const std::string rName = res.getSymName().str();
      resourceOps[rName] = res;
      for (Operation &child : res.getBody().front()) {
        if (auto st = dyn_cast<StateOp>(child)) {
          const std::string full = rName + "::" + st.getSymName().str();
          stateOps[full] = st;
          stateOwners[full] = rName;
        } else if (auto tr = dyn_cast<TransitionDeclOp>(child)) {
          transitionDecls[rName + "::" + tr.getSymName().str()] = tr;
        }
      }
    }
    for (ResourcePoolOp pool : module.getOps<ResourcePoolOp>()) {
      const std::string pName = pool.getSymName().str();
      poolRefs[pName] = SymbolRefAttr::get(context, pName);
    }
    for (PipelineOp pipe : module.getOps<PipelineOp>()) {
      const std::string pipeName = pipe.getSymName().str();
      if (pipe.getBody().empty()) continue;
      for (ResourcePoolOp pool : pipe.getBody().front().getOps<ResourcePoolOp>()) {
        const std::string leaf = pool.getSymName().str();
        const std::string full = pipeName + "::" + leaf;
        poolRefs[full] = SymbolRefAttr::get(
            context, pipeName, {FlatSymbolRefAttr::get(context, leaf)});
      }
    }
  }

  bool isUnsignedType(const std::string &typeText) const {
    return Syntax::valueType(typeText).reference.name.str().starts_with('u');
  }

  Value emitUnary(const graphir::CallableOperation &op, Value operand,
                  Location opLoc) {
    const std::string kind = requiredAttr(op.attributes, "operator");
    if (kind == "+") return operand;
    if (kind == "!") {
      Value one = builder.create<arith::ConstantOp>(opLoc, operand.getType(),
                                                    builder.getBoolAttr(true));
      return builder.create<arith::XOrIOp>(opLoc, operand, one);
    }
    if (kind == "-") {
      if (isa<FloatType>(operand.getType()))
        return builder.create<arith::NegFOp>(opLoc, operand);
      Value zero = builder.create<arith::ConstantOp>(
          opLoc, operand.getType(), builder.getZeroAttr(operand.getType()));
      return builder.create<arith::SubIOp>(opLoc, zero, operand);
    }
    fail("unsupported unary operator `" + kind + "` in resource dialect lowering");
  }

  Value emitBinary(const graphir::CallableOperation &op, Value left, Value right,
                   const std::string &operandSourceType, Location opLoc) {
    if (left.getType() != right.getType())
      fail("binary operand types disagree in resource dialect lowering");
    const std::string kind = requiredAttr(op.attributes, "operator");
    const bool floating = isa<FloatType>(left.getType());
    const bool isUnsigned = isUnsignedType(operandSourceType);
    if (floating) {
      if (kind == "+") return builder.create<arith::AddFOp>(opLoc, left, right);
      if (kind == "-") return builder.create<arith::SubFOp>(opLoc, left, right);
      if (kind == "*") return builder.create<arith::MulFOp>(opLoc, left, right);
      if (kind == "/") return builder.create<arith::DivFOp>(opLoc, left, right);
      arith::CmpFPredicate pred;
      if (kind == "==") pred = arith::CmpFPredicate::OEQ;
      else if (kind == "!=") pred = arith::CmpFPredicate::UNE;
      else if (kind == "<") pred = arith::CmpFPredicate::OLT;
      else if (kind == "<=") pred = arith::CmpFPredicate::OLE;
      else if (kind == ">") pred = arith::CmpFPredicate::OGT;
      else if (kind == ">=") pred = arith::CmpFPredicate::OGE;
      else fail("unsupported floating binary operator `" + kind + "`");
      return builder.create<arith::CmpFOp>(opLoc, pred, left, right);
    }
    if (kind == "+") return builder.create<arith::AddIOp>(opLoc, left, right);
    if (kind == "-") return builder.create<arith::SubIOp>(opLoc, left, right);
    if (kind == "*") return builder.create<arith::MulIOp>(opLoc, left, right);
    if (kind == "/") {
      return isUnsigned
                 ? Value(builder.create<arith::DivUIOp>(opLoc, left, right))
                 : Value(builder.create<arith::DivSIOp>(opLoc, left, right));
    }
    if (kind == "%") {
      return isUnsigned
                 ? Value(builder.create<arith::RemUIOp>(opLoc, left, right))
                 : Value(builder.create<arith::RemSIOp>(opLoc, left, right));
    }
    arith::CmpIPredicate pred;
    if (kind == "==") pred = arith::CmpIPredicate::eq;
    else if (kind == "!=") pred = arith::CmpIPredicate::ne;
    else if (kind == "<") pred = isUnsigned ? arith::CmpIPredicate::ult : arith::CmpIPredicate::slt;
    else if (kind == "<=") pred = isUnsigned ? arith::CmpIPredicate::ule : arith::CmpIPredicate::sle;
    else if (kind == ">") pred = isUnsigned ? arith::CmpIPredicate::ugt : arith::CmpIPredicate::sgt;
    else if (kind == ">=") pred = isUnsigned ? arith::CmpIPredicate::uge : arith::CmpIPredicate::sge;
    else fail("unsupported integer binary operator `" + kind + "`");
    return builder.create<arith::CmpIOp>(opLoc, pred, left, right);
  }

  void lowerOpList(const std::vector<graphir::CallableOperation> &ops,
                   const graphir::ContextMetadataRef &ambient,
                   const std::string &ownerResource, bool isTransitionBody,
                   std::map<graphir::CallableValueId, Value> &values,
                   std::map<graphir::CallableValueId, std::string> &valueTypes,
                   std::set<graphir::CallableValueId> &mutableSlots,
                   SmallVector<Attribute> &loopContexts,
                   bool &terminated) {
    auto getVal = [&](graphir::CallableValueId id) -> Value {
      auto it = values.find(id);
      if (it == values.end())
        fail("GraphIR value %" + std::to_string(id) +
             " is not defined before use in Metreon dialect lowering");
      return it->second;
    };

    for (const auto &op : ops) {
      if (terminated) break;
      current = op.location;
      const Location opLoc = loc(op.location);
      const graphir::ContextMetadataRef effective =
          op.context ? op.context : ambient;
      if (auto tIt = op.attributes.find("type"); tIt != op.attributes.end()) {
        valueTypes[op.id] = tIt->second;
      }

      switch (op.kind) {
      case graphir::CallableOperationKind::ContextRegion:
      case graphir::CallableOperationKind::Block:
      case graphir::CallableOperationKind::LifetimeScope: {
        lowerOpList(op.body, effective, ownerResource, isTransitionBody, values,
                    valueTypes, mutableSlots, loopContexts, terminated);
        break;
      }
      case graphir::CallableOperationKind::Literal: {
        values[op.id] = emitConstant(requiredAttr(op.attributes, "type"),
                                     requiredAttr(op.attributes, "kind"),
                                     requiredAttr(op.attributes, "value"),
                                     opLoc);
        break;
      }
      case graphir::CallableOperationKind::Variable: {
        const bool isMutSlot =
            op.attributes.contains("mutable_local") &&
            op.attributes.at("mutable_local") == "true";
        if (isMutSlot) {
          Type elemTy = resolveType(requiredAttr(op.attributes, "type"), ownerResource);
          Value slot = builder.create<memref::AllocaOp>(
              opLoc, MemRefType::get({}, elemTy));
          if (!op.operands.empty()) {
            builder.create<memref::StoreOp>(opLoc, getVal(op.operands[0]), slot,
                                            ValueRange{});
          } else if (op.attributes.contains("initializer.kind") &&
                     op.attributes.contains("initializer.value")) {
            Value initVal = emitConstant(
                requiredAttr(op.attributes, "type"),
                op.attributes.at("initializer.kind"),
                op.attributes.at("initializer.value"), opLoc);
            builder.create<memref::StoreOp>(opLoc, initVal, slot, ValueRange{});
          }
          mutableSlots.insert(op.id);
          values[op.id] = slot;
        } else if (!op.operands.empty()) {
          values[op.id] = getVal(op.operands[0]);
        } else if (op.attributes.contains("initializer.kind") &&
                   op.attributes.contains("initializer.value")) {
          values[op.id] = emitConstant(
              requiredAttr(op.attributes, "type"),
              op.attributes.at("initializer.kind"),
              op.attributes.at("initializer.value"), opLoc);
        }
        break;
      }
      case graphir::CallableOperationKind::Load: {
        if (op.operands.size() != 1)
          fail("GraphIR load requires one operand");
        if (mutableSlots.contains(op.operands[0])) {
          values[op.id] = builder.create<memref::LoadOp>(
              opLoc, getVal(op.operands[0]), ValueRange{});
        } else {
          values[op.id] = getVal(op.operands[0]);
        }
        break;
      }
      case graphir::CallableOperationKind::Assign: {
        if (op.operands.size() != 2)
          fail("GraphIR assign requires target and value operands");
        if (mutableSlots.contains(op.operands[0])) {
          builder.create<memref::StoreOp>(opLoc, getVal(op.operands[1]),
                                          getVal(op.operands[0]), ValueRange{});
        } else {
          values[op.operands[0]] = getVal(op.operands[1]);
        }
        break;
      }
      case graphir::CallableOperationKind::Unary: {
        values[op.id] = emitUnary(op, getVal(op.operands.at(0)), opLoc);
        break;
      }
      case graphir::CallableOperationKind::Binary: {
        const std::string opSrcTy =
            valueTypes.contains(op.operands.at(0))
                ? valueTypes.at(op.operands.at(0))
                : requiredAttr(op.attributes, "type");
        values[op.id] = emitBinary(op, getVal(op.operands.at(0)),
                                   getVal(op.operands.at(1)), opSrcTy, opLoc);
        break;
      }
      case graphir::CallableOperationKind::If: {
        bool condTerm = false;
        lowerOpList(op.condition, effective, ownerResource, isTransitionBody,
                    values, valueTypes, mutableSlots, loopContexts, condTerm);
        Value cond = getVal(op.operands.at(0));
        auto ifOp =
            builder.create<scf::IfOp>(opLoc, cond, !op.alternative.empty());
        {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
          auto thenVals = values;
          auto thenTypes = valueTypes;
          bool thenTerm = false;
          lowerOpList(op.body, effective, ownerResource, isTransitionBody,
                      thenVals, thenTypes, mutableSlots, loopContexts, thenTerm);
        }
        if (!op.alternative.empty()) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
          auto elseVals = values;
          auto elseTypes = valueTypes;
          bool elseTerm = false;
          lowerOpList(op.alternative, effective, ownerResource, isTransitionBody,
                      elseVals, elseTypes, mutableSlots, loopContexts, elseTerm);
        }
        break;
      }
      case graphir::CallableOperationKind::For:
      case graphir::CallableOperationKind::While: {
        if (op.loopContext) {
          SymbolRefAttr lcRef = contextRef(op.loopContext);
          if (std::none_of(loopContexts.begin(), loopContexts.end(),
                           [&](Attribute a) { return a == lcRef; })) {
            loopContexts.push_back(lcRef);
          }
        }
        bool initTerm = false;
        lowerOpList(op.initialization, effective, ownerResource, isTransitionBody,
                    values, valueTypes, mutableSlots, loopContexts, initTerm);
        auto whileOp =
            builder.create<scf::WhileOp>(opLoc, TypeRange{}, ValueRange{});
        {
          OpBuilder::InsertionGuard guard(builder);
          Block *beforeBlk = builder.createBlock(&whileOp.getBefore());
          builder.setInsertionPointToStart(beforeBlk);
          auto beforeVals = values;
          auto beforeTypes = valueTypes;
          bool beforeTerm = false;
          lowerOpList(op.condition, effective, ownerResource, isTransitionBody,
                      beforeVals, beforeTypes, mutableSlots, loopContexts,
                      beforeTerm);
          auto condIt = beforeVals.find(op.operands.at(0));
          if (condIt == beforeVals.end())
            fail("loop condition value missing in resource dialect lowering");
          builder.create<scf::ConditionOp>(opLoc, condIt->second, ValueRange{});
        }
        {
          OpBuilder::InsertionGuard guard(builder);
          Block *afterBlk = builder.createBlock(&whileOp.getAfter());
          builder.setInsertionPointToStart(afterBlk);
          auto bodyVals = values;
          auto bodyTypes = valueTypes;
          bool bodyTerm = false;
          lowerOpList(op.body, effective, ownerResource, isTransitionBody,
                      bodyVals, bodyTypes, mutableSlots, loopContexts, bodyTerm);
          if (!bodyTerm) {
            lowerOpList(op.step, effective, ownerResource, isTransitionBody,
                        bodyVals, bodyTypes, mutableSlots, loopContexts,
                        bodyTerm);
          }
          builder.create<scf::YieldOp>(opLoc);
        }
        break;
      }
      case graphir::CallableOperationKind::ResourceConstruct: {
        Type resTy =
            resolveType(requiredAttr(op.attributes, "type"), ownerResource);
        SymbolRefAttr poolRef;
        if (auto pIt = op.attributes.find("pool"); pIt != op.attributes.end()) {
          auto found = poolRefs.find(pIt->second);
          if (found == poolRefs.end())
            fail("state_construct references unknown resource pool `" +
                 pIt->second + "`");
          poolRef = found->second;
        }
        const bool hasSlot = op.attributes.contains("has_slot_index") &&
                             op.attributes.at("has_slot_index") == "true";
        Value slotIdx;
        SmallVector<Value> fields;
        std::size_t idx = 0;
        if (hasSlot) {
          if (op.operands.empty())
            fail("state_construct with has_slot_index=true missing slot_index operand");
          slotIdx = getVal(op.operands[0]);
          idx = 1;
        }
        for (; idx < op.operands.size(); ++idx)
          fields.push_back(getVal(op.operands[idx]));
        SymbolRefAttr ctxRef = contextRef(effective);
        auto constructed = builder.create<StateConstructOp>(
            opLoc, resTy, poolRef, slotIdx, fields, ctxRef);
        values[op.id] = constructed.getResult();
        break;
      }
      case graphir::CallableOperationKind::ResourceFieldRead: {
        if (op.operands.empty() || op.operands.size() > 2)
          fail("state_extract requires handle and optional element_index");
        Type valTy =
            resolveType(requiredAttr(op.attributes, "type"), ownerResource);
        Value handle = getVal(op.operands[0]);
        Value elemIdx =
            op.operands.size() == 2 ? getVal(op.operands[1]) : Value{};
        const std::string &fieldName =
            requiredAttr(op.attributes, "field_name");
        auto extracted = builder.create<StateExtractOp>(
            opLoc, valTy, handle, builder.getStringAttr(fieldName), elemIdx,
            contextRef(effective));
        values[op.id] = extracted.getValue();
        break;
      }
      case graphir::CallableOperationKind::ResourceFieldWrite: {
        if (op.operands.size() < 2 || op.operands.size() > 3)
          fail("state_update requires handle, value, and optional element_index");
        Value handle = getVal(op.operands[0]);
        Value newVal = getVal(op.operands[1]);
        Value elemIdx =
            op.operands.size() == 3 ? getVal(op.operands[2]) : Value{};
        const std::string &fieldName =
            requiredAttr(op.attributes, "field_name");
        auto updated = builder.create<StateUpdateOp>(
            opLoc, handle.getType(), handle, builder.getStringAttr(fieldName),
            newVal, elemIdx, contextRef(effective));
        values[op.id] = updated.getUpdated();
        break;
      }
      case graphir::CallableOperationKind::ResourceDrop: {
        if (op.operands.size() != 1)
          fail("resource_drop requires one resource handle operand");
        builder.create<ResourceDropOp>(opLoc, getVal(op.operands[0]),
                                       contextRef(effective));
        break;
      }
      case graphir::CallableOperationKind::AccumulatorInit: {
        if (op.operands.size() != 1)
          fail("accumulator_init requires one resource handle operand");
        SymbolRefAttr ctxRef = contextRef(effective);
        if (!ctxRef)
          fail("accumulator_init requires nominal execution context");
        Value handle = getVal(op.operands[0]);
        auto res = builder.create<AccumulatorInitOp>(
            opLoc, handle.getType(), handle,
            builder.getStringAttr(requiredAttr(op.attributes, "scope")),
            builder.getStringAttr(requiredAttr(op.attributes, "op")), ctxRef);
        values[op.id] = res.getUpdated();
        break;
      }
      case graphir::CallableOperationKind::AccumulatorUpdate: {
        if (op.operands.size() != 2)
          fail("accumulator_update requires resource handle and delta operands");
        SymbolRefAttr ctxRef = contextRef(effective);
        if (!ctxRef)
          fail("accumulator_update requires nominal execution context");
        Value handle = getVal(op.operands[0]);
        Value delta = getVal(op.operands[1]);
        auto res = builder.create<AccumulatorUpdateOp>(
            opLoc, handle.getType(), handle, delta, ctxRef);
        values[op.id] = res.getUpdated();
        break;
      }
      case graphir::CallableOperationKind::AccumulatorFinalize: {
        if (op.operands.size() != 1)
          fail("accumulator_finalize requires one resource handle operand");
        SymbolRefAttr ctxRef = contextRef(effective);
        if (!ctxRef)
          fail("accumulator_finalize requires nominal execution context");
        Value handle = getVal(op.operands[0]);
        Type resTy = op.attributes.contains("type")
                         ? resolveType(op.attributes.at("type"), ownerResource)
                         : handle.getType();
        auto res = builder.create<AccumulatorFinalizeOp>(
            opLoc, resTy, handle,
            builder.getStringAttr(requiredAttr(op.attributes, "scope")),
            builder.getStringAttr(requiredAttr(op.attributes, "op")), ctxRef);
        values[op.id] = res.getFinalized();
        break;
      }
      case graphir::CallableOperationKind::Call: {
        const auto kindIt = op.attributes.find("callee_kind");
        const std::string cKind =
            kindIt == op.attributes.end() ? "" : kindIt->second;
        if (cKind == "transition") {
          SmallVector<Value> args;
          for (auto argId : op.operands) args.push_back(getVal(argId));
          Type resTy =
              resolveType(requiredAttr(op.attributes, "type"), ownerResource);
          auto trOp = builder.create<TransitionOp>(
              opLoc, resTy, transitionSymbolRef(op.name), args,
              builder.getArrayAttr({}), contextRef(effective));
          values[op.id] = trOp.getSuccessor();
          break;
        }
        if (cKind == "gpu_builtin") {
          SymbolRefAttr ctxRef = contextRef(effective);
          if (!ctxRef)
            fail("GPU builtin `" + op.name + "` requires nominal execution context");
          std::string kindName;
          if (op.name == "gpu::global_id") kindName = "global_id";
          else if (op.name == "gpu::thread_id") kindName = "thread_id";
          else if (op.name == "gpu::block_id") kindName = "block_id";
          else if (op.name == "gpu::block_dim") kindName = "block_dim";
          else if (op.name == "gpu::barrier") kindName = "barrier";
          else if (op.name == "gpu::warp_barrier") kindName = "warp_barrier";
          else if (op.name == "gpu::load") kindName = "load";
          else if (op.name == "gpu::store") kindName = "store";
          else fail("unsupported GPU builtin `" + op.name + "` in resource dialect lowering");
          SmallVector<Value> args;
          for (auto argId : op.operands) args.push_back(getVal(argId));
          Type resTy =
              resolveType(requiredAttr(op.attributes, "type"), ownerResource);
          SmallVector<Type> resTypes;
          if (!isa<NoneType>(resTy)) resTypes.push_back(resTy);
          auto intr = builder.create<DeviceIntrinsicOp>(
              opLoc, resTypes, builder.getStringAttr(kindName), ctxRef, args);
          if (!resTypes.empty()) values[op.id] = intr.getResult(0);
          break;
        }
        if (cKind == "procedure") {
          SmallVector<Value> args;
          for (auto argId : op.operands) args.push_back(getVal(argId));
          Type resTy =
              resolveType(requiredAttr(op.attributes, "type"), ownerResource);
          SmallVector<Type> resTypes;
          if (!isa<NoneType>(resTy)) resTypes.push_back(resTy);
          auto callOp = builder.create<func::CallOp>(
              opLoc, builder.getStringAttr(op.name), resTypes, args);
          if (effective)
            callOp->setAttr("metreon.context", contextRef(effective));
          if (!resTypes.empty()) values[op.id] = callOp.getResult(0);
          break;
        }
        fail("unsupported call `" + op.name + "` (kind=" + cKind +
             ") in resource-to-Metreon dialect lowering");
      }
      case graphir::CallableOperationKind::AsyncIssue: {
        if (op.operands.size() != 2)
          fail("async_issue requires source and destination memref operands");
        SymbolRefAttr ctxRef = contextRef(effective);
        if (!ctxRef) fail("async_issue requires nominal execution context");
        builder.create<AsyncCopyOp>(
            opLoc, builder.getStringAttr(requiredAttr(op.attributes, "slot")),
            builder.getStringAttr(requiredAttr(op.attributes, "generation")),
            ctxRef, getVal(op.operands[0]), getVal(op.operands[1]));
        break;
      }
      case graphir::CallableOperationKind::AsyncWait: {
        SymbolRefAttr ctxRef = contextRef(effective);
        if (!ctxRef) fail("async_wait requires nominal execution context");
        builder.create<AsyncWaitOp>(
            opLoc, builder.getStringAttr(requiredAttr(op.attributes, "slot")),
            builder.getStringAttr(requiredAttr(op.attributes, "generation")),
            ctxRef);
        break;
      }
      case graphir::CallableOperationKind::Return: {
        if (isTransitionBody) {
          if (op.operands.size() != 1)
            fail("transition body return requires exactly one successor resource");
          builder.create<TransitionReturnOp>(opLoc, getVal(op.operands[0]));
        } else {
          SmallVector<Value> rets;
          for (auto rId : op.operands) rets.push_back(getVal(rId));
          builder.create<func::ReturnOp>(opLoc, rets);
        }
        terminated = true;
        break;
      }
      default:
        fail(std::string("unsupported GraphIR operation `") +
             graphir::callableOperationKindName(op.kind) +
             "` in Metreon resource dialect lowering");
      }
    }
  }

  void lowerTransitionBodies() {
    auto lowerEdge = [&](const std::string &rName,
                         const graphir::ResourceTransitionEdge &edge) {
      if (edge.body.empty()) return;
      const std::string tName =
          rName + "::" + requiredAttr(edge.attributes, "name");
      auto it = transitionDecls.find(tName);
      if (it == transitionDecls.end())
        fail("missing imported metreon.transition_decl for `" + tName + "`");
      TransitionDeclOp decl = it->second;
      if (!decl.getBody().empty()) return;

      FunctionType fnTy = decl.getFunctionType();
      Block *entry = new Block();
      decl.getBody().push_back(entry);
      std::map<graphir::CallableValueId, Value> values;
      graphir::ContextMetadataRef ambient;
      std::size_t runtimeIdx = 0;
      for (const auto &p : edge.bodyParameters) {
        if (p.context) {
          ambient = p.context;
          continue;
        }
        if (!p.id || runtimeIdx >= fnTy.getNumInputs())
          fail("transition body parameter count disagrees with signature");
        Value arg =
            entry->addArgument(fnTy.getInput(runtimeIdx++), loc(p.location));
        values[*p.id] = arg;
      }
      if (runtimeIdx != fnTy.getNumInputs())
        fail("transition body missing runtime parameter bindings");

      builder.setInsertionPointToEnd(entry);
      std::map<graphir::CallableValueId, std::string> valueTypes;
      for (const auto &p : edge.bodyParameters) {
        if (p.id) valueTypes[*p.id] = p.type;
      }
      std::set<graphir::CallableValueId> mutableSlots;
      SmallVector<Attribute> loopContexts;
      bool terminated = false;
      lowerOpList(edge.body, ambient, rName, /*isTransitionBody=*/true, values,
                  valueTypes, mutableSlots, loopContexts, terminated);
      if (!terminated)
        fail("transition body `" + tName + "` must end with a return");
    };

    for (const auto &graph : source.resourceGraphs()) {
      if (graph.attributes().contains("kind")) continue;
      std::function<void(const graphir::ResourceStateNode &)> walkCollapsed =
          [&](const auto &node) {
            for (const auto &edge : node.internalTransitions)
              lowerEdge(graph.name(), edge);
            for (const auto &member : node.members) walkCollapsed(member);
          };
      for (const auto &node : graph.states()) walkCollapsed(node);
      for (const auto &edge : graph.transitions())
        lowerEdge(graph.name(), edge);
    }
  }

  void lowerCallableBodies() {
    ModuleOp bodyContainer;
    auto ensureContainer = [&]() -> ModuleOp {
      if (bodyContainer) return bodyContainer;
      if (auto existing = dyn_cast_or_null<ModuleOp>(
              SymbolTable::lookupSymbolIn(module, "__metreon_resource_bodies")))
        return bodyContainer = existing;
      builder.setInsertionPointToEnd(module.getBody());
      bodyContainer = builder.create<ModuleOp>(
          loc({}), StringRef("__metreon_resource_bodies"));
      return bodyContainer;
    };

    auto lowerCallable = [&](const graphir::CallableGraph &cg,
                             Operation *contractOp,
                             const std::string &fnSymName) {
      if (!bodyUsesResourceDialectOps(cg.body())) return;
      if (contractOp->hasAttr("body_ref")) return;
      ModuleOp container = ensureContainer();

      SmallVector<Type> inputs, results;
      for (const auto &p : cg.parameters()) {
        if (!p.context) inputs.push_back(resolveType(p.type));
      }
      const std::string &retTypeText =
          requiredAttr(cg.attributes(), "return_type");
      Type retTy = resolveType(retTypeText);
      if (!isa<NoneType>(retTy)) results.push_back(retTy);

      builder.setInsertionPointToEnd(container.getBody());
      auto fn = builder.create<func::FuncOp>(
          loc(cg.location()), fnSymName,
          builder.getFunctionType(inputs, results));
      fn.setPrivate();
      if (cg.context())
        fn->setAttr("metreon.context", contextRef(cg.context()));

      Block *entry = fn.addEntryBlock();
      std::map<graphir::CallableValueId, Value> values;
      std::map<graphir::CallableValueId, std::string> valueTypes;
      std::set<graphir::CallableValueId> mutableSlots;
      SmallVector<Attribute> loopContexts;
      std::size_t argIdx = 0;
      for (const auto &p : cg.parameters()) {
        if (p.context) continue;
        if (!p.id) fail("runtime callable parameter missing value ID");
        values[*p.id] = entry->getArgument(argIdx++);
        valueTypes[*p.id] = p.type;
      }

      builder.setInsertionPointToEnd(entry);
      bool terminated = false;
      lowerOpList(cg.body(), cg.context(), /*ownerResource=*/{},
                  /*isTransitionBody=*/false, values, valueTypes, mutableSlots,
                  loopContexts, terminated);
      if (!terminated) {
        if (!results.empty())
          fail("non-void callable `" + cg.name() + "` missing return");
        builder.create<func::ReturnOp>(loc(cg.location()));
      }
      if (!loopContexts.empty()) {
        fn->setAttr("metreon.loop_contexts", builder.getArrayAttr(loopContexts));
      }

      SmallVector<Attribute> paramAttrs, resultAttrs;
      std::size_t rtIdx = 0;
      for (const auto &p : cg.parameters()) {
        if (p.context) continue;
        const auto parsed = Syntax::valueType(p.type);
        const std::string ownStr =
            parsed.ownership == ast::OwnershipQualifier::Own ? "own" : "none";
        paramAttrs.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("name", builder.getStringAttr(p.name)),
             builder.getNamedAttr("type", TypeAttr::get(inputs[rtIdx++])),
             builder.getNamedAttr("ownership", builder.getStringAttr(ownStr)),
             builder.getNamedAttr("source_type", application(parsed.reference))}));
      }
      if (!results.empty()) {
        const auto parsedRet = Syntax::valueType(retTypeText);
        const std::string ownStr =
            parsedRet.ownership == ast::OwnershipQualifier::Own ? "own" : "none";
        resultAttrs.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("name", builder.getStringAttr("")),
             builder.getNamedAttr("type", TypeAttr::get(results[0])),
             builder.getNamedAttr("ownership", builder.getStringAttr(ownStr)),
             builder.getNamedAttr("source_type",
                                  application(parsedRet.reference))}));
      }
      contractOp->setAttr("function_type", TypeAttr::get(fn.getFunctionType()));
      contractOp->setAttr("parameter_attrs", builder.getArrayAttr(paramAttrs));
      contractOp->setAttr("result_attrs", builder.getArrayAttr(resultAttrs));
      contractOp->setAttr("deferred_body", builder.getArrayAttr({}));
      contractOp->setAttr("deferred_cfg", builder.getArrayAttr({}));
      auto ref = SymbolRefAttr::get(
          context, "__metreon_resource_bodies",
          {FlatSymbolRefAttr::get(context, fnSymName)});
      contractOp->setAttr("body_ref", ref);
    };

    for (const auto &p : source.procedureGraphs()) {
      if (auto *op = SymbolTable::lookupSymbolIn(module, p.name()))
        lowerCallable(p, op, p.name());
    }
    for (const auto &k : source.kernelGraphs()) {
      if (auto *op = SymbolTable::lookupSymbolIn(module, k.name()))
        lowerCallable(k, op, k.name());
    }
    for (const auto &s : source.stageGraphs()) {
      auto sep = s.name().rfind("::");
      if (sep == std::string::npos) continue;
      const std::string pipeName = s.name().substr(0, sep);
      const std::string leaf = s.name().substr(sep + 2);
      auto pipe = dyn_cast_or_null<PipelineOp>(
          SymbolTable::lookupSymbolIn(module, pipeName));
      if (!pipe) continue;
      if (auto *stOp = SymbolTable::lookupSymbolIn(pipe, leaf)) {
        lowerCallable(s, stOp, pipeName + "__" + leaf);
      }
    }
  }

public:
  ResourceDialectLowerer(const graphir::Module &source, ModuleOp module)
      : source(source), module(module), context(module.getContext()),
        builder(context) {
    context->getOrLoadDialect<MetreonDialect>();
    context->getOrLoadDialect<func::FuncDialect>();
    context->getOrLoadDialect<arith::ArithDialect>();
    context->getOrLoadDialect<memref::MemRefDialect>();
    context->getOrLoadDialect<scf::SCFDialect>();
  }

  LogicalResult run() {
    try {
      indexModuleSymbols();
      lowerTransitionBodies();
      lowerCallableBodies();
      module->setAttr("metreon.resource_lowering",
                      builder.getStringAttr("metreon_dialect"));
      return verify(module);
    } catch (const std::exception &err) {
      emitError(loc(current))
          << "GraphIR-to-Metreon resource dialect lowering: " << err.what();
      return failure();
    }
  }
};

} // namespace

LogicalResult materializeMetreonResourceBodies(const graphir::Module &source,
                                               ModuleOp module) {
  return ResourceDialectLowerer(source, module).run();
}

FailureOr<OwningOpRef<ModuleOp>>
lowerGraphIRResourcesToMetreonDialect(const graphir::Module &source,
                                      MLIRContext &context) {
  auto imported = importGraphIR(source, context);
  if (failed(imported)) return failure();
  if (failed(materializeMetreonResourceBodies(source, **imported)))
    return failure();
  return std::move(*imported);
}

} // namespace metreon
