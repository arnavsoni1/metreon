#include "metreon/MLIR/TPUVerification.h"

#include "metreon/GraphIR/ControlFlow.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/Import.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

bool startsWith(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

std::string_view trimSpaces(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

bool isOwnedTypeString(std::string_view typeText) {
  typeText = trimSpaces(typeText);
  if (!startsWith(typeText, "own")) return false;
  if (typeText.size() == 3) return true;
  const char next = typeText[3];
  return next == ' ' || next == '\t' || next == '(';
}

std::optional<std::string> extractLifetimeFromType(std::string_view typeText) {
  typeText = trimSpaces(typeText);
  const auto at = typeText.find('@');
  if (at == std::string_view::npos) return std::nullopt;
  std::size_t end = at + 1;
  while (end < typeText.size() &&
         (std::isalnum(static_cast<unsigned char>(typeText[end])) ||
          typeText[end] == '_')) {
    ++end;
  }
  if (end <= at + 1) return std::nullopt;
  return std::string(typeText.substr(at + 1, end - (at + 1)));
}

std::string_view stripOwnershipAndLifetime(std::string_view typeText) {
  typeText = trimSpaces(typeText);
  for (std::string_view kw : {"own", "mut_view", "view"}) {
    if (startsWith(typeText, kw)) {
      const auto rest = typeText.substr(kw.size());
      if (!rest.empty() &&
          (rest.front() == ' ' || rest.front() == '\t' || rest.front() == '(')) {
        typeText = trimSpaces(rest);
        if (!typeText.empty() && typeText.front() == '(') {
          const auto close = typeText.find(')');
          if (close != std::string_view::npos)
            typeText = trimSpaces(typeText.substr(close + 1));
        }
        break;
      }
    }
  }
  return typeText;
}

std::string_view stripGenerics(std::string_view text) {
  const auto angle = text.find('<');
  return angle == std::string_view::npos ? text : text.substr(0, angle);
}

std::vector<std::string_view> splitTopLevelArgs(std::string_view text) {
  std::vector<std::string_view> args;
  const auto open = text.find('<');
  const auto close = text.rfind('>');
  if (open == std::string_view::npos || close == std::string_view::npos ||
      close <= open) {
    return args;
  }
  std::string_view inner = text.substr(open + 1, close - open - 1);
  std::size_t depth = 0, start = 0;
  for (std::size_t i = 0; i < inner.size(); ++i) {
    if (inner[i] == '<' || inner[i] == '(' || inner[i] == '[') ++depth;
    else if ((inner[i] == '>' || inner[i] == ')' || inner[i] == ']') && depth > 0)
      --depth;
    else if (inner[i] == ',' && depth == 0) {
      args.push_back(trimSpaces(inner.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (start <= inner.size()) {
    const auto tail = trimSpaces(inner.substr(start));
    if (!tail.empty()) args.push_back(tail);
  }
  return args;
}

bool isTPUContextName(std::string_view ctxName) {
  return startsWith(ctxName, "Tpu::");
}

bool isTPUCallable(const graphir::CallableGraph &callable) {
  if (callable.context() && isTPUContextName(callable.context()->name()))
    return true;
  if (auto dom = callable.attributes().find("execution_domain");
      dom != callable.attributes().end() && dom->second == "Tpu") {
    return true;
  }
  return false;
}

std::optional<std::string> inferTpuSpaceFromType(const std::string &typeStr) {
  if (typeStr.find("tpu::vmem_buffer") != std::string::npos ||
      typeStr.find("tpu::vmem_span") != std::string::npos ||
      typeStr.find("tpu::vmem_tile") != std::string::npos ||
      typeStr.find("tpu::vmem") != std::string::npos) {
    return std::string("tpu::vmem");
  }
  if (typeStr.find("tpu::smem_buffer") != std::string::npos ||
      typeStr.find("tpu::smem_span") != std::string::npos ||
      typeStr.find("tpu::smem_tile") != std::string::npos ||
      typeStr.find("tpu::smem") != std::string::npos) {
    return std::string("tpu::smem");
  }
  if (typeStr.find("tpu::hbm_buffer") != std::string::npos ||
      typeStr.find("tpu::hbm_span") != std::string::npos ||
      typeStr.find("tpu::remote_hbm_span") != std::string::npos ||
      typeStr.find("tpu::hbm") != std::string::npos) {
    return std::string("tpu::hbm");
  }
  return std::nullopt;
}

std::optional<std::string> inferTpuSpaceFromAllocOp(
    const graphir::CallableOperation &op) {
  if (auto it = op.attributes.find("memory_space"); it != op.attributes.end()) {
    if (it->second == "vmem" || it->second == "tpu::vmem")
      return std::string("tpu::vmem");
    if (it->second == "smem" || it->second == "tpu::smem")
      return std::string("tpu::smem");
    if (it->second == "hbm" || it->second == "tpu::hbm")
      return std::string("tpu::hbm");
  }
  if (op.name.find("vmem") != std::string::npos)
    return std::string("tpu::vmem");
  if (op.name.find("smem") != std::string::npos)
    return std::string("tpu::smem");
  if (op.name.find("hbm") != std::string::npos)
    return std::string("tpu::hbm");
  if (auto tIt = op.attributes.find("type"); tIt != op.attributes.end())
    return inferTpuSpaceFromType(tIt->second);
  return std::nullopt;
}

std::optional<int64_t> parseIntLiteral(std::string_view s) {
  s = trimSpaces(s);
  if (s.empty()) return std::nullopt;
  int64_t v = 0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
  if (res.ec == std::errc{} && res.ptr == s.data() + s.size()) return v;
  return std::nullopt;
}

int64_t parseElemDtypeBytes(const std::string &typeStr) {
  const auto stripped = stripOwnershipAndLifetime(typeStr);
  const auto args = splitTopLevelArgs(stripped);
  auto checkToken = [](std::string_view tok) -> int64_t {
    tok = trimSpaces(tok);
    if (tok == "bf16" || tok == "f16" || tok == "i16" || tok == "u16") return 2;
    if (tok == "i8" || tok == "u8" || tok == "f8e4m3fn" || tok == "f8e5m2" ||
        tok == "bool")
      return 1;
    if (tok == "f64" || tok == "i64" || tok == "u64" || tok == "index") return 8;
    if (tok == "f32" || tok == "i32" || tok == "u32") return 4;
    return 0;
  };
  if (int64_t b = checkToken(stripGenerics(stripped)); b > 0) return b;
  if (!args.empty()) {
    if (int64_t b = checkToken(args.front()); b > 0) return b;
  }
  return 4;
}

SmallVector<int64_t> parseShapeDims(const std::string &text) {
  SmallVector<int64_t> dims;
  const auto stripped = stripOwnershipAndLifetime(text);
  const auto args = splitTopLevelArgs(stripped);
  if (args.size() >= 2) {
    for (std::size_t i = 1; i < args.size(); ++i) {
      if (startsWith(args[i], "shape<")) {
        for (const auto &dStr : splitTopLevelArgs(args[i])) {
          if (auto v = parseIntLiteral(dStr); v && *v > 0) dims.push_back(*v);
        }
      } else if (auto v = parseIntLiteral(args[i]); v && *v > 0) {
        dims.push_back(*v);
      }
    }
    if (!dims.empty()) return dims;
  }
  // Fallback for plain `[M, N]` attribute strings (without touching dtype digits like `f32`).
  if (text.find('[') != std::string::npos || startsWith(trimSpaces(text), "shape<")) {
    std::size_t i = 0;
    while (i < text.size()) {
      while (i < text.size() && (text[i] < '0' || text[i] > '9')) ++i;
      if (i >= text.size()) break;
      std::size_t j = i;
      while (j < text.size() && text[j] >= '0' && text[j] <= '9') ++j;
      if (auto v = parseIntLiteral(std::string_view(text).substr(i, j - i));
          v && *v > 0) {
        dims.push_back(*v);
      }
      i = j;
    }
  }
  return dims;
}

class TPUExecutionLowerer {
  const graphir::Module &source;
  MLIRContext &context;
  OpBuilder builder;
  OwningOpRef<ModuleOp> output;
  std::vector<const graphir::CallableGraph *> callables;
  std::map<std::string, func::FuncOp> functions;
  SourceLocation currentLoc;

  Location toLoc(const SourceLocation &loc) {
    if (loc.line == 0) return UnknownLoc::get(&context);
    return FileLineColLoc::get(&context, "metreon_tpu", loc.line, loc.column);
  }

  Type lowerType(const std::string &typeStr, bool allowVoid = false) {
    const std::string_view trimmed = trimSpaces(typeStr);
    if (trimmed.empty() || trimmed == "void" || trimmed == "none" ||
        trimmed == "()") {
      return allowVoid ? Type(builder.getNoneType()) : Type(builder.getI64Type());
    }
    if (auto sp = inferTpuSpaceFromType(typeStr)) {
      int64_t addrSpace = 3;
      if (*sp == "tpu::smem") addrSpace = 4;
      else if (*sp == "tpu::hbm") addrSpace = 1;
      return MemRefType::get(
          {ShapedType::kDynamic}, builder.getIntegerType(8),
          MemRefLayoutAttrInterface{}, builder.getI64IntegerAttr(addrSpace));
    }
    const std::string_view base =
        stripGenerics(stripOwnershipAndLifetime(trimmed));
    if (base == "bool") return builder.getI1Type();
    if (base == "index") return builder.getIndexType();
    if (base == "i8" || base == "u8") return builder.getIntegerType(8);
    if (base == "i16" || base == "u16") return builder.getIntegerType(16);
    if (base == "i32" || base == "u32") return builder.getI32Type();
    if (base == "i64" || base == "u64") return builder.getI64Type();
    if (base == "bf16") return builder.getBF16Type();
    if (base == "f16") return builder.getF16Type();
    if (base == "f32") return builder.getF32Type();
    if (base == "f64") return builder.getF64Type();
    if (base == "tpu::semaphore" || base == "tpu::dma_semaphore" ||
        base == "tpu::barrier_semaphore") {
      return builder.getIndexType();
    }
    // Opaque TPU handles (vreg, accum, resource handles).
    return builder.getI64Type();
  }

  Value emitDefaultConstant(Type ty, Location loc) {
    if (ty.isIndex())
      return builder.create<arith::ConstantOp>(loc, ty, builder.getIndexAttr(0));
    if (auto it = dyn_cast<IntegerType>(ty))
      return builder.create<arith::ConstantOp>(
          loc, ty, builder.getIntegerAttr(it, 0));
    if (auto ft = dyn_cast<FloatType>(ty))
      return builder.create<arith::ConstantOp>(
          loc, ty, builder.getFloatAttr(ft, 0.0));
    return builder.create<arith::ConstantOp>(
        loc, builder.getI64Type(), builder.getI64IntegerAttr(0));
  }

  Value emitLiteral(const std::string &typeStr, const std::string &kind,
                    const std::string &valStr, Location loc) {
    Type ty = lowerType(typeStr);
    if (kind == "boolean" || ty.isInteger(1)) {
      return builder.create<arith::ConstantOp>(
          loc, builder.getI1Type(), builder.getBoolAttr(valStr == "true"));
    }
    if (kind == "integer") {
      const int64_t v = parseIntLiteral(valStr).value_or(0);
      if (ty.isIndex())
        return builder.create<arith::ConstantOp>(loc, ty, builder.getIndexAttr(v));
      if (auto it = dyn_cast<IntegerType>(ty))
        return builder.create<arith::ConstantOp>(
            loc, ty, builder.getIntegerAttr(it, v));
      if (auto ft = dyn_cast<FloatType>(ty))
        return builder.create<arith::ConstantOp>(
            loc, ty, builder.getFloatAttr(ft, static_cast<double>(v)));
    }
    if (kind == "float" || isa<FloatType>(ty)) {
      double d = 0.0;
      try {
        d = std::stod(valStr);
      } catch (...) {
        d = 0.0;
      }
      if (auto ft = dyn_cast<FloatType>(ty))
        return builder.create<arith::ConstantOp>(loc, ty,
                                                 builder.getFloatAttr(ft, d));
    }
    return emitDefaultConstant(ty, loc);
  }

  Value coerceToType(Value v, Type target, Location loc) {
    if (!v) return emitDefaultConstant(target, loc);
    if (v.getType() == target) return v;
    if (v.getType().isIndex() && isa<IntegerType>(target))
      return builder.create<arith::IndexCastOp>(loc, target, v);
    if (isa<IntegerType>(v.getType()) && target.isIndex())
      return builder.create<arith::IndexCastOp>(loc, target, v);
    if (auto srcInt = dyn_cast<IntegerType>(v.getType()),
        dstInt = dyn_cast<IntegerType>(target);
        srcInt && dstInt) {
      if (srcInt.getWidth() < dstInt.getWidth())
        return builder.create<arith::ExtSIOp>(loc, dstInt, v);
      return builder.create<arith::TruncIOp>(loc, dstInt, v);
    }
    if (auto srcF = dyn_cast<FloatType>(v.getType()),
        dstF = dyn_cast<FloatType>(target);
        srcF && dstF) {
      if (srcF.getWidth() < dstF.getWidth())
        return builder.create<arith::ExtFOp>(loc, dstF, v);
      return builder.create<arith::TruncFOp>(loc, dstF, v);
    }
    return emitDefaultConstant(target, loc);
  }

  Value emitBinary(const std::string &opKind, Value lhs, Value rhs,
                   Type resTy, Location loc) {
    if (!lhs) lhs = emitDefaultConstant(resTy, loc);
    if (!rhs) rhs = emitDefaultConstant(lhs.getType(), loc);
    if (lhs.getType() != rhs.getType())
      rhs = coerceToType(rhs, lhs.getType(), loc);
    if (opKind == "&&") {
      Value a = coerceToType(lhs, builder.getI1Type(), loc);
      Value b = coerceToType(rhs, builder.getI1Type(), loc);
      return builder.create<arith::AndIOp>(loc, a, b);
    }
    if (opKind == "||") {
      Value a = coerceToType(lhs, builder.getI1Type(), loc);
      Value b = coerceToType(rhs, builder.getI1Type(), loc);
      return builder.create<arith::OrIOp>(loc, a, b);
    }
    if (isa<FloatType>(lhs.getType())) {
      if (opKind == "+") return builder.create<arith::AddFOp>(loc, lhs, rhs);
      if (opKind == "-") return builder.create<arith::SubFOp>(loc, lhs, rhs);
      if (opKind == "*") return builder.create<arith::MulFOp>(loc, lhs, rhs);
      if (opKind == "/") return builder.create<arith::DivFOp>(loc, lhs, rhs);
      arith::CmpFPredicate pred = arith::CmpFPredicate::OEQ;
      if (opKind == "!=") pred = arith::CmpFPredicate::UNE;
      else if (opKind == "<") pred = arith::CmpFPredicate::OLT;
      else if (opKind == "<=") pred = arith::CmpFPredicate::OLE;
      else if (opKind == ">") pred = arith::CmpFPredicate::OGT;
      else if (opKind == ">=") pred = arith::CmpFPredicate::OGE;
      return builder.create<arith::CmpFOp>(loc, pred, lhs, rhs);
    }
    if (isa<IntegerType>(lhs.getType()) || lhs.getType().isIndex()) {
      if (opKind == "+") return builder.create<arith::AddIOp>(loc, lhs, rhs);
      if (opKind == "-") return builder.create<arith::SubIOp>(loc, lhs, rhs);
      if (opKind == "*") return builder.create<arith::MulIOp>(loc, lhs, rhs);
      if (opKind == "/") return builder.create<arith::DivSIOp>(loc, lhs, rhs);
      if (opKind == "%") return builder.create<arith::RemSIOp>(loc, lhs, rhs);
      arith::CmpIPredicate pred = arith::CmpIPredicate::eq;
      if (opKind == "!=") pred = arith::CmpIPredicate::ne;
      else if (opKind == "<") pred = arith::CmpIPredicate::slt;
      else if (opKind == "<=") pred = arith::CmpIPredicate::sle;
      else if (opKind == ">") pred = arith::CmpIPredicate::sgt;
      else if (opKind == ">=") pred = arith::CmpIPredicate::sge;
      return builder.create<arith::CmpIOp>(loc, pred, lhs, rhs);
    }
    return emitDefaultConstant(resTy, loc);
  }

  SymbolRefAttr resolveContextRef(const graphir::ContextMetadataRef &opCtx,
                                  const graphir::ContextMetadataRef &inherited,
                                  const graphir::CallableGraph &graph) {
    if (opCtx && opCtx->hasIdentifier())
      return FlatSymbolRefAttr::get(&context, opCtx->identifier());
    if (inherited && inherited->hasIdentifier())
      return FlatSymbolRefAttr::get(&context, inherited->identifier());
    if (graph.context() && graph.context()->hasIdentifier())
      return FlatSymbolRefAttr::get(&context, graph.context()->identifier());
    for (ContextOp c : output->getOps<ContextOp>()) {
      return FlatSymbolRefAttr::get(&context, c.getSymName());
    }
    return {};
  }

  bool needsMutableSlot(const graphir::CallableOperation &op) {
    if (op.kind != graphir::CallableOperationKind::Variable) return false;
    auto mIt = op.attributes.find("mutable");
    if (mIt == op.attributes.end() || mIt->second != "true") return false;
    auto tIt = op.attributes.find("type");
    if (tIt != op.attributes.end() && inferTpuSpaceFromType(tIt->second))
      return false;
    return true;
  }

  void declareFunctions() {
    for (const auto *graph : callables) {
      currentLoc = graph->location();
      SmallVector<Type> paramTypes, resultTypes;
      for (const auto &p : graph->parameters()) {
        if (!p.context && !p.isLifetimeEvidence)
          paramTypes.push_back(lowerType(p.type));
      }
      const std::string retStr =
          graph->attributes().contains("return_type")
              ? graph->attributes().at("return_type")
              : "void";
      Type retTy = lowerType(retStr, /*allowVoid=*/true);
      if (!isa<NoneType>(retTy)) resultTypes.push_back(retTy);
      builder.setInsertionPointToEnd(output->getBody());
      auto fn = builder.create<func::FuncOp>(
          toLoc(currentLoc), graph->name(),
          builder.getFunctionType(paramTypes, resultTypes));
      if (graph->context() && graph->context()->hasIdentifier()) {
        fn->setAttr("metreon.context",
                    FlatSymbolRefAttr::get(&context, graph->context()->identifier()));
      }
      fn->setAttr("metreon.execution_domain", builder.getStringAttr("Tpu"));
      functions.emplace(graph->name(), fn);
    }
  }

  void lowerFunction(const graphir::CallableGraph &graph) {
    const auto cfg = graphir::buildControlFlow(graph);
    auto fn = functions.at(graph.name());
    Block *entry = fn.addEntryBlock();

    std::map<graphir::ControlFlowBlockId, Block *> blocks{{cfg.entry, entry}};
    std::map<graphir::ControlFlowBlockId, const graphir::ControlFlowBlock *>
        sourceBlocks;
    std::map<graphir::CallableValueId, const graphir::CallableOperation *> ops;
    std::map<graphir::CallableValueId, graphir::ContextMetadataRef> inheritedCtx;
    std::map<graphir::CallableValueId, std::string> opTypes;
    std::map<graphir::CallableValueId, Value> values, locals;
    std::map<graphir::CallableValueId, int64_t> valueAllocId;
    std::map<graphir::CallableValueId, std::string> valueSemKey;
    std::map<graphir::CallableValueId, int64_t> constInts;
    int64_t nextAllocId = 1;

    SmallVector<Attribute> ownedParamAllocs;
    unsigned argIdx = 0;
    for (const auto &param : graph.parameters()) {
      if (param.context || param.isLifetimeEvidence) continue;
      if (param.id) {
        Value argVal = entry->getArgument(argIdx);
        values.emplace(*param.id, argVal);
        opTypes.emplace(*param.id, param.type);
        valueSemKey.emplace(*param.id, param.name);
        if (isOwnedTypeString(param.type)) {
          if (auto sp = inferTpuSpaceFromType(param.type)) {
            const int64_t aid = nextAllocId++;
            valueAllocId.emplace(*param.id, aid);
            SmallVector<NamedAttribute> d{
                builder.getNamedAttr("alloc_id", builder.getI64IntegerAttr(aid)),
                builder.getNamedAttr("arg_index", builder.getI64IntegerAttr(argIdx)),
                builder.getNamedAttr("space", builder.getStringAttr(*sp))};
            if (auto life = extractLifetimeFromType(param.type)) {
              d.push_back(builder.getNamedAttr(
                  "lifetime", builder.getStringAttr(*life)));
            }
            ownedParamAllocs.push_back(builder.getDictionaryAttr(d));
          }
        }
      }
      ++argIdx;
    }
    if (!ownedParamAllocs.empty()) {
      fn->setAttr("metreon.owned_param_allocs",
                  builder.getArrayAttr(ownedParamAllocs));
    }

    SmallVector<Attribute> autoAwaitScopes;
    graphir::walkCallableOperationsWithContext(
        graph.body(), graph.context(),
        [&](const graphir::CallableOperation &op,
            const graphir::ContextMetadataRef &effective) {
          ops.emplace(op.id, &op);
          inheritedCtx.emplace(op.id, effective);
          if (auto tIt = op.attributes.find("type"); tIt != op.attributes.end())
            opTypes.emplace(op.id, tIt->second);
          if (op.kind == graphir::CallableOperationKind::LifetimeScope) {
            auto aa = op.attributes.find("auto_await");
            if (aa != op.attributes.end() && aa->second == "true") {
              SymbolRefAttr ctxSym = resolveContextRef(op.context, effective, graph);
              auto lifeIt = op.attributes.find("lifetime");
              const std::string life =
                  lifeIt != op.attributes.end() ? lifeIt->second : op.name;
              autoAwaitScopes.push_back(builder.getDictionaryAttr({
                  builder.getNamedAttr(
                      "scope_id",
                      builder.getI64IntegerAttr(static_cast<int64_t>(op.id))),
                  builder.getNamedAttr("lifetime", builder.getStringAttr(life)),
                  builder.getNamedAttr("context", ctxSym),
                  builder.getNamedAttr("wait_kind",
                                       builder.getStringAttr("tpu::wait_dma"))}));
            }
          }
        });
    if (!autoAwaitScopes.empty()) {
      fn->setAttr("metreon.auto_await_scopes",
                  builder.getArrayAttr(autoAwaitScopes));
    }

    for (const auto &block : cfg.blocks) {
      sourceBlocks.emplace(block.id, &block);
      if (block.id != cfg.entry) {
        Block *target = new Block();
        fn.getBody().push_back(target);
        blocks.emplace(block.id, target);
      }
    }

    // Hoist mutable scalar variable allocas to function entry block.
    builder.setInsertionPointToStart(entry);
    for (const auto &block : cfg.blocks) {
      for (auto id : block.operations) {
        const auto &op = *ops.at(id);
        if (needsMutableSlot(op)) {
          const std::string tyStr =
              opTypes.contains(id) ? opTypes.at(id) : "i64";
          auto slot = builder.create<memref::AllocaOp>(
              toLoc(op.location), MemRefType::get({}, lowerType(tyStr)));
          locals.emplace(id, slot);
        }
      }
    }

    // Emit blocks in reverse post-order so SSA definitions dominate uses.
    std::set<graphir::ControlFlowBlockId> visited;
    std::vector<graphir::ControlFlowBlockId> order;
    std::function<void(graphir::ControlFlowBlockId)> dfs =
        [&](graphir::ControlFlowBlockId bid) {
          if (!visited.insert(bid).second) return;
          const auto &term = sourceBlocks.at(bid)->terminator;
          if (term.successor) dfs(*term.successor);
          if (term.falseSuccessor) dfs(*term.falseSuccessor);
          order.push_back(bid);
        };
    dfs(cfg.entry);
    std::reverse(order.begin(), order.end());

    for (auto bid : order) {
      const auto &block = *sourceBlocks.at(bid);
      builder.setInsertionPointToEnd(blocks.at(bid));
      const int64_t scopeId =
          block.scopes.empty() ? 0 : static_cast<int64_t>(block.scopes.back());

      for (auto id : block.operations) {
        const auto &op = *ops.at(id);
        currentLoc = op.location;
        Location loc = toLoc(currentLoc);
        const std::string tyStr =
            opTypes.contains(id) ? opTypes.at(id) : "void";
        const SymbolRefAttr ctxSym =
            resolveContextRef(op.context, inheritedCtx.at(id), graph);

        auto getOperandVal = [&](std::size_t idx) -> Value {
          if (idx >= op.operands.size()) return Value{};
          auto vIt = values.find(op.operands[idx]);
          if (vIt != values.end()) return vIt->second;
          if (auto lIt = locals.find(op.operands[idx]); lIt != locals.end()) {
            return builder.create<memref::LoadOp>(loc, lIt->second, ValueRange{});
          }
          return Value{};
        };

        Value result;
        switch (op.kind) {
        case graphir::CallableOperationKind::Literal: {
          const std::string kind =
              op.attributes.contains("kind") ? op.attributes.at("kind") : "integer";
          const std::string val =
              op.attributes.contains("value") ? op.attributes.at("value") : "0";
          result = emitLiteral(tyStr, kind, val, loc);
          if (kind == "integer") {
            if (auto ci = parseIntLiteral(val)) constInts[id] = *ci;
          }
          break;
        }
        case graphir::CallableOperationKind::Variable: {
          Value initVal;
          if (!op.operands.empty()) {
            initVal = getOperandVal(0);
          } else if (auto initIt = op.attributes.find("initialized");
                     initIt != op.attributes.end() && initIt->second == "true") {
            const std::string ik =
                op.attributes.contains("initializer.kind")
                    ? op.attributes.at("initializer.kind")
                    : "integer";
            const std::string iv =
                op.attributes.contains("initializer.value")
                    ? op.attributes.at("initializer.value")
                    : "0";
            initVal = emitLiteral(tyStr, ik, iv, loc);
          }
          if (needsMutableSlot(op)) {
            Value slot = locals.at(id);
            Type elemTy = cast<MemRefType>(slot.getType()).getElementType();
            if (!initVal) initVal = emitDefaultConstant(elemTy, loc);
            initVal = coerceToType(initVal, elemTy, loc);
            builder.create<memref::StoreOp>(loc, initVal, slot, ValueRange{});
          } else {
            Type expectedTy = lowerType(tyStr);
            result = initVal ? coerceToType(initVal, expectedTy, loc)
                             : emitDefaultConstant(expectedTy, loc);
            if (!op.operands.empty()) {
              if (auto aIt = valueAllocId.find(op.operands[0]);
                  aIt != valueAllocId.end()) {
                valueAllocId[id] = aIt->second;
              }
              if (auto sIt = valueSemKey.find(op.operands[0]);
                  sIt != valueSemKey.end()) {
                valueSemKey[id] = sIt->second;
              } else if (!op.name.empty()) {
                valueSemKey[id] = op.name;
              }
              if (auto cIt = constInts.find(op.operands[0]);
                  cIt != constInts.end()) {
                constInts[id] = cIt->second;
              }
            } else if (!op.name.empty()) {
              valueSemKey[id] = op.name;
            }
          }
          break;
        }
        case graphir::CallableOperationKind::Load: {
          if (!op.operands.empty()) {
            if (auto lIt = locals.find(op.operands[0]); lIt != locals.end()) {
              result = builder.create<memref::LoadOp>(loc, lIt->second,
                                                      ValueRange{});
            } else {
              result = getOperandVal(0);
              if (auto aIt = valueAllocId.find(op.operands[0]);
                  aIt != valueAllocId.end()) {
                valueAllocId[id] = aIt->second;
              }
              if (auto sIt = valueSemKey.find(op.operands[0]);
                  sIt != valueSemKey.end()) {
                valueSemKey[id] = sIt->second;
              }
              if (auto cIt = constInts.find(op.operands[0]);
                  cIt != constInts.end()) {
                constInts[id] = cIt->second;
              }
            }
          }
          break;
        }
        case graphir::CallableOperationKind::Assign: {
          if (op.operands.size() >= 2) {
            if (auto lIt = locals.find(op.operands[0]); lIt != locals.end()) {
              Type elemTy =
                  cast<MemRefType>(lIt->second.getType()).getElementType();
              Value v = coerceToType(getOperandVal(1), elemTy, loc);
              builder.create<memref::StoreOp>(loc, v, lIt->second, ValueRange{});
            }
          }
          break;
        }
        case graphir::CallableOperationKind::Binary: {
          const std::string opKind =
              op.attributes.contains("operator") ? op.attributes.at("operator")
                                                 : "+";
          Value lhs = getOperandVal(0);
          Value rhs = getOperandVal(1);
          result = emitBinary(opKind, lhs, rhs, lowerType(tyStr), loc);
          break;
        }
        case graphir::CallableOperationKind::Unary: {
          const std::string opKind =
              op.attributes.contains("operator") ? op.attributes.at("operator")
                                                 : "+";
          Value v = getOperandVal(0);
          if (opKind == "!") {
            Value b = coerceToType(v, builder.getI1Type(), loc);
            Value cTrue = builder.create<arith::ConstantOp>(
                loc, builder.getI1Type(), builder.getBoolAttr(true));
            result = builder.create<arith::XOrIOp>(loc, b, cTrue);
          } else if (opKind == "-" && v && isa<FloatType>(v.getType())) {
            result = builder.create<arith::NegFOp>(loc, v);
          } else if (opKind == "-" && v &&
                     (isa<IntegerType>(v.getType()) || v.getType().isIndex())) {
            Value zero = emitDefaultConstant(v.getType(), loc);
            result = builder.create<arith::SubIOp>(loc, zero, v);
          } else {
            result = v;
          }
          break;
        }
        case graphir::CallableOperationKind::Alloc: {
          if (op.name == "tpu::sem_alloc") {
            OperationState state(loc, TpuIntrinsicOp::getOperationName());
            state.addAttribute("kind", builder.getStringAttr("tpu::sem_alloc"));
            state.addAttribute("context", ctxSym);
            state.addTypes(builder.getIndexType());
            Operation *semOp = builder.create(state);
            valueSemKey[id] = "sem_" + std::to_string(id);
            result = semOp->getResult(0);
            break;
          }
          const std::string space =
              inferTpuSpaceFromAllocOp(op).value_or("tpu::vmem");
          const int64_t dtypeBytes = parseElemDtypeBytes(tyStr);
          SmallVector<int64_t> dims = parseShapeDims(tyStr);
          if (dims.empty()) {
            if (auto tsIt = op.attributes.find("tile_shape");
                tsIt != op.attributes.end()) {
              dims = parseShapeDims(tsIt->second);
            }
          }
          Value countBytesVal;
          if (!dims.empty()) {
            int64_t elems = 1;
            for (int64_t d : dims) elems *= d;
            countBytesVal = builder.create<arith::ConstantOp>(
                loc, builder.getIndexType(),
                builder.getIndexAttr(elems * dtypeBytes));
          } else if (op.operands.size() >= 2 &&
                     constInts.contains(op.operands[0]) &&
                     constInts.contains(op.operands[1]) &&
                     constInts.at(op.operands[0]) > 0 &&
                     constInts.at(op.operands[1]) > 0) {
            dims.push_back(constInts.at(op.operands[0]));
            dims.push_back(constInts.at(op.operands[1]));
            countBytesVal = builder.create<arith::ConstantOp>(
                loc, builder.getIndexType(),
                builder.getIndexAttr(dims[0] * dims[1] * dtypeBytes));
          } else if (!op.operands.empty()) {
            if (auto cIt = constInts.find(op.operands[0]);
                cIt != constInts.end() && cIt->second > 0) {
              countBytesVal = builder.create<arith::ConstantOp>(
                  loc, builder.getIndexType(),
                  builder.getIndexAttr(cIt->second * dtypeBytes));
            } else {
              Value cnt = coerceToType(getOperandVal(0), builder.getIndexType(), loc);
              Value cDb = builder.create<arith::ConstantOp>(
                  loc, builder.getIndexType(), builder.getIndexAttr(dtypeBytes));
              countBytesVal = builder.create<arith::MulIOp>(loc, cnt, cDb);
            }
          } else {
            countBytesVal = builder.create<arith::ConstantOp>(
                loc, builder.getIndexType(),
                builder.getIndexAttr(1024 * dtypeBytes));
          }

          StringRef allocKind = "tpu::alloc_vmem";
          int64_t addrSpace = 3;
          if (space == "tpu::smem") {
            allocKind = "tpu::alloc_smem";
            addrSpace = 4;
          } else if (space == "tpu::hbm") {
            allocKind = "tpu::alloc_hbm";
            addrSpace = 1;
          }
          Type memTy = MemRefType::get(
              {ShapedType::kDynamic}, builder.getIntegerType(8),
              MemRefLayoutAttrInterface{}, builder.getI64IntegerAttr(addrSpace));

          OperationState state(loc, TpuIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr(allocKind));
          state.addAttribute("context", ctxSym);
          state.addOperands(countBytesVal);
          state.addTypes(memTy);
          Operation *allocOp = builder.create(state);

          const int64_t aid = nextAllocId++;
          valueAllocId[id] = aid;
          allocOp->setAttr("metreon.alloc_id", builder.getI64IntegerAttr(aid));
          allocOp->setAttr("metreon.alloc_space", builder.getStringAttr(space));
          allocOp->setAttr("metreon.scope_id", builder.getI64IntegerAttr(scopeId));
          allocOp->setAttr("metreon.elem_bytes", builder.getI64IntegerAttr(1));
          allocOp->setAttr("metreon.dtype_bytes",
                           builder.getI64IntegerAttr(dtypeBytes));
          if (!dims.empty()) {
            allocOp->setAttr("metreon.tile_shape",
                             builder.getDenseI64ArrayAttr(dims));
          }
          if (auto lIt = op.attributes.find("lifetime");
              lIt != op.attributes.end()) {
            allocOp->setAttr("metreon.lifetime",
                             builder.getStringAttr(lIt->second));
          }
          if (auto pIt = op.attributes.find("alloc_policy");
              pIt != op.attributes.end()) {
            allocOp->setAttr("metreon.alloc_policy",
                             builder.getStringAttr(pIt->second));
          }
          result = allocOp->getResult(0);
          break;
        }
        case graphir::CallableOperationKind::BorrowView: {
          if (!op.operands.empty()) {
            result = getOperandVal(0);
            if (auto aIt = valueAllocId.find(op.operands[0]);
                aIt != valueAllocId.end()) {
              valueAllocId[id] = aIt->second;
            }
          }
          break;
        }
        case graphir::CallableOperationKind::LoanAcquire:
        case graphir::CallableOperationKind::AsyncIssue: {
          OperationState state(loc, TpuIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr("tpu::enqueue_dma"));
          state.addAttribute("context", ctxSym);
          SmallVector<Attribute> loanedIds;
          for (std::size_t k = 0; k < op.operands.size(); ++k) {
            if (Value v = getOperandVal(k)) state.addOperands(v);
            if (k < 2) {
              if (auto aIt = valueAllocId.find(op.operands[k]);
                  aIt != valueAllocId.end()) {
                loanedIds.push_back(builder.getI64IntegerAttr(aIt->second));
              }
            }
          }
          Operation *dmaOp = builder.create(state);
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : "dma";
          std::string semKey;
          if (op.operands.size() >= 3) {
            if (auto sIt = valueSemKey.find(op.operands[2]);
                sIt != valueSemKey.end()) {
              semKey = sIt->second;
            } else {
              semKey = "sem_" + std::to_string(op.operands[2]);
            }
          }
          const std::string token = semKey.empty() ? life : (life + "::" + semKey);
          dmaOp->setAttr("metreon.loan_acquire_lifetime",
                         builder.getStringAttr(token));
          if (!loanedIds.empty()) {
            dmaOp->setAttr("metreon.loan_alloc_ids",
                           builder.getArrayAttr(loanedIds));
          }
          break;
        }
        case graphir::CallableOperationKind::LoanRelease:
        case graphir::CallableOperationKind::AsyncWait: {
          OperationState state(loc, TpuIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr("tpu::wait_dma"));
          state.addAttribute("context", ctxSym);
          for (std::size_t k = 0; k < op.operands.size(); ++k) {
            if (Value v = getOperandVal(k)) state.addOperands(v);
          }
          Operation *waitOp = builder.create(state);
          const std::string life =
              op.attributes.contains("loan_lifetime")
                  ? op.attributes.at("loan_lifetime")
                  : "";
          std::string semKey;
          if (!op.operands.empty()) {
            if (auto sIt = valueSemKey.find(op.operands[0]);
                sIt != valueSemKey.end()) {
              semKey = sIt->second;
            } else {
              semKey = "sem_" + std::to_string(op.operands[0]);
            }
          }
          std::string releaseKey = life;
          if (!semKey.empty()) {
            releaseKey = life.empty() ? semKey : (life + "::" + semKey);
          }
          waitOp->setAttr("metreon.loan_release_lifetime",
                          builder.getStringAttr(releaseKey));
          break;
        }
        case graphir::CallableOperationKind::Call: {
          if (op.name == "tpu::sem_alloc") {
            OperationState state(loc, TpuIntrinsicOp::getOperationName());
            state.addAttribute("kind", builder.getStringAttr("tpu::sem_alloc"));
            state.addAttribute("context", ctxSym);
            state.addTypes(builder.getIndexType());
            Operation *semOp = builder.create(state);
            valueSemKey[id] = "sem_" + std::to_string(id);
            result = semOp->getResult(0);
            break;
          }
          if (auto fnIt = functions.find(op.name); fnIt != functions.end()) {
            SmallVector<Value> args;
            SmallVector<Attribute> movedIds;
            const auto *decl = *std::find_if(
                callables.begin(), callables.end(),
                [&](const auto *g) { return g->name() == op.name; });
            std::size_t rtIdx = 0;
            for (const auto &p : decl->parameters()) {
              if (p.context || p.isLifetimeEvidence) continue;
              if (rtIdx < op.operands.size()) {
                Value argV = getOperandVal(rtIdx);
                Type paramTy = fnIt->second.getFunctionType().getInput(rtIdx);
                args.push_back(coerceToType(argV, paramTy, loc));
                if (isOwnedTypeString(p.type)) {
                  if (auto aIt = valueAllocId.find(op.operands[rtIdx]);
                      aIt != valueAllocId.end()) {
                    movedIds.push_back(builder.getI64IntegerAttr(aIt->second));
                  }
                }
              }
              ++rtIdx;
            }
            auto call = builder.create<func::CallOp>(loc, fnIt->second, args);
            if (!movedIds.empty()) {
              call->setAttr("metreon.moved_alloc_ids",
                            builder.getArrayAttr(movedIds));
            }
            if (call.getNumResults() == 1) {
              result = call.getResult(0);
              if (isOwnedTypeString(tyStr)) {
                if (auto sp = inferTpuSpaceFromType(tyStr)) {
                  const int64_t aid = nextAllocId++;
                  valueAllocId[id] = aid;
                  call->setAttr("metreon.alloc_id",
                                builder.getI64IntegerAttr(aid));
                  call->setAttr("metreon.alloc_space",
                                builder.getStringAttr(*sp));
                  call->setAttr("metreon.scope_id",
                                builder.getI64IntegerAttr(scopeId));
                  call->setAttr("metreon.elem_bytes",
                                builder.getI64IntegerAttr(1));
                }
              }
            }
            break;
          }
          OperationState state(loc, TpuIntrinsicOp::getOperationName());
          const std::string kind =
              startsWith(op.name, "tpu::") ? op.name : ("tpu::call_" + op.name);
          state.addAttribute("kind", builder.getStringAttr(kind));
          state.addAttribute("context", ctxSym);
          for (std::size_t k = 0; k < op.operands.size(); ++k) {
            if (Value v = getOperandVal(k)) state.addOperands(v);
          }
          Type resTy = lowerType(tyStr, /*allowVoid=*/true);
          if (!isa<NoneType>(resTy)) state.addTypes(resTy);
          Operation *intr = builder.create(state);
          if (intr->getNumResults() == 1) result = intr->getResult(0);
          break;
        }
        default: {
          std::string kind = op.name;
          if (!startsWith(kind, "tpu::")) {
            kind = "tpu::" + (kind.empty() ? std::string("op") : kind);
          }
          OperationState state(loc, TpuIntrinsicOp::getOperationName());
          state.addAttribute("kind", builder.getStringAttr(kind));
          state.addAttribute("context", ctxSym);
          for (std::size_t k = 0; k < op.operands.size(); ++k) {
            if (Value v = getOperandVal(k)) state.addOperands(v);
          }
          Type resTy = lowerType(tyStr, /*allowVoid=*/true);
          if (!isa<NoneType>(resTy)) state.addTypes(resTy);
          Operation *intr = builder.create(state);
          if (intr->getNumResults() == 1) {
            result = intr->getResult(0);
            if (op.kind == graphir::CallableOperationKind::TileSlice &&
                !op.operands.empty()) {
              if (auto aIt = valueAllocId.find(op.operands[0]);
                  aIt != valueAllocId.end()) {
                valueAllocId[id] = aIt->second;
              }
            }
          }
          break;
        }
        }
        if (result) values.emplace(id, result);
      }

      const auto &term = block.terminator;
      currentLoc = term.location;
      Location tLoc = toLoc(currentLoc);
      Operation *termOp = nullptr;
      if (term.kind == graphir::ControlFlowTerminatorKind::Branch) {
        termOp = builder.create<cf::BranchOp>(tLoc, blocks.at(*term.successor));
      } else if (term.kind ==
                 graphir::ControlFlowTerminatorKind::ConditionalBranch) {
        Value cond = values.contains(term.operands.at(0))
                         ? values.at(term.operands.at(0))
                         : emitDefaultConstant(builder.getI1Type(), tLoc);
        cond = coerceToType(cond, builder.getI1Type(), tLoc);
        termOp = builder.create<cf::CondBranchOp>(
            tLoc, cond, blocks.at(*term.successor), ValueRange{},
            blocks.at(*term.falseSuccessor), ValueRange{});
      } else {
        SmallVector<Value> rets;
        SmallVector<Attribute> movedOnReturn;
        const std::string retStr =
            graph.attributes().contains("return_type")
                ? graph.attributes().at("return_type")
                : "void";
        const bool retIsOwned = isOwnedTypeString(retStr);
        Type expectedRetTy = lowerType(retStr, /*allowVoid=*/true);
        if (!isa<NoneType>(expectedRetTy)) {
          if (!term.operands.empty()) {
            const auto rid = term.operands.front();
            if (retIsOwned) {
              if (auto aIt = valueAllocId.find(rid); aIt != valueAllocId.end())
                movedOnReturn.push_back(builder.getI64IntegerAttr(aIt->second));
            }
            Value rv = values.contains(rid)
                           ? values.at(rid)
                           : emitDefaultConstant(expectedRetTy, tLoc);
            rets.push_back(coerceToType(rv, expectedRetTy, tLoc));
          } else {
            rets.push_back(emitDefaultConstant(expectedRetTy, tLoc));
          }
        }
        termOp = builder.create<func::ReturnOp>(tLoc, rets);
        if (!movedOnReturn.empty()) {
          termOp->setAttr("metreon.moved_alloc_ids",
                          builder.getArrayAttr(movedOnReturn));
        }
      }
      if (termOp) {
        SmallVector<Attribute> scopeAttrs;
        for (auto sc : block.scopes) {
          scopeAttrs.push_back(
              builder.getI64IntegerAttr(static_cast<int64_t>(sc)));
        }
        termOp->setAttr("metreon.block_scopes",
                        builder.getArrayAttr(scopeAttrs));
      }
    }
  }

public:
  TPUExecutionLowerer(const graphir::Module &source, MLIRContext &context)
      : source(source), context(context), builder(&context) {
    context.getOrLoadDialect<MetreonDialect>();
    context.getOrLoadDialect<arith::ArithDialect>();
    context.getOrLoadDialect<cf::ControlFlowDialect>();
    context.getOrLoadDialect<func::FuncDialect>();
    context.getOrLoadDialect<memref::MemRefDialect>();
    for (const auto &p : source.procedureGraphs())
      if (isTPUCallable(p)) callables.push_back(&p);
    for (const auto &k : source.kernelGraphs())
      if (isTPUCallable(k)) callables.push_back(&k);
    for (const auto &s : source.stageGraphs())
      if (isTPUCallable(s)) callables.push_back(&s);
    auto decls = importGraphIRContexts(source, context);
    if (succeeded(decls)) output = std::move(*decls);
  }

  FailureOr<OwningOpRef<ModuleOp>> run() {
    if (!output) return failure();
    try {
      declareFunctions();
      for (const auto *g : callables) lowerFunction(*g);
      if (failed(verify(*output))) return failure();
      return std::move(output);
    } catch (const std::exception &err) {
      emitError(toLoc(currentLoc))
          << "TPU MLIR pre-erasure lowering failed: " << err.what();
      return failure();
    }
  }
};

} // namespace

FailureOr<OwningOpRef<ModuleOp>> importAndVerifyTPUExecution(
    const graphir::Module &source, MLIRContext &context,
    const verification::TPUTargetProfile &profile, bool enableArenaPlanning,
    verification::TPUVerificationReport *outReport,
    std::vector<SlabPlanSummary> *outArenaSummaries) {
  // 1. Run pre-erasure GraphIR Gates T1-T4 fail-closed.
  auto report = verification::verifyTPUModule(source, profile);
  if (outReport) *outReport = report;
  if (!report.accepted()) {
    for (const auto &v : report.violations) {
      Location loc = v.location.line > 0
                         ? Location(FileLineColLoc::get(
                               &context, "metreon_tpu", v.location.line,
                               v.location.column))
                         : Location(UnknownLoc::get(&context));
      emitError(loc) << "[" << v.gate << "/" << v.code << "] "
                     << v.callableName << " (" << v.subject
                     << "): " << v.message;
    }
    return failure();
  }

  // 2. Import nominal TPU contexts and lower TPU callables into live CFG MLIR.
  TPUExecutionLowerer lowerer(source, context);
  auto lowered = lowerer.run();
  if (failed(lowered)) return failure();
  OwningOpRef<ModuleOp> module = std::move(*lowered);

  // 3. Run generalized device-side drop & auto-await elaboration (G7).
  if (failed(elaborateMetreonDrops(*module, /*enableEarlyReclamation=*/true))) {
    return failure();
  }

  // 4. Plan 2D-aligned VMEM / SMEM static slabs and certify disjointness +
  //    hard target profile VMEM/SMEM capacity ceilings.
  if (enableArenaPlanning) {
    if (failed(planStaticSlabArenas(*module, outArenaSummaries))) {
      return failure();
    }
    if (failed(verifyStaticSlabDisjointness(
            *module, /*maxGpuSlabBytes=*/std::nullopt,
            /*maxHostSlabBytes=*/std::nullopt,
            static_cast<int64_t>(profile.vmemBytes),
            static_cast<int64_t>(profile.smemBytes)))) {
      return failure();
    }
  }

  if (failed(verify(*module))) return failure();
  return module;
}

} // namespace metreon
