#include "metreon/MLIR/TPULowering.h"

#include "metreon/GraphIR/ControlFlow.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/Import.h"
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/MLIR/MosaicTPUSupport.h"
#include "metreon/MLIR/TPUVerification.h"

#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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

std::optional<int64_t> parseInt(std::string_view s) {
  s = trimSpaces(s);
  if (s.empty()) return std::nullopt;
  int64_t v = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
  return v;
}

Type parseScalarType(MLIRContext *ctx, std::string_view name) {
  name = trimSpaces(name);
  if (name == "bool") return IntegerType::get(ctx, 1);
  if (name == "index") return IndexType::get(ctx);
  if (name == "f16") return Float16Type::get(ctx);
  if (name == "bf16") return BFloat16Type::get(ctx);
  if (name == "f32") return Float32Type::get(ctx);
  if (name == "f64") return Float64Type::get(ctx);
  if (name == "f8e4m3fn") return Float8E4M3FNType::get(ctx);
  if (name == "f8e5m2") return Float8E5M2Type::get(ctx);
  if (name == "i8" || name == "u8") return IntegerType::get(ctx, 8);
  if (name == "i16" || name == "u16") return IntegerType::get(ctx, 16);
  if (name == "i32" || name == "u32") return IntegerType::get(ctx, 32);
  if (name == "i64" || name == "u64") return IntegerType::get(ctx, 64);
  return {};
}

SmallVector<int64_t> parseTileDimsFromType(std::string_view typeStr) {
  SmallVector<int64_t> dims;
  const auto stripped = stripOwnershipAndLifetime(typeStr);
  const auto args = splitTopLevelArgs(stripped);
  for (std::size_t i = 1; i < args.size(); ++i) {
    if (startsWith(args[i], "shape<")) {
      for (const auto &d : splitTopLevelArgs(args[i])) {
        if (auto v = parseInt(d); v && *v > 0) dims.push_back(*v);
      }
    } else if (auto v = parseInt(args[i]); v && *v > 0) {
      dims.push_back(*v);
    }
  }
  return dims;
}

std::optional<tpu::MemorySpace> inferTPUSpace(std::string_view typeStr) {
  const auto base = stripGenerics(stripOwnershipAndLifetime(typeStr));
  if (startsWith(base, "tpu::vmem")) return tpu::MemorySpace::vmem;
  if (startsWith(base, "tpu::smem")) return tpu::MemorySpace::smem;
  if (startsWith(base, "tpu::hbm") || startsWith(base, "tpu::remote_hbm"))
    return tpu::MemorySpace::hbm;
  if (startsWith(base, "tpu::cmem")) return tpu::MemorySpace::cmem;
  return std::nullopt;
}

bool isTPUCallable(const graphir::CallableGraph &callable) {
  if (callable.context() && startsWith(callable.context()->name(), "Tpu::"))
    return true;
  if (auto it = callable.attributes().find("execution_domain");
      it != callable.attributes().end() && it->second == "Tpu") {
    return true;
  }
  return false;
}

// ============================================================================
// Pure-SCF Control Flow Lifting (G8 — zero GPU dialect coupling)
// ============================================================================
LogicalResult liftCFGToPureSCF(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  ctx->getOrLoadDialect<scf::SCFDialect>();
  ctx->getOrLoadDialect<cf::ControlFlowDialect>();

  // Promote rank-0 scalar memref.alloca slots where profitable before lifting.
  auto promoteScalarSlots = [&](func::FuncOp fn) {
    if (fn.isExternal() || fn.getBody().empty()) return;
    SmallVector<PromotableAllocationOpInterface> allocs;
    fn.walk([&](memref::AllocaOp a) {
      if (a.getType().getRank() == 0 && !a.getType().getMemorySpace()) {
        if (auto p = dyn_cast<PromotableAllocationOpInterface>(a.getOperation()))
          allocs.push_back(p);
      }
    });
    if (allocs.empty()) return;
    IRRewriter rewriter(ctx);
    (void)tryToPromoteMemorySlots(allocs, rewriter);
  };

  ControlFlowToSCFTransformation conversion;
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (fn.isExternal() || fn.getBody().empty()) continue;
    promoteScalarSlots(fn);
    if (!fn.getBody().hasOneBlock()) {
      DominanceInfo dom(fn);
      if (failed(transformCFGToSCF(fn.getBody(), conversion, dom))) {
        return fn.emitError("failed to lift TPU CFG to pure structured scf");
      }
    }
  }

  // Run lightweight arith/scf canonicalization and dead-op cleanup.
  RewritePatternSet patterns(ctx);
  scf::WhileOp::getCanonicalizationPatterns(patterns, ctx);
  scf::IfOp::getCanonicalizationPatterns(patterns, ctx);
  scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
  FrozenRewritePatternSet frozen(std::move(patterns));
  PatternApplicator applicator(frozen);
  applicator.applyDefaultCostModel();
  struct LocalRewriter : PatternRewriter {
    explicit LocalRewriter(MLIRContext *c) : PatternRewriter(c) {}
  } rewriter(ctx);

  for (unsigned iter = 0; iter < 10000; ++iter) {
    OperationFolder folder(ctx);
    WalkResult res = module.walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (!op->getNumRegions() && !op->hasAttr("metreon.tpu_soa_resource") &&
          !isa<tpu::SemAllocOp>(op) && isOpTriviallyDead(op)) {
        rewriter.eraseOp(op);
        return WalkResult::interrupt();
      }
      if (!op->getNumRegions() && !op->hasTrait<OpTrait::ConstantLike>() &&
          succeeded(folder.tryToFold(op))) {
        return WalkResult::interrupt();
      }
      if (isa<scf::IfOp, scf::WhileOp, scf::ForOp>(op)) {
        rewriter.setInsertionPoint(op);
        if (succeeded(applicator.matchAndRewrite(op, rewriter)))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (!res.wasInterrupted()) break;
  }

  return success();
}

// ============================================================================
// Stage 3A-TPU Metadata Deserialization for Stage 3B-TPU
// ============================================================================
struct ParsedTPUBank {
  std::string fieldName;
  Type elementType;
  SmallVector<int64_t> tileShape;
  std::string memorySpace;
  bool isDmaSemaphore = false;
  bool isBarrierSemaphore = false;
  bool isDynamicStateTag = false;
  MemRefType memrefType;
};

struct ParsedTPULayout {
  std::string resourceName;
  std::string poolSymbol;
  std::string soaPolicy;
  std::string memorySpace;
  int64_t capacity = 1;
  SmallVector<int64_t> tileShape;
  std::string accumulatorScope;
  std::string accumulatorOp;
  std::vector<ParsedTPUBank> banks;

  const ParsedTPUBank *findBank(StringRef field) const {
    for (const auto &b : banks)
      if (b.fieldName == field) return &b;
    return nullptr;
  }
  const ParsedTPUBank *findDmaSemBank() const {
    for (const auto &b : banks)
      if (b.isDmaSemaphore) return &b;
    return nullptr;
  }
  const ParsedTPUBank *findPrimaryNumericBank() const {
    for (const auto &b : banks) {
      if (!b.isDmaSemaphore && !b.isBarrierSemaphore && !b.isDynamicStateTag &&
          isa<IntegerType, FloatType>(b.elementType)) {
        return &b;
      }
    }
    return nullptr;
  }
  const ParsedTPUBank *findBankBySpace(StringRef sp) const {
    for (const auto &b : banks)
      if (b.memorySpace == sp && !b.isDmaSemaphore && !b.isBarrierSemaphore)
        return &b;
    return nullptr;
  }
};

struct ParsedTPULayoutTable {
  std::vector<ParsedTPULayout> layouts;

  const ParsedTPULayout *findByPool(StringRef pool) const {
    for (const auto &l : layouts)
      if (l.poolSymbol == pool) return &l;
    return nullptr;
  }
  const ParsedTPULayout *findByResource(StringRef res) const {
    for (const auto &l : layouts)
      if (l.resourceName == res) return &l;
    return nullptr;
  }
};

ParsedTPULayoutTable parseTPUSoALayouts(ModuleOp module) {
  ParsedTPULayoutTable table;
  auto arr = module->getAttrOfType<ArrayAttr>("metreon.tpu_soa_layouts");
  if (!arr) return table;
  for (Attribute item : arr) {
    auto d = dyn_cast<DictionaryAttr>(item);
    if (!d) continue;
    ParsedTPULayout lay;
    lay.resourceName = d.getAs<StringAttr>("resource").str();
    lay.poolSymbol = d.getAs<StringAttr>("pool").str();
    lay.soaPolicy = d.getAs<StringAttr>("soa_policy").str();
    lay.memorySpace = d.getAs<StringAttr>("memory_space").str();
    lay.capacity = d.getAs<IntegerAttr>("capacity").getInt();
    if (auto sc = d.getAs<StringAttr>("accumulator_scope"))
      lay.accumulatorScope = sc.str();
    if (auto ao = d.getAs<StringAttr>("accumulator_op"))
      lay.accumulatorOp = ao.str();
    if (auto ts = d.getAs<ArrayAttr>("tile_shape")) {
      for (Attribute a : ts)
        if (auto ia = dyn_cast<IntegerAttr>(a)) lay.tileShape.push_back(ia.getInt());
    }
    if (auto banks = d.getAs<ArrayAttr>("banks")) {
      for (Attribute bAttr : banks) {
        auto bd = dyn_cast<DictionaryAttr>(bAttr);
        if (!bd) continue;
        ParsedTPUBank bank;
        bank.fieldName = bd.getAs<StringAttr>("field").str();
        bank.elementType = bd.getAs<TypeAttr>("element_type").getValue();
        bank.memorySpace = bd.getAs<StringAttr>("memory_space").str();
        bank.isDmaSemaphore = bd.getAs<BoolAttr>("is_dma_semaphore").getValue();
        bank.isBarrierSemaphore =
            bd.getAs<BoolAttr>("is_barrier_semaphore").getValue();
        bank.isDynamicStateTag =
            bd.getAs<BoolAttr>("is_dynamic_state_tag").getValue();
        bank.memrefType =
            cast<MemRefType>(bd.getAs<TypeAttr>("memref_type").getValue());
        if (auto bts = bd.getAs<ArrayAttr>("tile_shape")) {
          for (Attribute a : bts)
            if (auto ia = dyn_cast<IntegerAttr>(a))
              bank.tileShape.push_back(ia.getInt());
        }
        lay.banks.push_back(std::move(bank));
      }
    }
    table.layouts.push_back(std::move(lay));
  }
  return table;
}

// ============================================================================
// Helper Builders for Mosaic `tpu.*` Vector & Accumulator Lowering
// ============================================================================
Value emitZeroConstant(OpBuilder &b, Location loc, Type ty) {
  if (ty.isIndex())
    return b.create<arith::ConstantIndexOp>(loc, 0);
  if (auto it = dyn_cast<IntegerType>(ty))
    return b.create<arith::ConstantIntOp>(loc, 0, it.getWidth());
  if (auto ft = dyn_cast<FloatType>(ty))
    return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, 0.0));
  if (auto vt = dyn_cast<VectorType>(ty)) {
    Value scalar = emitZeroConstant(b, loc, vt.getElementType());
    return b.create<vector::BroadcastOp>(loc, vt, scalar);
  }
  return b.create<arith::ConstantIndexOp>(loc, 0);
}

Value emitAccumulatorIdentity(OpBuilder &b, Location loc, Type elemTy,
                              StringRef accumOp) {
  if (auto ft = dyn_cast<FloatType>(elemTy)) {
    if (accumOp == "mul")
      return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, 1.0));
    if (accumOp == "min") {
      auto inf = APFloat::getInf(ft.getFloatSemantics(), /*Negative=*/false);
      return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, inf));
    }
    if (accumOp == "max") {
      auto ninf = APFloat::getInf(ft.getFloatSemantics(), /*Negative=*/true);
      return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, ninf));
    }
    return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, 0.0));
  }
  if (auto it = dyn_cast<IntegerType>(elemTy)) {
    if (accumOp == "mul")
      return b.create<arith::ConstantIntOp>(loc, 1, it.getWidth());
    if (accumOp == "min") {
      return b.create<arith::ConstantOp>(
          loc, it,
          b.getIntegerAttr(it, APInt::getSignedMaxValue(it.getWidth())));
    }
    if (accumOp == "max") {
      return b.create<arith::ConstantOp>(
          loc, it,
          b.getIntegerAttr(it, APInt::getSignedMinValue(it.getWidth())));
    }
    return b.create<arith::ConstantIntOp>(loc, 0, it.getWidth());
  }
  return emitZeroConstant(b, loc, elemTy);
}

Value emitAccumCombine(OpBuilder &b, Location loc, Value lhs, Value rhs,
                       StringRef accumOp) {
  Type et = lhs.getType();
  if (auto vt = dyn_cast<VectorType>(et)) et = vt.getElementType();
  if (isa<FloatType>(et)) {
    if (accumOp == "mul") return b.create<arith::MulFOp>(loc, lhs, rhs);
    if (accumOp == "min") return b.create<arith::MinimumFOp>(loc, lhs, rhs);
    if (accumOp == "max") return b.create<arith::MaximumFOp>(loc, lhs, rhs);
    return b.create<arith::AddFOp>(loc, lhs, rhs);
  }
  if (accumOp == "mul") return b.create<arith::MulIOp>(loc, lhs, rhs);
  if (accumOp == "min") return b.create<arith::MinSIOp>(loc, lhs, rhs);
  if (accumOp == "max") return b.create<arith::MaxSIOp>(loc, lhs, rhs);
  return b.create<arith::AddIOp>(loc, lhs, rhs);
}

Value coerceScalar(OpBuilder &b, Location loc, Value v, Type target) {
  if (!v) return emitZeroConstant(b, loc, target);
  if (v.getType() == target) return v;
  if (v.getType().isIndex() && isa<IntegerType>(target))
    return b.create<arith::IndexCastOp>(loc, target, v);
  if (isa<IntegerType>(v.getType()) && target.isIndex())
    return b.create<arith::IndexCastOp>(loc, target, v);
  if (auto sI = dyn_cast<IntegerType>(v.getType()),
      dI = dyn_cast<IntegerType>(target);
      sI && dI) {
    if (sI.getWidth() < dI.getWidth())
      return b.create<arith::ExtSIOp>(loc, dI, v);
    return b.create<arith::TruncIOp>(loc, dI, v);
  }
  if (auto sF = dyn_cast<FloatType>(v.getType()),
      dF = dyn_cast<FloatType>(target);
      sF && dF) {
    if (sF.getWidth() < dF.getWidth())
      return b.create<arith::ExtFOp>(loc, dF, v);
    return b.create<arith::TruncFOp>(loc, dF, v);
  }
  if (isa<IntegerType>(v.getType()) && isa<FloatType>(target))
    return b.create<arith::SIToFPOp>(loc, target, v);
  if (isa<FloatType>(v.getType()) && isa<IntegerType>(target))
    return b.create<arith::FPToSIOp>(loc, target, v);
  return emitZeroConstant(b, loc, target);
}

VectorType computeVectorTileTypeForMemRef(MemRefType mr) {
  Type elem = mr.getElementType();
  if (mr.getRank() >= 2 && mr.hasStaticShape()) {
    int64_t r = mr.getDimSize(mr.getRank() - 2);
    int64_t c = mr.getDimSize(mr.getRank() - 1);
    // Cap huge non-tile scratchpads at (8, 128) VREG granularity while preserving
    // canonical MXU/VPU tile shapes (e.g. [8, 128], [128, 128]).
    if (r > 128) r = 8;
    if (c > 128) c = 128;
    return VectorType::get({r, c}, elem);
  }
  if (mr.getRank() == 1 && mr.hasStaticShape() && mr.getDimSize(0) > 0 &&
      mr.getDimSize(0) <= 1024) {
    return VectorType::get({mr.getDimSize(0)}, elem);
  }
  return VectorType::get({1}, elem);
}

SmallVector<Value> computeMemRefIndices(OpBuilder &b, Location loc,
                                        MemRefType mr, Value linearIdx) {
  SmallVector<Value> indices;
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  if (mr.getRank() == 1) {
    indices.push_back(linearIdx ? coerceScalar(b, loc, linearIdx, b.getIndexType())
                                : c0);
    return indices;
  }
  for (int64_t d = 0; d + 2 < mr.getRank(); ++d) indices.push_back(c0);
  if (!linearIdx || matchPattern(linearIdx, m_Zero())) {
    indices.push_back(c0);
    indices.push_back(c0);
    return indices;
  }
  Value idx = coerceScalar(b, loc, linearIdx, b.getIndexType());
  int64_t cols = mr.getDimSize(mr.getRank() - 1);
  if (cols > 0) {
    Value cCols = b.create<arith::ConstantIndexOp>(loc, cols);
    indices.push_back(b.create<arith::DivUIOp>(loc, idx, cCols));
    indices.push_back(b.create<arith::RemUIOp>(loc, idx, cCols));
  } else {
    indices.push_back(c0);
    indices.push_back(idx);
  }
  return indices;
}

// Resolves a `!metreon.resource` handle back to its slot `index` value
// (and optional HBM memref bank values if expanded by Stage 3A-TPU).
struct UnpackedTPUHandle {
  Value slotIdx;
  SmallVector<Value> hbmBanks;
};

UnpackedTPUHandle unpackResourceHandle(Value handle, OpBuilder &b, Location loc) {
  UnpackedTPUHandle out;
  if (!handle) {
    out.slotIdx = b.create<arith::ConstantIndexOp>(loc, 0);
    return out;
  }
  if (handle.getType().isIndex()) {
    out.slotIdx = handle;
    return out;
  }
  if (auto castOp = handle.getDefiningOp<UnrealizedConversionCastOp>()) {
    for (Value in : castOp.getInputs()) {
      if (isa<MemRefType>(in.getType())) out.hbmBanks.push_back(in);
      else if (in.getType().isIndex()) out.slotIdx = in;
    }
    if (!out.slotIdx) out.slotIdx = b.create<arith::ConstantIndexOp>(loc, 0);
    return out;
  }
  auto cast = b.create<UnrealizedConversionCastOp>(loc, b.getIndexType(), handle);
  out.slotIdx = cast.getResult(0);
  return out;
}

// Finds the on-chip `memref.alloca` or `tpu.sem_alloc` bank inside `fn`
// materialized by Stage 3A-TPU for `(resName, fieldName)`.
Value findOnChipSoABank(func::FuncOp fn, StringRef resName,
                        StringRef fieldName) {
  Value found;
  fn.walk([&](Operation *op) {
    if (found) return;
    auto rAttr = op->getAttrOfType<StringAttr>("metreon.tpu_soa_resource");
    auto fAttr = op->getAttrOfType<StringAttr>("metreon.tpu_soa_field");
    if (rAttr && fAttr && rAttr.getValue() == resName &&
        fAttr.getValue() == fieldName && op->getNumResults() == 1) {
      found = op->getResult(0);
    }
  });
  return found;
}

// ============================================================================
// Stage 3B-TPU Lowering Pass Implementation
// ============================================================================
LogicalResult lowerFunctionToMosaicTPU(
    func::FuncOp fn, ModuleOp rootModule,
    const ParsedTPULayoutTable &layouts,
    const std::map<std::string, TransitionDeclOp> &transitionDecls,
    const MosaicTPULoweringOptions &options) {
  if (fn.isExternal() || fn.getBody().empty()) return success();

  MLIRContext *ctx = fn.getContext();
  OpBuilder b(ctx);

  // Track DMA semaphore -> (srcMemRef, dstMemRef) for wait_dma / wait_dma2 lowering.
  llvm::DenseMap<Value, std::pair<Value, Value>> dmaSemTargets;
  std::pair<Value, Value> lastDmaTargets{Value{}, Value{}};
  Value fallbackDmaSem;

  auto getOrAllocFallbackDmaSem = [&](Location loc) -> Value {
    if (fallbackDmaSem) return fallbackDmaSem;
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(&fn.getBody().front());
    auto semTy = MemRefType::get(
        {1}, tpu::DMASemaphoreType::get(ctx), MemRefLayoutAttrInterface{},
        tpu::MemorySpaceAttr::get(ctx, tpu::MemorySpace::semaphore_mem));
    fallbackDmaSem = b.create<tpu::SemAllocOp>(loc, semTy).getResult();
    return fallbackDmaSem;
  };

  auto sliceBankAtSlot = [&](Location loc, Value bank, Value slotIdx) -> Value {
    if (!bank) return {};
    auto mr = cast<MemRefType>(bank.getType());
    SmallVector<Value> idx;
    idx.push_back(coerceScalar(b, loc, slotIdx, b.getIndexType()));
    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    for (int64_t d = 1; d < mr.getRank(); ++d) idx.push_back(c0);
    SmallVector<int64_t> sliceShape;
    if (mr.getRank() == 1) sliceShape.push_back(1);
    else {
      for (int64_t d = 1; d < mr.getRank(); ++d)
        sliceShape.push_back(mr.getDimSize(d));
    }
    auto sliceTy = MemRefType::get(sliceShape, mr.getElementType(),
                                   MemRefLayoutAttrInterface{},
                                   mr.getMemorySpace());
    return b.create<tpu::MemRefSliceOp>(loc, sliceTy, bank, idx).getResult();
  };

  // Phase 1: Lower Stage 3A-TPU resource/transition/accumulator ops.
  SmallVector<Operation *> resourceOps;
  fn.walk([&](Operation *op) {
    if (isa<StateConstructOp, StateExtractOp, StateUpdateOp, ResourceDropOp,
            TransitionOp, AccumulatorInitOp, AccumulatorUpdateOp,
            AccumulatorFinalizeOp>(op)) {
      resourceOps.push_back(op);
    }
  });

  for (Operation *op : resourceOps) {
    b.setInsertionPoint(op);
    Location loc = op->getLoc();

    if (auto sc = dyn_cast<StateConstructOp>(op)) {
      auto rt = dyn_cast<ResourceType>(sc.getResult().getType());
      if (!rt) continue;
      const std::string resName = rt.getState().getRootReference().str();
      const ParsedTPULayout *lay =
          sc.getPoolAttr()
              ? layouts.findByPool(sc.getPoolAttr().getLeafReference())
              : layouts.findByResource(resName);
      if (!lay) continue;

      Value slotIdx = sc.getSlotIndex()
                          ? coerceScalar(b, loc, sc.getSlotIndex(), b.getIndexType())
                          : b.create<arith::ConstantIndexOp>(loc, 0);
      unsigned fieldArg = 0;
      for (const auto &bank : lay->banks) {
        if (bank.isDmaSemaphore || bank.isBarrierSemaphore ||
            bank.isDynamicStateTag) {
          continue;
        }
        if (fieldArg >= sc.getFieldValues().size()) break;
        Value initVal = sc.getFieldValues()[fieldArg++];
        Value bankVal = findOnChipSoABank(fn, lay->resourceName, bank.fieldName);
        if (!bankVal) continue;
        auto bankMr = cast<MemRefType>(bankVal.getType());
        if (bank.tileShape.empty()) {
          Value coerced = coerceScalar(b, loc, initVal, bankMr.getElementType());
          b.create<memref::StoreOp>(loc, coerced, bankVal, ValueRange{slotIdx});
        } else {
          Value tileSlice = sliceBankAtSlot(loc, bankVal, slotIdx);
          auto tileMr = cast<MemRefType>(tileSlice.getType());
          VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
          Value vecVal;
          if (auto initMr = dyn_cast<MemRefType>(initVal.getType())) {
            auto sp = dyn_cast_or_null<tpu::MemorySpaceAttr>(initMr.getMemorySpace());
            if (sp && sp.getValue() == tpu::MemorySpace::hbm) {
              // HBM initializer -> enqueue DMA + wait into the VMEM tile bank!
              Value semVal = getOrAllocFallbackDmaSem(loc);
              b.create<tpu::EnqueueDMAOp>(loc, initVal, tileSlice, semVal,
                                          Value{}, Value{}, Value{},
                                          b.getI32IntegerAttr(0));
              if (options.useWaitDma2) {
                b.create<tpu::WaitDMA2Op>(loc, semVal, initVal, tileSlice,
                                          Value{}, Value{});
              } else {
                b.create<tpu::WaitDMAOp>(loc, semVal, tileSlice);
              }
              continue;
            }
            SmallVector<Value> zIdx(initMr.getRank(),
                                    b.create<arith::ConstantIndexOp>(loc, 0));
            vecVal = b.create<tpu::VectorLoadOp>(loc, vecTy, initVal, zIdx);
          } else {
            Value scalar = coerceScalar(b, loc, initVal, vecTy.getElementType());
            vecVal = b.create<vector::BroadcastOp>(loc, vecTy, scalar);
          }
          SmallVector<Value> zIdx(tileMr.getRank(),
                                  b.create<arith::ConstantIndexOp>(loc, 0));
          b.create<tpu::VectorStoreOp>(loc, vecVal, tileSlice, zIdx);
        }
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, sc.getResult().getType(), slotIdx);
      sc.getResult().replaceAllUsesWith(bridge.getResult(0));
      sc.erase();
      continue;
    }

    if (auto ext = dyn_cast<StateExtractOp>(op)) {
      auto rt = dyn_cast<ResourceType>(ext.getHandle().getType());
      if (!rt) continue;
      const std::string resName = rt.getState().getRootReference().str();
      const ParsedTPULayout *lay = layouts.findByResource(resName);
      if (!lay) continue;
      const ParsedTPUBank *bank = lay->findBank(ext.getFieldName());
      if (!bank) continue;
      UnpackedTPUHandle h = unpackResourceHandle(ext.getHandle(), b, loc);
      Value bankVal = findOnChipSoABank(fn, lay->resourceName, bank->fieldName);
      if (!bankVal && !h.hbmBanks.empty()) bankVal = h.hbmBanks.front();
      if (!bankVal) continue;

      Value extracted;
      if (bank->tileShape.empty()) {
        extracted = b.create<memref::LoadOp>(loc, bankVal, ValueRange{h.slotIdx});
      } else {
        Value tileSlice = sliceBankAtSlot(loc, bankVal, h.slotIdx);
        auto tileMr = cast<MemRefType>(tileSlice.getType());
        if (isa<MemRefType>(ext.getValue().getType())) {
          extracted = tileSlice;
        } else {
          VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
          auto idxs = computeMemRefIndices(b, loc, tileMr, ext.getElementIndex());
          Value vec = b.create<tpu::VectorLoadOp>(loc, vecTy, tileSlice, idxs);
          SmallVector<int64_t> zeroPos(vecTy.getRank(), 0);
          extracted = b.create<vector::ExtractOp>(loc, vec, zeroPos);
        }
      }
      extracted = coerceScalar(b, loc, extracted, ext.getValue().getType());
      ext.getValue().replaceAllUsesWith(extracted);
      ext.erase();
      continue;
    }

    if (auto upd = dyn_cast<StateUpdateOp>(op)) {
      auto rt = dyn_cast<ResourceType>(upd.getHandle().getType());
      if (!rt) continue;
      const std::string resName = rt.getState().getRootReference().str();
      const ParsedTPULayout *lay = layouts.findByResource(resName);
      if (!lay) continue;
      const ParsedTPUBank *bank = lay->findBank(upd.getFieldName());
      if (!bank) continue;
      UnpackedTPUHandle h = unpackResourceHandle(upd.getHandle(), b, loc);
      Value bankVal = findOnChipSoABank(fn, lay->resourceName, bank->fieldName);
      if (!bankVal) continue;

      if (bank->tileShape.empty()) {
        Value v = coerceScalar(b, loc, upd.getValue(), bank->elementType);
        b.create<memref::StoreOp>(loc, v, bankVal, ValueRange{h.slotIdx});
      } else {
        Value tileSlice = sliceBankAtSlot(loc, bankVal, h.slotIdx);
        auto tileMr = cast<MemRefType>(tileSlice.getType());
        VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
        Value scalar = coerceScalar(b, loc, upd.getValue(), vecTy.getElementType());
        Value vec = b.create<vector::BroadcastOp>(loc, vecTy, scalar);
        auto idxs = computeMemRefIndices(b, loc, tileMr, upd.getElementIndex());
        b.create<tpu::VectorStoreOp>(loc, vec, tileSlice, idxs);
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, upd.getUpdated().getType(), h.slotIdx);
      upd.getUpdated().replaceAllUsesWith(bridge.getResult(0));
      upd.erase();
      continue;
    }

    if (auto drop = dyn_cast<ResourceDropOp>(op)) {
      drop.erase();
      continue;
    }

    if (auto accInit = dyn_cast<AccumulatorInitOp>(op)) {
      auto rt = dyn_cast<ResourceType>(accInit.getHandle().getType());
      if (!rt) continue;
      const ParsedTPULayout *lay =
          layouts.findByResource(rt.getState().getRootReference());
      if (!lay) continue;
      const ParsedTPUBank *bank = lay->findPrimaryNumericBank();
      UnpackedTPUHandle h = unpackResourceHandle(accInit.getHandle(), b, loc);
      if (bank) {
        if (Value bankVal =
                findOnChipSoABank(fn, lay->resourceName, bank->fieldName)) {
          Value idVal = emitAccumulatorIdentity(b, loc, bank->elementType,
                                                accInit.getOp());
          if (bank->tileShape.empty()) {
            b.create<memref::StoreOp>(loc, idVal, bankVal, ValueRange{h.slotIdx});
          } else {
            Value tileSlice = sliceBankAtSlot(loc, bankVal, h.slotIdx);
            auto tileMr = cast<MemRefType>(tileSlice.getType());
            VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
            Value vec = b.create<vector::BroadcastOp>(loc, vecTy, idVal);
            SmallVector<Value> zIdx(tileMr.getRank(),
                                    b.create<arith::ConstantIndexOp>(loc, 0));
            b.create<tpu::VectorStoreOp>(loc, vec, tileSlice, zIdx);
          }
        }
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, accInit.getUpdated().getType(), h.slotIdx);
      accInit.getUpdated().replaceAllUsesWith(bridge.getResult(0));
      accInit.erase();
      continue;
    }

    if (auto accUpd = dyn_cast<AccumulatorUpdateOp>(op)) {
      auto rt = dyn_cast<ResourceType>(accUpd.getHandle().getType());
      if (!rt) continue;
      const ParsedTPULayout *lay =
          layouts.findByResource(rt.getState().getRootReference());
      if (!lay) continue;
      const ParsedTPUBank *bank = lay->findPrimaryNumericBank();
      UnpackedTPUHandle h = unpackResourceHandle(accUpd.getHandle(), b, loc);
      const std::string opName =
          lay->accumulatorOp.empty() ? "add" : lay->accumulatorOp;
      if (bank) {
        if (Value bankVal =
                findOnChipSoABank(fn, lay->resourceName, bank->fieldName)) {
          if (bank->tileShape.empty()) {
            Value cur =
                b.create<memref::LoadOp>(loc, bankVal, ValueRange{h.slotIdx});
            Value delta =
                coerceScalar(b, loc, accUpd.getDelta(), bank->elementType);
            Value next = emitAccumCombine(b, loc, cur, delta, opName);
            b.create<memref::StoreOp>(loc, next, bankVal, ValueRange{h.slotIdx});
          } else {
            Value tileSlice = sliceBankAtSlot(loc, bankVal, h.slotIdx);
            auto tileMr = cast<MemRefType>(tileSlice.getType());
            VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
            SmallVector<Value> zIdx(tileMr.getRank(),
                                    b.create<arith::ConstantIndexOp>(loc, 0));
            Value cur =
                b.create<tpu::VectorLoadOp>(loc, vecTy, tileSlice, zIdx);
            Value dScalar =
                coerceScalar(b, loc, accUpd.getDelta(), vecTy.getElementType());
            Value dVec = b.create<vector::BroadcastOp>(loc, vecTy, dScalar);
            Value next = emitAccumCombine(b, loc, cur, dVec, opName);
            b.create<tpu::VectorStoreOp>(loc, next, tileSlice, zIdx);
          }
        }
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, accUpd.getUpdated().getType(), h.slotIdx);
      accUpd.getUpdated().replaceAllUsesWith(bridge.getResult(0));
      accUpd.erase();
      continue;
    }

    if (auto accFin = dyn_cast<AccumulatorFinalizeOp>(op)) {
      auto rt = dyn_cast<ResourceType>(accFin.getHandle().getType());
      if (!rt) continue;
      const ParsedTPULayout *lay =
          layouts.findByResource(rt.getState().getRootReference());
      UnpackedTPUHandle h = unpackResourceHandle(accFin.getHandle(), b, loc);
      if (lay) {
        if (const ParsedTPUBank *bank = lay->findPrimaryNumericBank();
            bank && !bank->tileShape.empty()) {
          if (Value bankVal =
                  findOnChipSoABank(fn, lay->resourceName, bank->fieldName)) {
            // Emit VPU multi-reduction across tile lanes to finalize in-register!
            Value tileSlice = sliceBankAtSlot(loc, bankVal, h.slotIdx);
            auto tileMr = cast<MemRefType>(tileSlice.getType());
            VectorType vecTy = computeVectorTileTypeForMemRef(tileMr);
            SmallVector<Value> zIdx(tileMr.getRank(),
                                    b.create<arith::ConstantIndexOp>(loc, 0));
            Value loaded =
                b.create<tpu::VectorLoadOp>(loc, vecTy, tileSlice, zIdx);
            Value idVal = emitAccumulatorIdentity(b, loc, vecTy.getElementType(),
                                                  accFin.getOp());
            vector::CombiningKind ck = vector::CombiningKind::ADD;
            if (accFin.getOp() == "mul") ck = vector::CombiningKind::MUL;
            else if (accFin.getOp() == "min")
              ck = isa<FloatType>(vecTy.getElementType())
                       ? vector::CombiningKind::MINIMUMF
                       : vector::CombiningKind::MINSI;
            else if (accFin.getOp() == "max")
              ck = isa<FloatType>(vecTy.getElementType())
                       ? vector::CombiningKind::MAXIMUMF
                       : vector::CombiningKind::MAXSI;
            SmallVector<bool> redMask(vecTy.getRank(), true);
            Value reduced = b.create<vector::MultiDimReductionOp>(
                loc, loaded, idVal, redMask, ck);
            Value bcast = b.create<vector::BroadcastOp>(loc, vecTy, reduced);
            b.create<tpu::VectorStoreOp>(loc, bcast, tileSlice, zIdx);
          }
        }
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, accFin.getFinalized().getType(), h.slotIdx);
      accFin.getFinalized().replaceAllUsesWith(bridge.getResult(0));
      accFin.erase();
      continue;
    }

    if (auto tr = dyn_cast<TransitionOp>(op)) {
      const std::string resName =
          tr.getCallee().getRootReference().str();
      const std::string leafName =
          tr.getCallee().getLeafReference().str();
      const std::string fullKey = resName + "::" + leafName;
      auto declIt = transitionDecls.find(fullKey);
      const ParsedTPULayout *lay = layouts.findByResource(resName);
      UnpackedTPUHandle h =
          !tr.getOperands().empty()
              ? unpackResourceHandle(tr.getOperand(0), b, loc)
              : UnpackedTPUHandle{b.create<arith::ConstantIndexOp>(loc, 0), {}};

      std::string implKind;
      TransitionDeclOp decl;
      if (declIt != transitionDecls.end()) {
        decl = declIt->second;
        if (auto impl = decl.getImplementation()) {
          if (auto k = impl->getAs<StringAttr>("kind"))
            implKind = k.getValue().str();
        }
      }

      if (decl && !decl.getBody().empty()) {
        // Inline checked transition body directly.
        IRMapping map;
        Block &bodyBlk = decl.getBody().front();
        for (unsigned i = 0;
             i < bodyBlk.getNumArguments() && i < tr.getNumOperands(); ++i) {
          map.map(bodyBlk.getArgument(i), tr.getOperand(i));
        }
        Value returned;
        for (Operation &bodyOp : bodyBlk) {
          if (auto tret = dyn_cast<TransitionReturnOp>(bodyOp)) {
            returned = map.lookupOrDefault(tret.getSuccessor());
            break;
          }
          b.clone(bodyOp, map);
        }
        if (returned) {
          tr.getSuccessor().replaceAllUsesWith(returned);
        } else {
          auto bridge = b.create<UnrealizedConversionCastOp>(
              loc, tr.getSuccessor().getType(), h.slotIdx);
          tr.getSuccessor().replaceAllUsesWith(bridge.getResult(0));
        }
        tr.erase();
        continue;
      }

      if (lay && (implKind == "tpu_dma_issue" || implKind == "async_copy_issue")) {
        Value srcRef;
        for (unsigned k = 1; k < tr.getNumOperands(); ++k) {
          if (isa<MemRefType>(tr.getOperand(k).getType())) {
            srcRef = tr.getOperand(k);
            break;
          }
        }
        const ParsedTPUBank *dstBank = lay->findBankBySpace("vmem");
        if (!dstBank) dstBank = lay->findPrimaryNumericBank();
        const ParsedTPUBank *semBank = lay->findDmaSemBank();
        Value dstRef =
            dstBank
                ? sliceBankAtSlot(
                      loc, findOnChipSoABank(fn, lay->resourceName, dstBank->fieldName),
                      h.slotIdx)
                : Value{};
        Value semRef =
            semBank
                ? sliceBankAtSlot(
                      loc, findOnChipSoABank(fn, lay->resourceName, semBank->fieldName),
                      h.slotIdx)
                : getOrAllocFallbackDmaSem(loc);
        if (!srcRef && !h.hbmBanks.empty())
          srcRef = sliceBankAtSlot(loc, h.hbmBanks.front(), h.slotIdx);
        if (srcRef && dstRef && semRef) {
          b.create<tpu::EnqueueDMAOp>(loc, srcRef, dstRef, semRef, Value{},
                                      Value{}, Value{}, b.getI32IntegerAttr(0));
          dmaSemTargets[semRef] = {srcRef, dstRef};
          lastDmaTargets = {srcRef, dstRef};
        }
      } else if (lay &&
                 (implKind == "tpu_dma_wait" || implKind == "async_copy_wait")) {
        const ParsedTPUBank *dstBank = lay->findBankBySpace("vmem");
        if (!dstBank) dstBank = lay->findPrimaryNumericBank();
        const ParsedTPUBank *semBank = lay->findDmaSemBank();
        Value dstRef =
            dstBank
                ? sliceBankAtSlot(
                      loc, findOnChipSoABank(fn, lay->resourceName, dstBank->fieldName),
                      h.slotIdx)
                : lastDmaTargets.second;
        Value semRef =
            semBank
                ? sliceBankAtSlot(
                      loc, findOnChipSoABank(fn, lay->resourceName, semBank->fieldName),
                      h.slotIdx)
                : getOrAllocFallbackDmaSem(loc);
        Value srcRef = lastDmaTargets.first ? lastDmaTargets.first : dstRef;
        if (semRef && dstRef) {
          if (options.useWaitDma2) {
            b.create<tpu::WaitDMA2Op>(loc, semRef, srcRef, dstRef, Value{},
                                      Value{});
          } else {
            b.create<tpu::WaitDMAOp>(loc, semRef, dstRef);
          }
        }
      } else if (lay && implKind == "tpu_matmul") {
        if (const ParsedTPUBank *bank = lay->findPrimaryNumericBank();
            bank && !bank->tileShape.empty()) {
          Value tileSlice = sliceBankAtSlot(
              loc, findOnChipSoABank(fn, lay->resourceName, bank->fieldName),
              h.slotIdx);
          auto tileMr = cast<MemRefType>(tileSlice.getType());
          VectorType accTy = computeVectorTileTypeForMemRef(tileMr);
          SmallVector<Value> zIdx(tileMr.getRank(),
                                  b.create<arith::ConstantIndexOp>(loc, 0));
          Value acc = b.create<tpu::VectorLoadOp>(loc, accTy, tileSlice, zIdx);
          auto ddn = tpu::DotDimensionNumbersAttr::get(
              ctx, /*lhs_contracting=*/{1}, /*rhs_contracting=*/{0},
              /*lhs_batch=*/{}, /*rhs_batch=*/{},
              /*output_dim_order=*/{0, 0, 1, 1});
          Value res =
              b.create<tpu::MatmulOp>(loc, accTy, acc, acc, acc, ddn);
          b.create<tpu::VectorStoreOp>(loc, res, tileSlice, zIdx);
        }
      }
      auto bridge = b.create<UnrealizedConversionCastOp>(
          loc, tr.getSuccessor().getType(), h.slotIdx);
      tr.getSuccessor().replaceAllUsesWith(bridge.getResult(0));
      tr.erase();
    }
  }

  // Phase 2: Lower every `metreon.tpu_intrinsic` into verified Mosaic `tpu.*` /
  // `memref` / `vector` / `math` / `arith` operations!
  SmallVector<TpuIntrinsicOp> intrinsics;
  fn.walk([&](TpuIntrinsicOp op) { intrinsics.push_back(op); });

  // Cache last produced MXU vector result per scalar SSA value so a subsequent
  // `vmem_store` of an MXU result can store the full 2D VREG directly!
  llvm::DenseMap<Value, Value> scalarToVectorResult;

  for (TpuIntrinsicOp intr : intrinsics) {
    b.setInsertionPoint(intr);
    Location loc = intr.getLoc();
    const StringRef kind = intr.getKind();

    if (kind == "tpu::alloc_vmem_slab" || kind == "tpu::alloc_smem_slab" ||
        kind == "tpu::alloc_vmem" || kind == "tpu::alloc_smem") {
      auto resMr = cast<MemRefType>(intr.getResult(0).getType());
      Value allocated = b.create<memref::AllocaOp>(loc, resMr);
      intr.getResult(0).replaceAllUsesWith(allocated);
      intr.erase();
      continue;
    }

    if (kind == "tpu::alloc_hbm") {
      auto resMr = cast<MemRefType>(intr.getResult(0).getType());
      SmallVector<Value> dynSizes;
      for (int64_t d = 0; d < resMr.getRank(); ++d) {
        if (resMr.isDynamicDim(d)) {
          Value sz = !intr.getInputs().empty()
                         ? coerceScalar(b, loc, intr.getInputs()[0], b.getIndexType())
                         : b.create<arith::ConstantIndexOp>(loc, 1024);
          dynSizes.push_back(sz);
        }
      }
      Value allocated = b.create<memref::AllocOp>(loc, resMr, dynSizes);
      intr.getResult(0).replaceAllUsesWith(allocated);
      intr.erase();
      continue;
    }

    if (kind == "tpu::vmem_slab_slice" || kind == "tpu::smem_slab_slice") {
      Value slab = intr.getInputs()[0];
      Value byteOff =
          coerceScalar(b, loc, intr.getInputs()[1], b.getIndexType());
      auto dstMr = cast<MemRefType>(intr.getResult(0).getType());
      Value viewed =
          b.create<memref::ViewOp>(loc, dstMr, slab, byteOff, ValueRange{});
      intr.getResult(0).replaceAllUsesWith(viewed);
      intr.erase();
      continue;
    }

    if (kind == "tpu::free_vmem" || kind == "tpu::free_smem" ||
        kind == "tpu::free_hbm") {
      intr.erase();
      continue;
    }

    if (kind == "tpu::sem_alloc") {
      auto semTy = cast<MemRefType>(intr.getResult(0).getType());
      Value sem = b.create<tpu::SemAllocOp>(loc, semTy);
      intr.getResult(0).replaceAllUsesWith(sem);
      intr.erase();
      continue;
    }

    if (kind == "tpu::enqueue_dma") {
      Value src = intr.getInputs()[0];
      Value dst = intr.getInputs()[1];
      Value sem = intr.getInputs().size() >= 3
                      ? intr.getInputs()[2]
                      : getOrAllocFallbackDmaSem(loc);
      b.create<tpu::EnqueueDMAOp>(loc, src, dst, sem, Value{}, Value{}, Value{},
                                  b.getI32IntegerAttr(0));
      dmaSemTargets[sem] = {src, dst};
      lastDmaTargets = {src, dst};
      intr.erase();
      continue;
    }

    if (kind == "tpu::wait_dma") {
      Value sem = !intr.getInputs().empty() ? intr.getInputs()[0]
                                            : getOrAllocFallbackDmaSem(loc);
      Value src = lastDmaTargets.first;
      Value dst = lastDmaTargets.second;
      if (auto it = dmaSemTargets.find(sem); it != dmaSemTargets.end()) {
        src = it->second.first;
        dst = it->second.second;
      }
      if (sem && dst) {
        if (options.useWaitDma2) {
          b.create<tpu::WaitDMA2Op>(loc, sem, src ? src : dst, dst, Value{},
                                    Value{});
        } else {
          b.create<tpu::WaitDMAOp>(loc, sem, dst);
        }
      }
      intr.erase();
      continue;
    }

    if (kind == "tpu::sem_signal" || kind == "tpu::sem_wait") {
      Value sem = intr.getInputs()[0];
      Value amt = coerceScalar(b, loc, intr.getInputs()[1], b.getI32Type());
      if (kind == "tpu::sem_signal") {
        b.create<tpu::SemSignalOp>(loc, sem, amt, Value{}, Value{});
      } else {
        b.create<tpu::SemWaitOp>(loc, sem, amt);
      }
      intr.erase();
      continue;
    }

    if (kind == "tpu::slice") {
      Value base = intr.getInputs()[0];
      auto baseMr = cast<MemRefType>(base.getType());
      auto resMr = cast<MemRefType>(intr.getResult(0).getType());
      SmallVector<Value> idxs;
      for (std::size_t k = 1; k < intr.getInputs().size(); ++k) {
        idxs.push_back(coerceScalar(b, loc, intr.getInputs()[k], b.getIndexType()));
      }
      while (static_cast<int64_t>(idxs.size()) < baseMr.getRank())
        idxs.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
      while (static_cast<int64_t>(idxs.size()) > baseMr.getRank())
        idxs.pop_back();
      Value sliced = b.create<tpu::MemRefSliceOp>(loc, resMr, base, idxs);
      intr.getResult(0).replaceAllUsesWith(sliced);
      intr.erase();
      continue;
    }

    if (kind == "tpu::vmem_load") {
      Value base = intr.getInputs()[0];
      auto baseMr = cast<MemRefType>(base.getType());
      Value linIdx = intr.getInputs().size() >= 2 ? intr.getInputs()[1] : Value{};
      auto idxs = computeMemRefIndices(b, loc, baseMr, linIdx);
      VectorType vecTy = computeVectorTileTypeForMemRef(baseMr);
      Value vec = b.create<tpu::VectorLoadOp>(loc, vecTy, base, idxs);
      Type expectedTy = intr.getResult(0).getType();
      Value outVal = vec;
      if (!isa<VectorType>(expectedTy)) {
        SmallVector<int64_t> zPos(vecTy.getRank(), 0);
        outVal = b.create<vector::ExtractOp>(loc, vec, zPos);
        outVal = coerceScalar(b, loc, outVal, expectedTy);
        scalarToVectorResult[outVal] = vec;
      }
      intr.getResult(0).replaceAllUsesWith(outVal);
      intr.erase();
      continue;
    }

    if (kind == "tpu::vmem_store") {
      Value base = intr.getInputs()[0];
      auto baseMr = cast<MemRefType>(base.getType());
      Value linIdx = intr.getInputs()[1];
      Value val = intr.getInputs()[2];
      auto idxs = computeMemRefIndices(b, loc, baseMr, linIdx);
      VectorType vecTy = computeVectorTileTypeForMemRef(baseMr);
      Value vecToStore;
      if (auto vIt = scalarToVectorResult.find(val);
          vIt != scalarToVectorResult.end() && vIt->second.getType() == vecTy) {
        vecToStore = vIt->second;
      } else if (val.getType() == vecTy) {
        vecToStore = val;
      } else {
        Value s = coerceScalar(b, loc, val, vecTy.getElementType());
        vecToStore = b.create<vector::BroadcastOp>(loc, vecTy, s);
      }
      b.create<tpu::VectorStoreOp>(loc, vecToStore, base, idxs);
      intr.erase();
      continue;
    }

    if (kind == "tpu::smem_load") {
      Value base = intr.getInputs()[0];
      auto baseMr = cast<MemRefType>(base.getType());
      auto idxs = computeMemRefIndices(b, loc, baseMr, intr.getInputs()[1]);
      Value loaded = b.create<memref::LoadOp>(loc, base, idxs);
      loaded = coerceScalar(b, loc, loaded, intr.getResult(0).getType());
      intr.getResult(0).replaceAllUsesWith(loaded);
      intr.erase();
      continue;
    }

    if (kind == "tpu::smem_store") {
      Value base = intr.getInputs()[0];
      auto baseMr = cast<MemRefType>(base.getType());
      auto idxs = computeMemRefIndices(b, loc, baseMr, intr.getInputs()[1]);
      Value val = coerceScalar(b, loc, intr.getInputs()[2], baseMr.getElementType());
      b.create<memref::StoreOp>(loc, val, base, idxs);
      intr.erase();
      continue;
    }

    if (kind == "tpu::matmul") {
      Value lhsOpnd = intr.getInputs()[0];
      Value rhsOpnd = intr.getInputs()[1];
      Value accOpnd = intr.getInputs()[2];

      auto loadAs2DVec = [&](Value v) -> Value {
        if (auto vt = dyn_cast<VectorType>(v.getType()); vt && vt.getRank() >= 2)
          return v;
        if (auto mr = dyn_cast<MemRefType>(v.getType())) {
          VectorType vt = computeVectorTileTypeForMemRef(mr);
          if (vt.getRank() < 2)
            vt = VectorType::get({8, 128}, mr.getElementType());
          SmallVector<Value> zIdx(mr.getRank(),
                                  b.create<arith::ConstantIndexOp>(loc, 0));
          return b.create<tpu::VectorLoadOp>(loc, vt, v, zIdx);
        }
        VectorType vt = VectorType::get({8, 128}, b.getBF16Type());
        Value s = coerceScalar(b, loc, v, b.getBF16Type());
        return b.create<vector::BroadcastOp>(loc, vt, s);
      };

      Value lhsV = loadAs2DVec(lhsOpnd);
      Value rhsV = loadAs2DVec(rhsOpnd);
      auto lhsTy = cast<VectorType>(lhsV.getType());
      auto rhsTy = cast<VectorType>(rhsV.getType());
      const int64_t M = lhsTy.getDimSize(lhsTy.getRank() - 2);
      const int64_t N = rhsTy.getDimSize(rhsTy.getRank() - 1);
      Type accElemTy = b.getF32Type();
      if (auto resTy = intr.getResult(0).getType(); isa<FloatType, IntegerType>(resTy))
        accElemTy = resTy;
      else if (auto resMr = dyn_cast<MemRefType>(intr.getResult(0).getType()))
        accElemTy = resMr.getElementType();
      VectorType accVecTy = VectorType::get({M, N}, accElemTy);

      Value accV;
      if (auto vIt = scalarToVectorResult.find(accOpnd);
          vIt != scalarToVectorResult.end() && vIt->second.getType() == accVecTy) {
        accV = vIt->second;
      } else if (accOpnd.getType() == accVecTy) {
        accV = accOpnd;
      } else if (auto mr = dyn_cast<MemRefType>(accOpnd.getType())) {
        SmallVector<Value> zIdx(mr.getRank(),
                                b.create<arith::ConstantIndexOp>(loc, 0));
        accV = b.create<tpu::VectorLoadOp>(loc, accVecTy, accOpnd, zIdx);
      } else {
        Value s = coerceScalar(b, loc, accOpnd, accElemTy);
        accV = b.create<vector::BroadcastOp>(loc, accVecTy, s);
      }

      auto ddn = tpu::DotDimensionNumbersAttr::get(
          ctx, /*lhs_contracting_dims=*/{1}, /*rhs_contracting_dims=*/{0},
          /*lhs_batch_dims=*/{}, /*rhs_batch_dims=*/{},
          /*output_dim_order=*/{0, 0, 1, 1});
      Value matmulRes =
          b.create<tpu::MatmulOp>(loc, accVecTy, lhsV, rhsV, accV, ddn);

      Type expectedTy = intr.getResult(0).getType();
      Value outVal = matmulRes;
      if (!isa<VectorType>(expectedTy)) {
        outVal = b.create<vector::ExtractOp>(loc, matmulRes, ArrayRef<int64_t>{0, 0});
        outVal = coerceScalar(b, loc, outVal, expectedTy);
        scalarToVectorResult[outVal] = matmulRes;
      }
      intr.getResult(0).replaceAllUsesWith(outVal);
      intr.erase();
      continue;
    }

    if (kind == "tpu::transpose" || kind == "tpu::relayout" ||
        kind == "tpu::rotate" || kind == "tpu::repeat" ||
        kind == "tpu::bitcast_vreg") {
      Value src = intr.getInputs()[0];
      if (auto mr = dyn_cast<MemRefType>(src.getType())) {
        VectorType vt = computeVectorTileTypeForMemRef(mr);
        SmallVector<Value> zIdx(mr.getRank(),
                                b.create<arith::ConstantIndexOp>(loc, 0));
        Value loaded = b.create<tpu::VectorLoadOp>(loc, vt, src, zIdx);
        Value xformed = loaded;
        if (kind == "tpu::transpose") {
          SmallVector<int64_t> perm;
          if (vt.getRank() == 2) perm = {1, 0};
          else perm = {0};
          SmallVector<int64_t> tShape;
          for (int64_t p : perm) tShape.push_back(vt.getDimSize(p));
          VectorType dstVt = VectorType::get(tShape, vt.getElementType());
          xformed = b.create<tpu::TransposeOp>(loc, dstVt, loaded,
                                               b.getDenseI64ArrayAttr(perm));
        } else if (kind == "tpu::relayout") {
          xformed = b.create<tpu::RelayoutOp>(loc, vt, loaded);
        } else if (kind == "tpu::rotate") {
          int32_t amt = 1;
          if (intr.getInputs().size() >= 2) {
            IntegerAttr ca;
            if (matchPattern(intr.getInputs()[1], m_Constant(&ca)))
              amt = static_cast<int32_t>(ca.getInt());
          }
          xformed = b.create<tpu::RotateOp>(
              loc, vt, loaded, b.getSI32IntegerAttr(amt),
              b.getSI32IntegerAttr(0), IntegerAttr{}, IntegerAttr{});
        } else if (kind == "tpu::repeat") {
          xformed = b.create<tpu::RepeatOp>(loc, vt, loaded,
                                            b.getI32IntegerAttr(0),
                                            b.getI32IntegerAttr(1));
        } else if (kind == "tpu::bitcast_vreg") {
          xformed = b.create<tpu::BitcastVregOp>(loc, vt, loaded);
        }
        auto resMr = cast<MemRefType>(intr.getResult(0).getType());
        Value outBuf = b.create<memref::AllocaOp>(loc, resMr);
        SmallVector<Value> outZIdx(resMr.getRank(),
                                   b.create<arith::ConstantIndexOp>(loc, 0));
        if (xformed.getType() == computeVectorTileTypeForMemRef(resMr)) {
          b.create<tpu::VectorStoreOp>(loc, xformed, outBuf, outZIdx);
        } else {
          VectorType outVt = computeVectorTileTypeForMemRef(resMr);
          Value rel = b.create<tpu::RelayoutOp>(loc, outVt, xformed);
          b.create<tpu::VectorStoreOp>(loc, rel, outBuf, outZIdx);
        }
        intr.getResult(0).replaceAllUsesWith(outBuf);
      }
      intr.erase();
      continue;
    }

    if (kind == "tpu::iota") {
      VectorType ivt = VectorType::get({8, 128}, b.getI32Type());
      Value iotaVec = b.create<tpu::IotaOp>(loc, ivt, b.getI32IntegerAttr(0));
      Value elem = b.create<vector::ExtractOp>(loc, iotaVec, ArrayRef<int64_t>{0, 0});
      Value outVal = coerceScalar(b, loc, elem, intr.getResult(0).getType());
      intr.getResult(0).replaceAllUsesWith(outVal);
      intr.erase();
      continue;
    }

    if (kind == "tpu::reduce") {
      Value src = intr.getInputs()[0];
      Type outTy = intr.getResult(0).getType();
      if (auto mr = dyn_cast<MemRefType>(src.getType())) {
        VectorType vt = computeVectorTileTypeForMemRef(mr);
        SmallVector<Value> zIdx(mr.getRank(),
                                b.create<arith::ConstantIndexOp>(loc, 0));
        Value loaded = b.create<tpu::VectorLoadOp>(loc, vt, src, zIdx);
        Value zero = emitZeroConstant(b, loc, vt.getElementType());
        SmallVector<bool> redMask(vt.getRank(), true);
        Value red = b.create<vector::MultiDimReductionOp>(
            loc, loaded, zero, redMask, vector::CombiningKind::ADD);
        red = coerceScalar(b, loc, red, outTy);
        intr.getResult(0).replaceAllUsesWith(red);
      } else {
        intr.getResult(0).replaceAllUsesWith(coerceScalar(b, loc, src, outTy));
      }
      intr.erase();
      continue;
    }

    if (kind == "tpu::exp" || kind == "tpu::rsqrt" || kind == "tpu::tanh") {
      Value in = intr.getInputs()[0];
      Type resTy = intr.getResult(0).getType();
      Value fpIn = coerceScalar(b, loc, in, isa<FloatType>(resTy) ? resTy : b.getF32Type());
      Value res;
      if (kind == "tpu::exp") res = b.create<math::ExpOp>(loc, fpIn);
      else if (kind == "tpu::rsqrt") res = b.create<math::RsqrtOp>(loc, fpIn);
      else res = b.create<math::TanhOp>(loc, fpIn);
      res = coerceScalar(b, loc, res, resTy);
      intr.getResult(0).replaceAllUsesWith(res);
      intr.erase();
      continue;
    }

    return intr.emitOpError("unsupported TPU intrinsic `")
           << kind << "` during Stage 3B-TPU Mosaic lowering";
  }

  // Phase 3: Fuse `MosaicTpuTensorMath`-tagged `a * b + c` into `math.fma`!
  SmallVector<arith::AddFOp> fmaCandidates;
  fn.walk([&](arith::AddFOp add) {
    if (auto tgt = add->getAttrOfType<StringAttr>("metreon.tensor_math_target");
        tgt && tgt.getValue() == "mosaic_tpu") {
      fmaCandidates.push_back(add);
    }
  });
  for (arith::AddFOp add : fmaCandidates) {
    auto mul = add.getLhs().getDefiningOp<arith::MulFOp>();
    if (!mul || !mul->hasOneUse()) continue;
    auto mTgt = mul->getAttrOfType<StringAttr>("metreon.tensor_math_target");
    if (!mTgt || mTgt.getValue() != "mosaic_tpu") continue;
    b.setInsertionPoint(add);
    Value fma = b.create<math::FmaOp>(add.getLoc(), mul.getLhs(), mul.getRhs(),
                                      add.getRhs());
    add.replaceAllUsesWith(fma);
    add.erase();
    mul.erase();
  }

  // Phase 4: Eliminate any residual `builtin.unrealized_conversion_cast` chains.
  SmallVector<UnrealizedConversionCastOp> casts;
  fn.walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
  for (auto it = casts.rbegin(); it != casts.rend(); ++it) {
    UnrealizedConversionCastOp c = *it;
    if (c.use_empty()) {
      c.erase();
      continue;
    }
    if (c.getNumOperands() == 1 && c.getNumResults() == 1 &&
        c.getOperand(0).getType() == c.getResult(0).getType()) {
      c.getResult(0).replaceAllUsesWith(c.getOperand(0));
      c.erase();
      continue;
    }
    if (c.getNumOperands() == 1) {
      if (auto prev = c.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>();
          prev && prev.getOperandTypes() == c.getResultTypes()) {
        c.replaceAllUsesWith(prev.getOperands());
        c.erase();
      }
    }
  }
  // Sweep now-dead casts.
  SmallVector<UnrealizedConversionCastOp> deadCasts;
  fn.walk([&](UnrealizedConversionCastOp c) {
    if (c.use_empty()) deadCasts.push_back(c);
  });
  for (UnrealizedConversionCastOp c : deadCasts) c.erase();

  (void)rootModule;
  return success();
}

// ============================================================================
// Verified GraphIR -> Typed Pre-Erasure TPU MLIR Importer (for Stage 3A+3B)
// ============================================================================
class TPUMosaicPreLoweringImporter {
  const graphir::Module &source;
  const verification::TPUVerificationReport &tpu2Report;
  const MosaicTPULoweringOptions &options;
  MLIRContext &context;
  OpBuilder builder;
  OwningOpRef<ModuleOp> module;

  std::vector<const graphir::CallableGraph *> callables;
  std::map<std::string, func::FuncOp> functions;
  std::map<std::string, std::string> stateOwnerResource;
  std::map<std::string, TransitionDeclOp> transitionDecls;
  std::map<std::string, ResourceOp> resourceOps;
  std::map<std::string, SymbolRefAttr> poolRefs;

  Location toLoc(const SourceLocation &loc) {
    if (loc.line == 0) return UnknownLoc::get(&context);
    return FileLineColLoc::get(&context, source.sourceName(), loc.line,
                               loc.column);
  }

  SymbolRefAttr stateSymbolRef(const std::string &fullState) {
    auto it = stateOwnerResource.find(fullState);
    if (it == stateOwnerResource.end())
      throw std::runtime_error("unknown TPU resource state `" + fullState + "`");
    const std::string &owner = it->second;
    const std::string leaf = fullState.substr(owner.size() + 2);
    return SymbolRefAttr::get(&context, owner,
                              {FlatSymbolRefAttr::get(&context, leaf)});
  }

  SymbolRefAttr transitionSymbolRef(const std::string &fullName) {
    const auto sep = fullName.rfind("::");
    if (sep == std::string::npos)
      throw std::runtime_error("unqualified TPU transition `" + fullName + "`");
    return SymbolRefAttr::get(
        &context, fullName.substr(0, sep),
        {FlatSymbolRefAttr::get(&context, fullName.substr(sep + 2))});
  }

  Type lowerTPUType(const std::string &typeStr, bool allowVoid = false,
                    const std::string &ownerResource = {}) {
    const std::string_view trimmed = trimSpaces(typeStr);
    if (trimmed.empty() || trimmed == "void" || trimmed == "none" ||
        trimmed == "()") {
      return allowVoid ? Type(builder.getNoneType()) : Type(builder.getI64Type());
    }
    const std::string_view stripped = stripOwnershipAndLifetime(trimmed);
    const std::string base(stripGenerics(stripped));

    // Check if `base` is a declared resource state (e.g. `KVCacheSlot::Vacant`).
    std::string stateKey = base;
    if (!ownerResource.empty() &&
        stateOwnerResource.contains(ownerResource + "::" + base)) {
      stateKey = ownerResource + "::" + base;
    }
    if (stateOwnerResource.contains(stateKey)) {
      SmallVector<Attribute> args;
      for (const auto &a : splitTopLevelArgs(stripped)) {
        args.push_back(builder.getDictionaryAttr(
            {builder.getNamedAttr("name", builder.getStringAttr(a)),
             builder.getNamedAttr("arguments", builder.getArrayAttr({}))}));
      }
      return ResourceType::get(&context, stateSymbolRef(stateKey),
                               builder.getArrayAttr(args));
    }

    if (base == "tpu::dma_semaphore") {
      return MemRefType::get(
          {1}, tpu::DMASemaphoreType::get(&context), MemRefLayoutAttrInterface{},
          tpu::MemorySpaceAttr::get(&context, tpu::MemorySpace::semaphore_mem));
    }
    if (base == "tpu::semaphore" || base == "tpu::barrier_semaphore") {
      return MemRefType::get(
          {1}, tpu::SemaphoreType::get(&context), MemRefLayoutAttrInterface{},
          tpu::MemorySpaceAttr::get(&context, tpu::MemorySpace::semaphore_mem));
    }

    if (auto sp = inferTPUSpace(stripped)) {
      const auto args = splitTopLevelArgs(stripped);
      Type elemTy =
          !args.empty() ? parseScalarType(&context, args.front()) : Type{};
      if (!elemTy) elemTy = builder.getF32Type();
      SmallVector<int64_t> dims = parseTileDimsFromType(stripped);
      if (dims.empty()) dims.push_back(ShapedType::kDynamic);
      return MemRefType::get(dims, elemTy, MemRefLayoutAttrInterface{},
                             tpu::MemorySpaceAttr::get(&context, *sp));
    }

    if (Type sc = parseScalarType(&context, base)) return sc;
    return builder.getI64Type();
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
    for (ContextOp c : module->getOps<ContextOp>())
      return FlatSymbolRefAttr::get(&context, c.getSymName());
    return {};
  }

  Value emitLiteral(const std::string &typeStr, const std::string &kind,
                    const std::string &valStr, Location loc) {
    Type ty = lowerTPUType(typeStr);
    if (kind == "boolean" || ty.isInteger(1)) {
      return builder.create<arith::ConstantOp>(
          loc, builder.getI1Type(), builder.getBoolAttr(valStr == "true"));
    }
    if (kind == "integer") {
      const int64_t v = parseInt(valStr).value_or(0);
      if (ty.isIndex()) return builder.create<arith::ConstantIndexOp>(loc, v);
      if (auto it = dyn_cast<IntegerType>(ty))
        return builder.create<arith::ConstantIntOp>(loc, v, it.getWidth());
      if (auto ft = dyn_cast<FloatType>(ty))
        return builder.create<arith::ConstantOp>(
            loc, ft, builder.getFloatAttr(ft, static_cast<double>(v)));
    }
    if (kind == "floating" || kind == "float" || isa<FloatType>(ty)) {
      double d = 0.0;
      try {
        d = std::stod(valStr);
      } catch (...) {
        d = 0.0;
      }
      if (auto ft = dyn_cast<FloatType>(ty))
        return builder.create<arith::ConstantOp>(loc, ft,
                                                 builder.getFloatAttr(ft, d));
    }
    return emitZeroConstant(builder, loc, ty);
  }

  Value emitBinary(const std::string &opKind, Value lhs, Value rhs, Type resTy,
                   const std::map<std::string, std::string> &attrs,
                   Location loc) {
    if (!lhs) lhs = emitZeroConstant(builder, loc, resTy);
    if (!rhs) rhs = emitZeroConstant(builder, loc, lhs.getType());
    if (lhs.getType() != rhs.getType())
      rhs = coerceScalar(builder, loc, rhs, lhs.getType());
    Operation *created = nullptr;
    if (opKind == "&&") {
      created = builder.create<arith::AndIOp>(
          loc, coerceScalar(builder, loc, lhs, builder.getI1Type()),
          coerceScalar(builder, loc, rhs, builder.getI1Type()));
    } else if (opKind == "||") {
      created = builder.create<arith::OrIOp>(
          loc, coerceScalar(builder, loc, lhs, builder.getI1Type()),
          coerceScalar(builder, loc, rhs, builder.getI1Type()));
    } else if (isa<FloatType>(lhs.getType())) {
      if (opKind == "+") created = builder.create<arith::AddFOp>(loc, lhs, rhs);
      else if (opKind == "-")
        created = builder.create<arith::SubFOp>(loc, lhs, rhs);
      else if (opKind == "*")
        created = builder.create<arith::MulFOp>(loc, lhs, rhs);
      else if (opKind == "/")
        created = builder.create<arith::DivFOp>(loc, lhs, rhs);
      else {
        arith::CmpFPredicate p = arith::CmpFPredicate::OEQ;
        if (opKind == "!=") p = arith::CmpFPredicate::UNE;
        else if (opKind == "<") p = arith::CmpFPredicate::OLT;
        else if (opKind == "<=") p = arith::CmpFPredicate::OLE;
        else if (opKind == ">") p = arith::CmpFPredicate::OGT;
        else if (opKind == ">=") p = arith::CmpFPredicate::OGE;
        created = builder.create<arith::CmpFOp>(loc, p, lhs, rhs);
      }
    } else if (isa<IntegerType>(lhs.getType()) || lhs.getType().isIndex()) {
      if (opKind == "+") created = builder.create<arith::AddIOp>(loc, lhs, rhs);
      else if (opKind == "-")
        created = builder.create<arith::SubIOp>(loc, lhs, rhs);
      else if (opKind == "*")
        created = builder.create<arith::MulIOp>(loc, lhs, rhs);
      else if (opKind == "/")
        created = builder.create<arith::DivSIOp>(loc, lhs, rhs);
      else if (opKind == "%")
        created = builder.create<arith::RemSIOp>(loc, lhs, rhs);
      else {
        arith::CmpIPredicate p = arith::CmpIPredicate::eq;
        if (opKind == "!=") p = arith::CmpIPredicate::ne;
        else if (opKind == "<") p = arith::CmpIPredicate::slt;
        else if (opKind == "<=") p = arith::CmpIPredicate::sle;
        else if (opKind == ">") p = arith::CmpIPredicate::sgt;
        else if (opKind == ">=") p = arith::CmpIPredicate::sge;
        created = builder.create<arith::CmpIOp>(loc, p, lhs, rhs);
      }
    }
    if (!created) return emitZeroConstant(builder, loc, resTy);
    if (auto it = attrs.find("tensor_math_target"); it != attrs.end()) {
      created->setAttr("metreon.tensor_math_target",
                       builder.getStringAttr(it->second));
    }
    return created->getResult(0);
  }

  void attachMosaicEntryMetadata(func::FuncOp fn,
                                 const graphir::CallableGraph &graph) {
    fn->setAttr("tpu.schema_version", builder.getStringAttr("mosaic_tpu_v1"));
    fn->setAttr("tpu.target", builder.getStringAttr(options.profile.targetName));
    fn->setAttr("tpu.core_type",
                tpu::CoreTypeAttr::get(&context, tpu::CoreType::tc));

    SmallVector<int64_t> iterBounds;
    if (auto it = graph.attributes().find("tpu_iteration_bounds");
        it != graph.attributes().end() && !it->second.empty()) {
      std::string_view sv = it->second;
      while (!sv.empty()) {
        auto comma = sv.find(',');
        auto tok = comma == std::string_view::npos ? sv : sv.substr(0, comma);
        if (auto v = parseInt(tok)) iterBounds.push_back(*v);
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
      }
    }
    if (iterBounds.empty()) iterBounds.push_back(1);
    fn->setAttr("tpu.iteration_bounds", builder.getDenseI64ArrayAttr(iterBounds));

    SmallVector<Attribute> sems;
    if (auto it = graph.attributes().find("tpu_dimension_semantics");
        it != graph.attributes().end() && !it->second.empty()) {
      std::string_view sv = it->second;
      while (!sv.empty()) {
        auto comma = sv.find(',');
        auto tok = trimSpaces(comma == std::string_view::npos ? sv
                                                              : sv.substr(0, comma));
        const auto sem = (tok == "arbitrary")
                             ? tpu::DimensionSemantics::arbitrary
                             : tpu::DimensionSemantics::parallel;
        sems.push_back(tpu::DimensionSemanticsAttr::get(&context, sem));
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
      }
    }
    while (sems.size() < iterBounds.size()) {
      sems.push_back(tpu::DimensionSemanticsAttr::get(
          &context, tpu::DimensionSemantics::parallel));
    }
    fn->setAttr("tpu.dimension_semantics", builder.getArrayAttr(sems));

    // Index runtime parameter positions & directions (`view` -> "in", `mut_view` -> "out").
    std::map<std::string, unsigned> paramIndexByName;
    std::map<std::string, std::string> paramDirByName;
    std::map<std::string, MemRefType> paramHbmTypeByName;
    unsigned runtimeIdx = 0;
    for (const auto &p : graph.parameters()) {
      if (p.context || p.isLifetimeEvidence) continue;
      paramIndexByName[p.name] = runtimeIdx;
      const auto trimmed = trimSpaces(p.type);
      if (startsWith(trimmed, "mut_view")) paramDirByName[p.name] = "out";
      else if (startsWith(trimmed, "view")) paramDirByName[p.name] = "in";
      else paramDirByName[p.name] = "inout";
      if (auto mr = dyn_cast<MemRefType>(fn.getFunctionType().getInput(runtimeIdx))) {
        if (auto sp = dyn_cast_or_null<tpu::MemorySpaceAttr>(mr.getMemorySpace());
            sp && sp.getValue() == tpu::MemorySpace::hbm) {
          paramHbmTypeByName[p.name] = mr;
        }
      }
      ++runtimeIdx;
    }

    auto makeTransformIndices = [&](unsigned memrefRank) -> AffineMapAttr {
      const unsigned gRank = std::max(1u, static_cast<unsigned>(iterBounds.size()));
      SmallVector<AffineExpr> exprs;
      for (unsigned r = 0; r < memrefRank; ++r) {
        if (r < gRank) exprs.push_back(getAffineDimExpr(r, &context));
        else exprs.push_back(getAffineConstantExpr(0, &context));
      }
      return AffineMapAttr::get(AffineMap::get(gRank, 0, exprs, &context));
    };

    SmallVector<Attribute> windows;
    std::set<std::string> coveredArgs;
    if (auto it = graph.attributes().find("tpu_window_params");
        it != graph.attributes().end() && !it->second.empty()) {
      // Parse `"lhs:[128,128], rhs:[128,128]"` into structured `BlockSpec` dicts.
      std::string_view sv = it->second;
      std::size_t pos = 0;
      while (pos < sv.size()) {
        while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == ',')) ++pos;
        auto colon = sv.find(':', pos);
        if (colon == std::string_view::npos) break;
        std::string_view argName = trimSpaces(sv.substr(pos, colon - pos));
        auto open = sv.find('[', colon);
        auto close = sv.find(']', open);
        if (open == std::string_view::npos || close == std::string_view::npos)
          break;
        SmallVector<int64_t> wDims;
        std::string_view inside = sv.substr(open + 1, close - open - 1);
        while (!inside.empty()) {
          auto c = inside.find(',');
          auto tok = c == std::string_view::npos ? inside : inside.substr(0, c);
          if (auto v = parseInt(tok)) wDims.push_back(*v);
          if (c == std::string_view::npos) break;
          inside.remove_prefix(c + 1);
        }
        const std::string argStr(argName);
        coveredArgs.insert(argStr);
        const unsigned argIdx =
            paramIndexByName.contains(argStr) ? paramIndexByName.at(argStr) : 0u;
        const std::string dir =
            paramDirByName.contains(argStr) ? paramDirByName.at(argStr) : "inout";
        const unsigned mrRank =
            paramHbmTypeByName.contains(argStr)
                ? static_cast<unsigned>(paramHbmTypeByName.at(argStr).getRank())
                : static_cast<unsigned>(std::max<std::size_t>(1, wDims.size()));
        windows.push_back(builder.getDictionaryAttr({
            builder.getNamedAttr("arg", builder.getStringAttr(argStr)),
            builder.getNamedAttr("arg_index", builder.getI64IntegerAttr(argIdx)),
            builder.getNamedAttr("direction", builder.getStringAttr(dir)),
            builder.getNamedAttr("window_bounds",
                                 builder.getDenseI64ArrayAttr(wDims)),
            builder.getNamedAttr("transform_indices",
                                 makeTransformIndices(mrRank))}));
        pos = close + 1;
      }
    }
    // Auto-derive `BlockSpec` window entries for any remaining HBM parameters.
    for (const auto &p : graph.parameters()) {
      if (p.context || p.isLifetimeEvidence) continue;
      if (coveredArgs.contains(p.name) || !paramHbmTypeByName.contains(p.name))
        continue;
      MemRefType mr = paramHbmTypeByName.at(p.name);
      SmallVector<int64_t> wDims;
      for (int64_t r = 0; r < mr.getRank(); ++r) {
        const int64_t d = mr.getDimSize(r);
        wDims.push_back(d > 0 ? d : (r == mr.getRank() - 1 ? 128 : 8));
      }
      windows.push_back(builder.getDictionaryAttr({
          builder.getNamedAttr("arg", builder.getStringAttr(p.name)),
          builder.getNamedAttr(
              "arg_index", builder.getI64IntegerAttr(paramIndexByName.at(p.name))),
          builder.getNamedAttr("direction",
                               builder.getStringAttr(paramDirByName.at(p.name))),
          builder.getNamedAttr("window_bounds",
                               builder.getDenseI64ArrayAttr(wDims)),
          builder.getNamedAttr(
              "transform_indices",
              makeTransformIndices(static_cast<unsigned>(mr.getRank())))}));
    }
    if (!windows.empty())
      fn->setAttr("tpu.window_params", builder.getArrayAttr(windows));
  }

  void lowerCallableBody(const graphir::CallableGraph &graph) {
    func::FuncOp fn = functions.at(graph.name());
    Block *entry = fn.addEntryBlock();
    builder.setInsertionPointToStart(entry);

    // Prepare TPU-2 static VMEM / SMEM slab plan for this callable (if >= 2
    // non-escaping tiles share a space).
    const verification::TPUCallableArenaPlan *arenaPlan = nullptr;
    for (const auto &ap : tpu2Report.arenaPlans) {
      if (ap.callableName == graph.name()) {
        arenaPlan = &ap;
        break;
      }
    }
    std::map<std::string, const verification::TPUArenaMemberPlan *> vmemMembers;
    std::map<std::string, const verification::TPUArenaMemberPlan *> smemMembers;
    if (arenaPlan && options.enableArenaPlanning) {
      for (const auto &m : arenaPlan->members) {
        if (m.memorySpace == "tpu::vmem") vmemMembers[m.bufferName] = &m;
        else if (m.memorySpace == "tpu::smem") smemMembers[m.bufferName] = &m;
      }
    }
    Value vmemSlabHandle, smemSlabHandle;
    const SymbolRefAttr fnCtxSym = resolveContextRef({}, {}, graph);
    if (arenaPlan && vmemMembers.size() >= 2 &&
        arenaPlan->dynamicPeakVmemBytes > 0) {
      auto slabTy = MemRefType::get(
          {static_cast<int64_t>(arenaPlan->dynamicPeakVmemBytes)},
          builder.getIntegerType(8), MemRefLayoutAttrInterface{},
          tpu::MemorySpaceAttr::get(&context, tpu::MemorySpace::vmem));
      OperationState st(toLoc(graph.location()),
                        TpuIntrinsicOp::getOperationName());
      st.addAttribute("kind", builder.getStringAttr("tpu::alloc_vmem_slab"));
      st.addAttribute("context", fnCtxSym);
      st.addTypes(slabTy);
      Operation *slabOp = builder.create(st);
      slabOp->setAttr("metreon.is_static_slab", builder.getUnitAttr());
      slabOp->setAttr("metreon.slab_peak_bytes",
                      builder.getI64IntegerAttr(
                          static_cast<int64_t>(arenaPlan->dynamicPeakVmemBytes)));
      slabOp->setAttr("metreon.slab_naive_bytes",
                      builder.getI64IntegerAttr(
                          static_cast<int64_t>(arenaPlan->dynamicNaiveVmemBytes)));
      vmemSlabHandle = slabOp->getResult(0);
    }
    if (arenaPlan && smemMembers.size() >= 2 &&
        arenaPlan->dynamicPeakSmemBytes > 0) {
      auto slabTy = MemRefType::get(
          {static_cast<int64_t>(arenaPlan->dynamicPeakSmemBytes)},
          builder.getIntegerType(8), MemRefLayoutAttrInterface{},
          tpu::MemorySpaceAttr::get(&context, tpu::MemorySpace::smem));
      OperationState st(toLoc(graph.location()),
                        TpuIntrinsicOp::getOperationName());
      st.addAttribute("kind", builder.getStringAttr("tpu::alloc_smem_slab"));
      st.addAttribute("context", fnCtxSym);
      st.addTypes(slabTy);
      Operation *slabOp = builder.create(st);
      slabOp->setAttr("metreon.is_static_slab", builder.getUnitAttr());
      smemSlabHandle = slabOp->getResult(0);
    }

    // Also map `allocOp.id` -> variable display name (so we match `arenaPlan->members`).
    std::map<graphir::CallableValueId, std::string> allocVarName;
    graphir::walkCallableOperations(graph.body(), [&](const auto &op) {
      if (op.kind == graphir::CallableOperationKind::Variable &&
          !op.operands.empty() && !op.name.empty()) {
        allocVarName[op.operands[0]] = op.name;
      }
    });

    // Build CFG from `graph` (with GraphIR TPU auto-awaits materialized on
    // every `auto_await` `@exec` scope exit, early return, and Class 2 abort unwind!).
    std::map<graphir::CallableValueId, Value> values, mutableSlots;
    std::map<graphir::CallableValueId, std::string> valueTypes;
    unsigned argIdx = 0;
    for (const auto &p : graph.parameters()) {
      if (p.context || p.isLifetimeEvidence) continue;
      if (p.id) {
        values[*p.id] = entry->getArgument(argIdx);
        valueTypes[*p.id] = p.type;
      }
      ++argIdx;
    }

    // Track enclosing `auto_await` scopes so early returns & abortive exits emit
    // deterministic `tpu::wait_dma` right before exiting!
    struct ActiveAutoAwait {
      std::string lifetime;
      SymbolRefAttr ctxSym;
      bool dmaIssued = false;
      bool dmaWaited = false;
    };
    std::vector<ActiveAutoAwait> autoAwaitStack;

    // Detect whether a block/op-list can be lowered directly to pure `scf`
    // (`For` -> `scf.for`, `If` -> `scf.if`, `While` -> `scf.while`) — which
    // gives crisp, idiomatic `scf.for` loops!
    // Pre-allocate scalar slots for mutable scalar variables so mutations inside
    // `scf.if` / `scf.for` / `scf.while` work seamlessly (and Mem2Reg / SCF
    // canonicalization promotes them cleanly).
    auto isMutableScalar = [&](const graphir::CallableOperation &op) {
      if (op.kind != graphir::CallableOperationKind::Variable) return false;
      auto mIt = op.attributes.find("mutable");
      if (mIt == op.attributes.end() || mIt->second != "true") return false;
      auto tIt = op.attributes.find("type");
      if (tIt == op.attributes.end()) return false;
      if (inferTPUSpace(tIt->second)) return false;
      Type lowered = lowerTPUType(tIt->second);
      return isa<IntegerType, FloatType, IndexType>(lowered);
    };

    graphir::walkCallableOperations(graph.body(), [&](const auto &op) {
      if (isMutableScalar(op)) {
        Type t = lowerTPUType(op.attributes.at("type"));
        auto slot = builder.create<memref::AllocaOp>(toLoc(op.location),
                                                     MemRefType::get({}, t));
        mutableSlots[op.id] = slot;
        valueTypes[op.id] = op.attributes.at("type");
      }
    });

    // If the function has early returns inside branches (such as Class 2
    // abortive handler lowering), allocate a single-return slot + returned flag
    // so the ENTIRE function lowers cleanly to pure structured `scf` with a
    // single `func.return` at the end (ZERO `cf.br`/`cf.cond_br`)!
    const std::string retTypeStr =
        graph.attributes().contains("return_type")
            ? graph.attributes().at("return_type")
            : "void";
    Type retTy = lowerTPUType(retTypeStr, /*allowVoid=*/true);
    const bool hasReturnVal = !isa<NoneType>(retTy);

    unsigned returnCount = 0;
    graphir::walkCallableOperations(graph.body(), [&](const auto &op) {
      if (op.kind == graphir::CallableOperationKind::Return) ++returnCount;
    });
    const bool useSingleExitReturn = (returnCount > 1);
    Value returnSlot;
    if (useSingleExitReturn && hasReturnVal) {
      returnSlot = builder.create<memref::AllocaOp>(
          toLoc(graph.location()), MemRefType::get({}, retTy));
      builder.create<memref::StoreOp>(
          toLoc(graph.location()),
          emitZeroConstant(builder, toLoc(graph.location()), retTy), returnSlot,
          ValueRange{});
    }

    bool emittedDirectReturn = false;

    std::function<void(const std::vector<graphir::CallableOperation> &,
                       const graphir::ContextMetadataRef &, bool)>
        lowerOps = [&](const std::vector<graphir::CallableOperation> &ops,
                       const graphir::ContextMetadataRef &ambient,
                       bool inSubRegion) {
          for (const auto &op : ops) {
            const Location loc = toLoc(op.location);
            const auto eff = op.kind == graphir::CallableOperationKind::ContextRegion
                                 ? op.context
                                 : (op.context ? op.context : ambient);
            const SymbolRefAttr ctxSym = resolveContextRef(op.context, eff, graph);
            const std::string tyStr =
                op.attributes.contains("type") ? op.attributes.at("type") : "void";
            valueTypes[op.id] = tyStr;

            auto getOpnd = [&](std::size_t idx) -> Value {
              if (idx >= op.operands.size()) return Value{};
              const auto oid = op.operands[idx];
              if (auto vIt = values.find(oid); vIt != values.end())
                return vIt->second;
              if (auto sIt = mutableSlots.find(oid); sIt != mutableSlots.end())
                return builder.create<memref::LoadOp>(loc, sIt->second,
                                                      ValueRange{});
              return Value{};
            };

            auto emitAutoAwaitUnwinds = [&](std::size_t depthToPop) {
              for (std::size_t r = autoAwaitStack.size();
                   r > autoAwaitStack.size() - depthToPop; --r) {
                auto &aa = autoAwaitStack[r - 1];
                if (aa.dmaIssued && !aa.dmaWaited) {
                  OperationState st(loc, TpuIntrinsicOp::getOperationName());
                  st.addAttribute("kind", builder.getStringAttr("tpu::wait_dma"));
                  st.addAttribute("context", aa.ctxSym);
                  Operation *w = builder.create(st);
                  w->setAttr("metreon.auto_await", builder.getUnitAttr());
                  w->setAttr("metreon.loan_release_lifetime",
                             builder.getStringAttr(aa.lifetime));
                }
              }
            };

            switch (op.kind) {
            case graphir::CallableOperationKind::Block:
            case graphir::CallableOperationKind::ContextRegion: {
              lowerOps(op.body, eff, inSubRegion);
              break;
            }
            case graphir::CallableOperationKind::LifetimeScope: {
              const bool isAutoAwait =
                  op.attributes.contains("auto_await") &&
                  op.attributes.at("auto_await") == "true";
              const std::string life =
                  op.attributes.contains("lifetime") ? op.attributes.at("lifetime")
                                                     : op.name;
              if (isAutoAwait) {
                autoAwaitStack.push_back(
                    ActiveAutoAwait{life, ctxSym, false, false});
              }
              lowerOps(op.body, eff, inSubRegion);
              if (isAutoAwait) {
                emitAutoAwaitUnwinds(1);
                autoAwaitStack.pop_back();
              }
              break;
            }
            case graphir::CallableOperationKind::Literal: {
              const std::string k =
                  op.attributes.contains("kind") ? op.attributes.at("kind")
                                                 : "integer";
              const std::string v =
                  op.attributes.contains("value") ? op.attributes.at("value")
                                                  : "0";
              values[op.id] = emitLiteral(tyStr, k, v, loc);
              break;
            }
            case graphir::CallableOperationKind::Variable: {
              Value initVal;
              if (!op.operands.empty()) {
                initVal = getOpnd(0);
              } else if (op.attributes.contains("initialized") &&
                         op.attributes.at("initialized") == "true") {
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
              if (mutableSlots.contains(op.id)) {
                Value slot = mutableSlots.at(op.id);
                Type elemTy = cast<MemRefType>(slot.getType()).getElementType();
                if (!initVal) initVal = emitZeroConstant(builder, loc, elemTy);
                builder.create<memref::StoreOp>(
                    loc, coerceScalar(builder, loc, initVal, elemTy), slot,
                    ValueRange{});
              } else if (initVal) {
                values[op.id] = initVal;
              } else {
                values[op.id] =
                    emitZeroConstant(builder, loc, lowerTPUType(tyStr));
              }
              break;
            }
            case graphir::CallableOperationKind::Load: {
              if (!op.operands.empty()) {
                if (auto sIt = mutableSlots.find(op.operands[0]);
                    sIt != mutableSlots.end()) {
                  values[op.id] = builder.create<memref::LoadOp>(
                      loc, sIt->second, ValueRange{});
                } else {
                  values[op.id] = getOpnd(0);
                }
              }
              break;
            }
            case graphir::CallableOperationKind::Assign: {
              if (op.operands.size() >= 2) {
                if (auto sIt = mutableSlots.find(op.operands[0]);
                    sIt != mutableSlots.end()) {
                  Type elemTy =
                      cast<MemRefType>(sIt->second.getType()).getElementType();
                  Value rhs = coerceScalar(builder, loc, getOpnd(1), elemTy);
                  builder.create<memref::StoreOp>(loc, rhs, sIt->second,
                                                  ValueRange{});
                }
              }
              break;
            }
            case graphir::CallableOperationKind::Binary: {
              const std::string binOp =
                  op.attributes.contains("operator") ? op.attributes.at("operator")
                                                     : "+";
              values[op.id] = emitBinary(binOp, getOpnd(0), getOpnd(1),
                                         lowerTPUType(tyStr), op.attributes, loc);
              break;
            }
            case graphir::CallableOperationKind::Unary: {
              const std::string uOp =
                  op.attributes.contains("operator") ? op.attributes.at("operator")
                                                     : "+";
              Value v = getOpnd(0);
              if (uOp == "!") {
                Value bVal = coerceScalar(builder, loc, v, builder.getI1Type());
                Value cTrue = builder.create<arith::ConstantOp>(
                    loc, builder.getI1Type(), builder.getBoolAttr(true));
                values[op.id] = builder.create<arith::XOrIOp>(loc, bVal, cTrue);
              } else if (uOp == "-" && v && isa<FloatType>(v.getType())) {
                values[op.id] = builder.create<arith::NegFOp>(loc, v);
              } else if (uOp == "-" && v &&
                         (isa<IntegerType>(v.getType()) ||
                          v.getType().isIndex())) {
                values[op.id] = builder.create<arith::SubIOp>(
                    loc, emitZeroConstant(builder, loc, v.getType()), v);
              } else {
                values[op.id] = v;
              }
              break;
            }
            case graphir::CallableOperationKind::If: {
              lowerOps(op.condition, eff, true);
              Value cond =
                  !op.operands.empty()
                      ? coerceScalar(builder, loc, getOpnd(0), builder.getI1Type())
                      : builder.create<arith::ConstantOp>(
                            loc, builder.getI1Type(), builder.getBoolAttr(true));
              const bool hasElse = !op.alternative.empty();
              auto ifOp = builder.create<scf::IfOp>(loc, cond, hasElse);
              {
                OpBuilder::InsertionGuard g(builder);
                builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
                auto savedAwait = autoAwaitStack;
                lowerOps(op.body, eff, true);
                autoAwaitStack = savedAwait;
              }
              if (hasElse) {
                OpBuilder::InsertionGuard g(builder);
                builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
                auto savedAwait = autoAwaitStack;
                lowerOps(op.alternative, eff, true);
                autoAwaitStack = savedAwait;
              }
              break;
            }
            case graphir::CallableOperationKind::For: {
              // Lower counted range `for<@cx: tpu_loop> (T i) in lb..ub` directly
              // to clean `scf.for`!
              lowerOps(op.initialization, eff, true);
              Value lb, ub;
              std::optional<graphir::CallableValueId> ivVarId;
              if (op.attributes.contains("iteration_kind") &&
                  op.attributes.at("iteration_kind") == "range" &&
                  !op.initialization.empty() &&
                  op.initialization.back().kind ==
                      graphir::CallableOperationKind::Variable &&
                  !op.initialization.back().operands.empty()) {
                const auto &initVar = op.initialization.back();
                ivVarId = initVar.id;
                if (values.contains(initVar.operands[0]))
                  lb = values.at(initVar.operands[0]);
                for (const auto &cop : op.condition) {
                  if (cop.kind == graphir::CallableOperationKind::Binary &&
                      cop.attributes.contains("operator") &&
                      cop.attributes.at("operator") == "<" &&
                      cop.operands.size() == 2) {
                    if (values.contains(cop.operands[1]))
                      ub = values.at(cop.operands[1]);
                  }
                }
              }

              if (ivVarId && lb && ub) {
                Value lbIdx = coerceScalar(builder, loc, lb, builder.getIndexType());
                Value ubIdx = coerceScalar(builder, loc, ub, builder.getIndexType());
                Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
                auto forOp = builder.create<scf::ForOp>(loc, lbIdx, ubIdx, c1);
                OpBuilder::InsertionGuard g(builder);
                builder.setInsertionPointToStart(forOp.getBody());
                if (auto sIt = mutableSlots.find(*ivVarId);
                    sIt != mutableSlots.end()) {
                  Type ivTy =
                      cast<MemRefType>(sIt->second.getType()).getElementType();
                  builder.create<memref::StoreOp>(
                      loc, coerceScalar(builder, loc, forOp.getInductionVar(), ivTy),
                      sIt->second, ValueRange{});
                } else {
                  values[*ivVarId] = forOp.getInductionVar();
                }
                lowerOps(op.body, eff, true);
              } else {
                // General fallback: pure `scf.while` (still zero `cf`!).
                auto whileOp =
                    builder.create<scf::WhileOp>(loc, TypeRange{}, ValueRange{});
                {
                  OpBuilder::InsertionGuard g(builder);
                  Block *beforeBlk = builder.createBlock(&whileOp.getBefore());
                  builder.setInsertionPointToStart(beforeBlk);
                  lowerOps(op.condition, eff, true);
                  Value cond =
                      !op.operands.empty()
                          ? coerceScalar(builder, loc, getOpnd(0),
                                         builder.getI1Type())
                          : builder.create<arith::ConstantOp>(
                                loc, builder.getI1Type(),
                                builder.getBoolAttr(false));
                  builder.create<scf::ConditionOp>(loc, cond, ValueRange{});
                }
                {
                  OpBuilder::InsertionGuard g(builder);
                  Block *afterBlk = builder.createBlock(&whileOp.getAfter());
                  builder.setInsertionPointToStart(afterBlk);
                  lowerOps(op.body, eff, true);
                  lowerOps(op.step, eff, true);
                  builder.create<scf::YieldOp>(loc);
                }
              }
              break;
            }
            case graphir::CallableOperationKind::While:
            case graphir::CallableOperationKind::Until:
            case graphir::CallableOperationKind::Loop: {
              lowerOps(op.initialization, eff, true);
              auto whileOp =
                  builder.create<scf::WhileOp>(loc, TypeRange{}, ValueRange{});
              {
                OpBuilder::InsertionGuard g(builder);
                Block *beforeBlk = builder.createBlock(&whileOp.getBefore());
                builder.setInsertionPointToStart(beforeBlk);
                lowerOps(op.condition, eff, true);
                Value cond =
                    !op.operands.empty()
                        ? coerceScalar(builder, loc, getOpnd(0),
                                       builder.getI1Type())
                        : builder.create<arith::ConstantOp>(
                              loc, builder.getI1Type(),
                              builder.getBoolAttr(true));
                if (op.kind == graphir::CallableOperationKind::Until) {
                  Value cTrue = builder.create<arith::ConstantOp>(
                      loc, builder.getI1Type(), builder.getBoolAttr(true));
                  cond = builder.create<arith::XOrIOp>(loc, cond, cTrue);
                }
                builder.create<scf::ConditionOp>(loc, cond, ValueRange{});
              }
              {
                OpBuilder::InsertionGuard g(builder);
                Block *afterBlk = builder.createBlock(&whileOp.getAfter());
                builder.setInsertionPointToStart(afterBlk);
                lowerOps(op.body, eff, true);
                lowerOps(op.step, eff, true);
                builder.create<scf::YieldOp>(loc);
              }
              break;
            }
            case graphir::CallableOperationKind::Alloc: {
              Type resTy = lowerTPUType(tyStr);
              const std::string varName =
                  allocVarName.contains(op.id) ? allocVarName.at(op.id) : "";
              const auto sp = inferTPUSpace(tyStr);

              // Check if this VMEM/SMEM tile is packed into TPU-2's static slab!
              if (sp && *sp == tpu::MemorySpace::vmem && vmemSlabHandle &&
                  vmemMembers.contains(varName)) {
                const auto *m = vmemMembers.at(varName);
                Value offVal = builder.create<arith::ConstantIndexOp>(
                    loc, static_cast<int64_t>(m->assignedOffsetBytes));
                OperationState st(loc, TpuIntrinsicOp::getOperationName());
                st.addAttribute("kind",
                                builder.getStringAttr("tpu::vmem_slab_slice"));
                st.addAttribute("context", ctxSym);
                st.addOperands(ValueRange{vmemSlabHandle, offVal});
                st.addTypes(resTy);
                Operation *slOp = builder.create(st);
                slOp->setAttr("metreon.slab_offset_bytes",
                              builder.getI64IntegerAttr(
                                  static_cast<int64_t>(m->assignedOffsetBytes)));
                values[op.id] = slOp->getResult(0);
                break;
              }
              if (sp && *sp == tpu::MemorySpace::smem && smemSlabHandle &&
                  smemMembers.contains(varName)) {
                const auto *m = smemMembers.at(varName);
                Value offVal = builder.create<arith::ConstantIndexOp>(
                    loc, static_cast<int64_t>(m->assignedOffsetBytes));
                OperationState st(loc, TpuIntrinsicOp::getOperationName());
                st.addAttribute("kind",
                                builder.getStringAttr("tpu::smem_slab_slice"));
                st.addAttribute("context", ctxSym);
                st.addOperands(ValueRange{smemSlabHandle, offVal});
                st.addTypes(resTy);
                values[op.id] = builder.create(st)->getResult(0);
                break;
              }

              StringRef kind = "tpu::alloc_vmem";
              if (sp && *sp == tpu::MemorySpace::smem) kind = "tpu::alloc_smem";
              else if (sp && *sp == tpu::MemorySpace::hbm)
                kind = "tpu::alloc_hbm";
              OperationState st(loc, TpuIntrinsicOp::getOperationName());
              st.addAttribute("kind", builder.getStringAttr(kind));
              st.addAttribute("context", ctxSym);
              for (std::size_t k = 0; k < op.operands.size(); ++k)
                if (Value v = getOpnd(k)) st.addOperands(v);
              st.addTypes(resTy);
              values[op.id] = builder.create(st)->getResult(0);
              break;
            }
            case graphir::CallableOperationKind::BorrowView: {
              if (!op.operands.empty()) values[op.id] = getOpnd(0);
              break;
            }
            case graphir::CallableOperationKind::LoanAcquire:
            case graphir::CallableOperationKind::AsyncIssue: {
              if (!autoAwaitStack.empty()) {
                autoAwaitStack.back().dmaIssued = true;
                autoAwaitStack.back().dmaWaited = false;
              }
              OperationState st(loc, TpuIntrinsicOp::getOperationName());
              st.addAttribute("kind", builder.getStringAttr("tpu::enqueue_dma"));
              st.addAttribute("context", ctxSym);
              for (std::size_t k = 0; k < op.operands.size(); ++k)
                if (Value v = getOpnd(k)) st.addOperands(v);
              builder.create(st);
              break;
            }
            case graphir::CallableOperationKind::LoanRelease:
            case graphir::CallableOperationKind::AsyncWait: {
              if (!autoAwaitStack.empty())
                autoAwaitStack.back().dmaWaited = true;
              OperationState st(loc, TpuIntrinsicOp::getOperationName());
              st.addAttribute("kind", builder.getStringAttr("tpu::wait_dma"));
              st.addAttribute("context", ctxSym);
              for (std::size_t k = 0; k < op.operands.size(); ++k)
                if (Value v = getOpnd(k)) st.addOperands(v);
              builder.create(st);
              break;
            }
            case graphir::CallableOperationKind::ResourceConstruct: {
              Type resTy = lowerTPUType(tyStr);
              SymbolRefAttr poolRef;
              if (auto pIt = op.attributes.find("pool");
                  pIt != op.attributes.end()) {
                if (auto found = poolRefs.find(pIt->second);
                    found != poolRefs.end()) {
                  poolRef = found->second;
                }
              }
              const bool hasSlot = op.attributes.contains("has_slot_index") &&
                                   op.attributes.at("has_slot_index") == "true";
              Value slotIdx;
              SmallVector<Value> fields;
              std::size_t k = 0;
              if (hasSlot && !op.operands.empty()) {
                slotIdx = getOpnd(0);
                k = 1;
              }
              for (; k < op.operands.size(); ++k) fields.push_back(getOpnd(k));
              values[op.id] = builder
                                  .create<StateConstructOp>(loc, resTy, poolRef,
                                                            slotIdx, fields,
                                                            ctxSym)
                                  .getResult();
              break;
            }
            case graphir::CallableOperationKind::ResourceFieldRead: {
              Type valTy = lowerTPUType(tyStr);
              Value handle = getOpnd(0);
              Value elemIdx = op.operands.size() >= 2 ? getOpnd(1) : Value{};
              const std::string field =
                  op.attributes.contains("field_name")
                      ? op.attributes.at("field_name")
                      : "";
              values[op.id] =
                  builder
                      .create<StateExtractOp>(loc, valTy, handle,
                                              builder.getStringAttr(field),
                                              elemIdx, ctxSym)
                      .getValue();
              break;
            }
            case graphir::CallableOperationKind::ResourceFieldWrite: {
              Value handle = getOpnd(0);
              Value newVal = getOpnd(1);
              Value elemIdx = op.operands.size() >= 3 ? getOpnd(2) : Value{};
              const std::string field =
                  op.attributes.contains("field_name")
                      ? op.attributes.at("field_name")
                      : "";
              values[op.id] =
                  builder
                      .create<StateUpdateOp>(loc, handle.getType(), handle,
                                             builder.getStringAttr(field),
                                             newVal, elemIdx, ctxSym)
                      .getUpdated();
              break;
            }
            case graphir::CallableOperationKind::ResourceDrop: {
              builder.create<ResourceDropOp>(loc, getOpnd(0), ctxSym);
              break;
            }
            case graphir::CallableOperationKind::AccumulatorInit: {
              Value handle = getOpnd(0);
              const std::string sc =
                  op.attributes.contains("scope") ? op.attributes.at("scope")
                                                  : "tpu::mxu";
              const std::string aop =
                  op.attributes.contains("op") ? op.attributes.at("op") : "add";
              values[op.id] =
                  builder
                      .create<AccumulatorInitOp>(loc, handle.getType(), handle,
                                                 builder.getStringAttr(sc),
                                                 builder.getStringAttr(aop),
                                                 ctxSym)
                      .getUpdated();
              break;
            }
            case graphir::CallableOperationKind::AccumulatorUpdate: {
              Value handle = getOpnd(0);
              Value delta = getOpnd(1);
              values[op.id] =
                  builder
                      .create<AccumulatorUpdateOp>(loc, handle.getType(),
                                                   handle, delta, ctxSym)
                      .getUpdated();
              break;
            }
            case graphir::CallableOperationKind::AccumulatorFinalize: {
              Value handle = getOpnd(0);
              Type resTy = lowerTPUType(tyStr);
              const std::string sc =
                  op.attributes.contains("scope") ? op.attributes.at("scope")
                                                  : "tpu::mxu";
              const std::string aop =
                  op.attributes.contains("op") ? op.attributes.at("op") : "add";
              values[op.id] =
                  builder
                      .create<AccumulatorFinalizeOp>(loc, resTy, handle,
                                                     builder.getStringAttr(sc),
                                                     builder.getStringAttr(aop),
                                                     ctxSym)
                      .getFinalized();
              break;
            }
            case graphir::CallableOperationKind::Call: {
              const std::string cKind =
                  op.attributes.contains("callee_kind")
                      ? op.attributes.at("callee_kind")
                      : "";
              if (cKind == "transition") {
                SmallVector<Value> args;
                for (std::size_t k = 0; k < op.operands.size(); ++k)
                  args.push_back(getOpnd(k));
                Type resTy = lowerTPUType(tyStr);
                values[op.id] =
                    builder
                        .create<TransitionOp>(loc, resTy,
                                              transitionSymbolRef(op.name),
                                              args, builder.getArrayAttr({}),
                                              ctxSym)
                        .getSuccessor();
                break;
              }
              if (auto fnIt = functions.find(op.name); fnIt != functions.end()) {
                SmallVector<Value> args;
                auto fnTy = fnIt->second.getFunctionType();
                for (std::size_t k = 0;
                     k < op.operands.size() && k < fnTy.getNumInputs(); ++k) {
                  Value a = getOpnd(k);
                  args.push_back(
                      a.getType() == fnTy.getInput(k)
                          ? a
                          : coerceScalar(builder, loc, a, fnTy.getInput(k)));
                }
                auto callOp = builder.create<func::CallOp>(loc, fnIt->second, args);
                if (callOp.getNumResults() == 1)
                  values[op.id] = callOp.getResult(0);
                break;
              }
              // TPU builtin call (`tpu::sem_alloc`, `tpu::exp`, `tpu::rsqrt`, `tpu::tanh`)
              OperationState st(loc, TpuIntrinsicOp::getOperationName());
              const std::string kind =
                  startsWith(op.name, "tpu::") ? op.name : ("tpu::" + op.name);
              st.addAttribute("kind", builder.getStringAttr(kind));
              st.addAttribute("context", ctxSym);
              for (std::size_t k = 0; k < op.operands.size(); ++k)
                if (Value v = getOpnd(k)) st.addOperands(v);
              Type resTy = lowerTPUType(tyStr, /*allowVoid=*/true);
              if (!isa<NoneType>(resTy)) st.addTypes(resTy);
              Operation *intr = builder.create(st);
              if (intr->getNumResults() == 1)
                values[op.id] = intr->getResult(0);
              break;
            }
            case graphir::CallableOperationKind::Return: {
              // Unwind any active `auto_await` `@exec` scopes on early return!
              emitAutoAwaitUnwinds(autoAwaitStack.size());
              if (useSingleExitReturn || inSubRegion) {
                if (hasReturnVal && returnSlot && !op.operands.empty()) {
                  Value rv = coerceScalar(builder, loc, getOpnd(0), retTy);
                  builder.create<memref::StoreOp>(loc, rv, returnSlot,
                                                  ValueRange{});
                }
              } else {
                SmallVector<Value> rets;
                if (hasReturnVal) {
                  Value rv = !op.operands.empty()
                                 ? coerceScalar(builder, loc, getOpnd(0), retTy)
                                 : emitZeroConstant(builder, loc, retTy);
                  rets.push_back(rv);
                }
                builder.create<func::ReturnOp>(loc, rets);
                emittedDirectReturn = true;
              }
              break;
            }
            default: {
              // TileSlice, TileLoad, TileStore, TensorMatmul, TileTranspose,
              // TileRelayout, VectorReduce, SemaphoreSignal, SemaphoreWait
              std::string kind = op.name;
              if (!startsWith(kind, "tpu::"))
                kind = "tpu::" + (kind.empty() ? std::string("op") : kind);
              OperationState st(loc, TpuIntrinsicOp::getOperationName());
              st.addAttribute("kind", builder.getStringAttr(kind));
              st.addAttribute("context", ctxSym);
              for (std::size_t k = 0; k < op.operands.size(); ++k)
                if (Value v = getOpnd(k)) st.addOperands(v);
              Type resTy = lowerTPUType(tyStr, /*allowVoid=*/true);
              if (!isa<NoneType>(resTy)) st.addTypes(resTy);
              Operation *intr = builder.create(st);
              if (intr->getNumResults() == 1)
                values[op.id] = intr->getResult(0);
              break;
            }
            }
          }
        };

    lowerOps(graph.body(), graph.context(), /*inSubRegion=*/false);

    if (!emittedDirectReturn) {
      builder.setInsertionPointToEnd(entry);
      if (hasReturnVal) {
        Value rv = returnSlot
                       ? Value(builder.create<memref::LoadOp>(
                             toLoc(graph.location()), returnSlot, ValueRange{}))
                       : emitZeroConstant(builder, toLoc(graph.location()), retTy);
        builder.create<func::ReturnOp>(toLoc(graph.location()), rv);
      } else {
        builder.create<func::ReturnOp>(toLoc(graph.location()));
      }
    }
  }

public:
  TPUMosaicPreLoweringImporter(
      const graphir::Module &source,
      const verification::TPUVerificationReport &tpu2Report,
      const MosaicTPULoweringOptions &options, MLIRContext &context)
      : source(source), tpu2Report(tpu2Report), options(options),
        context(context), builder(&context) {
    loadMosaicTPURequiredDialects(context);
    context.getOrLoadDialect<MetreonDialect>();
    context.getOrLoadDialect<cf::ControlFlowDialect>();
  }

  FailureOr<OwningOpRef<ModuleOp>> run() {
    auto imported = importGraphIR(source, context);
    if (failed(imported)) return failure();
    module = std::move(*imported);

    // Erase deferred callable/protocol/pipeline contracts (already verified by
    // TPU-2) so live top-level `func.func` definitions occupy their exact names
    // without SymbolTable collisions while preserving `metreon.context`,
    // `metreon.resource`, and `metreon.resource_pool` for Stage 3A-TPU.
    SmallVector<Operation *> deferredContracts;
    for (Operation &op : module->getBody()->getOperations()) {
      if (isa<ProcedureOp, KernelOp, StageOp, ProtocolOp, PipelineOp>(op))
        deferredContracts.push_back(&op);
    }
    for (Operation *op : deferredContracts) op->erase();

    // Index imported resources, states, pools, and transition declarations.
    module->walk([&](ResourceOp r) {
      const std::string rName = r.getSymName().str();
      resourceOps[rName] = r;
      for (Operation &op : r.getBody().front()) {
        if (auto st = dyn_cast<StateOp>(op))
          stateOwnerResource[rName + "::" + st.getSymName().str()] = rName;
        else if (auto td = dyn_cast<TransitionDeclOp>(op))
          transitionDecls[rName + "::" + td.getSymName().str()] = td;
      }
    });
    module->walk([&](ResourcePoolOp p) {
      poolRefs[p.getSymName().str()] =
          FlatSymbolRefAttr::get(&context, p.getSymName());
    });

    // Collect all TPU kernels/procedures AND any helper procedures called by them.
    std::map<std::string, const graphir::CallableGraph *> procByName;
    for (const auto &p : source.procedureGraphs())
      procByName[p.name()] = &p;
    std::set<std::string> selectedNames;
    auto select = [&](const graphir::CallableGraph &g) {
      if (selectedNames.insert(g.name()).second) callables.push_back(&g);
    };
    for (const auto &k : source.kernelGraphs())
      if (isTPUCallable(k)) select(k);
    for (const auto &p : source.procedureGraphs())
      if (isTPUCallable(p)) select(p);
    for (std::size_t i = 0; i < callables.size(); ++i) {
      graphir::walkCallableOperations(callables[i]->body(), [&](const auto &op) {
        if (op.kind == graphir::CallableOperationKind::Call) {
          if (auto it = procByName.find(op.name); it != procByName.end())
            select(*it->second);
        }
      });
    }

    bool hasTpuPipeline = false;
    for (const auto &pipe : source.pipelineGraphs()) {
      for (const auto &member : pipe.members) {
        if (member.graph >= source.resourceGraphs().size() ||
            member.member >=
                source.resourceGraphs()[member.graph].references().size()) {
          continue;
        }
        const auto ref = source.resourceGraphs()[member.graph]
                             .references()[member.member]
                             .target;
        if (ref.kind == graphir::DefinitionKind::Stage &&
            isTPUCallable(source.stageGraphs().at(ref.index))) {
          hasTpuPipeline = true;
        } else if (ref.kind == graphir::DefinitionKind::PipelineEdge) {
          const auto &ed = source.compositionDefinitions().at(ref.index);
          if (auto sIt = ed.attributes.find("storage");
              sIt != ed.attributes.end() && startsWith(sIt->second, "tpu::")) {
            hasTpuPipeline = true;
          }
        }
      }
    }

    if (callables.empty() && !hasTpuPipeline) {
      return emitError(UnknownLoc::get(&context))
                 << "Mosaic TPU lowering requires at least one Tpu::* kernel, "
                    "procedure, or pipeline",
             failure();
    }

    // Declare live `func.func` signatures for all selected TPU callables.
    for (const auto *g : callables) {
      SmallVector<Type> paramTys, resTys;
      for (const auto &p : g->parameters()) {
        if (!p.context && !p.isLifetimeEvidence)
          paramTys.push_back(lowerTPUType(p.type));
      }
      const std::string retStr =
          g->attributes().contains("return_type") ? g->attributes().at("return_type")
                                                  : "void";
      Type retTy = lowerTPUType(retStr, /*allowVoid=*/true);
      if (!isa<NoneType>(retTy)) resTys.push_back(retTy);
      builder.setInsertionPointToEnd(module->getBody());
      auto fn = builder.create<func::FuncOp>(
          toLoc(g->location()), g->name(),
          builder.getFunctionType(paramTys, resTys));
      if (isTPUCallable(*g)) attachMosaicEntryMetadata(fn, *g);
      functions.emplace(g->name(), fn);
    }

    try {
      for (const auto *g : callables) lowerCallableBody(*g);
    } catch (const std::exception &err) {
      emitError(UnknownLoc::get(&context))
          << "TPU pre-lowering import failed: " << err.what();
      return failure();
    }

    if (failed(verify(*module))) return failure();
    return std::move(module);
  }
};

struct MetreonToMosaicTPUPass
    : PassWrapper<MetreonToMosaicTPUPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonToMosaicTPUPass)

  explicit MetreonToMosaicTPUPass(MosaicTPULoweringOptions opts)
      : options(std::move(opts)) {}

  StringRef getArgument() const final { return "metreon-to-mosaic-tpu"; }
  StringRef getDescription() const final {
    return "Stage 3B-TPU: Lower verified TPU Metreon MLIR into pure-SCF "
           "Mosaic tpu dialect (mosaic_tpu_v1) and erase MetreonDialect";
  }

  void runOnOperation() override {
    if (failed(lowerMetreonToMosaicTPU(getOperation(), options)))
      signalPassFailure();
  }

  MosaicTPULoweringOptions options;
};

} // namespace

LogicalResult lowerMetreonToMosaicTPU(ModuleOp module,
                                      const MosaicTPULoweringOptions &options) {
  MLIRContext *ctx = module.getContext();
  loadMosaicTPURequiredDialects(*ctx);

  // 1. Parse Stage 3A-TPU layouts & index transition declarations before erasure.
  const ParsedTPULayoutTable layouts = parseTPUSoALayouts(module);
  std::map<std::string, TransitionDeclOp> transitionDecls;
  module.walk([&](ResourceOp r) {
    const std::string rName = r.getSymName().str();
    for (Operation &op : r.getBody().front()) {
      if (auto td = dyn_cast<TransitionDeclOp>(op))
        transitionDecls[rName + "::" + td.getSymName().str()] = td;
    }
  });

  // 2. Lift any residual CFG (`cf`) blocks into pure structured `scf` (G8).
  if (failed(liftCFGToPureSCF(module))) return failure();

  // 3. Lower all TPU resource/accumulator/transition ops & `tpu_intrinsic`s.
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    if (failed(lowerFunctionToMosaicTPU(fn, module, layouts, transitionDecls,
                                        options))) {
      return failure();
    }
  }

  // 4. Erase all `MetreonDialect` top-level declarations and `metreon.*` attrs.
  SmallVector<Operation *> toErase;
  for (Operation &op : module.getBody()->getOperations()) {
    if (op.getName().getDialectNamespace() == "metreon")
      toErase.push_back(&op);
  }
  for (Operation *op : toErase) op->erase();

  module.walk([](Operation *op) {
    SmallVector<StringAttr> remove;
    for (NamedAttribute attr : op->getAttrs()) {
      if (attr.getName().getValue().starts_with("metreon."))
        remove.push_back(attr.getName());
    }
    for (StringAttr name : remove) op->removeAttr(name);
  });

  // 5. Stamp module-level `mosaic_tpu_v1` schema metadata and certify structural
  //    baseline (zero `MetreonDialect`, zero `cf`, zero SIMT, zero direct HBM!).
  OpBuilder b(ctx);
  module->setAttr("tpu.schema_version", b.getStringAttr("mosaic_tpu_v1"));
  module->setAttr("tpu.target", b.getStringAttr(options.profile.targetName));
  return verifyMosaicTPUStructuralBaseline(module);
}

std::unique_ptr<Pass>
createMetreonToMosaicTPUPass(const MosaicTPULoweringOptions &options) {
  return std::make_unique<MetreonToMosaicTPUPass>(options);
}

FailureOr<OwningOpRef<ModuleOp>> compileGraphIRToMosaicTPU(
    const graphir::Module &source, MLIRContext &context,
    const MosaicTPULoweringOptions &options,
    verification::TPUVerificationReport *outReport,
    TPUResourceSoALayoutTable *outResourceLayouts,
    std::vector<SlabPlanSummary> *outArenaSummaries,
    std::vector<TPUPipelineScheduleSummary> *outPipelineSchedules) {
  // Mandatory Verify-Before-Erase Gate (TPU-2):
  // Runs Gates T1-T4 + Device-Side DropElaboration + StaticArenaPlanner +
  // hard VMEM/SMEM profile ceiling verification BEFORE any erasure or lowering!
  verification::TPUVerificationReport localReport;
  {
    MLIRContext verifyCtx;
    auto verified = importAndVerifyTPUExecution(
        source, verifyCtx, options.profile, options.enableArenaPlanning,
        &localReport, outArenaSummaries);
    if (outReport) *outReport = localReport;
    if (failed(verified)) {
      for (const auto &v : localReport.violations) {
        Location loc = v.location.line > 0
                           ? Location(FileLineColLoc::get(
                                 &context, source.sourceName(), v.location.line,
                                 v.location.column))
                           : Location(UnknownLoc::get(&context));
        emitError(loc) << "[" << v.gate << "/" << v.code << "] "
                       << v.callableName << " (" << v.subject
                       << "): " << v.message;
      }
      return failure();
    }
  }

  // Import verified GraphIR into typed pre-erasure TPU MLIR carrying TPU-2's
  // interval-colored slab offsets, auto-await scopes, and resource contracts.
  TPUMosaicPreLoweringImporter importer(source, localReport, options, context);
  auto imported = importer.run();
  if (failed(imported)) return failure();
  OwningOpRef<ModuleOp> module = std::move(*imported);

  // Stage 3A-TPU: Lower TPU resources & pools to ND tiled SoA MemRefs.
  if (failed(lowerMetreonResourcesToTPUMemRefSoA(*module, outResourceLayouts)))
    return failure();

  // Stage 3B-TPU: Lower to pure-SCF Mosaic `tpu` dialect & erase MetreonDialect.
  if (failed(lowerMetreonToMosaicTPU(*module, options))) return failure();

  // Phase TPU-4: Lower verified credit-seeded `C >= 2` TPU ping-pong pipelines
  // into 3-phase software-pipelined double-buffered Mosaic `func.func` kernels
  // and normalize `mosaic_tpu_v1` `BlockSpec` entry contracts.
  if (failed(lowerTPUPingPongPipelines(source, *module, options,
                                       outPipelineSchedules))) {
    return failure();
  }

  return module;
}

} // namespace metreon
