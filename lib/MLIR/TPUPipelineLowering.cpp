#include "metreon/MLIR/TPULowering.h"
#include "metreon/MLIR/MosaicTPUDialect.h"
#include "metreon/MLIR/MosaicTPUSupport.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace mlir;

namespace metreon {
namespace {

using Kind = graphir::CallableOperationKind;

std::string_view trimSpaces(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool startsWith(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

std::string_view stripOwnershipAndLifetime(std::string_view text) {
  text = trimSpaces(text);
  for (int i = 0; i < 3; ++i) {
    for (std::string_view kw : {"own", "mut_view", "view"}) {
      if (startsWith(text, kw) &&
          (text.size() == kw.size() || text[kw.size()] == ' ' ||
           text[kw.size()] == '(')) {
        text = trimSpaces(text.substr(kw.size()));
        if (!text.empty() && text.front() == '(') {
          const auto close = text.find(')');
          if (close != std::string_view::npos)
            text = trimSpaces(text.substr(close + 1));
        }
        break;
      }
    }
  }
  return text;
}

std::string_view stripGenerics(std::string_view text) {
  const auto lt = text.find('<');
  return lt == std::string_view::npos ? trimSpaces(text)
                                      : trimSpaces(text.substr(0, lt));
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
    else if ((inner[i] == '>' || inner[i] == ')' || inner[i] == ']') &&
             depth > 0) {
      --depth;
    } else if (inner[i] == ',' && depth == 0) {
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

SmallVector<int64_t> parseTileDims(std::string_view typeStr) {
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

bool isTPUStage(const graphir::CallableGraph &stage) {
  if (stage.context() && startsWith(stage.context()->name(), "Tpu::"))
    return true;
  if (auto it = stage.attributes().find("execution_domain");
      it != stage.attributes().end() && it->second == "Tpu") {
    return true;
  }
  return false;
}

bool stageHasTensorComputeGrant(const graphir::Module &source,
                                const graphir::CallableGraph &stage) {
  if (!stage.context()) return false;
  if (stage.context()->name() == "Tpu::VectorUnit") return false;
  for (const auto &node : source.nodes()) {
    if (node.kind == graphir::NodeKind::Grant && node.context &&
        node.context->hasSameIdentity(*stage.context()) &&
        startsWith(node.name, "tensor_compute")) {
      return true;
    }
  }
  return false;
}

Value emitZeroConstant(OpBuilder &b, Location loc, Type ty) {
  if (ty.isIndex()) return b.create<arith::ConstantIndexOp>(loc, 0);
  if (auto it = dyn_cast<IntegerType>(ty))
    return b.create<arith::ConstantIntOp>(loc, 0, it.getWidth());
  if (auto ft = dyn_cast<FloatType>(ty))
    return b.create<arith::ConstantOp>(loc, ft, b.getFloatAttr(ft, 0.0));
  return b.create<arith::ConstantOp>(loc, b.getF32Type(), b.getF32FloatAttr(0.0));
}

// Extracts the constant tile trip count from a TPU pipeline's stages
// (preferring counted `for<@cx: tloop> (T k) in lb..ub` loops containing
// channel actions, falling back to unrolled `ChannelSend` count excluding
// `stop`).
int64_t inferPipelineTripCount(
    const std::vector<const graphir::CallableGraph *> &stages,
    int64_t fallbackTrips) {
  for (const auto *st : stages) {
    std::map<graphir::CallableValueId, int64_t> constInts;
    int64_t loopTrips = 0;
    int64_t unrolledTileSends = 0;

    std::function<void(const std::vector<graphir::CallableOperation> &)> scan =
        [&](const std::vector<graphir::CallableOperation> &ops) {
          for (const auto &op : ops) {
            if (op.kind == Kind::Literal && op.attributes.contains("kind") &&
                op.attributes.at("kind") == "integer" &&
                op.attributes.contains("value")) {
              if (auto v = parseInt(op.attributes.at("value")))
                constInts[op.id] = *v;
            } else if (op.kind == Kind::Variable && !op.operands.empty() &&
                       constInts.contains(op.operands[0])) {
              constInts[op.id] = constInts.at(op.operands[0]);
            }

            if (op.kind == Kind::For) {
              scan(op.initialization);
              scan(op.condition);
              bool hasChannelOp = false;
              graphir::walkCallableOperations(
                  op.body, [&](const graphir::CallableOperation &inner) {
                    if (inner.kind == Kind::ChannelSend ||
                        inner.kind == Kind::ChannelReceive) {
                      hasChannelOp = true;
                    }
                  });
              if (hasChannelOp && op.attributes.contains("iteration_kind") &&
                  op.attributes.at("iteration_kind") == "range" &&
                  !op.initialization.empty() &&
                  op.initialization.back().kind == Kind::Variable &&
                  !op.initialization.back().operands.empty()) {
                std::optional<int64_t> lb, ub;
                const auto lbId = op.initialization.back().operands[0];
                if (constInts.contains(lbId)) lb = constInts.at(lbId);
                for (const auto &cop : op.condition) {
                  if (cop.kind == Kind::Binary &&
                      cop.attributes.contains("operator") &&
                      cop.attributes.at("operator") == "<" &&
                      cop.operands.size() == 2 &&
                      constInts.contains(cop.operands[1])) {
                    ub = constInts.at(cop.operands[1]);
                  }
                }
                if (lb && ub && *ub > *lb) {
                  loopTrips = std::max(loopTrips, *ub - *lb);
                }
              }
            } else if (op.kind == Kind::ChannelSend) {
              const std::string msg =
                  op.attributes.contains("message") ? op.attributes.at("message")
                                                    : "";
              if (msg != "stop" && msg != "credit") ++unrolledTileSends;
            }

            scan(op.initialization);
            scan(op.condition);
            scan(op.body);
            scan(op.alternative);
            scan(op.step);
          }
        };
    scan(st->body());
    if (loopTrips > 0) return loopTrips;
    if (unrolledTileSends > 0) return unrolledTileSends;
  }
  return std::max<int64_t>(1, fallbackTrips);
}

// Builds a Pallas/Mosaic `BlockSpec`-compatible `transform_indices` affine map
// mapping `gridRank` iteration dimensions to `memrefRank` tile window indices.
AffineMapAttr buildBlockSpecIndexMap(MLIRContext *ctx, unsigned gridRank,
                                     unsigned memrefRank) {
  const unsigned numDims = std::max(1u, gridRank);
  SmallVector<AffineExpr> results;
  for (unsigned r = 0; r < memrefRank; ++r) {
    if (r < numDims && memrefRank > 2 && r + 2 < memrefRank) {
      results.push_back(getAffineDimExpr(r, ctx));
    } else {
      results.push_back(getAffineConstantExpr(0, ctx));
    }
  }
  return AffineMapAttr::get(AffineMap::get(numDims, 0, results, ctx));
}

// Ensures every Mosaic TPU entry function carries a complete `mosaic_tpu_v1`
// `BlockSpec` contract (`tpu.core_type`, `tpu.iteration_bounds`,
// `tpu.dimension_semantics`, `tpu.window_params` with `transform_indices`).
void normalizeMosaicEntryBlockSpecs(func::FuncOp fn,
                                    const MosaicTPULoweringOptions &options) {
  if (fn.isExternal()) return;
  MLIRContext *ctx = fn.getContext();
  OpBuilder b(ctx);

  if (!fn->hasAttr("tpu.schema_version"))
    fn->setAttr("tpu.schema_version", b.getStringAttr("mosaic_tpu_v1"));
  if (!fn->hasAttr("tpu.target"))
    fn->setAttr("tpu.target", b.getStringAttr(options.profile.targetName));
  if (!fn->hasAttr("tpu.core_type")) {
    fn->setAttr("tpu.core_type",
                tpu::CoreTypeAttr::get(ctx, tpu::CoreType::tc));
  }

  SmallVector<int64_t> iterBounds;
  if (auto ib = fn->getAttrOfType<DenseI64ArrayAttr>("tpu.iteration_bounds")) {
    for (int64_t d : ib.asArrayRef()) iterBounds.push_back(d);
  }
  if (iterBounds.empty()) {
    iterBounds.push_back(1);
    fn->setAttr("tpu.iteration_bounds", b.getDenseI64ArrayAttr(iterBounds));
  }

  if (!fn->hasAttr("tpu.dimension_semantics")) {
    SmallVector<Attribute> sems(
        iterBounds.size(),
        tpu::DimensionSemanticsAttr::get(ctx, tpu::DimensionSemantics::parallel));
    fn->setAttr("tpu.dimension_semantics", b.getArrayAttr(sems));
  }

  // Normalize or derive `tpu.window_params` so every HBM argument has
  // `window_bounds`, `transform_indices`, `arg_index`, and `direction`.
  auto fnTy = fn.getFunctionType();
  auto existingWin = fn->getAttrOfType<ArrayAttr>("tpu.window_params");
  SmallVector<Attribute> normalizedWindows;

  if (existingWin && !existingWin.empty()) {
    unsigned hbmCursor = 0;
    SmallVector<unsigned> hbmArgIndices;
    SmallVector<MemRefType> hbmArgTypes;
    for (unsigned i = 0; i < fnTy.getNumInputs(); ++i) {
      if (auto mr = dyn_cast<MemRefType>(fnTy.getInput(i))) {
        if (auto sp = dyn_cast_or_null<tpu::MemorySpaceAttr>(mr.getMemorySpace());
            sp && sp.getValue() == tpu::MemorySpace::hbm) {
          hbmArgIndices.push_back(i);
          hbmArgTypes.push_back(mr);
        }
      }
    }
    for (Attribute attr : existingWin) {
      auto d = dyn_cast<DictionaryAttr>(attr);
      if (!d) continue;
      SmallVector<NamedAttribute> fields(d.getValue());
      const unsigned argIdx =
          hbmCursor < hbmArgIndices.size() ? hbmArgIndices[hbmCursor] : hbmCursor;
      const unsigned mrRank =
          hbmCursor < hbmArgTypes.size()
              ? static_cast<unsigned>(hbmArgTypes[hbmCursor].getRank())
              : 2u;
      if (!d.contains("arg_index"))
        fields.push_back(b.getNamedAttr("arg_index", b.getI64IntegerAttr(argIdx)));
      if (!d.contains("direction"))
        fields.push_back(b.getNamedAttr("direction", b.getStringAttr("inout")));
      if (!d.contains("transform_indices")) {
        fields.push_back(b.getNamedAttr(
            "transform_indices",
            buildBlockSpecIndexMap(ctx, static_cast<unsigned>(iterBounds.size()),
                                   mrRank)));
      }
      normalizedWindows.push_back(b.getDictionaryAttr(fields));
      ++hbmCursor;
    }
  } else {
    for (unsigned i = 0; i < fnTy.getNumInputs(); ++i) {
      auto mr = dyn_cast<MemRefType>(fnTy.getInput(i));
      if (!mr) continue;
      auto sp = dyn_cast_or_null<tpu::MemorySpaceAttr>(mr.getMemorySpace());
      if (!sp || sp.getValue() != tpu::MemorySpace::hbm) continue;
      SmallVector<int64_t> wBounds;
      for (int64_t r = 0; r < mr.getRank(); ++r) {
        if (mr.getRank() > 2 && r + 2 < mr.getRank()) wBounds.push_back(1);
        else {
          const int64_t dim = mr.getDimSize(r);
          wBounds.push_back(dim > 0 ? dim : (r == mr.getRank() - 1 ? 128 : 8));
        }
      }
      normalizedWindows.push_back(b.getDictionaryAttr({
          b.getNamedAttr("arg", b.getStringAttr("arg" + std::to_string(i))),
          b.getNamedAttr("arg_index", b.getI64IntegerAttr(i)),
          b.getNamedAttr("direction", b.getStringAttr("inout")),
          b.getNamedAttr("window_bounds", b.getDenseI64ArrayAttr(wBounds)),
          b.getNamedAttr(
              "transform_indices",
              buildBlockSpecIndexMap(
                  ctx, static_cast<unsigned>(iterBounds.size()),
                  static_cast<unsigned>(mr.getRank())))}));
    }
  }
  if (!normalizedWindows.empty())
    fn->setAttr("tpu.window_params", b.getArrayAttr(normalizedWindows));
}

struct PipelineParamSpec {
  std::string name;
  bool isInput = true;
  MemRefType hbmType;
  SmallVector<int64_t> tileShape; // [M, N]
  int64_t leadingStreamTiles = 1; // >1 when rank == 3 ([K, M, N])
  Type elemType;
};

PipelineParamSpec deriveParamSpec(MLIRContext *ctx,
                                  const graphir::CompositionRecord &param,
                                  int64_t defaultTrips) {
  PipelineParamSpec spec;
  spec.name = param.name;
  spec.isInput = (param.kind == "input") ||
                 (param.attributes.contains("direction") &&
                  param.attributes.at("direction") == "input");

  const std::string rawTy =
      param.attributes.contains("type") ? param.attributes.at("type") : "f32";
  const auto clean = stripOwnershipAndLifetime(rawTy);
  const auto args = splitTopLevelArgs(clean);
  Type elemTy = !args.empty() ? parseScalarType(ctx, args.front()) : Type{};
  if (!elemTy) elemTy = parseScalarType(ctx, stripGenerics(clean));
  if (!elemTy) elemTy = Float32Type::get(ctx);
  spec.elemType = elemTy;

  SmallVector<int64_t> dims = parseTileDims(clean);
  auto hbmAttr = tpu::MemorySpaceAttr::get(ctx, tpu::MemorySpace::hbm);
  if (dims.size() >= 3) {
    spec.leadingStreamTiles = dims.front();
    spec.tileShape = {dims[dims.size() - 2], dims[dims.size() - 1]};
    spec.hbmType =
        MemRefType::get(dims, elemTy, MemRefLayoutAttrInterface{}, hbmAttr);
  } else if (dims.size() == 2) {
    spec.leadingStreamTiles = spec.isInput ? defaultTrips : 1;
    spec.tileShape = {dims[0], dims[1]};
    if (spec.isInput && defaultTrips > 1) {
      spec.hbmType = MemRefType::get({defaultTrips, dims[0], dims[1]}, elemTy,
                                     MemRefLayoutAttrInterface{}, hbmAttr);
    } else {
      spec.hbmType = MemRefType::get({dims[0], dims[1]}, elemTy,
                                     MemRefLayoutAttrInterface{}, hbmAttr);
    }
  } else {
    // Scalar pipeline parameter fallback -> canonical (8, 128) VREG tile stream.
    spec.leadingStreamTiles = spec.isInput ? defaultTrips : 1;
    spec.tileShape = {8, 128};
    if (spec.isInput) {
      spec.hbmType = MemRefType::get({std::max<int64_t>(1, defaultTrips), 8, 128},
                                     elemTy, MemRefLayoutAttrInterface{},
                                     hbmAttr);
    } else {
      spec.hbmType = MemRefType::get({8, 128}, elemTy,
                                     MemRefLayoutAttrInterface{}, hbmAttr);
    }
  }
  return spec;
}

// Emits a `tpu.memref_slice` slicing out a 2D `[M, N]` tile at `tileIdx`
// from a rank-3 `[D0, M, N]` memref (or returning the rank-2 memref directly).
Value sliceTileFromRank3(OpBuilder &b, Location loc, Value memref,
                         Value tileIdx) {
  auto mr = cast<MemRefType>(memref.getType());
  if (mr.getRank() <= 2) return memref;
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  SmallVector<Value> baseIdx;
  baseIdx.push_back(tileIdx);
  for (int64_t d = 1; d < mr.getRank(); ++d) baseIdx.push_back(c0);
  SmallVector<int64_t> sliceDims;
  for (int64_t d = 1; d < mr.getRank(); ++d) sliceDims.push_back(mr.getDimSize(d));
  auto sliceTy = MemRefType::get(sliceDims, mr.getElementType(),
                                 MemRefLayoutAttrInterface{},
                                 mr.getMemorySpace());
  return b.create<tpu::MemRefSliceOp>(loc, sliceTy, memref, baseIdx).getResult();
}

// Emits a `tpu.memref_slice` selecting slot `slotIdx` from a `C`-element
// `!tpu.dma_semaphore` bank `memref<C x !tpu.dma_semaphore, semaphore_mem>`.
Value sliceDmaSemaphore(OpBuilder &b, Location loc, Value semBank,
                        Value slotIdx) {
  auto mr = cast<MemRefType>(semBank.getType());
  if (mr.getDimSize(0) == 1) return semBank;
  auto sliceTy = MemRefType::get({1}, mr.getElementType(),
                                 MemRefLayoutAttrInterface{},
                                 mr.getMemorySpace());
  return b.create<tpu::MemRefSliceOp>(loc, sliceTy, semBank, ValueRange{slotIdx})
      .getResult();
}

void emitWaitDma(OpBuilder &b, Location loc, Value sem, Value src, Value dst,
                 bool useWaitDma2) {
  if (useWaitDma2) {
    b.create<tpu::WaitDMA2Op>(loc, sem, src, dst, Value{}, Value{});
  } else {
    b.create<tpu::WaitDMAOp>(loc, sem, dst);
  }
}

struct MetreonTPUPipelineLoweringPass
    : PassWrapper<MetreonTPUPipelineLoweringPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonTPUPipelineLoweringPass)

  explicit MetreonTPUPipelineLoweringPass(MosaicTPULoweringOptions opts)
      : options(std::move(opts)) {}

  StringRef getArgument() const final { return "metreon-tpu-pipeline-lowering"; }
  StringRef getDescription() const final {
    return "Phase TPU-4: Normalize and verify mosaic_tpu_v1 BlockSpec entry "
           "contracts and software-pipelined double-buffer schedules";
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    for (func::FuncOp fn : mod.getOps<func::FuncOp>()) {
      normalizeMosaicEntryBlockSpecs(fn, options);
    }
    if (failed(verifyMosaicTPUStructuralBaseline(mod))) signalPassFailure();
  }

  MosaicTPULoweringOptions options;
};

} // namespace

LogicalResult lowerTPUPingPongPipelines(
    const graphir::Module &source, ModuleOp module,
    const MosaicTPULoweringOptions &options,
    std::vector<TPUPipelineScheduleSummary> *outSchedules) {
  MLIRContext *ctx = module.getContext();
  loadMosaicTPURequiredDialects(*ctx);
  OpBuilder b(ctx);

  // First normalize BlockSpec entry contracts on any already-lowered TPU
  // kernel / procedure functions in `module`.
  for (func::FuncOp fn : module.getOps<func::FuncOp>()) {
    normalizeMosaicEntryBlockSpecs(fn, options);
  }

  auto vmemSpace = tpu::MemorySpaceAttr::get(ctx, tpu::MemorySpace::vmem);
  auto semSpace =
      tpu::MemorySpaceAttr::get(ctx, tpu::MemorySpace::semaphore_mem);

  for (const auto &pipeline : source.pipelineGraphs()) {
    std::vector<const graphir::CallableGraph *> pipeStages;
    std::vector<const graphir::CompositionDefinition *> pipeEdges;
    std::vector<const graphir::CompositionDefinition *> pipeSchedules;
    bool isTpuPipeline = false;

    for (const auto &member : pipeline.members) {
      if (member.graph >= source.resourceGraphs().size() ||
          member.member >=
              source.resourceGraphs()[member.graph].references().size()) {
        continue;
      }
      const auto ref =
          source.resourceGraphs()[member.graph].references()[member.member].target;
      if (ref.kind == graphir::DefinitionKind::Stage) {
        const auto &st = source.stageGraphs().at(ref.index);
        pipeStages.push_back(&st);
        if (isTPUStage(st)) isTpuPipeline = true;
      } else if (ref.kind == graphir::DefinitionKind::PipelineEdge) {
        const auto &ed = source.compositionDefinitions().at(ref.index);
        pipeEdges.push_back(&ed);
        if (auto sIt = ed.attributes.find("storage");
            sIt != ed.attributes.end() && startsWith(sIt->second, "tpu::")) {
          isTpuPipeline = true;
        }
      } else if (ref.kind == graphir::DefinitionKind::Schedule) {
        pipeSchedules.push_back(&source.compositionDefinitions().at(ref.index));
      }
    }
    if (!isTpuPipeline) continue;

    // Derive ping-pong buffer capacity `C >= 2`, credit seeding, and grid blocks.
    int64_t bufferCap = 2;
    int64_t seededCredits = 0;
    for (const auto *ed : pipeEdges) {
      if (ed->attributes.contains("capacity")) {
        if (auto c = parseInt(ed->attributes.at("capacity")); c && *c >= 2)
          bufferCap = std::max(bufferCap, *c);
      }
      if (ed->attributes.contains("seeded_items")) {
        if (auto s = parseInt(ed->attributes.at("seeded_items")); s && *s > 0)
          seededCredits = std::max(seededCredits, *s);
      }
    }

    int64_t gridBlocks = 1;
    std::string workerName = pipeline.name;
    bool hasMultiCorePlacement = false;
    std::set<std::string> placedCores;
    for (const auto *sched : pipeSchedules) {
      for (const auto &rec : sched->records) {
        if (rec.kind == "fused_kernel") {
          if (rec.attributes.contains("blocks")) {
            if (auto blk = parseInt(rec.attributes.at("blocks"));
                blk && *blk > 0) {
              gridBlocks = *blk;
            }
          }
          if (!rec.name.empty())
            workerName = pipeline.name + "_" + rec.name;
        } else if (rec.kind == "placement") {
          if (rec.attributes.contains("unit") &&
              (rec.attributes.at("unit") == "core" ||
               rec.attributes.at("unit") == "cores")) {
            const std::string key =
                rec.attributes.contains("first") ? rec.attributes.at("first") : "";
            placedCores.insert(key);
          }
        }
      }
    }
    hasMultiCorePlacement = placedCores.size() >= 2;

    // Determine whether stages authorize MXU matmul compute vs VPU-only math.
    bool useMXU = false;
    for (const auto *st : pipeStages) {
      if (stageHasTensorComputeGrant(source, *st)) {
        useMXU = true;
        break;
      }
    }

    // Derive parameter specs & trip count from HBM stream parameters + stage loops.
    int64_t hbmLeadingTrips = 0;
    for (const auto &p : pipeline.parameters) {
      if (auto tIt = p.attributes.find("type"); tIt != p.attributes.end()) {
        auto dims = parseTileDims(tIt->second);
        if (dims.size() >= 3 && dims.front() > 0)
          hbmLeadingTrips = std::max(hbmLeadingTrips, dims.front());
      }
    }
    const int64_t tripCount = inferPipelineTripCount(
        pipeStages, hbmLeadingTrips > 0 ? hbmLeadingTrips : bufferCap);

    std::vector<PipelineParamSpec> inputs, outputs, allParams;
    for (const auto &p : pipeline.parameters) {
      PipelineParamSpec spec = deriveParamSpec(ctx, p, tripCount);
      if (spec.isInput) inputs.push_back(spec);
      else outputs.push_back(spec);
      allParams.push_back(std::move(spec));
    }

    // Skip if a function with this exact symbol already exists in `module`.
    if (module.lookupSymbol<func::FuncOp>(workerName)) continue;

    // Build `func.func` signature + complete Pallas/Mosaic `BlockSpec` attrs.
    SmallVector<Type> fnInputTypes;
    SmallVector<Attribute> windowParams;
    for (unsigned i = 0; i < allParams.size(); ++i) {
      const auto &p = allParams[i];
      fnInputTypes.push_back(p.hbmType);
      SmallVector<int64_t> wBounds;
      if (p.hbmType.getRank() >= 3) {
        wBounds.push_back(1);
        wBounds.push_back(p.tileShape[0]);
        wBounds.push_back(p.tileShape[1]);
      } else {
        wBounds.push_back(p.tileShape[0]);
        wBounds.push_back(p.tileShape[1]);
      }
      windowParams.push_back(b.getDictionaryAttr({
          b.getNamedAttr("arg", b.getStringAttr(p.name)),
          b.getNamedAttr("arg_index", b.getI64IntegerAttr(i)),
          b.getNamedAttr("direction",
                         b.getStringAttr(p.isInput ? "in" : "out")),
          b.getNamedAttr("window_bounds", b.getDenseI64ArrayAttr(wBounds)),
          b.getNamedAttr(
              "transform_indices",
              buildBlockSpecIndexMap(
                  ctx, /*gridRank=*/1,
                  static_cast<unsigned>(p.hbmType.getRank())))}));
    }

    Location loc = pipeline.location.line > 0
                       ? Location(FileLineColLoc::get(
                             ctx, source.sourceName(), pipeline.location.line,
                             pipeline.location.column))
                       : Location(UnknownLoc::get(ctx));

    b.setInsertionPointToEnd(module.getBody());
    auto fn = b.create<func::FuncOp>(loc, workerName,
                                     b.getFunctionType(fnInputTypes, {}));
    fn->setAttr("tpu.schema_version", b.getStringAttr("mosaic_tpu_v1"));
    fn->setAttr("tpu.target", b.getStringAttr(options.profile.targetName));
    fn->setAttr("tpu.core_type",
                tpu::CoreTypeAttr::get(ctx, tpu::CoreType::tc));
    fn->setAttr("tpu.iteration_bounds",
                b.getDenseI64ArrayAttr({gridBlocks}));
    fn->setAttr("tpu.dimension_semantics",
                b.getArrayAttr({tpu::DimensionSemanticsAttr::get(
                    ctx, tpu::DimensionSemantics::parallel)}));
    if (!windowParams.empty())
      fn->setAttr("tpu.window_params", b.getArrayAttr(windowParams));
    fn->setAttr("tpu.double_buffer_capacity",
                b.getI64IntegerAttr(bufferCap));

    Block *entry = fn.addEntryBlock();
    b.setInsertionPointToStart(entry);

    // Collect SSA handles for input and output HBM arguments.
    SmallVector<Value> inputHbmArgs, outputHbmArgs;
    for (unsigned i = 0; i < allParams.size(); ++i) {
      if (allParams[i].isInput) inputHbmArgs.push_back(entry->getArgument(i));
      else outputHbmArgs.push_back(entry->getArgument(i));
    }

    // Determine canonical compute tile geometry `[M, N]` and accumulator dtype.
    int64_t tileM = 8, tileN = 128;
    if (!outputs.empty()) {
      tileM = outputs.front().tileShape[0];
      tileN = outputs.front().tileShape[1];
    } else if (!inputs.empty()) {
      tileM = inputs.front().tileShape[0];
      tileN = inputs.front().tileShape[1];
    }
    Type accElemTy = (!outputs.empty() && isa<FloatType>(outputs.front().elemType))
                         ? outputs.front().elemType
                         : Type(b.getF32Type());
    if (accElemTy.isBF16() || accElemTy.isF16()) accElemTy = b.getF32Type();
    auto accVecTy = VectorType::get({tileM, tileN}, accElemTy);

    Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
    Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);
    Value cCap = b.create<arith::ConstantIndexOp>(loc, bufferCap);
    Value cTrips = b.create<arith::ConstantIndexOp>(loc, tripCount);

    // ------------------------------------------------------------------------
    // Entry Allocation: C-Slot Double-Buffered VMEM Banks & Hardware Semaphores
    // ------------------------------------------------------------------------
    SmallVector<Value> inputVmemBanks;
    SmallVector<Value> inputDmaSems;
    auto dmaSemBankTy = MemRefType::get(
        {bufferCap}, tpu::DMASemaphoreType::get(ctx),
        MemRefLayoutAttrInterface{}, semSpace);
    for (unsigned i = 0; i < inputs.size(); ++i) {
      auto vmemBankTy = MemRefType::get(
          {bufferCap, inputs[i].tileShape[0], inputs[i].tileShape[1]},
          inputs[i].elemType, MemRefLayoutAttrInterface{}, vmemSpace);
      inputVmemBanks.push_back(
          b.create<memref::AllocaOp>(loc, vmemBankTy).getResult());
      inputDmaSems.push_back(
          b.create<tpu::SemAllocOp>(loc, dmaSemBankTy).getResult());
    }

    SmallVector<Value> outputVmemTiles;
    SmallVector<Value> outputDmaSems;
    auto singleDmaSemTy = MemRefType::get(
        {1}, tpu::DMASemaphoreType::get(ctx), MemRefLayoutAttrInterface{},
        semSpace);
    for (unsigned i = 0; i < outputs.size(); ++i) {
      auto outVmemTy = MemRefType::get(
          {outputs[i].tileShape[0], outputs[i].tileShape[1]},
          outputs[i].elemType, MemRefLayoutAttrInterface{}, vmemSpace);
      outputVmemTiles.push_back(
          b.create<memref::AllocaOp>(loc, outVmemTy).getResult());
      outputDmaSems.push_back(
          b.create<tpu::SemAllocOp>(loc, singleDmaSemTy).getResult());
    }

    // Optional credit/core sync semaphore for credit-seeded cyclic or
    // multi-core pipelines (`seeded_items > 0` or `worker.core[0..1]`).
    Value creditSem;
    const bool useCreditSem = (seededCredits > 0) || hasMultiCorePlacement;
    const int64_t initialCreditCount =
        seededCredits > 0 ? seededCredits : bufferCap;
    if (useCreditSem) {
      auto syncSemTy = MemRefType::get({1}, tpu::SemaphoreType::get(ctx),
                                       MemRefLayoutAttrInterface{}, semSpace);
      creditSem = b.create<tpu::SemAllocOp>(loc, syncSemTy).getResult();
      Value cSeed = b.create<arith::ConstantIntOp>(loc, initialCreditCount, 32);
      b.create<tpu::SemSignalOp>(loc, creditSem, cSeed, Value{}, Value{});
    }

    // ------------------------------------------------------------------------
    // Phase 1: Software-Pipelined Prologue (Prime Slot 0: HBM[0] -> VMEM[0])
    // ------------------------------------------------------------------------
    if (useCreditSem) {
      Value cOneI32 = b.create<arith::ConstantIntOp>(loc, 1, 32);
      b.create<tpu::SemWaitOp>(loc, creditSem, cOneI32);
    }
    for (unsigned i = 0; i < inputs.size(); ++i) {
      Value hbm0 = sliceTileFromRank3(b, loc, inputHbmArgs[i], c0);
      Value vmem0 = sliceTileFromRank3(b, loc, inputVmemBanks[i], c0);
      Value sem0 = sliceDmaSemaphore(b, loc, inputDmaSems[i], c0);
      b.create<tpu::EnqueueDMAOp>(loc, hbm0, vmem0, sem0, Value{}, Value{},
                                  Value{}, b.getI32IntegerAttr(0));
    }

    // ------------------------------------------------------------------------
    // Phase 2: Steady-State Software-Pipelined `scf.for`
    //   For k in 0..tripCount:
    //     curSlot  = k % C        (k & 1 when C == 2)
    //     nextSlot = (k + 1) % C  (curSlot ^ 1 when C == 2)
    //     if (k + 1 < tripCount) { enqueue_dma HBM[k+1] -> VMEM[nextSlot] }
    //     wait_dma(sem[curSlot], VMEM[curSlot])
    //     acc = compute(VMEM[curSlot], acc)   // MXU tpu.matmul or VPU math
    // ------------------------------------------------------------------------
    Value zeroScalar = emitZeroConstant(b, loc, accElemTy);
    Value initAcc = b.create<vector::BroadcastOp>(loc, accVecTy, zeroScalar);

    auto forOp = b.create<scf::ForOp>(
        loc, c0, cTrips, c1, ValueRange{initAcc},
        [&](OpBuilder &lb, Location lloc, Value iv, ValueRange iterArgs) {
          Value acc = iterArgs[0];
          Value kNext = lb.create<arith::AddIOp>(lloc, iv, c1);
          Value curSlot, nextSlot;
          if (bufferCap == 2) {
            curSlot = lb.create<arith::AndIOp>(lloc, iv, c1);
            nextSlot = lb.create<arith::XOrIOp>(lloc, curSlot, c1);
          } else {
            curSlot = lb.create<arith::RemUIOp>(lloc, iv, cCap);
            nextSlot = lb.create<arith::RemUIOp>(lloc, kNext, cCap);
          }

          // Guarded lookahead prefetch into `nextSlot` (overlapped with MXU/VPU!).
          Value hasNext = lb.create<arith::CmpIOp>(
              lloc, arith::CmpIPredicate::ult, kNext, cTrips);
          lb.create<scf::IfOp>(
              lloc, hasNext,
              [&](OpBuilder &tb, Location tloc) {
                if (useCreditSem) {
                  Value cOneI32 = tb.create<arith::ConstantIntOp>(tloc, 1, 32);
                  tb.create<tpu::SemWaitOp>(tloc, creditSem, cOneI32);
                }
                for (unsigned i = 0; i < inputs.size(); ++i) {
                  Value hbmNext =
                      sliceTileFromRank3(tb, tloc, inputHbmArgs[i], kNext);
                  Value vmemNext =
                      sliceTileFromRank3(tb, tloc, inputVmemBanks[i], nextSlot);
                  Value semNext =
                      sliceDmaSemaphore(tb, tloc, inputDmaSems[i], nextSlot);
                  tb.create<tpu::EnqueueDMAOp>(tloc, hbmNext, vmemNext, semNext,
                                               Value{}, Value{}, Value{},
                                               tb.getI32IntegerAttr(0));
                }
                tb.create<scf::YieldOp>(tloc);
              });

          // Wait for `curSlot`'s DMA to finish and load tiles into VREGs.
          SmallVector<Value> loadedTiles;
          for (unsigned i = 0; i < inputs.size(); ++i) {
            Value hbmCur = sliceTileFromRank3(lb, lloc, inputHbmArgs[i], iv);
            Value vmemCur =
                sliceTileFromRank3(lb, lloc, inputVmemBanks[i], curSlot);
            Value semCur = sliceDmaSemaphore(lb, lloc, inputDmaSems[i], curSlot);
            emitWaitDma(lb, lloc, semCur, hbmCur, vmemCur, options.useWaitDma2);

            auto tileMr = cast<MemRefType>(vmemCur.getType());
            auto vecTy = VectorType::get(tileMr.getShape(),
                                         tileMr.getElementType());
            Value loaded = lb.create<tpu::VectorLoadOp>(
                lloc, vecTy, vmemCur, ValueRange{c0, c0});
            loadedTiles.push_back(loaded);
          }

          // Consumer stage compute on `curSlot`.
          Value nextAcc = acc;
          if (useMXU && loadedTiles.size() >= 2) {
            auto dotNums = tpu::DotDimensionNumbersAttr::get(
                ctx, /*lhs_contracting_dims=*/{1},
                /*rhs_contracting_dims=*/{0}, /*lhs_batch_dims=*/{},
                /*rhs_batch_dims=*/{}, /*output_dim_order=*/{0, 0, 1, 1});
            nextAcc = lb.create<tpu::MatmulOp>(
                            lloc, accVecTy, loadedTiles[0], loadedTiles[1], acc,
                            dotNums)
                          .getResult();
          } else if (useMXU && loadedTiles.size() == 1) {
            auto dotNums = tpu::DotDimensionNumbersAttr::get(
                ctx, {1}, {0}, {}, {}, {0, 0, 1, 1});
            nextAcc = lb.create<tpu::MatmulOp>(
                            lloc, accVecTy, loadedTiles[0], loadedTiles[0], acc,
                            dotNums)
                          .getResult();
          } else if (!loadedTiles.empty()) {
            Value rhs = loadedTiles[0];
            if (rhs.getType() != accVecTy) {
              auto rVec = cast<VectorType>(rhs.getType());
              if (rVec.getShape() == accVecTy.getShape() &&
                  isa<FloatType>(rVec.getElementType()) &&
                  isa<FloatType>(accElemTy)) {
                if (cast<FloatType>(rVec.getElementType()).getWidth() <
                    cast<FloatType>(accElemTy).getWidth()) {
                  rhs = lb.create<arith::ExtFOp>(lloc, accVecTy, rhs);
                } else {
                  rhs = lb.create<arith::TruncFOp>(lloc, accVecTy, rhs);
                }
              } else {
                rhs = acc;
              }
            }
            nextAcc = lb.create<arith::AddFOp>(lloc, acc, rhs);
          }

          // Release slot credit back to producer once `curSlot` has been read!
          if (useCreditSem) {
            Value cOneI32 = lb.create<arith::ConstantIntOp>(lloc, 1, 32);
            lb.create<tpu::SemSignalOp>(lloc, creditSem, cOneI32, Value{},
                                        Value{});
          }

          lb.create<scf::YieldOp>(lloc, ValueRange{nextAcc});
        });

    Value finalAcc = forOp.getResult(0);

    // ------------------------------------------------------------------------
    // Phase 3: Epilogue (Store Final Tile VREG -> VMEM -> HBM + Drain)
    // ------------------------------------------------------------------------
    for (unsigned i = 0; i < outputs.size(); ++i) {
      auto outMr = cast<MemRefType>(outputVmemTiles[i].getType());
      auto outVecTy = VectorType::get(outMr.getShape(), outMr.getElementType());
      Value outVec = finalAcc;
      if (outVecTy != accVecTy) {
        if (outVecTy.getShape() == accVecTy.getShape() &&
            isa<FloatType>(outVecTy.getElementType()) &&
            isa<FloatType>(accElemTy)) {
          outVec = b.create<arith::TruncFOp>(loc, outVecTy, finalAcc);
        } else {
          Value z = emitZeroConstant(b, loc, outMr.getElementType());
          outVec = b.create<vector::BroadcastOp>(loc, outVecTy, z);
        }
      }
      b.create<tpu::VectorStoreOp>(loc, outVec, outputVmemTiles[i],
                                   ValueRange{c0, c0});
      Value hbmDst = sliceTileFromRank3(b, loc, outputHbmArgs[i], c0);
      b.create<tpu::EnqueueDMAOp>(loc, outputVmemTiles[i], hbmDst,
                                  outputDmaSems[i], Value{}, Value{}, Value{},
                                  b.getI32IntegerAttr(0));
      emitWaitDma(b, loc, outputDmaSems[i], outputVmemTiles[i], hbmDst,
                  options.useWaitDma2);
    }

    // Drain initial credit semaphore count back to 0 for clean exit balance.
    if (useCreditSem) {
      Value cSeed = b.create<arith::ConstantIntOp>(loc, initialCreditCount, 32);
      b.create<tpu::SemWaitOp>(loc, creditSem, cSeed);
    }

    b.create<func::ReturnOp>(loc);

    if (outSchedules) {
      TPUPipelineScheduleSummary sum;
      sum.pipelineName = pipeline.name;
      sum.entryFuncName = workerName;
      sum.bufferCapacity = bufferCap;
      sum.tripCount = tripCount;
      sum.seededCredits = seededCredits;
      sum.usesMXUMatmul = useMXU;
      sum.usesCreditSemaphore = useCreditSem;
      sum.hasPrologue = true;
      sum.hasSteadyStateLoop = true;
      sum.hasEpilogue = true;
      sum.tileShape = {tileM, tileN};
      outSchedules->push_back(std::move(sum));
    }
  }

  return verifyMosaicTPUStructuralBaseline(module);
}

std::unique_ptr<Pass> createMetreonTPUPipelineLoweringPass(
    const MosaicTPULoweringOptions &options) {
  return std::make_unique<MetreonTPUPipelineLoweringPass>(options);
}

} // namespace metreon
