#include "metreon/MLIR/TPULowering.h"

#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/MosaicTPUDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <charconv>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace metreon {

const TPUResourceSoALayout *
TPUResourceSoALayoutTable::findByPool(StringRef poolSymbol) const {
  for (const auto &layout : layouts) {
    if (layout.poolSymbol == poolSymbol) return &layout;
  }
  return nullptr;
}

const TPUResourceSoALayout *
TPUResourceSoALayoutTable::findByResource(StringRef resourceName) const {
  for (const auto &layout : layouts) {
    if (layout.resourceName == resourceName) return &layout;
  }
  return nullptr;
}

namespace {

std::optional<std::int64_t> parsePositiveInt(StringRef text) {
  if (text.empty()) return std::nullopt;
  std::int64_t val = 0;
  const auto [ptr, ec] =
      std::from_chars(text.data(), text.data() + text.size(), val);
  if (ec != std::errc{} || ptr != text.data() + text.size() || val <= 0)
    return std::nullopt;
  return val;
}

Type resolveScalarName(MLIRContext *ctx, StringRef name) {
  if (name == "bool") return IntegerType::get(ctx, 1);
  if (name == "index") return IndexType::get(ctx);
  if (name == "f16") return Float16Type::get(ctx);
  if (name == "bf16") return BFloat16Type::get(ctx);
  if (name == "f32") return Float32Type::get(ctx);
  if (name == "f64") return Float64Type::get(ctx);
  if (name == "f8e4m3fn") return Float8E4M3FNType::get(ctx);
  if (name == "f8e5m2") return Float8E5M2Type::get(ctx);
  if ((name.starts_with("i") || name.starts_with("u")) && name.size() > 1) {
    if (auto w = parsePositiveInt(name.drop_front(1)); w && *w <= 65536)
      return IntegerType::get(ctx, static_cast<unsigned>(*w));
  }
  return {};
}

std::string normalizeTPUMemorySpace(StringRef raw) {
  if (raw == "tpu::hbm" || raw == "hbm") return "hbm";
  if (raw == "tpu::vmem" || raw == "vmem") return "vmem";
  if (raw == "tpu::smem" || raw == "smem") return "smem";
  if (raw == "tpu::cmem" || raw == "cmem") return "cmem";
  if (raw == "tpu::semaphore_mem" || raw == "semaphore_mem")
    return "semaphore_mem";
  return "";
}

tpu::MemorySpace toMosaicMemorySpaceEnum(StringRef space) {
  if (space == "hbm") return tpu::MemorySpace::hbm;
  if (space == "smem") return tpu::MemorySpace::smem;
  if (space == "cmem") return tpu::MemorySpace::cmem;
  if (space == "semaphore_mem") return tpu::MemorySpace::semaphore_mem;
  return tpu::MemorySpace::vmem;
}

tpu::MemorySpaceAttr makeMemorySpaceAttr(MLIRContext *ctx, StringRef space) {
  return tpu::MemorySpaceAttr::get(ctx, toMosaicMemorySpaceEnum(space));
}

bool isTPUResourceOrPool(ResourceOp resOp,
                         const std::vector<ResourcePoolOp> &pools) {
  if (auto pol = resOp.getSoaPolicy(); pol && pol->starts_with("tpu_"))
    return true;
  for (ResourcePoolOp pool : pools) {
    if (auto ms = pool.getMemorySpace(); ms && ms->starts_with("tpu::"))
      return true;
  }
  for (Operation &op : resOp.getBody().front()) {
    if (auto st = dyn_cast<StateOp>(op)) {
      if (auto sc = st.getAccumulatorScope()) {
        if (auto n = sc->getAs<StringAttr>("name");
            n && n.getValue().starts_with("tpu::"))
          return true;
      }
    }
  }
  return false;
}

struct PhysicalTPUFieldSpec {
  Type elementType;
  std::vector<std::int64_t> tileShape;
  std::string memorySpaceOverride; // empty => inherit pool space
  bool isDmaSemaphore = false;
  bool isBarrierSemaphore = false;
};

void extractShapeDimsFromAttrArray(ArrayAttr args,
                                   std::vector<std::int64_t> &out) {
  for (Attribute a : args) {
    auto d = dyn_cast<DictionaryAttr>(a);
    if (!d) continue;
    auto n = d.getAs<StringAttr>("name");
    auto sub = d.getAs<ArrayAttr>("arguments");
    if (!n) continue;
    if (n.getValue() == "shape" && sub) {
      extractShapeDimsFromAttrArray(sub, out);
    } else if (auto v = parsePositiveInt(n.getValue())) {
      out.push_back(*v);
    }
  }
}

FailureOr<PhysicalTPUFieldSpec>
resolvePhysicalTPUField(Operation *diagOp, DictionaryAttr fieldDict,
                        const std::vector<std::int64_t> &poolTileShape) {
  auto typeAttr = fieldDict.getAs<TypeAttr>("type");
  auto fieldName = fieldDict.getAs<StringAttr>("name");
  if (!typeAttr || !fieldName) {
    return diagOp->emitOpError("malformed TPU state field metadata"), failure();
  }
  MLIRContext *ctx = diagOp->getContext();
  Type ty = typeAttr.getValue();
  while (auto owned = dyn_cast<OwnedType>(ty)) ty = owned.getValueType();
  while (auto view = dyn_cast<ViewType>(ty)) ty = view.getValueType();

  if (isa<IntegerType, FloatType, IndexType>(ty)) {
    return PhysicalTPUFieldSpec{ty, {}, "", false, false};
  }
  if (isa<tpu::DMASemaphoreType>(ty)) {
    return PhysicalTPUFieldSpec{ty, {}, "semaphore_mem", true, false};
  }
  if (isa<tpu::SemaphoreType>(ty)) {
    return PhysicalTPUFieldSpec{ty, {}, "semaphore_mem", false, true};
  }
  if (auto mr = dyn_cast<MemRefType>(ty)) {
    std::vector<std::int64_t> shape;
    if (mr.hasStaticShape()) {
      for (int64_t d : mr.getShape()) shape.push_back(d);
    } else {
      shape = poolTileShape;
    }
    return PhysicalTPUFieldSpec{mr.getElementType(), shape, "", false, false};
  }
  if (auto unres = dyn_cast<UnresolvedType>(ty)) {
    DictionaryAttr src = unres.getSourceType();
    auto nameAttr = src.getAs<StringAttr>("name");
    auto argsAttr = src.getAs<ArrayAttr>("arguments");
    if (!nameAttr || !argsAttr) {
      return diagOp->emitOpError("malformed unresolved type on TPU field `")
                 << fieldName.getValue() << "`",
             failure();
    }
    const StringRef name = nameAttr.getValue();

    // `event<tpu::LocalDma|RemoteDma>` / `tpu::dma_semaphore` -> !tpu.dma_semaphore
    if (name == "event" || name == "completion" || name == "tpu::dma_semaphore") {
      return PhysicalTPUFieldSpec{
          tpu::DMASemaphoreType::get(ctx), {}, "semaphore_mem", true, false};
    }
    if (name == "tpu::semaphore" || name == "tpu::barrier_semaphore") {
      return PhysicalTPUFieldSpec{
          tpu::SemaphoreType::get(ctx), {}, "semaphore_mem", false, true};
    }

    // TPU tile / buffer / span types: extract element type and ND shape.
    if (name == "tpu::vmem_tile" || name == "tpu::vmem_span" ||
        name == "tpu::vmem_buffer" || name == "tpu::hbm_span" ||
        name == "tpu::hbm_buffer" || name == "tpu::smem_tile" ||
        name == "tpu::smem_span" || name == "tpu::smem_buffer" ||
        name == "buffer" || name == "Buffer" || name == "tile") {
      Type elemTy = Float32Type::get(ctx);
      std::vector<std::int64_t> shape;
      for (Attribute a : argsAttr) {
        auto d = dyn_cast<DictionaryAttr>(a);
        if (!d) continue;
        auto n = d.getAs<StringAttr>("name");
        if (!n) continue;
        if (Type resolved = resolveScalarName(ctx, n.getValue())) {
          elemTy = resolved;
        }
      }
      extractShapeDimsFromAttrArray(argsAttr, shape);
      if (shape.empty()) shape = poolTileShape;
      if (shape.empty()) shape = {8, 128}; // canonical TPU VREG tile fallback

      std::string spaceOverride;
      if (name.starts_with("tpu::vmem")) spaceOverride = "vmem";
      else if (name.starts_with("tpu::hbm")) spaceOverride = "hbm";
      else if (name.starts_with("tpu::smem")) spaceOverride = "smem";
      return PhysicalTPUFieldSpec{elemTy, std::move(shape), spaceOverride,
                                  false, false};
    }
  }

  return diagOp->emitOpError(
             "cannot derive TPU ND MemRef SoA layout for field `")
             << fieldName.getValue() << "`",
         failure();
}

MemRefType buildBankMemRefType(MLIRContext *ctx, std::int64_t capacity,
                               const PhysicalTPUFieldSpec &spec,
                               StringRef effectiveSpace) {
  SmallVector<int64_t> dims;
  dims.push_back(std::max<std::int64_t>(1, capacity));
  for (int64_t d : spec.tileShape) dims.push_back(d);
  return MemRefType::get(dims, spec.elementType, MemRefLayoutAttrInterface{},
                         makeMemorySpaceAttr(ctx, effectiveSpace));
}

LogicalResult deriveTPULayout(ResourceOp resOp, ResourcePoolOp poolOp,
                              TPUResourceSoALayout &layout) {
  MLIRContext *ctx = resOp.getContext();
  layout.resourceName = resOp.getSymName().str();
  layout.poolSymbol = poolOp ? poolOp.getSymName().str() : "";
  layout.soaPolicy = resOp.getSoaPolicy() ? resOp.getSoaPolicy()->str() : "";
  layout.capacity = (poolOp && poolOp.getCapacity())
                        ? static_cast<std::int64_t>(*poolOp.getCapacity())
                        : 1;

  // Determine canonical TPU memory space.
  std::string space;
  if (poolOp && poolOp.getMemorySpace())
    space = normalizeTPUMemorySpace(*poolOp.getMemorySpace());
  if (space.empty()) {
    if (layout.soaPolicy == "tpu_hbm_pool") space = "hbm";
    else if (layout.soaPolicy == "tpu_smem_pool") space = "smem";
    else space = "vmem";
  }
  layout.memorySpace = space;

  // Preserve declared ND tile_shape (e.g., [128, 128] or [8, 128]).
  if (poolOp && poolOp.getTileShape()) {
    for (int64_t d : *poolOp.getTileShape()) layout.tileShape.push_back(d);
  } else if (poolOp && poolOp.getTileExtent()) {
    layout.tileShape.push_back(static_cast<std::int64_t>(*poolOp.getTileExtent()));
  }

  // Unify fields across all states of `resOp`.
  std::map<std::string, std::size_t> bankByField;
  for (Operation &op : resOp.getBody().front()) {
    auto stateOp = dyn_cast<StateOp>(op);
    if (!stateOp) continue;
    layout.stateOrder.push_back(stateOp.getSymName().str());
    if (auto sc = stateOp.getAccumulatorScope()) {
      if (auto n = sc->getAs<StringAttr>("name"))
        layout.accumulatorScope = n.getValue().str();
      if (auto opAttr = sc->getAs<StringAttr>("op"))
        layout.accumulatorOp = opAttr.getValue().str();
      else
        layout.accumulatorOp = "add";
    }
    for (Attribute attr : stateOp.getFields()) {
      auto fieldDict = dyn_cast<DictionaryAttr>(attr);
      if (!fieldDict) continue;
      auto fnameAttr = fieldDict.getAs<StringAttr>("name");
      if (!fnameAttr) continue;
      const std::string fname = fnameAttr.getValue().str();
      auto specOrErr = resolvePhysicalTPUField(stateOp, fieldDict, layout.tileShape);
      if (failed(specOrErr)) return failure();
      const PhysicalTPUFieldSpec &spec = *specOrErr;
      const std::string bankSpace =
          spec.memorySpaceOverride.empty() ? layout.memorySpace
                                           : spec.memorySpaceOverride;
      MemRefType bankTy =
          buildBankMemRefType(ctx, layout.capacity, spec, bankSpace);

      if (auto it = bankByField.find(fname); it != bankByField.end()) {
        const auto &existing = layout.banks[it->second];
        if (existing.memrefType != bankTy) {
          return stateOp.emitOpError("TPU SoA field `")
                     << fname
                     << "` has conflicting physical types across resource states",
                 failure();
        }
        continue;
      }
      TPUSoAFieldBank bank;
      bank.fieldName = fname;
      bank.elementType = spec.elementType;
      bank.tileShape = spec.tileShape;
      bank.memorySpace = bankSpace;
      bank.isDmaSemaphore = spec.isDmaSemaphore;
      bank.isBarrierSemaphore = spec.isBarrierSemaphore;
      bank.memrefType = bankTy;
      bankByField[fname] = layout.banks.size();
      layout.banks.push_back(std::move(bank));
    }
  }

  return success();
}

DictionaryAttr serializeLayout(OpBuilder &b, const TPUResourceSoALayout &layout) {
  SmallVector<Attribute> stateAttrs;
  for (const auto &s : layout.stateOrder)
    stateAttrs.push_back(b.getStringAttr(s));
  SmallVector<Attribute> bankAttrs;
  for (const auto &bank : layout.banks) {
    SmallVector<Attribute> tsAttrs;
    for (int64_t d : bank.tileShape) tsAttrs.push_back(b.getI64IntegerAttr(d));
    bankAttrs.push_back(b.getDictionaryAttr({
        b.getNamedAttr("field", b.getStringAttr(bank.fieldName)),
        b.getNamedAttr("element_type", TypeAttr::get(bank.elementType)),
        b.getNamedAttr("tile_shape", b.getArrayAttr(tsAttrs)),
        b.getNamedAttr("memory_space", b.getStringAttr(bank.memorySpace)),
        b.getNamedAttr("is_dma_semaphore", b.getBoolAttr(bank.isDmaSemaphore)),
        b.getNamedAttr("is_barrier_semaphore",
                       b.getBoolAttr(bank.isBarrierSemaphore)),
        b.getNamedAttr("is_dynamic_state_tag",
                       b.getBoolAttr(bank.isDynamicStateTag)),
        b.getNamedAttr("memref_type", TypeAttr::get(bank.memrefType))}));
  }
  SmallVector<Attribute> layoutShapeAttrs;
  for (int64_t d : layout.tileShape)
    layoutShapeAttrs.push_back(b.getI64IntegerAttr(d));
  return b.getDictionaryAttr({
      b.getNamedAttr("resource", b.getStringAttr(layout.resourceName)),
      b.getNamedAttr("pool", b.getStringAttr(layout.poolSymbol)),
      b.getNamedAttr("soa_policy", b.getStringAttr(layout.soaPolicy)),
      b.getNamedAttr("memory_space", b.getStringAttr(layout.memorySpace)),
      b.getNamedAttr("capacity", b.getI64IntegerAttr(layout.capacity)),
      b.getNamedAttr("tile_shape", b.getArrayAttr(layoutShapeAttrs)),
      b.getNamedAttr("accumulator_scope",
                     b.getStringAttr(layout.accumulatorScope)),
      b.getNamedAttr("accumulator_op", b.getStringAttr(layout.accumulatorOp)),
      b.getNamedAttr("uses_dynamic_state_tag",
                     b.getBoolAttr(layout.usesDynamicStateTag)),
      b.getNamedAttr("states", b.getArrayAttr(stateAttrs)),
      b.getNamedAttr("banks", b.getArrayAttr(bankAttrs))});
}

// Rewrites `!metreon.resource<@R::@S, ...>` types on functions, block args,
// calls, returns, and allocas into TPU SoA handles (1-to-N expanded HBM banks +
// index slot for HBM pools; index slot + entry-block `memref.alloca`/`tpu.sem_alloc`
// for VMEM/SMEM pools) using `builtin.unrealized_conversion_cast` bridges for
// Stage 3B-TPU ops.
LogicalResult convertFunctionResourceTypes(
    ModuleOp module, const TPUResourceSoALayoutTable &table) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);

  // Materialize on-chip VMEM/SMEM/semaphore_mem SoA backing storage in every
  // function that uses a VMEM/SMEM TPU resource pool.
  auto materializeOnChipPools = [&](func::FuncOp fn) {
    if (fn.isExternal() || fn.getBody().empty()) return;
    std::set<std::string> usedResources;
    fn.walk([&](Operation *op) {
      auto checkTy = [&](Type t) {
        if (auto rt = dyn_cast<ResourceType>(t))
          usedResources.insert(rt.getState().getRootReference().str());
      };
      for (Type t : op->getOperandTypes()) checkTy(t);
      for (Type t : op->getResultTypes()) checkTy(t);
      if (auto sc = dyn_cast<StateConstructOp>(op); sc && sc.getPoolAttr()) {
        if (const auto *lay = table.findByPool(sc.getPoolAttr().getLeafReference()))
          usedResources.insert(lay->resourceName);
      }
    });
    if (usedResources.empty()) return;

    Block &entry = fn.getBody().front();
    b.setInsertionPointToStart(&entry);
    for (const auto &resName : usedResources) {
      const auto *lay = table.findByResource(resName);
      if (!lay || lay->memorySpace == "hbm") continue;
      for (const auto &bank : lay->banks) {
        Operation *allocOp = nullptr;
        if (bank.isDmaSemaphore || bank.isBarrierSemaphore) {
          allocOp = b.create<tpu::SemAllocOp>(fn.getLoc(), bank.memrefType);
        } else {
          allocOp = b.create<memref::AllocaOp>(fn.getLoc(), bank.memrefType);
        }
        allocOp->setAttr("metreon.tpu_soa_resource",
                         b.getStringAttr(lay->resourceName));
        allocOp->setAttr("metreon.tpu_soa_pool",
                         b.getStringAttr(lay->poolSymbol));
        allocOp->setAttr("metreon.tpu_soa_field",
                         b.getStringAttr(bank.fieldName));
      }
    }
  };

  module.walk([&](func::FuncOp fn) { materializeOnChipPools(fn); });

  // Build 1-to-N TypeConverter for TPU `!metreon.resource` types.
  TypeConverter converter;
  converter.addConversion([](Type t) { return t; });
  converter.addConversion(
      [&](ResourceType rt, SmallVectorImpl<Type> &results) -> LogicalResult {
        const std::string resName = rt.getState().getRootReference().str();
        const auto *lay = table.findByResource(resName);
        if (!lay) {
          results.push_back(rt); // Non-TPU resource left untouched.
          return success();
        }
        if (lay->memorySpace == "hbm") {
          for (const auto &bank : lay->banks) {
            if (bank.memorySpace == "hbm") results.push_back(bank.memrefType);
          }
        }
        results.push_back(IndexType::get(ctx)); // physical slot coordinate
        return success();
      });

  // Rewrite `func.func` signatures, `func.call`, and `func.return` for TPU resources.
  bool anyConverted = false;
  module.walk([&](func::FuncOp fn) {
    auto fnTy = fn.getFunctionType();
    bool touchesTpuRes = false;
    auto checkTypeList = [&](TypeRange types) {
      for (Type t : types) {
        if (auto rt = dyn_cast<ResourceType>(t)) {
          if (table.findByResource(rt.getState().getRootReference()))
            touchesTpuRes = true;
        }
      }
    };
    checkTypeList(fnTy.getInputs());
    checkTypeList(fnTy.getResults());
    if (!touchesTpuRes) return;
    anyConverted = true;

    TypeConverter::SignatureConversion sigConv(fnTy.getNumInputs());
    for (unsigned i = 0; i < fnTy.getNumInputs(); ++i) {
      SmallVector<Type> conv;
      if (succeeded(converter.convertTypes(fnTy.getInput(i), conv))) {
        sigConv.addInputs(i, conv);
      } else {
        sigConv.addInputs(i, fnTy.getInput(i));
      }
    }
    SmallVector<Type> newResults;
    for (Type r : fnTy.getResults()) {
      (void)converter.convertTypes(r, newResults);
    }

    fn.setType(FunctionType::get(ctx, sigConv.getConvertedTypes(), newResults));
    if (!fn.isExternal() && !fn.getBody().empty()) {
      Block &entry = fn.getBody().front();
      SmallVector<Type> oldArgTypes(entry.getArgumentTypes());
      SmallVector<Location> oldArgLocs;
      for (BlockArgument arg : entry.getArguments())
        oldArgLocs.push_back(arg.getLoc());

      // Append new converted args, bridge old args via UnrealizedConversionCast,
      // and erase old args.
      b.setInsertionPointToStart(&entry);
      unsigned oldCount = entry.getNumArguments();
      for (unsigned i = 0; i < oldCount; ++i) {
        SmallVector<Type> conv;
        (void)converter.convertTypes(oldArgTypes[i], conv);
        SmallVector<Value> newArgs;
        for (Type ct : conv)
          newArgs.push_back(entry.addArgument(ct, oldArgLocs[i]));
        if (conv.size() == 1 && conv[0] == oldArgTypes[i]) {
          entry.getArgument(i).replaceAllUsesWith(newArgs[0]);
        } else {
          auto cast = b.create<UnrealizedConversionCastOp>(
              oldArgLocs[i], oldArgTypes[i], newArgs);
          entry.getArgument(i).replaceAllUsesWith(cast.getResult(0));
        }
      }
      entry.eraseArguments(0, oldCount);

      // Update func.return ops inside `fn` to unpack resource operands.
      fn.walk([&](func::ReturnOp ret) {
        if (ret.getNumOperands() == 0) return;
        b.setInsertionPoint(ret);
        SmallVector<Value> newRetVals;
        for (Value v : ret.getOperands()) {
          SmallVector<Type> conv;
          (void)converter.convertTypes(v.getType(), conv);
          if (conv.size() == 1 && conv[0] == v.getType()) {
            newRetVals.push_back(v);
          } else {
            auto cast =
                b.create<UnrealizedConversionCastOp>(ret.getLoc(), conv, v);
            newRetVals.append(cast.result_begin(), cast.result_end());
          }
        }
        ret->setOperands(newRetVals);
      });
    }
  });

  // Update func.call ops targeting converted TPU resource functions.
  if (anyConverted) {
    module.walk([&](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee) return;
      if (call.getOperandTypes() == callee.getFunctionType().getInputs() &&
          call.getResultTypes() == callee.getFunctionType().getResults()) {
        return;
      }
      b.setInsertionPoint(call);
      SmallVector<Value> newOperands;
      for (Value v : call.getOperands()) {
        SmallVector<Type> conv;
        (void)converter.convertTypes(v.getType(), conv);
        if (conv.size() == 1 && conv[0] == v.getType()) {
          newOperands.push_back(v);
        } else {
          auto cast =
              b.create<UnrealizedConversionCastOp>(call.getLoc(), conv, v);
          newOperands.append(cast.result_begin(), cast.result_end());
        }
      }
      auto newCall = b.create<func::CallOp>(
          call.getLoc(), call.getCalleeAttr(),
          callee.getFunctionType().getResults(), newOperands);
      unsigned resCursor = 0;
      for (OpResult oldRes : call.getResults()) {
        SmallVector<Type> conv;
        (void)converter.convertTypes(oldRes.getType(), conv);
        ValueRange slice = newCall.getResults().slice(resCursor, conv.size());
        resCursor += conv.size();
        if (conv.size() == 1 && conv[0] == oldRes.getType()) {
          oldRes.replaceAllUsesWith(slice[0]);
        } else {
          auto cast = b.create<UnrealizedConversionCastOp>(
              call.getLoc(), oldRes.getType(), slice);
          oldRes.replaceAllUsesWith(cast.getResult(0));
        }
      }
      call.erase();
    });
  }

  return success();
}

struct MetreonResourceToTPUMemRefPass
    : PassWrapper<MetreonResourceToTPUMemRefPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonResourceToTPUMemRefPass)

  StringRef getArgument() const final {
    return "metreon-resource-to-tpu-memref";
  }
  StringRef getDescription() const final {
    return "Stage 3A-TPU: Lower TPU Metreon resources and pools to ND tiled "
           "SoA MemRefs in #tpu.memory_space<hbm|vmem|smem|semaphore_mem>";
  }

  void runOnOperation() override {
    if (failed(lowerMetreonResourcesToTPUMemRefSoA(getOperation())))
      signalPassFailure();
  }
};

} // namespace

LogicalResult lowerMetreonResourcesToTPUMemRefSoA(
    ModuleOp module, TPUResourceSoALayoutTable *outLayout) {
  MLIRContext *ctx = module.getContext();
  ctx->getOrLoadDialect<tpu::MosaicTPUDialect>();
  ctx->getOrLoadDialect<memref::MemRefDialect>();
  ctx->getOrLoadDialect<arith::ArithDialect>();
  ctx->getOrLoadDialect<func::FuncDialect>();

  // Collect TPU resource declarations and their associated pools.
  std::map<std::string, ResourceOp> resources;
  std::map<std::string, std::vector<ResourcePoolOp>> poolsByResource;
  module.walk([&](ResourceOp r) { resources[r.getSymName().str()] = r; });
  module.walk([&](ResourcePoolOp p) {
    poolsByResource[p.getResource().getRootReference().str()].push_back(p);
  });

  TPUResourceSoALayoutTable table;
  for (const auto &[resName, resOp] : resources) {
    const auto &pools = poolsByResource[resName];
    if (!isTPUResourceOrPool(resOp, pools)) continue;
    if (pools.empty()) {
      TPUResourceSoALayout lay;
      if (failed(deriveTPULayout(resOp, ResourcePoolOp{}, lay)))
        return failure();
      table.layouts.push_back(std::move(lay));
    } else {
      for (ResourcePoolOp poolOp : pools) {
        TPUResourceSoALayout lay;
        if (failed(deriveTPULayout(resOp, poolOp, lay))) return failure();
        table.layouts.push_back(std::move(lay));
      }
    }
  }

  if (table.layouts.empty()) {
    if (outLayout) *outLayout = table;
    return success();
  }

  if (failed(convertFunctionResourceTypes(module, table))) return failure();

  OpBuilder b(ctx);
  SmallVector<Attribute> serialized;
  for (const auto &lay : table.layouts)
    serialized.push_back(serializeLayout(b, lay));
  module->setAttr("metreon.tpu_soa_layouts", b.getArrayAttr(serialized));

  if (outLayout) *outLayout = std::move(table);
  return verify(module);
}

std::unique_ptr<Pass> createMetreonResourceToTPUMemRefPass() {
  return std::make_unique<MetreonResourceToTPUMemRefPass>();
}

} // namespace metreon
