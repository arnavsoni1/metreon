#include "metreon/MLIR/ResourceLowering.h"

#include "metreon/MLIR/Dialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/DialectConversion.h"

#include <algorithm>
#include <charconv>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace mlir;

namespace metreon {

const ResourceSoALayout *
ResourceSoALayoutTable::findByPool(StringRef poolSymbol) const {
  for (const auto &layout : layouts) {
    if (layout.poolSymbol == poolSymbol) return &layout;
  }
  return nullptr;
}

const ResourceSoALayout *
ResourceSoALayoutTable::findByResource(StringRef resourceName) const {
  for (const auto &layout : layouts) {
    if (layout.resourceName == resourceName) return &layout;
  }
  return nullptr;
}

namespace {

constexpr std::int64_t kMaxWorkgroupWarps = 32;

std::string sanitizeSymbol(StringRef raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out;
}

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
  if ((name.starts_with("i") || name.starts_with("u")) && name.size() > 1) {
    if (auto w = parsePositiveInt(name.drop_front(1)); w && *w <= 65536)
      return IntegerType::get(ctx, static_cast<unsigned>(*w));
  }
  return {};
}

struct PhysicalFieldSpec {
  Type elementType;
  std::int64_t tileExtent = 1;
  bool isEventTicket = false;
};

// Resolves a declared `metreon.state` field dictionary to its physical rank-1
// SoA element type and per-slot tile extent. Fails closed on opaque/non-physical
// types (e.g. context evidence or unsized buffers with no pool tile_extent).
FailureOr<PhysicalFieldSpec>
resolvePhysicalField(Operation *diagOp, DictionaryAttr fieldDict,
                     std::optional<std::int64_t> poolTileExtent) {
  auto typeAttr = fieldDict.getAs<TypeAttr>("type");
  auto fieldName = fieldDict.getAs<StringAttr>("name");
  if (!typeAttr || !fieldName)
    return diagOp->emitOpError("malformed state field metadata"), failure();

  MLIRContext *ctx = diagOp->getContext();
  Type ty = typeAttr.getValue();
  while (auto owned = dyn_cast<OwnedType>(ty)) ty = owned.getValueType();

  if (isa<IntegerType, FloatType, IndexType>(ty)) {
    return PhysicalFieldSpec{ty, 1, false};
  }
  if (auto memTy = dyn_cast<MemRefType>(ty)) {
    if (!isa<IntegerType, FloatType, IndexType>(memTy.getElementType())) {
      return diagOp->emitOpError("SoA field `")
                 << fieldName.getValue()
                 << "` requires scalar memref element type",
             failure();
    }
    std::int64_t extent = poolTileExtent.value_or(1);
    if (memTy.hasStaticShape()) {
      extent = memTy.getNumElements();
    }
    return PhysicalFieldSpec{memTy.getElementType(), extent, false};
  }
  if (auto unres = dyn_cast<UnresolvedType>(ty)) {
    DictionaryAttr src = unres.getSourceType();
    auto nameAttr = src.getAs<StringAttr>("name");
    auto argsAttr = src.getAs<ArrayAttr>("arguments");
    if (!nameAttr || !argsAttr) {
      return diagOp->emitOpError("malformed unresolved type on field `")
                 << fieldName.getValue() << "`",
             failure();
    }
    const StringRef name = nameAttr.getValue();

    // `event<...>` (e.g. `event<Copy>`) -> i32 generation/ticket counter bank.
    if (name == "event") {
      return PhysicalFieldSpec{IntegerType::get(ctx, 32), 1, true};
    }

    // `tile<ElemTy, N>` -> linearized rank-1 tile bank `[slot * N + elem]`.
    if (name == "tile" && argsAttr.size() == 2) {
      auto elemDict = dyn_cast<DictionaryAttr>(argsAttr[0]);
      auto lenDict = dyn_cast<DictionaryAttr>(argsAttr[1]);
      if (elemDict && lenDict) {
        auto elemName = elemDict.getAs<StringAttr>("name");
        auto lenName = lenDict.getAs<StringAttr>("name");
        Type elemTy = elemName ? resolveScalarName(ctx, elemName.getValue()) : Type{};
        auto len = lenName ? parsePositiveInt(lenName.getValue()) : std::nullopt;
        if (elemTy && len) {
          return PhysicalFieldSpec{elemTy, *len, false};
        }
      }
    }

    // `buffer<S, ElemTy, N>` / `Buffer<S, ElemTy, N>`
    if ((name == "buffer" || name == "Buffer") && argsAttr.size() == 3) {
      auto elemDict = dyn_cast<DictionaryAttr>(argsAttr[1]);
      auto lenDict = dyn_cast<DictionaryAttr>(argsAttr[2]);
      if (elemDict && lenDict) {
        auto elemName = elemDict.getAs<StringAttr>("name");
        auto lenName = lenDict.getAs<StringAttr>("name");
        Type elemTy = elemName ? resolveScalarName(ctx, elemName.getValue()) : Type{};
        auto len = lenName ? parsePositiveInt(lenName.getValue()) : std::nullopt;
        if (elemTy && len) {
          return PhysicalFieldSpec{elemTy, *len, false};
        }
      }
    }

    // `buffer<S>` / `Buffer<S>` / `gpu::span<T>` / `gpu::shared_span<T>` /
    // `host::span<T>` backed by a concrete pool `tile_extent`.
    if (name == "buffer" || name == "Buffer" || name == "gpu::span" ||
        name == "gpu::shared_span" || name == "host::span") {
      Type elemTy = Float32Type::get(ctx);
      if ((name == "gpu::span" || name == "gpu::shared_span" ||
           name == "host::span") &&
          argsAttr.size() == 1) {
        if (auto elemDict = dyn_cast<DictionaryAttr>(argsAttr[0])) {
          if (auto elemName = elemDict.getAs<StringAttr>("name")) {
            Type resolved = resolveScalarName(ctx, elemName.getValue());
            if (!resolved) {
              return diagOp->emitOpError("unsupported span element type `")
                         << elemName.getValue() << "` on field `"
                         << fieldName.getValue() << "`",
                     failure();
            }
            elemTy = resolved;
          }
        }
      }
      if (!poolTileExtent) {
        return diagOp->emitOpError("abstract storage field `")
                   << fieldName.getValue()
                   << "` requires a concrete `tile_extent` on its "
                      "metreon.resource_pool (or explicit `tile<T, N>`) for "
                      "MemRef SoA lowering",
               failure();
      }
      return PhysicalFieldSpec{elemTy, *poolTileExtent, false};
    }
  }

  return diagOp->emitOpError("cannot derive physical MemRef SoA layout for "
                             "field `")
             << fieldName.getValue() << "` of type " << ty,
         failure();
}

MemRefType buildRank1SoAMemRef(MLIRContext *ctx, Type elemTy,
                               std::optional<std::int64_t> totalElems,
                               std::int64_t addressSpace) {
  const std::int64_t dim = totalElems.value_or(ShapedType::kDynamic);
  Attribute memSpace;
  if (addressSpace != 0) {
    memSpace = IntegerAttr::get(IntegerType::get(ctx, 64), addressSpace);
  }
  return MemRefType::get({dim}, elemTy, MemRefLayoutAttrInterface{}, memSpace);
}

std::string policyForAddressSpace(std::int64_t addressSpace) {
  if (addressSpace == 3) return "shared_pool";
  if (addressSpace == 1) return "global_pool";
  return "local_slot";
}

std::int64_t defaultAddressSpaceForPolicy(StringRef policy) {
  if (policy == "shared_pool") return 3;
  if (policy == "global_pool") return 1;
  return 5;
}

bool isBlockAccumulatorScope(DictionaryAttr scopeDict) {
  if (!scopeDict) return false;
  auto name = scopeDict.getAs<StringAttr>("name");
  if (!name) return false;
  const StringRef s = name.getValue();
  return s == "block" || s == "workgroup" || s == "device" || s == "cluster";
}

// Detects whether a resource requires a dynamic `state_tag` bank (either
// explicitly requested via `metreon.dynamic_state_tag` or because a region
// merges handles of different states of the same resource).
bool resourceNeedsDynamicStateTag(ModuleOp module, ResourceOp resOp) {
  if (auto attr = resOp->getAttrOfType<BoolAttr>("metreon.dynamic_state_tag");
      attr && attr.getValue()) {
    return true;
  }
  const StringRef resName = resOp.getSymName();
  bool needsDynamic = false;
  module.walk([&](Operation *op) {
    if (needsDynamic) return;
    if (auto attr = op->getAttrOfType<BoolAttr>("metreon.dynamic_state_tag");
        attr && attr.getValue()) {
      for (Type t : op->getResultTypes()) {
        if (auto rt = dyn_cast<ResourceType>(t);
            rt && rt.getState().getRootReference() == resName) {
          needsDynamic = true;
          return;
        }
      }
    }
  });
  return needsDynamic;
}

// Derives the unified SoA bank table for `(resOp, poolOpOrNull)`.
FailureOr<ResourceSoALayout>
deriveResourceSoALayout(ModuleOp module, ResourceOp resOp,
                        ResourcePoolOp poolOp, StringRef fullPoolSym) {
  MLIRContext *ctx = module.getContext();
  ResourceSoALayout layout;
  layout.resourceName = resOp.getSymName().str();
  layout.poolSymbol = fullPoolSym.str();

  if (poolOp) {
    layout.addressSpace = poolOp.getAddressSpace();
    if (auto cap = poolOp.getCapacity()) layout.capacity = *cap;
    if (auto te = poolOp.getTileExtent()) layout.tileExtent = *te;
    if (auto pol = resOp.getSoaPolicy())
      layout.soaPolicy = pol->str();
    else
      layout.soaPolicy = policyForAddressSpace(layout.addressSpace);
  } else {
    layout.soaPolicy =
        resOp.getSoaPolicy() ? resOp.getSoaPolicy()->str() : "local_slot";
    layout.addressSpace = defaultAddressSpaceForPolicy(layout.soaPolicy);
    layout.capacity = 1;
    layout.tileExtent = 1;
  }

  // Validate policy vs address space consistency when a pool is declared.
  if (poolOp) {
    if (layout.soaPolicy == "shared_pool" && layout.addressSpace != 3) {
      return poolOp.emitOpError("resource `")
                 << layout.resourceName
                 << "` declares soa_policy = \"shared_pool\" but pool uses "
                    "address_space = "
                 << layout.addressSpace << " (expected 3)",
             failure();
    }
    if (layout.soaPolicy == "global_pool" && layout.addressSpace != 1) {
      return poolOp.emitOpError("resource `")
                 << layout.resourceName
                 << "` declares soa_policy = \"global_pool\" but pool uses "
                    "address_space = "
                 << layout.addressSpace << " (expected 1)",
             failure();
    }
  }

  const std::optional<std::int64_t> poolTileOpt =
      poolOp && poolOp.getTileExtent() ? std::optional<std::int64_t>(*poolOp.getTileExtent())
                                       : std::nullopt;
  const std::string bankPrefix =
      "__soa_" +
      sanitizeSymbol(layout.poolSymbol.empty() ? layout.resourceName
                                               : layout.poolSymbol) +
      "_";

  // 1. Unify fields across all states in deterministic declaration order.
  std::map<std::string, std::size_t> bankIndexByField;
  std::set<std::string> scratchFieldsAdded;

  for (Operation &child : resOp.getBody().front()) {
    auto stateOp = dyn_cast<StateOp>(child);
    if (!stateOp) continue;
    layout.stateOrder.push_back(stateOp.getSymName().str());

    const bool needsWgScratch =
        isBlockAccumulatorScope(stateOp.getAccumulatorScopeAttr());

    for (Attribute fAttr : stateOp.getFields()) {
      auto fDict = cast<DictionaryAttr>(fAttr);
      const std::string fName = fDict.getAs<StringAttr>("name").str();
      auto specOrErr = resolvePhysicalField(stateOp, fDict, poolTileOpt);
      if (failed(specOrErr)) return failure();
      const PhysicalFieldSpec spec = *specOrErr;

      auto existing = bankIndexByField.find(fName);
      if (existing != bankIndexByField.end()) {
        const SoAFieldBank &prev = layout.banks[existing->second];
        if (prev.elementType != spec.elementType ||
            prev.tileExtent != spec.tileExtent ||
            prev.isEventTicket != spec.isEventTicket) {
          return stateOp.emitOpError("conflicting physical SoA layout for "
                                     "field `")
                     << fName << "` across states of `" << layout.resourceName
                     << "`",
                 failure();
        }
      } else {
        SoAFieldBank bank;
        bank.fieldName = fName;
        bank.elementType = spec.elementType;
        bank.tileExtent = spec.tileExtent;
        bank.isEventTicket = spec.isEventTicket;
        bank.addressSpace = layout.addressSpace;

        // Global AS-1 and dynamic host pools use rank-1 dynamic memref<?xT, AS>
        // matching Metreon's expanded rank-1 host/device ABI; static AS-3
        // shared globals and AS-5 local slots use static memref<(N*L)xT, AS>.
        std::optional<std::int64_t> totalElems;
        if (layout.addressSpace == 3 || layout.addressSpace == 5) {
          if (!layout.capacity) {
            return (poolOp ? poolOp.getOperation() : resOp.getOperation())
                       ->emitOpError("shared/private SoA pool for `")
                       << layout.resourceName
                       << "` requires a static positive `capacity`",
                   failure();
          }
          totalElems = (*layout.capacity) * spec.tileExtent;
        } else if (layout.addressSpace == 0 && layout.capacity) {
          totalElems = (*layout.capacity) * spec.tileExtent;
        }
        bank.memrefType = buildRank1SoAMemRef(ctx, spec.elementType, totalElems,
                                              layout.addressSpace);
        if (layout.addressSpace == 3) {
          bank.globalSymbol = bankPrefix + sanitizeSymbol(fName);
        }
        bankIndexByField[fName] = layout.banks.size();
        layout.banks.push_back(std::move(bank));
      }

      // 2. Accumulator workgroup scratch bank extension for `block`/`device`/
      //    `cluster` scoped numeric accumulator states.
      if (needsWgScratch && !spec.isEventTicket &&
          isa<IntegerType, FloatType>(spec.elementType) &&
          scratchFieldsAdded.insert(fName).second) {
        SoAFieldBank scratch;
        scratch.fieldName = fName + "_wg_scratch";
        scratch.elementType = spec.elementType;
        scratch.tileExtent = 1;
        scratch.isWorkgroupScratch = true;
        scratch.addressSpace = 3;
        scratch.globalSymbol =
            bankPrefix + sanitizeSymbol(fName) + "_wg_scratch";
        scratch.memrefType = buildRank1SoAMemRef(ctx, spec.elementType,
                                                 kMaxWorkgroupWarps, 3);
        layout.auxScratchBanks.push_back(std::move(scratch));
      }
    }
  }

  // 3. Optional dynamic `state_tag` bank (omitted for zero-cost static typestate).
  layout.usesDynamicStateTag = resourceNeedsDynamicStateTag(module, resOp);
  if (layout.usesDynamicStateTag) {
    SoAFieldBank tagBank;
    tagBank.fieldName = "__state_tag";
    tagBank.elementType = IntegerType::get(ctx, 32);
    tagBank.tileExtent = 1;
    tagBank.isDynamicStateTag = true;
    tagBank.addressSpace = layout.addressSpace;
    std::optional<std::int64_t> totalElems;
    if (layout.addressSpace == 3 || layout.addressSpace == 5) {
      totalElems = layout.capacity.value_or(1);
    } else if (layout.addressSpace == 0 && layout.capacity) {
      totalElems = *layout.capacity;
    }
    tagBank.memrefType = buildRank1SoAMemRef(
        ctx, tagBank.elementType, totalElems, layout.addressSpace);
    if (layout.addressSpace == 3) {
      tagBank.globalSymbol = bankPrefix + "state_tag";
    }
    layout.banks.push_back(std::move(tagBank));
  }

  return layout;
}

// Emits a private `memref.global` at module (or `gpu.module`) scope if not
// already present.
void ensureSharedSoAGlobal(OpBuilder &b, ModuleOp module, Location loc,
                           const SoAFieldBank &bank) {
  if (bank.globalSymbol.empty()) return;
  if (SymbolTable::lookupSymbolIn(module, bank.globalSymbol)) return;
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module.getBody());
  b.create<memref::GlobalOp>(loc, bank.globalSymbol,
                             b.getStringAttr("private"), bank.memrefType,
                             b.getUnitAttr(), /*constant=*/false,
                             IntegerAttr{});
}

// Serializes the derived SoA layout table as structured MLIR attributes on the
// `ModuleOp` so Stage 3B (`MetreonTransitionAndAccumulatorToSCFPass`) can read
// it cleanly across pass boundaries and IR serialization.
ArrayAttr serializeLayoutTable(OpBuilder &b,
                               const ResourceSoALayoutTable &table) {
  auto encodeBank = [&](const SoAFieldBank &bank) -> Attribute {
    SmallVector<NamedAttribute> attrs{
        b.getNamedAttr("field", b.getStringAttr(bank.fieldName)),
        b.getNamedAttr("element_type", TypeAttr::get(bank.elementType)),
        b.getNamedAttr("tile_extent", b.getI64IntegerAttr(bank.tileExtent)),
        b.getNamedAttr("memref_type", TypeAttr::get(bank.memrefType)),
        b.getNamedAttr("address_space", b.getI64IntegerAttr(bank.addressSpace)),
        b.getNamedAttr("is_event_ticket", b.getBoolAttr(bank.isEventTicket)),
        b.getNamedAttr("is_dynamic_state_tag",
                       b.getBoolAttr(bank.isDynamicStateTag)),
        b.getNamedAttr("is_workgroup_scratch",
                       b.getBoolAttr(bank.isWorkgroupScratch))};
    if (!bank.globalSymbol.empty()) {
      attrs.push_back(
          b.getNamedAttr("global_symbol",
                         FlatSymbolRefAttr::get(b.getContext(), bank.globalSymbol)));
    }
    return b.getDictionaryAttr(attrs);
  };

  SmallVector<Attribute> entries;
  for (const auto &layout : table.layouts) {
    SmallVector<Attribute> banks, scratchBanks, states;
    for (const auto &bk : layout.banks) banks.push_back(encodeBank(bk));
    for (const auto &sk : layout.auxScratchBanks)
      scratchBanks.push_back(encodeBank(sk));
    for (const auto &st : layout.stateOrder) states.push_back(b.getStringAttr(st));

    SmallVector<NamedAttribute> attrs{
        b.getNamedAttr("resource", b.getStringAttr(layout.resourceName)),
        b.getNamedAttr("pool", b.getStringAttr(layout.poolSymbol)),
        b.getNamedAttr("soa_policy", b.getStringAttr(layout.soaPolicy)),
        b.getNamedAttr("address_space",
                       b.getI64IntegerAttr(layout.addressSpace)),
        b.getNamedAttr("tile_extent", b.getI64IntegerAttr(layout.tileExtent)),
        b.getNamedAttr("uses_dynamic_state_tag",
                       b.getBoolAttr(layout.usesDynamicStateTag)),
        b.getNamedAttr("states", b.getArrayAttr(states)),
        b.getNamedAttr("banks", b.getArrayAttr(banks)),
        b.getNamedAttr("aux_scratch_banks", b.getArrayAttr(scratchBanks))};
    if (layout.capacity) {
      attrs.push_back(
          b.getNamedAttr("capacity", b.getI64IntegerAttr(*layout.capacity)));
    }
    entries.push_back(b.getDictionaryAttr(attrs));
  }
  return b.getArrayAttr(entries);
}

// Determines the lowered SSA handle types for `!metreon.resource<@R::@S, ...>`:
//  - `shared_pool` (AS-3 `memref.global` banks): single `index` (`slot_idx`)
//  - `global_pool` (AS-1) / host (`AS = 0`): 1-to-N expansion
//      `(bank_0 : memref<?xT0, AS>, ..., bank_{k-1} : memref<?xT_{k-1}, AS>,
//        slot_idx : index)`
//  - `local_slot` (`AS = 5`): 1-to-N expansion `(bank_0 : memref<...>, ...,
//    slot_idx : index)`
void getLoweredResourceHandleTypes(MLIRContext *ctx,
                                   const ResourceSoALayout &layout,
                                   SmallVectorImpl<Type> &outTypes) {
  if (layout.addressSpace != 3) {
    for (const auto &bank : layout.banks) outTypes.push_back(bank.memrefType);
  }
  outTypes.push_back(IndexType::get(ctx));
}

// Converts `!metreon.resource<...>` types on `func.func` signatures, block
// arguments, `func.call`, `func.return`, and `memref.alloca` / `memref.load` /
// `memref.store` scalar resource-handle slots into their MemRef SoA handle
// representations. Inserts `builtin.unrealized_conversion_cast` strictly at
// boundaries of still-unlowered Stage-3B `metreon.*` ops so the module stays
// 100% MLIR-valid between Stage 3A and Stage 3B.
LogicalResult convertFunctionResourceHandles(
    ModuleOp module, const ResourceSoALayoutTable &table) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);

  auto layoutForType = [&](Type t) -> const ResourceSoALayout * {
    auto rt = dyn_cast<ResourceType>(t);
    if (!rt) return nullptr;
    return table.findByResource(rt.getState().getRootReference());
  };

  auto hasResourceType = [](TypeRange types) {
    return llvm::any_of(types, [](Type t) { return isa<ResourceType>(t); });
  };

  // Helper: convert one `func.func` signature + entry block + returns +
  // local resource-handle allocas + function-local AS-5 SoA bank allocas.
  SmallVector<func::FuncOp> funcs;
  module.walk([&](func::FuncOp fn) { funcs.push_back(fn); });

  for (func::FuncOp fn : funcs) {
    // 1. Materialize function-local AS-5 `memref.alloca` SoA banks when this
    //    function constructs a `local_slot` (AS-5) resource with no global/shared
    //    backing pool.
    if (!fn.isExternal() && !fn.getBody().empty()) {
      std::set<std::string> localResourcesConstructed;
      fn.walk([&](StateConstructOp sc) {
        if (sc.getPoolAttr()) return;
        if (auto rt = dyn_cast<ResourceType>(sc.getResult().getType())) {
          const StringRef rName = rt.getState().getRootReference();
          if (const auto *lay = table.findByResource(rName);
              lay && lay->addressSpace == 5) {
            localResourcesConstructed.insert(rName.str());
          }
        }
      });
      if (!localResourcesConstructed.empty()) {
        b.setInsertionPointToStart(&fn.getBody().front());
        SmallVector<Attribute> localBankAttrs;
        for (const std::string &rName : localResourcesConstructed) {
          const auto *lay = table.findByResource(rName);
          for (const auto &bank : lay->banks) {
            auto alloca = b.create<memref::AllocaOp>(fn.getLoc(), bank.memrefType);
            alloca->setAttr("metreon.soa_resource", b.getStringAttr(rName));
            alloca->setAttr("metreon.soa_field", b.getStringAttr(bank.fieldName));
            localBankAttrs.push_back(b.getDictionaryAttr(
                {b.getNamedAttr("resource", b.getStringAttr(rName)),
                 b.getNamedAttr("field", b.getStringAttr(bank.fieldName)),
                 b.getNamedAttr("memref_type", TypeAttr::get(bank.memrefType))}));
          }
        }
        fn->setAttr("metreon.soa_local_banks", b.getArrayAttr(localBankAttrs));
      }
    }

    // 2. Convert `memref.alloca() : memref<!metreon.resource<...>>` scalar
    //    handle slots (and their `memref.load`/`memref.store` users) into
    //    lowered SoA handle slots (`memref<index>` + bank slots).
    if (!fn.isExternal()) {
      SmallVector<memref::AllocaOp> handleAllocas;
      fn.walk([&](memref::AllocaOp alloca) {
        auto memTy = alloca.getType();
        if (memTy.getRank() == 0 && isa<ResourceType>(memTy.getElementType()))
          handleAllocas.push_back(alloca);
      });
      for (memref::AllocaOp alloca : handleAllocas) {
        auto resTy = cast<ResourceType>(alloca.getType().getElementType());
        const auto *lay = layoutForType(resTy);
        if (!lay) {
          return alloca.emitOpError("missing SoA layout for resource handle alloca"),
                 failure();
        }
        SmallVector<Type> handleTypes;
        getLoweredResourceHandleTypes(ctx, *lay, handleTypes);
        b.setInsertionPoint(alloca);
        SmallVector<Value> splitSlots;
        for (Type ht : handleTypes) {
          auto slotTy = MemRefType::get({}, ht);
          splitSlots.push_back(
              b.create<memref::AllocaOp>(alloca.getLoc(), slotTy));
        }

        SmallVector<Operation *> users(alloca->getUsers().begin(),
                                       alloca->getUsers().end());
        for (Operation *user : users) {
          if (auto load = dyn_cast<memref::LoadOp>(user)) {
            b.setInsertionPoint(load);
            SmallVector<Value> loaded;
            for (Value sl : splitSlots)
              loaded.push_back(
                  b.create<memref::LoadOp>(load.getLoc(), sl, ValueRange{}));
            auto castBack = b.create<UnrealizedConversionCastOp>(
                load.getLoc(), TypeRange{resTy}, loaded);
            load.replaceAllUsesWith(castBack.getResult(0));
            load.erase();
          } else if (auto store = dyn_cast<memref::StoreOp>(user)) {
            b.setInsertionPoint(store);
            auto unpacked = b.create<UnrealizedConversionCastOp>(
                store.getLoc(), handleTypes, ValueRange{store.getValueToStore()});
            for (auto [sl, val] : llvm::zip(splitSlots, unpacked.getResults()))
              b.create<memref::StoreOp>(store.getLoc(), val, sl, ValueRange{});
            store.erase();
          } else {
            return user->emitOpError(
                       "unsupported user of resource-handle alloca in Stage 3A"),
                   failure();
          }
        }
        alloca.erase();
      }
    }

    // 3. Convert `func.func` signature, entry block arguments, `func.call`,
    //    and `func.return` carrying `!metreon.resource<...>`.
    FunctionType origTy = fn.getFunctionType();
    const bool needsSigConv = hasResourceType(origTy.getInputs()) ||
                              hasResourceType(origTy.getResults());

    // Convert any `func.call` inside `fn` whose callee uses resource handles.
    if (!fn.isExternal()) {
      SmallVector<func::CallOp> calls;
      fn.walk([&](func::CallOp c) {
        if (hasResourceType(c.getOperandTypes()) ||
            hasResourceType(c.getResultTypes()))
          calls.push_back(c);
      });
      for (func::CallOp call : calls) {
        b.setInsertionPoint(call);
        SmallVector<Value> newOperands;
        for (Value opnd : call.getOperands()) {
          if (const auto *lay = layoutForType(opnd.getType())) {
            SmallVector<Type> hTys;
            getLoweredResourceHandleTypes(ctx, *lay, hTys);
            auto unpacked = b.create<UnrealizedConversionCastOp>(
                call.getLoc(), hTys, ValueRange{opnd});
            newOperands.append(unpacked.getResults().begin(),
                               unpacked.getResults().end());
          } else {
            newOperands.push_back(opnd);
          }
        }
        SmallVector<Type> newResTypes;
        SmallVector<std::pair<Type, std::size_t>> resGroups;
        for (Type rt : call.getResultTypes()) {
          if (const auto *lay = layoutForType(rt)) {
            SmallVector<Type> hTys;
            getLoweredResourceHandleTypes(ctx, *lay, hTys);
            resGroups.emplace_back(rt, hTys.size());
            newResTypes.append(hTys.begin(), hTys.end());
          } else {
            resGroups.emplace_back(rt, 1u);
            newResTypes.push_back(rt);
          }
        }
        auto newCall = b.create<func::CallOp>(call.getLoc(), call.getCallee(),
                                              newResTypes, newOperands);
        std::size_t cursor = 0;
        for (auto [origRes, grp] : llvm::zip(call.getResults(), resGroups)) {
          const auto [origType, count] = grp;
          if (isa<ResourceType>(origType)) {
            auto repacked = b.create<UnrealizedConversionCastOp>(
                call.getLoc(), TypeRange{origType},
                newCall.getResults().slice(cursor, count));
            origRes.replaceAllUsesWith(repacked.getResult(0));
          } else {
            origRes.replaceAllUsesWith(newCall.getResult(cursor));
          }
          cursor += count;
        }
        call.erase();
      }
    }

    if (!needsSigConv) continue;

    SmallVector<Type> newInputs, newResults;
    SmallVector<std::pair<Type, std::size_t>> inGroups;
    for (Type inTy : origTy.getInputs()) {
      if (const auto *lay = layoutForType(inTy)) {
        SmallVector<Type> hTys;
        getLoweredResourceHandleTypes(ctx, *lay, hTys);
        inGroups.emplace_back(inTy, hTys.size());
        newInputs.append(hTys.begin(), hTys.end());
      } else {
        inGroups.emplace_back(inTy, 1u);
        newInputs.push_back(inTy);
      }
    }
    for (Type resTy : origTy.getResults()) {
      if (const auto *lay = layoutForType(resTy)) {
        SmallVector<Type> hTys;
        getLoweredResourceHandleTypes(ctx, *lay, hTys);
        newResults.append(hTys.begin(), hTys.end());
      } else {
        newResults.push_back(resTy);
      }
    }

    fn.setFunctionType(FunctionType::get(ctx, newInputs, newResults));

    if (!fn.isExternal() && !fn.getBody().empty()) {
      Block &entry = fn.getBody().front();
      b.setInsertionPointToStart(&entry);
      // Append converted arguments, bridge uses of old resource args, then erase old.
      const unsigned oldCount = entry.getNumArguments();
      SmallVector<Value> newBlockArgs;
      for (Type nt : newInputs) {
        newBlockArgs.push_back(entry.addArgument(nt, fn.getLoc()));
      }
      std::size_t cursor = 0;
      for (unsigned i = 0; i < oldCount; ++i) {
        BlockArgument oldArg = entry.getArgument(i);
        const auto [origTyI, count] = inGroups[i];
        if (isa<ResourceType>(origTyI)) {
          auto slice =
              ArrayRef<Value>(newBlockArgs).slice(cursor, count);
          auto castBack = b.create<UnrealizedConversionCastOp>(
              fn.getLoc(), TypeRange{origTyI}, slice);
          oldArg.replaceAllUsesWith(castBack.getResult(0));
        } else {
          oldArg.replaceAllUsesWith(newBlockArgs[cursor]);
        }
        cursor += count;
      }
      for (unsigned i = oldCount; i > 0; --i) {
        entry.eraseArgument(i - 1);
      }

      // Rewrite `func.return` operands returning `!metreon.resource<...>`.
      SmallVector<func::ReturnOp> rets;
      fn.walk([&](func::ReturnOp r) { rets.push_back(r); });
      for (func::ReturnOp ret : rets) {
        if (!hasResourceType(ret.getOperandTypes())) continue;
        b.setInsertionPoint(ret);
        SmallVector<Value> newRetVals;
        for (Value v : ret.getOperands()) {
          if (const auto *lay = layoutForType(v.getType())) {
            SmallVector<Type> hTys;
            getLoweredResourceHandleTypes(ctx, *lay, hTys);
            auto unpacked = b.create<UnrealizedConversionCastOp>(
                ret.getLoc(), hTys, ValueRange{v});
            newRetVals.append(unpacked.getResults().begin(),
                              unpacked.getResults().end());
          } else {
            newRetVals.push_back(v);
          }
        }
        b.create<func::ReturnOp>(ret.getLoc(), newRetVals);
        ret.erase();
      }
    }

    // 4. Fold back-to-back identity `unrealized_conversion_cast` pairs
    //    (`T -> !metreon.resource -> T`) so pure handle forwarding/calls have
    //    ZERO residual `!metreon.resource` types or casts!
    if (!fn.isExternal()) {
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<UnrealizedConversionCastOp> casts;
        fn.walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
        for (UnrealizedConversionCastOp c : casts) {
          if (c.use_empty()) {
            c.erase();
            changed = true;
            continue;
          }
          if (c.getNumOperands() == 1) {
            if (auto prod =
                    c.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>()) {
              if (prod.getOperandTypes() == c.getResultTypes()) {
                c.replaceAllUsesWith(prod.getOperands());
                c.erase();
                changed = true;
              }
            }
          }
        }
      }
    }
  }

  return success();
}

struct MetreonResourceSoALayoutPass
    : public PassWrapper<MetreonResourceSoALayoutPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MetreonResourceSoALayoutPass)

  StringRef getArgument() const final { return "metreon-resource-soa-layout"; }
  StringRef getDescription() const final {
    return "Lower Metreon resources and resource pools to coalesced rank-1 "
           "MemRef Structure-of-Arrays (SoA) banks and convert resource handle "
           "types (Stage 3A)";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<MetreonDialect, memref::MemRefDialect, func::FuncDialect,
                    arith::ArithDialect>();
  }

  void runOnOperation() final {
    if (failed(lowerMetreonResourcesToMemRefSoA(getOperation())))
      signalPassFailure();
  }
};

} // namespace

LogicalResult lowerMetreonResourcesToMemRefSoA(
    ModuleOp module, ResourceSoALayoutTable *outLayout) {
  MLIRContext *ctx = module.getContext();
  ctx->getOrLoadDialect<MetreonDialect>();
  ctx->getOrLoadDialect<memref::MemRefDialect>();
  ctx->getOrLoadDialect<func::FuncDialect>();
  ctx->getOrLoadDialect<arith::ArithDialect>();

  if (failed(verify(module))) return failure();

  // Index all `metreon.resource` declarations.
  std::map<std::string, ResourceOp> resourcesByName;
  for (ResourceOp res : module.getOps<ResourceOp>()) {
    resourcesByName[res.getSymName().str()] = res;
  }

  // Collect all module-level and pipeline-scoped `metreon.resource_pool` ops.
  struct PoolEntry {
    ResourcePoolOp op;
    std::string fullSymbol;
    std::string resourceName;
  };
  std::vector<PoolEntry> pools;
  std::set<std::string> resourcesWithPools;

  for (ResourcePoolOp pool : module.getOps<ResourcePoolOp>()) {
    const std::string rName = pool.getResource().getRootReference().str();
    pools.push_back({pool, pool.getSymName().str(), rName});
    resourcesWithPools.insert(rName);
  }
  for (PipelineOp pipe : module.getOps<PipelineOp>()) {
    if (pipe.getBody().empty()) continue;
    const std::string pipeName = pipe.getSymName().str();
    for (ResourcePoolOp pool : pipe.getBody().front().getOps<ResourcePoolOp>()) {
      const std::string rName = pool.getResource().getRootReference().str();
      pools.push_back({pool, pipeName + "::" + pool.getSymName().str(), rName});
      resourcesWithPools.insert(rName);
    }
  }

  ResourceSoALayoutTable table;
  OpBuilder b(ctx);

  // Derive and materialize SoA banks for every explicit `metreon.resource_pool`.
  for (auto &entry : pools) {
    auto it = resourcesByName.find(entry.resourceName);
    if (it == resourcesByName.end()) {
      return entry.op.emitOpError("references unknown resource `")
                 << entry.resourceName << "`",
             failure();
    }
    auto layoutOrErr =
        deriveResourceSoALayout(module, it->second, entry.op, entry.fullSymbol);
    if (failed(layoutOrErr)) return failure();
    ResourceSoALayout layout = std::move(*layoutOrErr);

    for (const auto &bank : layout.banks)
      ensureSharedSoAGlobal(b, module, entry.op.getLoc(), bank);
    for (const auto &scratch : layout.auxScratchBanks)
      ensureSharedSoAGlobal(b, module, entry.op.getLoc(), scratch);

    table.layouts.push_back(std::move(layout));
  }

  // Also derive SoA layouts for any `metreon.resource` without an explicit pool
  // (e.g., `local_slot` AS-5 thread-private resources).
  for (auto &[rName, resOp] : resourcesByName) {
    if (resourcesWithPools.contains(rName)) continue;
    auto layoutOrErr = deriveResourceSoALayout(module, resOp, {}, "");
    if (failed(layoutOrErr)) return failure();
    ResourceSoALayout layout = std::move(*layoutOrErr);
    for (const auto &bank : layout.banks)
      ensureSharedSoAGlobal(b, module, resOp.getLoc(), bank);
    for (const auto &scratch : layout.auxScratchBanks)
      ensureSharedSoAGlobal(b, module, resOp.getLoc(), scratch);
    table.layouts.push_back(std::move(layout));
  }

  // Convert `!metreon.resource<...>` handle types across functions, block args,
  // calls, returns, and scalar handle allocas.
  if (failed(convertFunctionResourceHandles(module, table))) return failure();

  // Record structured SoA layout metadata on the module for Stage 3B.
  module->setAttr("metreon.soa_layouts", serializeLayoutTable(b, table));
  module->setAttr("metreon.resource_lowering",
                  b.getStringAttr("memref_soa"));

  if (failed(verify(module))) return failure();
  if (outLayout) *outLayout = std::move(table);
  return success();
}

std::unique_ptr<Pass> createMetreonResourceSoALayoutPass() {
  return std::make_unique<MetreonResourceSoALayoutPass>();
}

} // namespace metreon
