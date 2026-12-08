#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/DropElaboration.h"
#include "metreon/MLIR/GPUVerification.h"
#include "metreon/MLIR/ResourceDialectLowering.h"
#include "metreon/MLIR/ResourceLowering.h"
#include "metreon/MLIR/StaticArenaPlanner.h"
#include "CanonicalSyntax.h"
#include "ScalarLowering.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"

#include <map>
#include <set>
#include <stdexcept>

using namespace mlir;
namespace metreon {
namespace {
using Syntax = parser::CanonicalSyntax;
ContextOp contextFor(Operation *op, SymbolRefAttr ref) {
  return ref ? dyn_cast_or_null<ContextOp>(SymbolTable::lookupNearestSymbolFrom(op, ref)) : ContextOp{};
}
StringRef nominal(ContextOp context) { return context.getNominalType().getAs<StringAttr>("name").getValue(); }
bool grant(ContextOp context, StringRef name, ContextOp target = {}) {
  for (auto item : context.getGrants()) {
    auto application = cast<DictionaryAttr>(item);
    if (application.getAs<StringAttr>("name").getValue() != name) continue;
    auto args = application.getAs<ArrayAttr>("arguments");
    if (!target && args.empty()) return true;
    if (target && args.size() == 1) {
      const auto identifier = cast<DictionaryAttr>(args[0]).getAs<StringAttr>("name").getValue();
      if (contextFor(context, FlatSymbolRefAttr::get(context.getContext(), identifier)) == target) return true;
    }
  }
  return false;
}

struct HostConversion : OpConversionPattern<HostIntrinsicOp> {
  ModuleOp module;
  std::vector<HostABI> &abi;
  HostConversion(MLIRContext *context, ModuleOp module, std::vector<HostABI> &abi)
      : OpConversionPattern(context), module(module), abi(abi) {}
  LogicalResult matchAndRewrite(HostIntrinsicOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    auto args = adaptor.getInputs();
    const auto kind = op.getKind();
    if (kind == "host::alloc") rewriter.replaceOpWithNewOp<memref::AllocOp>(op, cast<MemRefType>(op.getResult(0).getType()), args);
    else if (kind == "host::free") {
      rewriter.create<memref::DeallocOp>(op.getLoc(), args[0]); rewriter.eraseOp(op);
    } else if (kind == "host::load") rewriter.replaceOpWithNewOp<memref::LoadOp>(op, args[0], ValueRange{args[1]});
    else if (kind == "host::store") {
      rewriter.create<memref::StoreOp>(op.getLoc(), args[2], args[0], ValueRange{args[1]}); rewriter.eraseOp(op);
    } else {
      auto container = module;
      const auto kernel = op.getCalleeAttr() ? op.getCalleeAttr().getRootReference().str() : std::string{};
      std::string symbol;
      for (const auto &item : abi) if (item.kind == kind && item.kernel == kernel) symbol = item.symbol;
      if (symbol.empty()) {
        symbol = "__metreon_abi_" + std::to_string(abi.size());
        while (SymbolTable::lookupSymbolIn(container, symbol)) symbol += '_';
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToEnd(container.getBody());
        auto declaration = rewriter.create<func::FuncOp>(op.getLoc(), symbol,
            rewriter.getFunctionType(args.getTypes(), op.getResultTypes()));
        declaration.setPrivate();
        HostABI entry{symbol, kind.str(), kernel};
        if (kind == "gpu::launch" && op.getCalleeAttr()) {
          if (auto kOp = dyn_cast_or_null<KernelOp>(
                  SymbolTable::lookupSymbolIn(container, op.getCalleeAttr()))) {
            if (auto minA = kOp->getAttrOfType<IntegerAttr>(
                    "metreon.min_threads_per_block")) {
              entry.minThreadsPerBlock =
                  static_cast<std::uint64_t>(minA.getInt());
              entry.requireWarpMultiple = true;
            }
            if (auto maxA = kOp->getAttrOfType<IntegerAttr>(
                    "metreon.max_threads_per_block")) {
              entry.maxThreadsPerBlock =
                  static_cast<std::uint64_t>(maxA.getInt());
            }
          }
        }
        abi.push_back(std::move(entry));
      }
      rewriter.replaceOpWithNewOp<func::CallOp>(op, symbol, op.getResultTypes(), args);
    }
    return success();
  }
};
} // namespace

FailureOr<OwningOpRef<ModuleOp>> importHostExecution(const graphir::Module &source, MLIRContext &context,
                                                     bool enableStaticArenaPlanning) {
  try {
    // Select all `Host` procedures plus all `context_independent` procedures
    // except uncalled resource/view/buffer typestate helpers (so device-side
    // resource helpers can coexist with host AoT while preserving platform ABI
    // symbol conflict checks on ordinary context-independent procedures).
    auto hasResourceOrAbstractType = [](const graphir::CallableGraph &g) {
      auto isResTy = [](const std::string &t) {
        return t.starts_with("own ") || t.find("::") != std::string::npos ||
               t.find("view<") != std::string::npos ||
               t.find("buffer<") != std::string::npos;
      };
      for (const auto &p : g.parameters()) {
        if (!p.context && isResTy(p.type)) return true;
      }
      if (auto it = g.attributes().find("return_type");
          it != g.attributes().end() && isResTy(it->second)) {
        return true;
      }
      bool usesResOp = false;
      graphir::walkCallableOperations(g.body(), [&](const auto &op) {
        using Kind = graphir::CallableOperationKind;
        if (op.kind == Kind::ResourceConstruct || op.kind == Kind::ResourceFieldRead ||
            op.kind == Kind::ResourceFieldWrite || op.kind == Kind::ResourceDrop ||
            op.kind == Kind::AccumulatorInit || op.kind == Kind::AccumulatorUpdate ||
            op.kind == Kind::AccumulatorFinalize ||
            (op.kind == Kind::Call && op.attributes.contains("callee_kind") &&
             op.attributes.at("callee_kind") == "transition")) {
          usesResOp = true;
        }
      });
      return usesResOp;
    };

    std::map<std::string, const graphir::CallableGraph *> procByName;
    for (const auto &g : source.procedureGraphs()) procByName.emplace(g.name(), &g);

    SmallVector<const graphir::CallableGraph *> graphs;
    std::set<std::string> selected;
    for (const auto &graph : source.procedureGraphs()) {
      const auto domain = graph.attributes().at("execution_domain");
      if (domain == "Gpu") continue;
      if (domain != "Host" && domain != "context_independent")
        throw std::runtime_error("executable host body has a non-host domain");
      if (domain == "context_independent" && hasResourceOrAbstractType(graph))
        continue;
      graphs.push_back(&graph);
      selected.insert(graph.name());
    }
    // Also pull in any context-independent resource helper actually called by host.
    for (std::size_t i = 0; i < graphs.size(); ++i) {
      graphir::walkCallableOperations(graphs[i]->body(), [&](const auto &op) {
        if (op.kind != graphir::CallableOperationKind::Call) return;
        auto it = op.attributes.find("callee_kind");
        if (it == op.attributes.end() || it->second != "procedure") return;
        auto pIt = procByName.find(op.name);
        if (pIt == procByName.end()) return;
        const auto dom = pIt->second->attributes().at("execution_domain");
        if (dom != "Host" && dom != "context_independent")
          throw std::runtime_error("executable host body calls a non-host procedure");
        if (selected.insert(op.name).second) graphs.push_back(pIt->second);
      });
    }

    bool hostUsesResources = false;
    for (const auto *graphPtr : graphs) {
      const auto &graph = *graphPtr;
      auto check = [&](const graphir::ContextMetadataRef &metadata, bool loop) {
        if (!metadata) return;
        source.requireContextUse(metadata, graphir::ContextUse::MetadataAttachment);
        const auto name = Syntax::type(metadata->name()).name.str();
        if (loop ? name != "Host::Loop" : !name.starts_with("Host::") || name == "Host::Loop")
          throw std::runtime_error("host execution requires Host execution/loop contexts");
        if (!loop && (!graph.context() || !graph.context()->hasSameIdentity(*metadata)))
          throw std::runtime_error("host operation changes nominal execution context");
      };
      check(graph.context(), false);
      for (const auto &parameter : graph.parameters()) check(parameter.context, false);
      graphir::walkCallableOperationsWithContext(graph.body(), {}, [&](const auto &op, const auto &effective) {
        using Kind = graphir::CallableOperationKind;
        if (graphir::isBehavioralOrAsyncOperation(op.kind))
          throw std::runtime_error("host execution profile does not yet lower behavioral channel or async operations");
        if (op.kind == Kind::ResourceConstruct || op.kind == Kind::ResourceFieldRead ||
            op.kind == Kind::ResourceFieldWrite || op.kind == Kind::ResourceDrop) {
          hostUsesResources = true;
        }
        if (op.kind == Kind::AccumulatorInit || op.kind == Kind::AccumulatorUpdate ||
            op.kind == Kind::AccumulatorFinalize) {
          throw std::runtime_error("host execution cannot run GPU warp/block/device accumulators");
        }
        if (op.kind == Kind::ContextRegion && !op.context)
          throw std::runtime_error("host context region has no declared context");
        if ((op.kind == Kind::For || op.kind == Kind::While || op.kind == Kind::Until || op.kind == Kind::Loop) && !op.loopContext)
          throw std::runtime_error("host loop has no Host::Loop evidence");
        check(effective, false); check(op.loopContext, true);
        if (op.kind == graphir::CallableOperationKind::Call) {
          const auto &ck = op.attributes.at("callee_kind");
          if (ck == "transition") {
            hostUsesResources = true;
          } else if (ck != "procedure" && ck != "host_builtin") {
            throw std::runtime_error("host execution cannot consume device/resource intrinsics");
          }
        }
      });
    }
    if (hostUsesResources) {
      auto result = lowerGraphIRResourcesToMetreonDialect(source, context);
      if (failed(result) || failed(verifyHostContexts(**result))) return failure();
      return std::move(*result);
    }
    auto result = detail::lowerScalarCFG(source, graphs, context, 64, false, true);
    if (failed(result) || failed(elaborateMetreonDrops(**result)))
      return failure();
    if (enableStaticArenaPlanning && failed(planStaticSlabArenas(**result)))
      return failure();
    if (failed(verifyHostContexts(**result)))
      return failure();
    return std::move(*result);
  } catch (const std::exception &error) {
    emitError(FileLineColLoc::get(&context, source.sourceName(), 1, 1)) << "GraphIR host executable import: " << error.what();
    return failure();
  }
}

LogicalResult verifyHostContexts(ModuleOp module) {
  if (failed(verify(module))) return failure();
  bool valid = true;
  auto reject = [&](Operation *op, StringRef message) { op->emitError(message); valid = false; };
  module.walk([&](func::FuncOp function) {
    auto ambient = contextFor(function, function->getAttrOfType<SymbolRefAttr>("metreon.context"));
    if (function->hasAttr("metreon.context") && (!ambient || !nominal(ambient).starts_with("Host::") || nominal(ambient) == "Host::Loop"))
      reject(function, "host body requires a Host execution context");
    if (auto loops = function->getAttrOfType<ArrayAttr>("metreon.loop_contexts")) for (auto item : loops) {
      auto loop = contextFor(function, dyn_cast<SymbolRefAttr>(item));
      if (!loop || nominal(loop) != "Host::Loop" || !loop.getGrants().empty() || !loop.getGenericParameters().empty())
        reject(function, "host loops require grant-free Host::Loop evidence");
    }
    function.walk([&](Operation *op) {
      if (auto intrinsic = dyn_cast<HostIntrinsicOp>(op)) {
        if (!ambient || contextFor(op, intrinsic.getContextAttr()) != ambient) {
          reject(op, "host intrinsic requires the same nominal execution context as its body"); return;
        }
        const auto kind = intrinsic.getKind();
        StringRef required = kind.starts_with("host::") ? "host_memory" : "";
        ContextOp target;
        if (kind == "host::print_f32") required = "host_io";
        if (kind == "host::slab_slice") {
          if (intrinsic.getInputs().size() != 3 || intrinsic.getNumResults() != 1) {
            reject(op, "host::slab_slice requires (slab, offset, count) -> span");
            return;
          }
          required = "host_memory";
        }
        if (kind == "gpu::alloc") required = "gpu_alloc";
        if (kind == "gpu::slab_slice") {
          if (intrinsic.getInputs().size() != 3 || intrinsic.getNumResults() != 1) {
            reject(op, "gpu::slab_slice requires (slab, offset, count) -> span");
            return;
          }
          required = "gpu_alloc";
        }
        if (kind == "gpu::free") required = "gpu_free";
        if (kind == "gpu::upload" || kind == "gpu::download") required = "gpu_copy";
        if (kind == "gpu::wait") required = "gpu_await";
        if (kind == "gpu::launch") {
          auto kernel = dyn_cast_or_null<KernelOp>(SymbolTable::lookupNearestSymbolFrom(op, intrinsic.getCalleeAttr()));
          target = kernel ? contextFor(kernel, kernel.getContextAttr()) : ContextOp{};
          if (!target || !nominal(target).starts_with("Gpu::") || nominal(target) == "Gpu::Loop") {
            reject(op, "launch requires a kernel with a nominal GPU execution context"); return;
          }
          auto kFnTy = kernel.getFunctionType();
          if (intrinsic.getInputs().size() != 2 + kFnTy.getNumInputs()) {
            reject(op, "GPU launch argument count disagrees with target kernel/pipeline contract"); return;
          }
          for (unsigned idx = 0; idx < kFnTy.getNumInputs(); ++idx) {
            if (intrinsic.getInputs()[idx + 2].getType() != kFnTy.getInput(idx)) {
              reject(op, "GPU launch argument type disagrees with target kernel/pipeline contract"); return;
            }
          }
          if (auto minAttr = kernel->getAttrOfType<IntegerAttr>("metreon.min_threads_per_block")) {
            const int64_t minT = minAttr.getInt();
            const int64_t maxT = kernel->hasAttrOfType<IntegerAttr>("metreon.max_threads_per_block")
                                     ? kernel->getAttrOfType<IntegerAttr>("metreon.max_threads_per_block").getInt()
                                     : 1024;
            if (auto cThreads = intrinsic.getInputs()[1].getDefiningOp<arith::ConstantOp>()) {
              if (auto iAttr = dyn_cast<IntegerAttr>(cThreads.getValue())) {
                const int64_t tVal = iAttr.getInt();
                if (tVal < minT || tVal > maxT || (tVal % 32) != 0) {
                  reject(op, "GPU pipeline launch threads-per-block violates warp-specialization schedule bounds");
                  return;
                }
              }
            }
          }
          required = "gpu_launch";
        }
        if (required.empty() || !grant(ambient, required, target)) reject(op, "host context lacks the required intrinsic/launch grant");
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        auto callee = dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupNearestSymbolFrom(op, call.getCalleeAttr()));
        if (!callee || callee.isExternal()) { reject(op, "host call requires a source procedure definition"); return; }
        auto target = contextFor(callee, callee->getAttrOfType<SymbolRefAttr>("metreon.context"));
        if (target && (target != ambient || contextFor(op, op->getAttrOfType<SymbolRefAttr>("metreon.context")) != ambient))
          reject(op, "host procedure call changes nominal execution context");
      } else if (isa<memref::LoadOp, memref::StoreOp>(op)) {
        const auto memory = isa<memref::LoadOp>(op) ? cast<memref::LoadOp>(op).getMemref() : cast<memref::StoreOp>(op).getMemref();
        auto type = cast<MemRefType>(memory.getType());
        if (type.getMemorySpace()) reject(op, "host code cannot dereference a GPU address");
        if (!isa_and_nonnull<memref::AllocaOp>(memory.getDefiningOp()) && (!ambient || !grant(ambient, "host_memory")))
          reject(op, "host memory access requires host_memory authority");
      } else if (isa<AsyncCopyOp, AsyncWaitOp, TransitionOp, StateConstructOp,
                     StateExtractOp, StateUpdateOp, ResourceDropOp>(op)) {
        // Cross-space check: host code cannot construct/use GPU-space resources.
        if (auto sc = dyn_cast<StateConstructOp>(op)) {
          if (auto pRef = sc.getPoolAttr()) {
            if (auto pool = dyn_cast_or_null<ResourcePoolOp>(
                    SymbolTable::lookupNearestSymbolFrom(op, pRef))) {
              if (pool.getAddressSpace() != 0)
                reject(op, "host code cannot construct a GPU-address-space resource pool slot");
            }
          }
          if (auto rt = dyn_cast<ResourceType>(sc.getResult().getType())) {
            if (auto resOp = dyn_cast_or_null<ResourceOp>(
                    SymbolTable::lookupNearestSymbolFrom(
                        op, FlatSymbolRefAttr::get(
                                op->getContext(),
                                rt.getState().getRootReference())))) {
              if (auto pol = resOp.getSoaPolicy();
                  pol && (*pol == "shared_pool" || *pol == "global_pool")) {
                reject(op, "host code cannot construct a GPU-space SoA resource");
              }
            }
          }
        }
        // Further verified by verifyGPUContextHierarchyAndLoans below.
      } else if (!isa<func::FuncOp, func::ReturnOp, memref::AllocaOp,
                      memref::AllocOp, memref::DeallocOp, memref::SubViewOp>(op) &&
          op->getName().getDialectNamespace() != "arith" && op->getName().getDialectNamespace() != "cf" &&
          op->getName().getDialectNamespace() != "scf" && op->getName().getDialectNamespace() != "affine")
        reject(op, "operation is outside the host executable profile");
    });
  });
  if (!valid) return failure();
  if (failed(verifyStaticSlabDisjointness(module))) return failure();
  if (failed(verifyElaboratedOwnershipAndDrops(module))) return failure();
  return verifyGPUContextHierarchyAndLoans(module);
}

FailureOr<std::vector<HostABI>> lowerHostExecution(ModuleOp module) {
  if (failed(verifyHostContexts(module))) return failure();
  bool hasUnloweredAsync = false;
  bool hasHostResources = false;
  module.walk([&](Operation *op) {
    if (isa<AsyncCopyOp, AsyncWaitOp>(op)) {
      op->emitError("host executable lowering requires async physical specialization");
      hasUnloweredAsync = true;
    }
    if (isa<ResourceOp, ResourcePoolOp, TransitionOp, StateConstructOp,
            StateExtractOp, StateUpdateOp, ResourceDropOp>(op)) {
      hasHostResources = true;
    }
  });
  if (hasUnloweredAsync) return failure();
  if (hasHostResources) {
    // Reject any GPU-space resource pool/policy referenced inside a host module.
    bool crossSpace = false;
    module.walk([&](ResourcePoolOp p) {
      if (p.getAddressSpace() != 0) {
        p.emitOpError("host executable lowering cannot materialize GPU-space resource pool");
        crossSpace = true;
      }
    });
    if (crossSpace) return failure();
    if (!module->hasAttr("metreon.soa_layouts")) {
      if (failed(lowerMetreonResourcesToMemRefSoA(module))) return failure();
    }
    if (failed(lowerMetreonTransitionsAndAccumulatorsToSCF(module)))
      return failure();
    // Verify post-lowering host memory space invariants (no GPU memref access).
    bool gpuMemOnHost = false;
    module.walk([&](Operation *op) {
      if (isa<memref::LoadOp, memref::StoreOp>(op)) {
        Value m = isa<memref::LoadOp>(op) ? cast<memref::LoadOp>(op).getMemref()
                                          : cast<memref::StoreOp>(op).getMemref();
        if (auto mt = dyn_cast<MemRefType>(m.getType());
            mt && mt.getMemorySpace()) {
          if (auto ia = dyn_cast<IntegerAttr>(mt.getMemorySpace());
              !ia || ia.getInt() != 0) {
            op->emitOpError("host code cannot dereference a non-host SoA bank");
            gpuMemOnHost = true;
          }
        }
      }
    });
    if (gpuMemOnHost) return failure();
    // Hoist any lowered `func.func` out of `@__metreon_resource_bodies` to
    // top-level `module` before LLVM lowering.
    SmallVector<ModuleOp> nestedMods(module.getOps<ModuleOp>());
    for (ModuleOp nested : nestedMods) {
      SmallVector<func::FuncOp> fns(nested.getOps<func::FuncOp>());
      for (func::FuncOp fn : fns) fn->moveBefore(module.getBody()->getTerminator());
      if (nested.getBody()->empty()) nested.erase();
    }
  }
  auto *context = module.getContext();
  context->getOrLoadDialect<LLVM::LLVMDialect>();
  context->getOrLoadDialect<scf::SCFDialect>();
  std::vector<HostABI> abi;
  RewritePatternSet host(context);
  host.add<HostConversion>(context, module, abi);
  ConversionTarget semantic(*context);
  semantic.addIllegalOp<HostIntrinsicOp>();
  semantic.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
  if (failed(applyFullConversion(module, semantic, std::move(host)))) return failure();
  SmallVector<Operation *> declarations;
  for (auto &op : module.getBody()->getOperations())
    if (isa<ContextOp, KernelOp, ProcedureOp, ResourceOp, ResourcePoolOp,
            ProtocolOp, PipelineOp>(op))
      declarations.push_back(&op);
  for (auto *op : declarations) op->erase();
  module.walk([](Operation *op) {
    SmallVector<StringAttr> names;
    for (auto attr : op->getAttrs()) if (attr.getName().strref().starts_with("metreon.")) names.push_back(attr.getName());
    for (auto name : names) op->removeAttr(name);
  });
  PassManager scfToCF(context);
  scfToCF.addPass(memref::createExpandStridedMetadataPass());
  scfToCF.addPass(createLowerAffinePass());
  scfToCF.addPass(createConvertSCFToCFPass());
  if (failed(scfToCF.run(module))) return failure();
  LowerToLLVMOptions options(context);
  options.overrideIndexBitwidth(64);
  LLVMTypeConverter converter(context, options);
  RewritePatternSet patterns(context);
  populateFuncToLLVMConversionPatterns(converter, patterns);
  arith::populateArithToLLVMConversionPatterns(converter, patterns);
  cf::populateControlFlowToLLVMConversionPatterns(converter, patterns);
  populateFinalizeMemRefToLLVMConversionPatterns(converter, patterns);
  LLVMConversionTarget target(*context);
  target.addLegalOp<ModuleOp>();
  if (failed(applyFullConversion(module, target, std::move(patterns))) || failed(verify(module))) return failure();
  return abi;
}
} // namespace metreon
