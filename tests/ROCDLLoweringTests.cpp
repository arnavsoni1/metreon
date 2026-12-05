#include "metreon/GraphIR/Lowering.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/Parser/Parser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/raw_ostream.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}
std::string print(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream output(text);
  module.print(output);
  return text;
}
metreon::graphir::Module graph(const std::string &source) {
  metreon::parser::Parser parser(source);
  return metreon::graphir::lowerModule(parser.parseModule(), "amd-test.mtr", true);
}
mlir::OwningOpRef<mlir::ModuleOp> lower(const metreon::graphir::Module &source, mlir::MLIRContext &context) {
  const auto before = source.print();
  auto semantic = metreon::importDeviceExecution(source, context);
  check(mlir::succeeded(semantic), "Metreon import failed");
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(print(**semantic), &context);
  check(static_cast<bool>(parsed), "Metreon round-trip failed");
  check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(*parsed)), "context-checked primary conversion failed");
  auto lowered = metreon::lowerDeviceToROCDL(*parsed);
  check(mlir::succeeded(lowered), "ROCDL conversion failed");
  check(source.print() == before, "AMD lowering mutated GraphIR");
  (**lowered).walk([](mlir::Operation *op) {
    const auto name = op->getName().getDialectNamespace();
    check(name == "builtin" || name == "llvm" || name == "rocdl", "unconverted operation in ROCDL module");
  });
  auto result = mlir::parseSourceString<mlir::ModuleOp>(print(**lowered), &context);
  check(static_cast<bool>(result), "ROCDL round-trip failed");
  return result;
}
void emit(mlir::ModuleOp module, const std::string &chip) {
  auto assembly = metreon::emitDeviceAMDGPU(module, chip);
  check(mlir::succeeded(assembly), "AMD assembly emission failed");
  check(assembly->find("amdgcn-amd-amdhsa--" + chip) != std::string::npos &&
      assembly->find(".amdhsa_code_object_version 5") != std::string::npos &&
      assembly->find(".amdhsa_kernel vector_add") != std::string::npos &&
      assembly->find("v_add_f32") != std::string::npos, "missing AMD target, kernel or source addition");
  auto object = metreon::emitDeviceAMDGPU(module, chip, true);
  check(mlir::succeeded(object) && object->size() > 64, "AMD object emission failed");
  check(object->substr(0, 4) == std::string("\x7f" "ELF", 4) &&
      llvm::support::endian::read16le(object->data() + 18) == llvm::ELF::EM_AMDGPU &&
      static_cast<unsigned char>((*object)[7]) == llvm::ELF::ELFOSABI_AMDGPU_HSA &&
      static_cast<unsigned char>((*object)[8]) == llvm::ELF::ELFABIVERSION_AMDGPU_HSA_V5,
      "wrong ELF machine or HSA ABI");
}
void emitNamed(mlir::ModuleOp module, const std::string &chip,
               const std::string &kernelName) {
  auto assembly = metreon::emitDeviceAMDGPU(module, chip);
  check(mlir::succeeded(assembly), "AMD assembly emission failed for " + kernelName);
  check(assembly->find("amdgcn-amd-amdhsa--" + chip) != std::string::npos &&
            assembly->find(".amdhsa_code_object_version 5") != std::string::npos &&
            assembly->find(".amdhsa_kernel " + kernelName) != std::string::npos,
        "missing AMD target or kernel " + kernelName);
  auto object = metreon::emitDeviceAMDGPU(module, chip, true);
  check(mlir::succeeded(object) && object->size() > 64,
        "AMD object emission failed for " + kernelName);
  check(object->substr(0, 4) == std::string("\x7f" "ELF", 4) &&
            llvm::support::endian::read16le(object->data() + 18) ==
                llvm::ELF::EM_AMDGPU &&
            static_cast<unsigned char>((*object)[7]) ==
                llvm::ELF::ELFOSABI_AMDGPU_HSA &&
            static_cast<unsigned char>((*object)[8]) ==
                llvm::ELF::ELFABIVERSION_AMDGPU_HSA_V5,
        "wrong ELF machine or HSA ABI for " + kernelName);
}

void testROCDLResourcesAndAccumulators(mlir::MLIRContext &context,
                                       bool emitCodegen) {
  context.getOrLoadDialect<metreon::MetreonDialect>();
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  context.getOrLoadDialect<mlir::gpu::GPUDialect>();

  // Exercises AS-3 `shared_pool` (`KVCacheSlot` async copy + `BlockAccum`),
  // AS-1 `global_pool` (`DeviceAccum` with `memref.atomic_rmw` -> `agent`
  // syncscope), and AS-5 `local_slot` (`LocalSlot` -> private `ptr<5>`)
  // through Stage 3A -> Stage 3B -> `lowerMetreonDeviceToGPU` -> `lowerDeviceToROCDL`.
  const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [
      {arguments = [], name = "gpu_async_copy"},
      {arguments = [], name = "gpu_atomic"},
      {arguments = [], name = "gpu_await"},
      {arguments = [], name = "gpu_barrier"},
      {arguments = [], name = "gpu_load"},
      {arguments = [], name = "gpu_store"},
      {arguments = [], name = "gpu_warp_barrier"}
    ],
    identifier = "blk_ctx",
    nominal_type = {arguments = [], name = "Gpu::Block"},
    resolution = "declared",
    sym_name = "blk_ctx"
  }> : () -> ()

  "metreon.resource"() <{
    entry_states = [@Vacant],
    generic_parameters = [],
    soa_policy = "shared_pool",
    sym_name = "KVCacheSlot"
  }> ({
    "metreon.state"() <{
      fields = [{name = "storage", ownership = "own", source_type = {arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}, type = !metreon.owned<!metreon.unresolved<{arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}>>}],
      lifecycle = "droppable",
      sym_name = "Vacant"
    }> : () -> ()
    "metreon.state"() <{
      fields = [
        {name = "storage", ownership = "own", source_type = {arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}, type = !metreon.owned<!metreon.unresolved<{arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}>>},
        {name = "ticket", ownership = "own", source_type = {arguments = [{arguments = [], name = "Copy"}], name = "event"}, type = !metreon.owned<!metreon.unresolved<{arguments = [{arguments = [], name = "Copy"}], name = "event"}>>}
      ],
      lifecycle = "must_complete",
      sym_name = "Prefetching"
    }> : () -> ()
    "metreon.state"() <{
      fields = [{name = "storage", ownership = "own", source_type = {arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}, type = !metreon.owned<!metreon.unresolved<{arguments = [{arguments = [], name = "gpu::shared"}], name = "buffer"}>>}],
      lifecycle = "terminal",
      sym_name = "Ready"
    }> : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [], effects = [],
      function_type = (!metreon.resource<@KVCacheSlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@KVCacheSlot::@Prefetching, []>,
      generic_parameters = [], implementation = {kind = "async_copy_issue"}, is_await = false,
      parameter_attrs = [
        {name = "self", ownership = "own", source_type = {arguments = [], name = "Vacant"}, type = !metreon.resource<@KVCacheSlot::@Vacant, []>},
        {name = "src", ownership = "none", source_type = {arguments = [{arguments = [], name = "f32"}], name = "gpu::span"}, type = memref<?xf32, 1>}
      ],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Prefetching"}, type = !metreon.resource<@KVCacheSlot::@Prefetching, []>}],
      self_index = 0 : i64, source_state = @Vacant, sym_name = "prefetch", target_state = @Prefetching
    }> ({}) : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [], effects = [],
      function_type = (!metreon.resource<@KVCacheSlot::@Prefetching, []>) -> !metreon.resource<@KVCacheSlot::@Ready, []>,
      generic_parameters = [], implementation = {kind = "async_copy_wait"}, is_await = true,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "Prefetching"}, type = !metreon.resource<@KVCacheSlot::@Prefetching, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Ready"}, type = !metreon.resource<@KVCacheSlot::@Ready, []>}],
      self_index = 0 : i64, source_state = @Prefetching, sym_name = "complete", target_state = @Ready
    }> ({}) : () -> ()
  }) : () -> ()

  "metreon.resource_pool"() <{
    address_space = 3 : i64, capacity = 2 : i64,
    resource = @KVCacheSlot, sym_name = "kv_pool", tile_extent = 16 : i64
  }> : () -> ()

  "metreon.resource"() <{
    entry_states = [@Running],
    generic_parameters = [],
    soa_policy = "global_pool",
    sym_name = "DeviceAccum"
  }> ({
    "metreon.state"() <{
      accumulator_scope = {arguments = [], name = "device", op = "add"},
      fields = [{name = "total", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "droppable",
      sym_name = "Running"
    }> : () -> ()
    "metreon.state"() <{
      fields = [{name = "total", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "terminal",
      sym_name = "Committed"
    }> : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [], effects = [],
      function_type = (!metreon.resource<@DeviceAccum::@Running, []>) -> !metreon.resource<@DeviceAccum::@Committed, []>,
      generic_parameters = [], implementation = {kind = "accumulator_commit"}, is_await = false,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "Running"}, type = !metreon.resource<@DeviceAccum::@Running, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Committed"}, type = !metreon.resource<@DeviceAccum::@Committed, []>}],
      self_index = 0 : i64, source_state = @Running, sym_name = "commit", target_state = @Committed
    }> ({}) : () -> ()
  }) : () -> ()

  "metreon.resource_pool"() <{
    address_space = 1 : i64, capacity = 4 : i64,
    resource = @DeviceAccum, sym_name = "dev_pool"
  }> : () -> ()

  "metreon.resource"() <{
    entry_states = [@Live],
    generic_parameters = [],
    soa_policy = "local_slot",
    sym_name = "LocalSlot"
  }> ({
    "metreon.state"() <{
      fields = [{name = "reg", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "droppable",
      sym_name = "Live"
    }> : () -> ()
  }) : () -> ()

  module @__bodies {
    func.func @rocdl_res_kernel(%src: memref<?xf32, 1>,
                                %acc: !metreon.resource<@DeviceAccum::@Running, []>)
        attributes {metreon.context = @blk_ctx} {
      %c0 = arith.constant 0 : index
      %z = arith.constant 0.0 : f32
      %s0 = "metreon.state_construct"(%c0, %z) <{
        execution_context = @blk_ctx, operandSegmentSizes = array<i32: 1, 1>, pool = @kv_pool
      }> : (index, f32) -> !metreon.resource<@KVCacheSlot::@Vacant, []>
      %s1 = "metreon.transition"(%s0, %src) <{
        callee = @KVCacheSlot::@prefetch, context = @blk_ctx, type_arguments = []
      }> : (!metreon.resource<@KVCacheSlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@KVCacheSlot::@Prefetching, []>
      %s2 = "metreon.transition"(%s1) <{
        callee = @KVCacheSlot::@complete, context = @blk_ctx, type_arguments = []
      }> : (!metreon.resource<@KVCacheSlot::@Prefetching, []>) -> !metreon.resource<@KVCacheSlot::@Ready, []>
      %v = "metreon.state_extract"(%s2, %c0) <{context = @blk_ctx, field_name = "storage"}>
          : (!metreon.resource<@KVCacheSlot::@Ready, []>, index) -> f32
      "metreon.resource_drop"(%s2) <{context = @blk_ctx}>
          : (!metreon.resource<@KVCacheSlot::@Ready, []>) -> ()

      %loc0 = "metreon.state_construct"(%v) <{
        execution_context = @blk_ctx, operandSegmentSizes = array<i32: 0, 1>
      }> : (f32) -> !metreon.resource<@LocalSlot::@Live, []>
      %lv = "metreon.state_extract"(%loc0) <{context = @blk_ctx, field_name = "reg"}>
          : (!metreon.resource<@LocalSlot::@Live, []>) -> f32
      "metreon.resource_drop"(%loc0) <{context = @blk_ctx}>
          : (!metreon.resource<@LocalSlot::@Live, []>) -> ()

      %a0 = "metreon.accumulator_init"(%acc) <{context = @blk_ctx, op = "add", scope = "device"}>
          : (!metreon.resource<@DeviceAccum::@Running, []>) -> !metreon.resource<@DeviceAccum::@Running, []>
      %a1 = "metreon.accumulator_update"(%a0, %lv) <{context = @blk_ctx}>
          : (!metreon.resource<@DeviceAccum::@Running, []>, f32) -> !metreon.resource<@DeviceAccum::@Running, []>
      %a2 = "metreon.transition"(%a1) <{
        callee = @DeviceAccum::@commit, context = @blk_ctx, type_arguments = []
      }> : (!metreon.resource<@DeviceAccum::@Running, []>) -> !metreon.resource<@DeviceAccum::@Committed, []>
      "metreon.resource_drop"(%a2) <{context = @blk_ctx}>
          : (!metreon.resource<@DeviceAccum::@Committed, []>) -> ()
      return
    }
  }

  "metreon.kernel"() <{
    body_ref = @__bodies::@rocdl_res_kernel,
    context = @blk_ctx,
    context_requirements = [],
    deferred_body = [],
    deferred_cfg = [],
    effects = [],
    execution_domain = "Gpu",
    function_type = (memref<?xf32, 1>, !metreon.resource<@DeviceAccum::@Running, []>) -> (),
    parameter_attrs = [
      {name = "src", ownership = "none", source_type = {arguments = [{arguments = [], name = "f32"}], name = "gpu::span"}, type = memref<?xf32, 1>},
      {name = "acc", ownership = "own", source_type = {arguments = [], name = "DeviceAccum::Running"}, type = !metreon.resource<@DeviceAccum::@Running, []>}
    ],
    result_attrs = [],
    sym_name = "rocdl_res_kernel"
  }> : () -> ()
}
)mlir";

  auto mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
  check(static_cast<bool>(mod) && mlir::succeeded(mlir::verify(*mod)),
        "failed to parse ROCDL resource/accumulator MLIR");
  check(mlir::succeeded(metreon::lowerMetreonDeviceToGPU(*mod)),
        "lowerMetreonDeviceToGPU failed for ROCDL resource/accumulator test");
  auto rocdl = metreon::lowerDeviceToROCDL(*mod);
  check(mlir::succeeded(rocdl),
        "lowerDeviceToROCDL failed for resource/accumulator/async kernel");

  const std::string text = print(**rocdl);
  check(text.find("rocdl.ds_bpermute") != std::string::npos,
        "expected rocdl.ds_bpermute from warp butterfly accumulator reduction");
  check(text.find("rocdl.barrier") != std::string::npos,
        "expected rocdl.barrier from block/device accumulator + async_wait");
  check(text.find("llvm.fence syncscope(\"workgroup\")") != std::string::npos,
        "expected ROCDL workgroup fence from async_copy_issue/wait");
  check(text.find("llvm.atomicrmw fadd") != std::string::npos &&
            text.find("syncscope(\"agent\")") != std::string::npos,
        "expected AMDGPU agent-scoped llvm.atomicrmw fadd from device accumulator");
  check(text.find("addr_space = 3") != std::string::npos,
        "expected LDS addr_space = 3 SoA globals in ROCDL module");
  check(text.find("ptr<5>") != std::string::npos,
        "expected AMD private ptr<5> from AS-5 local_slot SoA alloca");

  if (emitCodegen) {
    emitNamed(**rocdl, "gfx1030", "rocdl_res_kernel");
    emitNamed(**rocdl, "gfx1100", "rocdl_res_kernel");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2 || argc == 3, "expected vector-add source and optional codegen mode");
    std::ifstream file(argv[1]);
    check(static_cast<bool>(file), "cannot read source");
    const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    auto original = graph(source);
    mlir::MLIRContext context;
    auto rocdl = lower(original, context);
    const auto text = print(*rocdl);
    check(text.find("rocdl.workitem.id.x") != std::string::npos && text.find("rocdl.workgroup.dim.x") != std::string::npos &&
        text.find("llvm.fadd") != std::string::npos && text.find("llvm.zext") != std::string::npos,
        "missing device operations or unsigned hardware-index widening");
    if (argc == 3) { emit(*rocdl, "gfx1030"); emit(*rocdl, "gfx1100"); }
    {
      std::string diagnostic;
      mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &value) {
        llvm::raw_string_ostream out(diagnostic); value.print(out); return mlir::success();
      });
      check(mlir::failed(metreon::emitDeviceAMDGPU(*rocdl, "gfx9999")), "invalid architecture accepted");
      check(diagnostic.find("unsupported AMDGPU") != std::string::npos, "wrong architecture diagnostic");
      auto bad = metreon::importDeviceExecution(original, context);
      check(mlir::succeeded(bad), "test Metreon import failed");
      (**bad).walk([&](metreon::DeviceIntrinsicOp op) { op.setContextAttr(mlir::FlatSymbolRefAttr::get(&context, "host")); });
      check(mlir::failed(metreon::lowerMetreonDeviceToGPU(**bad)), "AMD path erased mismatched nominal contexts");
    }
    // Mutable GPU slots must lower using the AMD private address space; a
    // helper call and backedge exercise more than a straight-line kernel.
    std::string loops = "context Gpu::Loop repeat;\nprocedure sum(@cx: gpu_thread; a: f32, b: f32) -> f32 { return a + b; }\n" + source;
    const std::string store = "gpu::store(@cx; out, i, left + right);";
    const auto at = loops.find(store);
    check(at != std::string::npos, "missing store in fixture");
    loops.replace(at, store.size(), "f32 total = 0.0; for<@cx: repeat> (i32 pass) in 0..2 { if (pass == 0) { continue; } total = sum(@cx; left, right); } gpu::store(@cx; out, i, total);");
    auto loopModule = lower(graph(loops), context);
    check(print(*loopModule).find("llvm.alloca") != std::string::npos && print(*loopModule).find("ptr<5>") != std::string::npos,
        "AMD private local slots are missing");
    if (argc == 3) emit(*loopModule, "gfx1030");
    testROCDLResourcesAndAccumulators(context, argc == 3);
    std::cout << "ROCDL lowering checks passed; no GPU program executed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
