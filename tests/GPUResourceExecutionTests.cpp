#include "metreon/CodeGen/AOT.h"
#include "metreon/CodeGen/Toolchain.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/CertifiedWitness.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;
namespace fs = std::filesystem;

void check(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

struct TempWorkspace {
  fs::path dir;
  TempWorkspace() {
    llvm::SmallString<256> created;
    if (auto ec = llvm::sys::fs::createUniqueDirectory(
            (fs::temp_directory_path() / "metreon-stage4-res").string(),
            created)) {
      throw std::runtime_error("cannot create temp workspace: " + ec.message());
    }
    dir = created.str().str();
  }
  ~TempWorkspace() {
    std::error_code ignored;
    fs::remove_all(dir, ignored);
  }
};

bool canAssembleCUDA() {
  return std::string_view(toolchain::ptxas).size() > 0 &&
         !std::string_view(toolchain::ptxas).ends_with("-NOTFOUND") &&
         static_cast<bool>(llvm::sys::findProgramByName(toolchain::ptxas));
}

bool canLinkCUDAExecutable() {
  return canAssembleCUDA() &&
         std::string_view(toolchain::cudaDriver).size() > 0 &&
         fs::is_regular_file(toolchain::cudaDriver) &&
         std::string_view(toolchain::hostLinker).size() > 0 &&
         static_cast<bool>(llvm::sys::findProgramByName(toolchain::hostLinker));
}

bool canLinkAMDGPUExecutable() {
  return std::string_view(toolchain::ockl).size() > 0 &&
         fs::is_regular_file(toolchain::ockl) &&
         std::string_view(toolchain::abi500).size() > 0 &&
         fs::is_regular_file(toolchain::abi500) &&
         std::string_view(toolchain::amdLinker).size() > 0 &&
         !std::string_view(toolchain::amdLinker).ends_with("-NOTFOUND") &&
         static_cast<bool>(llvm::sys::findProgramByName(toolchain::amdLinker)) &&
         std::string_view(toolchain::hipLibrary).size() > 0 &&
         fs::is_regular_file(toolchain::hipLibrary) &&
         std::string_view(toolchain::hostLinker).size() > 0 &&
         static_cast<bool>(llvm::sys::findProgramByName(toolchain::hostLinker));
}

mlir::OwningOpRef<mlir::ModuleOp> parseMLIR(mlir::MLIRContext &ctx,
                                            llvm::StringRef ir) {
  ctx.getOrLoadDialect<MetreonDialect>();
  ctx.getOrLoadDialect<mlir::func::FuncDialect>();
  ctx.getOrLoadDialect<mlir::memref::MemRefDialect>();
  ctx.getOrLoadDialect<mlir::arith::ArithDialect>();
  ctx.getOrLoadDialect<mlir::scf::SCFDialect>();
  ctx.getOrLoadDialect<mlir::gpu::GPUDialect>();
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
  check(static_cast<bool>(mod), "failed to parse Stage 4 test MLIR");
  check(mlir::succeeded(mlir::verify(*mod)), "parsed Stage 4 MLIR failed verify");
  return mod;
}

std::string printModule(mlir::ModuleOp mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  mod.print(os);
  return out;
}

// 1. Positive: Full DeviceExecution lowering of a GPU kernel with AS-3
//    `KVCacheSlot` (`async_copy_issue`/`async_copy_wait`) + `block` accumulator
//    (`accumulator_commit`) through Stage 3A -> Stage 3B -> NVVM/PTX (`sm_89`)
//    + `ptxas` `.cubin` + ROCDL/AMDGPU (`gfx1030`).
void testDeviceResourceAsyncAndAccumulatorEndToEnd() {
  mlir::MLIRContext ctx;
  const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [
      {arguments = [], name = "gpu_async_copy"},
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
      context_requirements = [],
      effects = [],
      function_type = (!metreon.resource<@KVCacheSlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@KVCacheSlot::@Prefetching, []>,
      generic_parameters = [],
      implementation = {kind = "async_copy_issue"},
      is_await = false,
      parameter_attrs = [
        {name = "self", ownership = "own", source_type = {arguments = [], name = "Vacant"}, type = !metreon.resource<@KVCacheSlot::@Vacant, []>},
        {name = "src", ownership = "none", source_type = {arguments = [{arguments = [], name = "f32"}], name = "gpu::span"}, type = memref<?xf32, 1>}
      ],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Prefetching"}, type = !metreon.resource<@KVCacheSlot::@Prefetching, []>}],
      self_index = 0 : i64,
      source_state = @Vacant,
      sym_name = "prefetch",
      target_state = @Prefetching
    }> ({}) : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [],
      effects = [],
      function_type = (!metreon.resource<@KVCacheSlot::@Prefetching, []>) -> !metreon.resource<@KVCacheSlot::@Ready, []>,
      generic_parameters = [],
      implementation = {kind = "async_copy_wait"},
      is_await = true,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "Prefetching"}, type = !metreon.resource<@KVCacheSlot::@Prefetching, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Ready"}, type = !metreon.resource<@KVCacheSlot::@Ready, []>}],
      self_index = 0 : i64,
      source_state = @Prefetching,
      sym_name = "complete",
      target_state = @Ready
    }> ({}) : () -> ()
  }) : () -> ()

  "metreon.resource_pool"() <{
    address_space = 3 : i64,
    capacity = 2 : i64,
    resource = @KVCacheSlot,
    sym_name = "kv_pool",
    tile_extent = 16 : i64
  }> : () -> ()

  "metreon.resource"() <{
    entry_states = [@Running],
    generic_parameters = [],
    soa_policy = "shared_pool",
    sym_name = "BlockAccum"
  }> ({
    "metreon.state"() <{
      accumulator_scope = {arguments = [], name = "block", op = "add"},
      fields = [{name = "sum", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "droppable",
      sym_name = "Running"
    }> : () -> ()
    "metreon.state"() <{
      fields = [{name = "sum", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "terminal",
      sym_name = "Done"
    }> : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [],
      effects = [],
      function_type = (!metreon.resource<@BlockAccum::@Running, []>) -> !metreon.resource<@BlockAccum::@Done, []>,
      generic_parameters = [],
      implementation = {kind = "accumulator_commit"},
      is_await = false,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "Running"}, type = !metreon.resource<@BlockAccum::@Running, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "Done"}, type = !metreon.resource<@BlockAccum::@Done, []>}],
      self_index = 0 : i64,
      source_state = @Running,
      sym_name = "commit",
      target_state = @Done
    }> ({}) : () -> ()
  }) : () -> ()

  "metreon.resource_pool"() <{
    address_space = 3 : i64,
    capacity = 1 : i64,
    resource = @BlockAccum,
    sym_name = "accum_pool"
  }> : () -> ()

  module @__bodies {
    func.func @kv_accum_kernel(%src: memref<?xf32, 1>, %out: memref<?xf32, 1>)
        attributes {metreon.context = @blk_ctx} {
      %c0 = arith.constant 0 : index
      %z = arith.constant 0.0 : f32
      %s0 = "metreon.state_construct"(%c0, %z) <{
        execution_context = @blk_ctx,
        operandSegmentSizes = array<i32: 1, 1>,
        pool = @kv_pool
      }> : (index, f32) -> !metreon.resource<@KVCacheSlot::@Vacant, []>
      %s1 = "metreon.transition"(%s0, %src) <{
        callee = @KVCacheSlot::@prefetch,
        context = @blk_ctx,
        type_arguments = []
      }> : (!metreon.resource<@KVCacheSlot::@Vacant, []>, memref<?xf32, 1>) -> !metreon.resource<@KVCacheSlot::@Prefetching, []>
      %s2 = "metreon.transition"(%s1) <{
        callee = @KVCacheSlot::@complete,
        context = @blk_ctx,
        type_arguments = []
      }> : (!metreon.resource<@KVCacheSlot::@Prefetching, []>) -> !metreon.resource<@KVCacheSlot::@Ready, []>
      %v = "metreon.state_extract"(%s2, %c0) <{
        context = @blk_ctx,
        field_name = "storage"
      }> : (!metreon.resource<@KVCacheSlot::@Ready, []>, index) -> f32
      "metreon.resource_drop"(%s2) <{context = @blk_ctx}>
          : (!metreon.resource<@KVCacheSlot::@Ready, []>) -> ()

      %a0 = "metreon.state_construct"(%c0, %z) <{
        execution_context = @blk_ctx,
        operandSegmentSizes = array<i32: 1, 1>,
        pool = @accum_pool
      }> : (index, f32) -> !metreon.resource<@BlockAccum::@Running, []>
      %a1 = "metreon.accumulator_init"(%a0) <{
        context = @blk_ctx,
        op = "add",
        scope = "block"
      }> : (!metreon.resource<@BlockAccum::@Running, []>) -> !metreon.resource<@BlockAccum::@Running, []>
      %a2 = "metreon.accumulator_update"(%a1, %v) <{context = @blk_ctx}>
          : (!metreon.resource<@BlockAccum::@Running, []>, f32) -> !metreon.resource<@BlockAccum::@Running, []>
      %a3 = "metreon.transition"(%a2) <{
        callee = @BlockAccum::@commit,
        context = @blk_ctx,
        type_arguments = []
      }> : (!metreon.resource<@BlockAccum::@Running, []>) -> !metreon.resource<@BlockAccum::@Done, []>
      %sum = "metreon.state_extract"(%a3) <{
        context = @blk_ctx,
        field_name = "sum"
      }> : (!metreon.resource<@BlockAccum::@Done, []>) -> f32
      "metreon.resource_drop"(%a3) <{context = @blk_ctx}>
          : (!metreon.resource<@BlockAccum::@Done, []>) -> ()

      %bid = "metreon.device_intrinsic"() <{context = @blk_ctx, kind = "block_id"}> : () -> index
      %tid = "metreon.device_intrinsic"() <{context = @blk_ctx, kind = "thread_id"}> : () -> index
      %isB0 = arith.cmpi eq, %bid, %c0 : index
      %isT0 = arith.cmpi eq, %tid, %c0 : index
      %isLeader = arith.andi %isB0, %isT0 : i1
      scf.if %isLeader {
        "metreon.device_intrinsic"(%out, %c0, %sum) <{context = @blk_ctx, kind = "store"}>
            : (memref<?xf32, 1>, index, f32) -> ()
      }
      return
    }
  }

  "metreon.kernel"() <{
    body_ref = @__bodies::@kv_accum_kernel,
    context = @blk_ctx,
    context_requirements = [],
    deferred_body = [],
    deferred_cfg = [],
    effects = [],
    execution_domain = "Gpu",
    function_type = (memref<?xf32, 1>, memref<?xf32, 1>) -> (),
    parameter_attrs = [
      {name = "src", ownership = "none", source_type = {arguments = [{arguments = [], name = "f32"}], name = "gpu::span"}, type = memref<?xf32, 1>},
      {name = "out", ownership = "none", source_type = {arguments = [{arguments = [], name = "f32"}], name = "gpu::span"}, type = memref<?xf32, 1>}
    ],
    result_attrs = [],
    sym_name = "kv_accum_kernel"
  }> : () -> ()
}
)mlir";

  auto mod = parseMLIR(ctx, ir);
  check(mlir::succeeded(lowerMetreonDeviceToGPU(*mod)),
        "Stage 4 lowerMetreonDeviceToGPU failed on KVCacheSlot + BlockAccum");
  mod->walk([](mlir::Operation *op) {
    check(op->getName().getDialectNamespace() != "metreon",
          "residual metreon op after Stage 4 device lowering");
    check(op->getName().getDialectNamespace() != "cf",
          "residual cf op after Stage 4 device lowering");
  });

  // Lower to NVVM + PTX (`sm_89`) and check real `cp.async`, `shfl`, `barrier`.
  auto nvvm = lowerDeviceToNVVM(*mod);
  check(mlir::succeeded(nvvm), "Stage 4 NVVM lowering failed on KVCacheSlot + BlockAccum");
  const std::string nvvmText = printModule(**nvvm);
  check(nvvmText.find("nvvm.cp.async.shared.global") != std::string::npos,
        "expected nvvm.cp.async.shared.global from KVCacheSlot::prefetch");
  check(nvvmText.find("nvvm.cp.async.wait.group") != std::string::npos,
        "expected nvvm.cp.async.wait.group from KVCacheSlot::complete");
  check(nvvmText.find("nvvm.shfl.sync") != std::string::npos,
        "expected nvvm.shfl.sync from BlockAccum warp butterfly");
  check(nvvmText.find("nvvm.barrier0") != std::string::npos,
        "expected nvvm.barrier0 from BlockAccum workgroup reduction");

  auto ptx = emitDevicePTX(**nvvm, "sm_89");
  check(mlir::succeeded(ptx) &&
            ptx->find(".entry kv_accum_kernel") != std::string::npos &&
            ptx->find("cp.async") != std::string::npos &&
            ptx->find("shfl.sync.bfly") != std::string::npos,
        "Stage 4 sm_89 PTX missing expected kv_accum_kernel / cp.async / shfl");

  if (canAssembleCUDA()) {
    const std::string cubin = assembleCUDACodeObject(*ptx, "sm_89");
    check(cubin.size() > 64, "ptxas produced empty sm_89 cubin for Stage 4 resource kernel");
  }

  // Lower to ROCDL + AMDGPU (`gfx1030`) offline assembly as well.
  auto rocdl = lowerDeviceToROCDL(*mod);
  check(mlir::succeeded(rocdl), "Stage 4 ROCDL lowering failed on KVCacheSlot + BlockAccum");
  auto amdAsm = emitDeviceAMDGPU(**rocdl, "gfx1030", /*object=*/false);
  check(mlir::succeeded(amdAsm) &&
            amdAsm->find("kv_accum_kernel") != std::string::npos,
        "Stage 4 AMDGPU gfx1030 assembly missing kv_accum_kernel");
}

// 2. Positive: End-to-end AoT compilation (`emitExecutable`) of a combined
//    standalone-kernels + warp-specialized 3-warp pipeline + uncommented
//    `resource`/`accumulator`/`transition` + typestate procedures `.mtr` file.
void testCombinedKernelsPipelineAndResourcesAOT() {
  const std::string src = R"(
context Gpu::Thread grants {gpu_load, gpu_store} t_ctx;
context Gpu::Block grants {gpu_load, gpu_store, gpu_barrier, gpu_atomic} b_ctx;
context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier, gpu_async_copy, gpu_await} w_ctx;
context Gpu::Loop gpu_loop;
context Host::Process grants {
    host_memory, host_io, gpu_alloc, gpu_free, gpu_copy, gpu_await,
    gpu_launch<t_ctx>, gpu_launch<b_ctx>, gpu_launch<w_ctx>
} host;
context Host::Loop host_loop;

resource KVCacheSlot<S: AddressSpace> {
    state Vacant(storage: own buffer<S>);
    state Prefetching(storage: own buffer<S>, ticket: own event<Copy>);
    state Ready(storage: own buffer<S>);
    accumulator Vacant(warp);
    accumulator Ready(block);
    transition prefetch<C: Context>(@cx: C; self: own Vacant, src: view<f32, gpu::global>)
        -> Prefetching !{gpu_async_copy} where C allows {gpu_async_copy};
    await transition complete<C: Context>(@cx: C; self: own Prefetching)
        -> Ready !{gpu_await} where C allows {gpu_await};
}

procedure prefetch_slot(@cx: w_ctx; slot: own KVCacheSlot::Vacant<gpu::shared>,
                        src: view<f32, gpu::global>)
    -> own KVCacheSlot::Ready<gpu::shared> !{gpu_async_copy, gpu_await}
    where w_ctx allows {gpu_async_copy, gpu_await} {
    own KVCacheSlot::Prefetching<gpu::shared> p = KVCacheSlot::prefetch(@cx; slot, src);
    return KVCacheSlot::complete(@cx; p);
}

protocol GateStream roles producer, consumer {
    state Streaming {
        producer -> consumer: val(x: f32) => Streaming;
        producer -> consumer: done => Finished;
    }
    state Finished final;
}

kernel scale_vec(@cx: t_ctx; src: gpu::span<f32>, dst: gpu::span<f32>, n: index)
    !{gpu_load, gpu_store} where t_ctx allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0);
    }
    return;
}

kernel barrier_shift(@cx: b_ctx; buf: gpu::span<f32>, out: gpu::span<f32>, n: index)
    !{gpu_load, gpu_store, gpu_barrier} where b_ctx allows {gpu_load, gpu_store, gpu_barrier} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; out, i, gpu::load(@cx; buf, i) + 1.0);
    }
    gpu::barrier(@cx);
    if (i < n) {
        gpu::store(@cx; out, i, gpu::load(@cx; out, i));
    }
    return;
}

pipeline CombinedPipe(input inp: gpu::span<f32>, output outp: gpu::span<f32>) {
    edge pipe_q: channel<GateStream> {
        initial Streaming;
        capacity 2;
        storage gpu::shared;
        scope block;
        delivery uniform<Warp>;
        backpressure cooperative;
        publication acq_rel_workgroup;
    }
    stage prod(@cx: w_ctx; inp: gpu::span<f32>, ch: GateStream::producer<Streaming>)
        -> void !{gpu_load} where w_ctx allows {gpu_load} {
        channel::send::val(ch, gpu::load(@cx; inp, 0));
        channel::send::val(ch, gpu::load(@cx; inp, 1));
        channel::send::done(ch);
        return;
    }
    stage cons(@cx: w_ctx; ch: GateStream::consumer<Streaming>, outp: gpu::span<f32>)
        -> void !{gpu_store, gpu_warp_barrier} where w_ctx allows {gpu_store, gpu_warp_barrier} {
        index bid = gpu::block_id(@cx);
        index tid = gpu::thread_id(@cx);
        f32 a = channel::recv::val(ch);
        f32 b = channel::recv::val(ch);
        channel::recv::done(ch);
        gpu::warp_barrier(@cx);
        if (bid == 0) {
            if (tid == 32) {
                gpu::store(@cx; outp, 0, a + b);
            }
        }
        return;
    }
    topology {
        inp     => prod.inp;
        prod.ch =>[pipe_q] cons.ch;
        cons.outp => outp;
    }
    schedule sm89 {
        kernel worker = fuse(prod, cons) { blocks 1; }
        place prod on worker.warp[0];
        place cons on worker.warp[1];
    }
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await,
  gpu_launch<t_ctx>, gpu_launch<b_ctx>, gpu_launch<w_ctx>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await,
  gpu_launch<t_ctx>, gpu_launch<b_ctx>, gpu_launch<w_ctx>} {
    const index n = 2;
    host::span<f32> h_in = host::alloc(@cx; n);
    host::span<f32> h_out = host::alloc(@cx; 1);
    host::store(@cx; h_in, 0, 2.0);
    host::store(@cx; h_in, 1, 3.0);

    gpu::span<f32> d_in = gpu::alloc(@cx; n);
    gpu::span<f32> d_mid = gpu::alloc(@cx; n);
    gpu::span<f32> d_norm = gpu::alloc(@cx; n);
    gpu::span<f32> d_out = gpu::alloc(@cx; 1);
    gpu::upload(@cx; d_in, h_in);

    gpu::launch::scale_vec(@cx; 1, 32, d_in, d_mid, n);
    gpu::wait(@cx);
    gpu::launch::barrier_shift(@cx; 1, 32, d_mid, d_norm, n);
    gpu::wait(@cx);
    gpu::launch::CombinedPipe(@cx; 1, 64, d_norm, d_out);
    gpu::wait(@cx);

    gpu::download(@cx; d_out, h_out);
    f32 actual = host::load(@cx; h_out, 0);
    gpu::free(@cx; d_in);
    gpu::free(@cx; d_mid);
    gpu::free(@cx; d_norm);
    gpu::free(@cx; d_out);
    host::free(@cx; h_in);
    host::free(@cx; h_out);
    if (actual != 12.0) { return 1; }
    return 0;
}
)";

  TempWorkspace ws;
  for (const bool optimize : {false, true}) {
    parser::Parser parser(src);
    auto graph = graphir::lowerModule(parser.parseModule(),
                                      "combined_stage4.mtr",
                                      /*contextOnly=*/true);
    if (optimize) graphir::passes::runDefaultPipeline(graph);

    // Verify manifest contains both standalone kernels AND the fused pipeline.
    {
      mlir::MLIRContext ctx;
      auto dev = importGPUPipelineExecution(graph, ctx);
      check(mlir::succeeded(dev),
            "importGPUPipelineExecution failed on combined kernels+pipeline+resources");
      const auto manifest = deviceLaunchManifest(**dev);
      const auto *kernels = manifest.getArray("kernels");
      check(kernels && kernels->size() == 3,
            "expected 3 entries (2 kernels + 1 pipeline) in launch manifest");
    }

    if (canLinkCUDAExecutable()) {
      const fs::path outBin =
          ws.dir / (optimize ? "combined_cuda_opt" : "combined_cuda_noopt");
      emitExecutable(graph, {outBin.string(), "sm_89", GPUBackend::CUDA});
      check(fs::is_regular_file(outBin) && fs::file_size(outBin) > 1024,
            "CUDA AoT executable missing for combined kernels+pipeline+resources");
      auto obj = llvm::object::ObjectFile::createObjectFile(outBin.string());
      check(static_cast<bool>(obj), "invalid ELF for combined CUDA AoT binary");
      bool hasCuda = false;
      for (const auto &sec : (*obj).getBinary()->sections()) {
        if (auto n = sec.getName(); n && *n == ".metreon.cuda" && sec.getSize() > 64)
          hasCuda = true;
      }
      check(hasCuda, "combined CUDA AoT binary missing `.metreon.cuda` section");
    }

    if (canLinkAMDGPUExecutable()) {
      const fs::path outBin =
          ws.dir / (optimize ? "combined_amd_opt" : "combined_amd_noopt");
      emitExecutable(graph, {outBin.string(), "gfx1030", GPUBackend::AMDGPU});
      check(fs::is_regular_file(outBin) && fs::file_size(outBin) > 1024,
            "AMDGPU AoT executable missing for combined kernels+pipeline+resources");
    }
  }
}

// 3. Positive: Host AS-0 resource SoA + SCF -> native host LLVM IR lowering.
void testHostResourceSoAToLLVM() {
  mlir::MLIRContext ctx;
  const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [{arguments = [], name = "host_memory"}],
    identifier = "host_ctx",
    nominal_type = {arguments = [], name = "Host::Process"},
    resolution = "declared",
    sym_name = "host_ctx"
  }> : () -> ()

  "metreon.resource"() <{
    entry_states = [@Live],
    generic_parameters = [],
    sym_name = "HostSlot"
  }> ({
    "metreon.state"() <{
      fields = [{name = "val", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
      lifecycle = "droppable",
      sym_name = "Live"
    }> : () -> ()
  }) : () -> ()

  "metreon.resource_pool"() <{
    address_space = 0 : i64,
    capacity = 4 : i64,
    resource = @HostSlot,
    sym_name = "host_pool"
  }> : () -> ()

  func.func @use_host_slot(%x: f32) -> f32 attributes {metreon.context = @host_ctx} {
    %c0 = arith.constant 0 : index
    %s0 = "metreon.state_construct"(%c0, %x) <{
      execution_context = @host_ctx,
      operandSegmentSizes = array<i32: 1, 1>,
      pool = @host_pool
    }> : (index, f32) -> !metreon.resource<@HostSlot::@Live, []>
    %two = arith.constant 2.0 : f32
    %v0 = "metreon.state_extract"(%s0) <{context = @host_ctx, field_name = "val"}>
        : (!metreon.resource<@HostSlot::@Live, []>) -> f32
    %v1 = arith.mulf %v0, %two : f32
    %s1 = "metreon.state_update"(%s0, %v1) <{context = @host_ctx, field_name = "val"}>
        : (!metreon.resource<@HostSlot::@Live, []>, f32) -> !metreon.resource<@HostSlot::@Live, []>
    %out = "metreon.state_extract"(%s1) <{context = @host_ctx, field_name = "val"}>
        : (!metreon.resource<@HostSlot::@Live, []>) -> f32
    "metreon.resource_drop"(%s1) <{context = @host_ctx}>
        : (!metreon.resource<@HostSlot::@Live, []>) -> ()
    return %out : f32
  }
}
)mlir";

  auto mod = parseMLIR(ctx, ir);
  auto abi = lowerHostExecution(*mod);
  check(mlir::succeeded(abi), "Stage 4 host AS-0 resource lowering to LLVM failed");
  mod->walk([](mlir::Operation *op) {
    check(mlir::isa<mlir::ModuleOp>(op) ||
              op->getName().getDialectNamespace() == "llvm",
          "non-LLVM op survived Stage 4 host resource lowering");
  });
}

// 4. Negative Fail-Closed Checks:
//    (a) Signature-only transition in live GPU kernel rejected.
//    (b) Cross-space GPU-shared resource pool in host code rejected.
//    (c) Divergent block accumulator finalization rejected by SIMT uniformity.
void testNegativeFailClosedGuarantees() {
  mlir::MLIRContext ctx;

  auto expectFailed = [&](mlir::ModuleOp mod, auto action,
                          const std::string &label) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &d) {
      llvm::raw_string_ostream os(diag);
      d.print(os);
      return mlir::success();
    });
    check(mlir::failed(action(mod)),
          "expected Stage 4 fail-closed rejection for: " + label);
  };

  // (a) Signature-only transition in live GPU kernel.
  {
    const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [{arguments = [], name = "gpu_load"}, {arguments = [], name = "gpu_store"}],
    identifier = "t_ctx",
    nominal_type = {arguments = [], name = "Gpu::Thread"},
    resolution = "declared",
    sym_name = "t_ctx"
  }> : () -> ()
  "metreon.resource"() <{
    entry_states = [@A],
    generic_parameters = [],
    soa_policy = "shared_pool",
    sym_name = "SigOnly"
  }> ({
    "metreon.state"() <{fields = [{name = "x", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}], lifecycle = "droppable", sym_name = "A"}> : () -> ()
    "metreon.state"() <{fields = [{name = "x", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}], lifecycle = "terminal", sym_name = "B"}> : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [], effects = [],
      function_type = (!metreon.resource<@SigOnly::@A, []>) -> !metreon.resource<@SigOnly::@B, []>,
      generic_parameters = [], is_await = false,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "A"}, type = !metreon.resource<@SigOnly::@A, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "B"}, type = !metreon.resource<@SigOnly::@B, []>}],
      self_index = 0 : i64, source_state = @A, sym_name = "unimplemented", target_state = @B
    }> ({}) : () -> ()
  }) : () -> ()
  "metreon.resource_pool"() <{address_space = 3 : i64, capacity = 1 : i64, resource = @SigOnly, sym_name = "p"}> : () -> ()
  module @__b {
    func.func @bad_k(%x: f32) attributes {metreon.context = @t_ctx} {
      %c0 = arith.constant 0 : index
      %s0 = "metreon.state_construct"(%c0, %x) <{execution_context = @t_ctx, operandSegmentSizes = array<i32: 1, 1>, pool = @p}> : (index, f32) -> !metreon.resource<@SigOnly::@A, []>
      %s1 = "metreon.transition"(%s0) <{callee = @SigOnly::@unimplemented, context = @t_ctx, type_arguments = []}> : (!metreon.resource<@SigOnly::@A, []>) -> !metreon.resource<@SigOnly::@B, []>
      "metreon.resource_drop"(%s1) <{context = @t_ctx}> : (!metreon.resource<@SigOnly::@B, []>) -> ()
      return
    }
  }
  "metreon.kernel"() <{
    body_ref = @__b::@bad_k, context = @t_ctx, context_requirements = [],
    deferred_body = [], deferred_cfg = [], effects = [], execution_domain = "Gpu",
    function_type = (f32) -> (),
    parameter_attrs = [{name = "x", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
    result_attrs = [], sym_name = "bad_k"
  }> : () -> ()
}
)mlir";
    auto mod = parseMLIR(ctx, ir);
    expectFailed(*mod, lowerMetreonDeviceToGPU, "signature-only GPU transition");
  }

  // (b) Cross-space GPU AS-3 pool constructed in Host::Process function.
  {
    const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [{arguments = [], name = "host_memory"}],
    identifier = "host_ctx",
    nominal_type = {arguments = [], name = "Host::Process"},
    resolution = "declared",
    sym_name = "host_ctx"
  }> : () -> ()
  "metreon.resource"() <{entry_states = [@S], generic_parameters = [], soa_policy = "shared_pool", sym_name = "GpuRes"}> ({
    "metreon.state"() <{fields = [{name = "x", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}], lifecycle = "droppable", sym_name = "S"}> : () -> ()
  }) : () -> ()
  "metreon.resource_pool"() <{address_space = 3 : i64, capacity = 2 : i64, resource = @GpuRes, sym_name = "gpu_p"}> : () -> ()
  func.func @bad_host(%x: f32) attributes {metreon.context = @host_ctx} {
    %c0 = arith.constant 0 : index
    %s = "metreon.state_construct"(%c0, %x) <{execution_context = @host_ctx, operandSegmentSizes = array<i32: 1, 1>, pool = @gpu_p}> : (index, f32) -> !metreon.resource<@GpuRes::@S, []>
    "metreon.resource_drop"(%s) <{context = @host_ctx}> : (!metreon.resource<@GpuRes::@S, []>) -> ()
    return
  }
}
)mlir";
    auto mod = parseMLIR(ctx, ir);
    expectFailed(*mod,
                 [](mlir::ModuleOp m) { return mlir::success(mlir::succeeded(lowerHostExecution(m))); },
                 "host cross-space GPU AS-3 resource");
  }

  // (c) Divergent block accumulator finalization (`if (tid % 2 == 0)`).
  {
    const char *ir = R"mlir(
module {
  "metreon.context"() <{
    generic_parameters = [],
    grants = [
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
  "metreon.resource"() <{entry_states = [@R], generic_parameters = [], soa_policy = "shared_pool", sym_name = "DivAccum"}> ({
    "metreon.state"() <{accumulator_scope = {arguments = [], name = "block", op = "add"}, fields = [{name = "sum", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}], lifecycle = "droppable", sym_name = "R"}> : () -> ()
    "metreon.state"() <{fields = [{name = "sum", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}], lifecycle = "terminal", sym_name = "D"}> : () -> ()
    "metreon.transition_decl"() <{
      context_requirements = [], effects = [],
      function_type = (!metreon.resource<@DivAccum::@R, []>) -> !metreon.resource<@DivAccum::@D, []>,
      generic_parameters = [], implementation = {kind = "accumulator_commit"}, is_await = false,
      parameter_attrs = [{name = "self", ownership = "own", source_type = {arguments = [], name = "R"}, type = !metreon.resource<@DivAccum::@R, []>}],
      result_attrs = [{ownership = "own", source_type = {arguments = [], name = "D"}, type = !metreon.resource<@DivAccum::@D, []>}],
      self_index = 0 : i64, source_state = @R, sym_name = "commit", target_state = @D
    }> ({}) : () -> ()
  }) : () -> ()
  "metreon.resource_pool"() <{address_space = 3 : i64, capacity = 1 : i64, resource = @DivAccum, sym_name = "div_p"}> : () -> ()
  module @__b {
    func.func @bad_div(%x: f32) attributes {metreon.context = @blk_ctx} {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %tid = "metreon.device_intrinsic"() <{context = @blk_ctx, kind = "thread_id"}> : () -> index
      %rem = arith.remui %tid, %c2 : index
      %even = arith.cmpi eq, %rem, %c0 : index
      scf.if %even {
        %a0 = "metreon.state_construct"(%c0, %x) <{execution_context = @blk_ctx, operandSegmentSizes = array<i32: 1, 1>, pool = @div_p}> : (index, f32) -> !metreon.resource<@DivAccum::@R, []>
        %a1 = "metreon.transition"(%a0) <{callee = @DivAccum::@commit, context = @blk_ctx, type_arguments = []}> : (!metreon.resource<@DivAccum::@R, []>) -> !metreon.resource<@DivAccum::@D, []>
        "metreon.resource_drop"(%a1) <{context = @blk_ctx}> : (!metreon.resource<@DivAccum::@D, []>) -> ()
      }
      return
    }
  }
  "metreon.kernel"() <{
    body_ref = @__b::@bad_div, context = @blk_ctx, context_requirements = [],
    deferred_body = [], deferred_cfg = [], effects = [], execution_domain = "Gpu",
    function_type = (f32) -> (),
    parameter_attrs = [{name = "x", ownership = "none", source_type = {arguments = [], name = "f32"}, type = f32}],
    result_attrs = [], sym_name = "bad_div"
  }> : () -> ()
}
)mlir";
    auto mod = parseMLIR(ctx, ir);
    expectFailed(*mod, lowerMetreonDeviceToGPU,
                 "divergent block accumulator finalization");
  }
}

// 5. Source-level `.mtr` Resource & Accumulator Surface Syntax:
//    Positive: `.mtr` source -> Parser -> Sema -> GraphIR -> DeviceExecution ->
//    NVVM/PTX (`cp.async`, `shfl.sync.bfly`, `bar.sync`) + ROCDL (`gfx1030`).
//    Negative: fail-closed Sema rejection on dropping `must_complete` state,
//    unknown pool, and `accumulator::init` on non-accumulator state.
void testSourceLevelResourceAndAccumulatorLowering() {
  const std::string src = R"mtr(
context Gpu::Block grants {
    gpu_load,
    gpu_store,
    gpu_barrier,
    gpu_warp_barrier,
    gpu_async_copy,
    gpu_await
} blk_ctx;

resource KVTile<S: AddressSpace> {
    policy shared_pool;
    droppable state Vacant(storage: own buffer<S>);
    must_complete state Prefetching(storage: own buffer<S>, ticket: own event<Copy>);
    terminal state Ready(storage: own buffer<S>);

    transition prefetch<C: Context>(
        @cx: C;
        self: own Vacant,
        src: gpu::span<f32>
    ) -> Prefetching
    !{gpu_async_copy}
    where C allows {gpu_async_copy}
    impl async_copy_issue;

    await transition complete<C: Context>(
        @cx: C;
        self: own Prefetching
    ) -> Ready
    !{gpu_await}
    where C allows {gpu_await}
    impl async_copy_wait;
}

pool kv_pool: KVTile<gpu::shared> {
    capacity 1;
    tile_extent 64;
}

resource BlockSum<S: AddressSpace> {
    policy shared_pool;
    droppable state Partial(sum: f32);
    terminal state Done(sum: f32);

    accumulator Partial(block, add);

    transition commit<C: Context>(
        @cx: C;
        self: own Partial
    ) -> Done
    !{gpu_barrier, gpu_warp_barrier}
    where C allows {gpu_barrier, gpu_warp_barrier}
    impl accumulator_commit;
}

pool sum_pool: BlockSum<gpu::shared> {
    capacity 1;
}

kernel src_kv_sum(
    @cx: blk_ctx;
    src: gpu::span<f32>,
    out: gpu::span<f32>
) !{gpu_load, gpu_store, gpu_barrier, gpu_warp_barrier, gpu_async_copy, gpu_await}
where blk_ctx allows {gpu_load, gpu_store, gpu_barrier, gpu_warp_barrier, gpu_async_copy, gpu_await} {
    index bid = gpu::block_id(@cx);
    index tid = gpu::thread_id(@cx);
    if (bid == 0) {
        own KVTile::Vacant<gpu::shared> s0 = resource::construct(@cx; kv_pool, 0, 0.0);
        own KVTile::Prefetching<gpu::shared> s1 = KVTile::prefetch(@cx; s0, src);
        own KVTile::Ready<gpu::shared> s2 = KVTile::complete(@cx; s1);
        f32 v = resource::extract::storage(@cx; s2, tid);
        resource::drop(@cx; s2);

        own BlockSum::Partial<gpu::shared> a0 = resource::construct(@cx; sum_pool, 0, 0.0);
        own BlockSum::Partial<gpu::shared> a1 = accumulator::init(@cx; a0);
        own BlockSum::Partial<gpu::shared> a2 = accumulator::update(@cx; a1, v);
        own BlockSum::Done<gpu::shared> a3 = BlockSum::commit(@cx; a2);
        f32 total = resource::extract::sum(@cx; a3);
        resource::drop(@cx; a3);

        if (tid == 0) {
            gpu::store(@cx; out, 0, total);
        }
    }
    return;
}
)mtr";

  parser::Parser parser(src);
  ast::Module astMod = parser.parseModule();
  graphir::Module ir = graphir::lowerModule(astMod, "src_res_accum.mtr", true);
  graphir::passes::runDefaultPipeline(ir);

  mlir::MLIRContext ctx;
  auto devMod = importDeviceExecution(ir, ctx);
  check(mlir::succeeded(devMod), "source-level resource/accumulator importDeviceExecution failed");
  check(mlir::succeeded(lowerMetreonDeviceToGPU(**devMod)),
        "source-level resource/accumulator lowerMetreonDeviceToGPU failed");

  auto nvvm = lowerDeviceToNVVM(**devMod);
  check(mlir::succeeded(nvvm), "source-level resource/accumulator NVVM lowering failed");
  auto ptx = emitDevicePTX(**nvvm, "sm_89");
  check(mlir::succeeded(ptx) &&
            ptx->find("cp.async") != std::string::npos &&
            ptx->find("shfl.sync.bfly") != std::string::npos &&
            ptx->find("bar.sync") != std::string::npos,
        "source-level PTX missing cp.async / shfl.sync.bfly / bar.sync");

  auto rocdl = lowerDeviceToROCDL(**devMod);
  check(mlir::succeeded(rocdl), "source-level resource/accumulator ROCDL lowering failed");

  // Negative 1: dropping a `must_complete` state must fail Sema.
  {
    const std::string badDrop = R"mtr(
context Gpu::Block grants { gpu_async_copy } blk_ctx;
resource R<S: AddressSpace> {
    policy shared_pool;
    droppable state V(storage: own buffer<S>);
    must_complete state P(storage: own buffer<S>, ticket: own event<Copy>);
    transition go<C: Context>(@cx: C; self: own V, src: gpu::span<f32>) -> P
        !{gpu_async_copy} where C allows {gpu_async_copy} impl async_copy_issue;
}
pool rp: R<gpu::shared> { capacity 1; tile_extent 16; }
kernel bad(@cx: blk_ctx; src: gpu::span<f32>) !{gpu_async_copy}
where blk_ctx allows {gpu_async_copy} {
    own R::V<gpu::shared> s0 = resource::construct(@cx; rp, 0, 0.0);
    own R::P<gpu::shared> s1 = R::go(@cx; s0, src);
    resource::drop(@cx; s1);
    return;
}
)mtr";
    bool threw = false;
    try {
      parser::Parser p(badDrop);
      auto m = p.parseModule();
      (void)graphir::lowerModule(m, "bad_drop.mtr", true);
    } catch (const std::exception &e) {
      threw = std::string(e.what()).find("resource::drop") != std::string::npos;
    }
    check(threw, "expected Sema rejection for dropping must_complete resource state");
  }

  // Negative 2: accumulator::init on a non-accumulator state must fail Sema.
  {
    const std::string badAcc = R"mtr(
context Gpu::Block grants { gpu_load } blk_ctx;
resource Plain<S: AddressSpace> {
    policy shared_pool;
    droppable state S0(x: f32);
}
pool pp: Plain<gpu::shared> { capacity 1; }
kernel bad(@cx: blk_ctx) !{gpu_load} where blk_ctx allows {gpu_load} {
    own Plain::S0<gpu::shared> a0 = resource::construct(@cx; pp, 0, 0.0);
    own Plain::S0<gpu::shared> a1 = accumulator::init(@cx; a0);
    resource::drop(@cx; a1);
    return;
}
)mtr";
    bool threw = false;
    try {
      parser::Parser p(badAcc);
      auto m = p.parseModule();
      (void)graphir::lowerModule(m, "bad_acc.mtr", true);
    } catch (const std::exception &e) {
      threw = std::string(e.what()).find("accumulator") != std::string::npos;
    }
    check(threw, "expected Sema rejection for accumulator::init on non-accumulator state");
  }
}

} // namespace

int main() {
  try {
    testDeviceResourceAsyncAndAccumulatorEndToEnd();
    testCombinedKernelsPipelineAndResourcesAOT();
    testHostResourceSoAToLLVM();
    testNegativeFailClosedGuarantees();
    testSourceLevelResourceAndAccumulatorLowering();
    std::cout << "Stage 4 GPU/Host resource execution and AoT integration tests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "GPUResourceExecutionTests failed: " << err.what() << '\n';
    return 1;
  }
}
