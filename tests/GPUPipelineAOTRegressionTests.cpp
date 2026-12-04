#include "metreon/Basic/Diagnostic.h"
#include "metreon/CodeGen/AOT.h"
#include "metreon/CodeGen/Toolchain.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/MLIR/DeviceExecution.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/Parser/Parser.h"

#include "mlir/IR/Diagnostics.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;
namespace fs = std::filesystem;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

struct TempWorkspace {
  fs::path dir;
  TempWorkspace() {
    llvm::SmallString<256> created;
    if (auto ec = llvm::sys::fs::createUniqueDirectory(
            (fs::temp_directory_path() / "metreon-gpu6-aot").string(), created)) {
      throw std::runtime_error("cannot create temp workspace: " + ec.message());
    }
    dir = created.str().str();
  }
  ~TempWorkspace() {
    std::error_code ignored;
    fs::remove_all(dir, ignored);
  }
};

bool canLinkCUDAExecutable() {
  return std::string_view(toolchain::ptxas).size() > 0 &&
         !std::string_view(toolchain::ptxas).ends_with("-NOTFOUND") &&
         static_cast<bool>(llvm::sys::findProgramByName(toolchain::ptxas)) &&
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

graphir::Module compileSourceToGraphIR(const std::string &src,
                                       const std::string &name,
                                       bool optimize) {
  parser::Parser parser(src);
  auto graph = graphir::lowerModule(parser.parseModule(), name, /*contextOnly=*/true);
  if (optimize) graphir::passes::runDefaultPipeline(graph);
  return graph;
}

void verifyPositivePipelineAOTAndManifest(const std::string &spscSource) {
  TempWorkspace ws;

  for (const bool optimize : {false, true}) {
    for (const int capacity : {1, 2}) {
      std::string src = spscSource;
      if (capacity == 1) {
        const auto pos = src.find("capacity 2;");
        check(pos != std::string::npos, "missing `capacity 2;` in SPSC fixture");
        src.replace(pos, std::string("capacity 2;").size(), "capacity 1;");
      }

      auto graph = compileSourceToGraphIR(
          src, optimize ? "spsc_opt.mtr" : "spsc_noopt.mtr", optimize);

      // 1. Check `deviceLaunchManifest` metadata on the verified pipeline MLIR.
      {
        mlir::MLIRContext ctx;
        auto dev = importGPUPipelineExecution(graph, ctx);
        check(mlir::succeeded(dev),
              "importGPUPipelineExecution failed on valid SPSC pipeline");
        const auto manifest = deviceLaunchManifest(**dev);
        const auto *kernels = manifest.getArray("kernels");
        check(kernels != nullptr && kernels->size() == 1,
              "expected 1 pipeline entry in deviceLaunchManifest");
        const auto *kObj = (*kernels)[0].getAsObject();
        check(kObj != nullptr &&
                  kObj->getString("name") == llvm::StringRef("WorkgroupSPSC") &&
                  kObj->getString("kind") == llvm::StringRef("pipeline") &&
                  kObj->getInteger("min_threads_per_block") == 64 &&
                  kObj->getInteger("max_threads_per_block") == 1024 &&
                  kObj->getBoolean("warp_multiple") == true &&
                  kObj->getInteger("scheduled_blocks") == 1,
              "unexpected pipeline launch manifest metadata");
        const auto *params = kObj->getArray("parameters");
        check(params != nullptr && params->size() == 3,
              "expected 3 pipeline parameters in launch manifest");
      }

      // 2. Full CUDA AoT executable emission (`sm_89`).
      if (canLinkCUDAExecutable()) {
        const fs::path cudaOut =
            ws.dir / ("spsc_cuda_c" + std::to_string(capacity) +
                      (optimize ? "_opt" : "_noopt"));
        emitExecutable(graph, {cudaOut.string(), "sm_89", GPUBackend::CUDA});
        check(fs::is_regular_file(cudaOut) && fs::file_size(cudaOut) > 1024,
              "CUDA AoT pipeline executable was not emitted");
        auto binOrErr = llvm::object::ObjectFile::createObjectFile(cudaOut.string());
        check(static_cast<bool>(binOrErr), "emitted CUDA AoT binary is not a valid object file");
        bool foundCudaSection = false;
        for (const auto &sec : (*binOrErr).getBinary()->sections()) {
          if (auto secName = sec.getName(); secName && *secName == ".metreon.cuda") {
            foundCudaSection = sec.getSize() > 64;
          }
        }
        check(foundCudaSection, "CUDA AoT binary is missing `.metreon.cuda` cubin section");
      }

      // 3. Full AMDGPU AoT executable emission (`gfx1030`, offline inspection only;
      //    never executed on AMD GPU hardware).
      if (canLinkAMDGPUExecutable()) {
        const fs::path amdOut =
            ws.dir / ("spsc_amd_c" + std::to_string(capacity) +
                      (optimize ? "_opt" : "_noopt"));
        emitExecutable(graph, {amdOut.string(), "gfx1030", GPUBackend::AMDGPU});
        check(fs::is_regular_file(amdOut) && fs::file_size(amdOut) > 1024,
              "AMDGPU AoT pipeline executable was not emitted");
        auto binOrErr = llvm::object::ObjectFile::createObjectFile(amdOut.string());
        check(static_cast<bool>(binOrErr), "emitted AMDGPU AoT binary is not a valid object file");
        bool foundHsacoSection = false;
        for (const auto &sec : (*binOrErr).getBinary()->sections()) {
          auto secName = sec.getName();
          if (secName && *secName == ".metreon.amdgpu") {
            llvm::Expected<llvm::StringRef> contents = sec.getContents();
            check(static_cast<bool>(contents) && contents->size() > 64,
                  "cannot read `.metreon.amdgpu` section");
            check(contents->substr(0, 4) == llvm::StringRef("\x7f" "ELF", 4) &&
                      static_cast<unsigned char>((*contents)[7]) ==
                          llvm::ELF::ELFOSABI_AMDGPU_HSA &&
                      static_cast<unsigned char>((*contents)[8]) ==
                          llvm::ELF::ELFABIVERSION_AMDGPU_HSA_V5,
                  "embedded `.metreon.amdgpu` section is not a valid HSA v5 code object");
            foundHsacoSection = true;
          }
        }
        check(foundHsacoSection, "AMDGPU AoT binary is missing `.metreon.amdgpu` hsaco section");
      }
    }
  }

  // 4. Positive credit-seeded cyclic workgroup pipeline AoT compilation across
  //    both optimization settings.
  const std::string seededCyclicAOT = R"(
context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier} warp_ctx;
context Host::Process grants {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<warp_ctx>} host;

protocol DataFlow roles prod, cons {
    state Streaming { prod -> cons: item(val: f32) => Done; }
    state Done final;
}
protocol CreditFlow roles issuer, holder {
    state Ready { issuer -> holder: grant(val: f32) => Done; }
    state Done final;
}

pipeline SeededCycleAOT(input src_in: gpu::span<f32>, output dst_out: gpu::span<f32>) {
    edge data_q: channel<DataFlow> {
        initial Streaming;
        capacity 1;
        storage gpu::shared;
        scope block;
        backpressure cooperative;
        publication acq_rel_workgroup;
    }
    edge credit_q: channel<CreditFlow> {
        initial Ready;
        capacity 1;
        seeded_items 1;
        storage gpu::shared;
        scope block;
        backpressure cooperative;
        publication acq_rel_workgroup;
    }
    stage prod(@cx: warp_ctx; src: gpu::span<f32>, c_in: CreditFlow::holder<Ready>, d_out: DataFlow::prod<Streaming>) -> void {
        f32 tok = channel::recv::grant(c_in);
        f32 x = gpu::load(@cx; src, 0) + tok;
        channel::send::item(d_out, x);
        return;
    }
    stage cons(@cx: warp_ctx; d_in: DataFlow::cons<Streaming>, c_out: CreditFlow::issuer<Ready>, dst: gpu::span<f32>) -> void {
        index bid = gpu::block_id(@cx);
        index tid = gpu::thread_id(@cx);
        f32 v = channel::recv::item(d_in);
        channel::send::grant(c_out, 0.0);
        if (bid == 0) {
            if (tid == 32) {
                gpu::store(@cx; dst, 0, v * 4.0);
            }
        }
        return;
    }
    topology {
        src_in     => prod.src;
        prod.d_out =>[data_q] cons.d_in;
        cons.c_out =>[credit_q] prod.c_in;
        cons.dst   => dst_out;
    }
    schedule sm89 {
        kernel worker = fuse(prod, cons) { blocks 1; }
        place prod on worker.warp[0];
        place cons on worker.warp[1];
    }
}

procedure main(@cx: host) -> i32 {
    const index n = 1;
    host::span<f32> h = host::alloc(@cx; n);
    host::store(@cx; h, 0, 3.0);
    gpu::span<f32> d_in = gpu::alloc(@cx; n);
    gpu::span<f32> d_out = gpu::alloc(@cx; n);
    gpu::upload(@cx; d_in, h);
    gpu::launch::SeededCycleAOT(@cx; 1, 64, d_in, d_out);
    gpu::wait(@cx);
    gpu::download(@cx; d_out, h);
    f32 res = host::load(@cx; h, 0);
    gpu::free(@cx; d_in);
    gpu::free(@cx; d_out);
    host::free(@cx; h);
    if (res != 12.0) { return 1; }
    return 0;
}
)";
  for (const bool optimize : {false, true}) {
    auto g = compileSourceToGraphIR(seededCyclicAOT, "seeded_aot.mtr", optimize);
    if (canLinkCUDAExecutable()) {
      const fs::path out =
          ws.dir / (std::string("seeded_cuda_") + (optimize ? "opt" : "noopt"));
      emitExecutable(g, {out.string(), "sm_89", GPUBackend::CUDA});
      check(fs::is_regular_file(out), "SeededCycleAOT CUDA executable missing");
    }
    if (canLinkAMDGPUExecutable()) {
      const fs::path out =
          ws.dir / (std::string("seeded_amd_") + (optimize ? "opt" : "noopt"));
      emitExecutable(g, {out.string(), "gfx1030", GPUBackend::AMDGPU});
      check(fs::is_regular_file(out), "SeededCycleAOT AMDGPU executable missing");
    }
  }
}

void verifyNegativeRegressionMatrix(const std::string &spscSource) {
  TempWorkspace ws;
  const fs::path sentinelBin = ws.dir / "preserved_binary";
  {
    std::ofstream f(sentinelBin, std::ios::binary | std::ios::trunc);
    f << "SENTINEL_GOOD_BINARY";
  }

  auto expectCompileFailureBeforeEmission =
      [&](const std::string &label, const std::string &badSrc,
          const std::string &expectedSubstring) {
        for (const bool optimize : {false, true}) {
          bool failed = false;
          std::string capturedDiag;
          mlir::MLIRContext diagCtx;
          mlir::ScopedDiagnosticHandler handler(
              &diagCtx, [&](mlir::Diagnostic &d) {
                llvm::raw_string_ostream os(capturedDiag);
                d.print(os);
                os.flush();
                return mlir::success();
              });
          try {
            auto graph = compileSourceToGraphIR(badSrc, label + ".mtr", optimize);
            // Verify both MLIR device/host gates and full `emitExecutable` reject
            // before overwriting `sentinelBin`!
            auto hostMod = importHostExecution(graph, diagCtx);
            auto devMod = importGPUPipelineExecution(graph, diagCtx);
            if (mlir::failed(hostMod) || mlir::failed(devMod) ||
                mlir::failed(lowerMetreonDeviceToGPU(**devMod))) {
              failed = true;
            } else {
              emitExecutable(graph,
                             {sentinelBin.string(), "sm_89", GPUBackend::CUDA});
            }
          } catch (const DiagnosticError &err) {
            failed = true;
            capturedDiag +=
                err.diagnostic().code + ": " + err.diagnostic().message;
          } catch (const std::exception &err) {
            failed = true;
            capturedDiag += err.what();
          }

          check(failed, "negative case `" + label + "` (optimize=" +
                            (optimize ? "true" : "false") +
                            ") unexpectedly succeeded!");
          if (!expectedSubstring.empty()) {
            check(capturedDiag.find(expectedSubstring) != std::string::npos,
                  "negative case `" + label + "` (optimize=" +
                      (optimize ? "true" : "false") + ") expected `" +
                      expectedSubstring + "`, got: " + capturedDiag);
          }

          // Confirm sentinel binary was never overwritten or deleted!
          std::ifstream checkSentinel(sentinelBin, std::ios::binary);
          const std::string content((std::istreambuf_iterator<char>(checkSentinel)),
                                    {});
          check(content == "SENTINEL_GOOD_BINARY",
                "failed compilation mutated existing output executable on `" +
                    label + "`");
        }
      };

  // Case 1: Invalid host launch context grant (`gpu_launch<other_warp>` vs `warp_ctx`).
  {
    std::string bad =
        "context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier} other_warp;\n" +
        spscSource;
    const auto pos = bad.find("gpu_launch<warp_ctx>");
    check(pos != std::string::npos, "missing gpu_launch<warp_ctx>");
    bad.replace(pos, std::string("gpu_launch<warp_ctx>").size(),
                "gpu_launch<other_warp>");
    expectCompileFailureBeforeEmission("wrong_launch_grant", bad,
                                       "missing_capability");
  }

  // Case 2: Invalid stage execution scope (`Gpu::Warp` stage invoking workgroup `gpu::barrier`).
  {
    std::string bad = spscSource;
    const auto gPos = bad.find("gpu_warp_barrier}");
    bad.replace(gPos, std::string("gpu_warp_barrier}").size(),
                "gpu_warp_barrier, gpu_barrier}");
    const auto sPos = bad.find("f32 t0 =");
    bad.insert(sPos, "gpu::barrier(@cx);\n        ");
    expectCompileFailureBeforeEmission("warp_scope_workgroup_barrier", bad,
                                       "forbidden");
  }

  // Case 3: Insufficient launch block size (`32` threads for a 2-warp `[0..1]` schedule).
  {
    std::string bad = spscSource;
    const auto lPos = bad.find("1, 64, da");
    check(lPos != std::string::npos, "missing launch args");
    bad.replace(lPos, std::string("1, 64, da").size(), "1, 32, da");
    expectCompileFailureBeforeEmission("insufficient_pipeline_threads", bad,
                                       "invalid_pipeline_launch_bounds");
  }

  // Case 4: SIMT warp-divergent workgroup `gpu::barrier` (`Gpu::Block` context
  //         placed on `worker.warp[0]`, so only warp 0 reaches `gpu.barrier`).
  {
    std::string bad = spscSource;
    const auto cPos = bad.find("context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier} warp_ctx;");
    bad.replace(
        cPos,
        std::string("context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier} warp_ctx;")
            .size(),
        "context Gpu::Block grants {gpu_load, gpu_store, gpu_warp_barrier, gpu_barrier} warp_ctx;");
    const auto sPos = bad.find("f32 t0 =");
    bad.insert(sPos, "gpu::barrier(@cx);\n        ");
    expectCompileFailureBeforeEmission("divergent_stage_workgroup_barrier", bad,
                                       "divergent");
  }

  // Case 5: Unsynchronized SIMT W-W data race in consumer (`cons` on `worker.warp[1]`
  //         writes `dst[0..3]` across all 32 lanes without `if (tid == 32)`).
  {
    std::string bad = spscSource;
    const auto ifPos = bad.find("if (tid == 32) {");
    check(ifPos != std::string::npos, "missing leader guard in SPSC fixture");
    bad.replace(ifPos, std::string("if (tid == 32) {").size(), "{");
    expectCompileFailureBeforeEmission("racy_consumer_global_store", bad,
                                       "race");
  }

  // Case 6: Bounded-queue capacity-1 deadlock (`prod` sends 2 tiles on `capacity 1`
  //         while `cons` exits immediately without receiving).
  {
    std::string bad = spscSource;
    const auto capPos = bad.find("capacity 2;");
    bad.replace(capPos, std::string("capacity 2;").size(), "capacity 1;");
    const auto recvStart = bad.find("f32 v0 = channel::recv::tile(ch);");
    const auto consRet = bad.find("return;", recvStart);
    bad.replace(recvStart, consRet - recvStart, "");
    expectCompileFailureBeforeEmission("two_send_cap1_deadlock", bad,
                                       "gpu.queue.deadlock");
  }

  // Case 7: Insufficient atomic publication ordering (`publication relaxed;`).
  {
    std::string bad = spscSource;
    const auto pubPos = bad.find("publication acq_rel_workgroup;");
    bad.replace(pubPos, std::string("publication acq_rel_workgroup;").size(),
                "publication relaxed;");
    expectCompileFailureBeforeEmission(
        "relaxed_channel_publication", bad,
        "gpu.memory.insufficient_publication_scope");
  }

  // Case 8: Unscheduled cross-block blocking (`blocks 2;` without `residency cooperative;`).
  {
    std::string bad = spscSource;
    const auto scPos = bad.find("scope block;");
    bad.replace(scPos, std::string("scope block;").size(), "scope device;");
    const auto blkPos = bad.find("blocks 1;");
    bad.replace(blkPos, std::string("blocks 1;").size(), "blocks 2;");
    expectCompileFailureBeforeEmission(
        "unscheduled_inter_block_blocking", bad,
        "gpu.residency.unscheduled_cross_block_blocking");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected workgroup_spsc_pipeline.mtr path");
    std::ifstream input(argv[1]);
    check(static_cast<bool>(input), "cannot read workgroup_spsc_pipeline.mtr");
    const std::string spscSource((std::istreambuf_iterator<char>(input)), {});

    verifyPositivePipelineAOTAndManifest(spscSource);
    verifyNegativeRegressionMatrix(spscSource);

    std::cout << "GPU Phase 6 end-to-end pipeline AoT and negative regression tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "GPUPipelineAOTRegressionTests failed: " << error.what()
              << '\n';
    return 1;
  }
}
