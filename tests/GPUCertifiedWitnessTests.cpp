#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/CertifiedWitness.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;
namespace fs = std::filesystem;

void check(bool cond, const std::string &msg) {
  if (!cond) throw std::runtime_error(msg);
}

std::string readFile(const std::string &path) {
  std::ifstream f(path);
  check(static_cast<bool>(f), "cannot open file: " + path);
  return std::string((std::istreambuf_iterator<char>(f)), {});
}

void writeFile(const fs::path &path, const std::string &content) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f << content;
  check(static_cast<bool>(f), "cannot write file: " + path.string());
}

void replaceOnce(std::string &text, const std::string &from,
                 const std::string &to) {
  const auto pos = text.find(from);
  check(pos != std::string::npos, "missing expected pattern: " + from);
  text.replace(pos, from.size(), to);
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 3 || (argc == 5 && std::string(argv[3]) == "--export-dir"),
          "usage: metreon_gpu_certified_witness_tests <vector_add.mtr> "
          "<workgroup_spsc_pipeline.mtr> [--export-dir <dir>]");

    const std::string vecSrc = readFile(argv[1]);
    const std::string pipeSrc = readFile(argv[2]);

    // Positive 1: vector_add.mtr (optimized GraphIR -> witness)
    parser::Parser pVec(vecSrc);
    auto gVec = graphir::lowerModule(pVec.parseModule(), "vector_add.mtr", true);
    graphir::passes::runDefaultPipeline(gVec);
    const std::string wVec = verification::exportCertifiedGPUWitness(gVec);
    check(wVec.find("metreon_gpu_witness_v1") != std::string::npos &&
              wVec.find("(aff 0 0 1 1 0)") != std::string::npos,
          "vector_add certified witness missing expected linear gid access");

    // Positive 2: workgroup_spsc_pipeline.mtr (optimized GraphIR -> witness with
    //             bounded-queue compatibility certificate & warp-specialized SIMT)
    parser::Parser pPipe(pipeSrc);
    auto gPipe = graphir::lowerModule(pPipe.parseModule(),
                                      "workgroup_spsc_pipeline.mtr", true);
    graphir::passes::runDefaultPipeline(gPipe);
    const std::string wPipe = verification::exportCertifiedGPUWitness(gPipe);
    check(wPipe.find("(queue_cert") != std::string::npos &&
              wPipe.find("workgroup_local acq_rel_wg true") != std::string::npos &&
              wPipe.find("span_f32 span_f32 span_f32") != std::string::npos,
          "workgroup_spsc certified witness missing expected queue cert or ABI");

    // Positive 3: Credit-seeded cyclic workgroup pipeline witness
    const std::string seededSrc = R"(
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
pipeline SeededCycle(input src_in: gpu::span<f32>, output dst_out: gpu::span<f32>) {
    edge data_q: channel<DataFlow> {
        initial Streaming; capacity 1; storage gpu::shared; scope block;
        backpressure cooperative; publication acq_rel_workgroup;
    }
    edge credit_q: channel<CreditFlow> {
        initial Ready; capacity 1; seeded_items 1; storage gpu::shared; scope block;
        backpressure cooperative; publication acq_rel_workgroup;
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
        if (bid == 0) { if (tid == 32) { gpu::store(@cx; dst, 0, v); } }
        return;
    }
    topology {
        src_in => prod.src;
        prod.d_out =>[data_q] cons.d_in;
        cons.c_out =>[credit_q] prod.c_in;
        cons.dst => dst_out;
    }
    schedule sm89 {
        kernel worker = fuse(prod, cons) { blocks 1; }
        place prod on worker.warp[0];
        place cons on worker.warp[1];
    }
}
)";
    parser::Parser pSeed(seededSrc);
    auto gSeed = graphir::lowerModule(pSeed.parseModule(), "seeded.mtr", true);
    graphir::passes::runDefaultPipeline(gSeed);
    const std::string wSeed = verification::exportCertifiedGPUWitness(gSeed);
    check(wSeed.find("(qspec 1 1 workgroup_local acq_rel_wg true)") !=
              std::string::npos,
          "seeded cycle witness missing seeded_items=1 qspec");

    // Positive 4: Standalone async-copy issue -> wait -> post-wait load witness
    const std::string wAsyncPos = R"(
(metreon_gpu_witness_v1
  (context_module
    ((ctx 0 GpuBlock (gpu_load gpu_store gpu_barrier gpu_async_copy gpu_await) 0))
    ((callable 0 ()
       (seq (async_issue 0 Global1 Shared3 10 20 0 0)
            (seq (async_wait 0 0 0)
                 (load 0 Shared3 20))))))
  (simt (wg_barrier 0))
  (accesses ((access 0 Shared3 read 1 1 (guard none none none) (aff 0 0 1 0 0))))
  (queues ())
  (translation 0 16 false true true (span_f32 span_f32) 12 64 64))
)";

    // Live in-process mandatory Rocq certification via stdin/stdout pipes
    {
      const auto rVec = verification::certifyGPUWithRocq(gVec);
      check(rVec.certified,
            "in-process Rocq validator rejected vector_add: " +
                rVec.validatorOutput);
      const auto rPipe = verification::certifyGPUWithRocq(gPipe);
      check(rPipe.certified,
            "in-process Rocq validator rejected workgroup_spsc: " +
                rPipe.validatorOutput);
      const auto rSeed = verification::certifyGPUWithRocq(gSeed);
      check(rSeed.certified,
            "in-process Rocq validator rejected seeded_cycle: " +
                rSeed.validatorOutput);
      const auto rAsync = verification::certifyGPUWitnessWithRocq(wAsyncPos);
      check(rAsync.certified,
            "in-process Rocq validator rejected async_loan: " +
                rAsync.validatorOutput);

      std::string badLaunch = wVec;
      replaceOnce(badLaunch, "(gpu_launch 0)", "(gpu_launch 99)");
      const auto rBad = verification::certifyGPUWitnessWithRocq(badLaunch);
      check(!rBad.certified &&
                rBad.validatorOutput.find("context=false") != std::string::npos,
            "in-process Rocq validator failed to reject bad launch witness: " +
                rBad.validatorOutput);
    }

    if (argc == 5) {
      const fs::path outDir(argv[4]);
      fs::create_directories(outDir);

      // Export all 4 positive witnesses
      writeFile(outDir / "pos_vector_add.sexp", wVec);
      writeFile(outDir / "pos_workgroup_spsc.sexp", wPipe);
      writeFile(outDir / "pos_seeded_cycle.sexp", wSeed);
      writeFile(outDir / "pos_async_loan.sexp", wAsyncPos);

      // Negative 1: Context violation — wrong launch target context key
      {
        std::string neg = wVec;
        replaceOnce(neg, "(gpu_launch 0)", "(gpu_launch 99)");
        writeFile(outDir / "neg_context_wrong_launch.sexp", neg);
      }

      // Negative 2: Async loan violation — pre-wait read on in-flight destination
      {
        std::string neg = wAsyncPos;
        replaceOnce(neg, "(seq (async_wait 0 0 0)\n                 (load 0 Shared3 20))",
                    "(seq (load 0 Shared3 20) (async_wait 0 0 0))");
        writeFile(outDir / "neg_context_pre_wait_loan.sexp", neg);
      }

      // Negative 3: SIMT divergence — workgroup barrier inside subgroup-divergent branch
      {
        std::string neg = wPipe;
        replaceOnce(neg, "(sg_collective 1)", "(wg_barrier 99)");
        writeFile(outDir / "neg_simt_divergent_barrier.sexp", neg);
      }

      // Negative 4: Memory-access DRF violation — remove leader `tid == 32` guard on write
      {
        std::string neg = wPipe;
        replaceOnce(neg, "(some 32)", "none");
        writeFile(outDir / "neg_drf_unsync_ww_race.sexp", neg);
      }

      // Negative 5: Bounded-queue credit-conservation violation (`free+res+queued != cap`)
      {
        std::string neg = wPipe;
        replaceOnce(neg, "(qs 2 0 0)", "(qs 3 0 0)");
        writeFile(outDir / "neg_queue_credit_violation.sexp", neg);
      }

      // Negative 6: Bounded-queue insufficient publication scope (`relaxed`)
      {
        std::string neg = wPipe;
        replaceOnce(neg, "acq_rel_wg", "relaxed");
        writeFile(outDir / "neg_queue_relaxed_pub.sexp", neg);
      }

      // Negative 7: Translation validation — `SExt` hardware ID / ABI arg mismatch
      {
        verification::CertifiedWitnessOptions badOpts;
        badOpts.hasSExtHardwareId = true;
        badOpts.overrideHostExpandedArgs = 9;
        writeFile(outDir / "neg_translation_sext_abi.sexp",
                  verification::exportCertifiedGPUWitness(gPipe, badOpts));
      }
    }

    std::cout << "GPU certified witness export tests passed\n";
    return 0;
  } catch (const std::exception &err) {
    std::cerr << "GPUCertifiedWitnessTests failed: " << err.what() << '\n';
    return 1;
  }
}
