#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/Behavioral.h"
#include "metreon/Verification/GPUOwnershipAndLoans.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

void expectSemaError(const std::string &src, const std::string &expectedCode) {
  bool caught = false;
  try {
    parser::Parser p(src);
    (void)graphir::lowerModule(p.parseModule(), "bad_source.mtr", /*contextOnly=*/true);
  } catch (const DiagnosticError &err) {
    caught = (err.diagnostic().code == expectedCode);
    if (!caught) {
      throw std::runtime_error("expected `" + expectedCode + "`, got `" +
                               err.diagnostic().code + "`: " +
                               err.diagnostic().message);
    }
  }
  check(caught, "expected `" + expectedCode + "` to be thrown");
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected workgroup_spsc_pipeline.mtr path");
    std::ifstream input(argv[1]);
    check(static_cast<bool>(input), "cannot read workgroup_spsc_pipeline.mtr");
    const std::string src((std::istreambuf_iterator<char>(input)), {});

    for (const bool optimize : {false, true}) {
      parser::Parser p(src);
      auto graph = graphir::lowerModule(p.parseModule(), "spsc.mtr", /*contextOnly=*/true);
      if (optimize) graphir::passes::runDefaultPipeline(graph);

      const auto ownRep = verification::verifyGPUOwnershipAndLoans(graph);
      check(ownRep.accepted(),
            "GPU ownership/context verifier rejected workgroup_spsc_pipeline.mtr");
      const auto qRep = verification::verifyGPUBoundedQueueCompatibility(graph);
      check(qRep.accepted() &&
                qRep.status == verification::VerificationStatus::UnboundedProved,
            "GPU bounded-queue solver failed on source-lowered workgroup_spsc_pipeline.mtr");
    }

    // Negative source-level checks:
    // 1. Channel send outside a pipeline stage.
    expectSemaError(R"(
context Gpu::Warp grants {} w;
procedure bad(@cx: w; x: f32) -> void {
    channel::send::tile(x, 1.0);
}
)",
                    "sema.channel_outside_stage");

    // 2. Wrong protocol message role direction (`consumer` attempting `send::tile`).
    {
      std::string bad = src;
      const auto pos = bad.find("f32 v0 = channel::recv::tile(ch);");
      check(pos != std::string::npos, "missing recv::tile in fixture");
      bad.insert(pos, "channel::send::tile(ch, 1.0);\n        ");
      expectSemaError(bad, "sema.invalid_channel_message");
    }

    // 3. Launching a 2-warp pipeline with fewer than 64 threads (`32` threads).
    {
      std::string bad = src;
      const auto pos = bad.find("1, 64, da");
      bad.replace(pos, std::string("1, 64, da").size(), "1, 32, da");
      expectSemaError(bad, "sema.invalid_pipeline_launch_bounds");
    }

    // 4. Launching a GPU pipeline without matching `gpu_launch<warp_ctx>` grant.
    {
      std::string bad =
          "context Gpu::Warp grants {gpu_load, gpu_store, gpu_warp_barrier} other_w;\n" +
          src;
      const auto pos = bad.find("gpu_launch<warp_ctx>");
      bad.replace(pos, std::string("gpu_launch<warp_ctx>").size(),
                  "gpu_launch<other_w>");
      expectSemaError(bad, "sema.missing_capability");
    }

    std::cout << "GPU source-level pipeline channel and launch validation tests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "GPUPipelineSourceTests failed: " << error.what() << '\n';
    return 1;
  }
}
