#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Passes.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/TPUProfile.h"
#include "metreon/Verification/Toolchain.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace metreon;
using namespace metreon::verification;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

std::string readFile(const char *path) {
  std::ifstream input(path);
  check(static_cast<bool>(input), std::string("cannot open fixture: ") + path);
  return std::string((std::istreambuf_iterator<char>(input)), {});
}

graphir::Module lowerSource(const std::string &source,
                            const char *name = "tpu-profile-test.mtr",
                            bool optimize = true) {
  parser::Parser parser(source);
  auto module = graphir::lowerModule(parser.parseModule(), name, false);
  if (optimize) graphir::passes::runDefaultPipeline(module);
  return module;
}

bool hasViolationCode(const TPUProfileReport &report, std::string_view code) {
  return std::any_of(report.violations.begin(), report.violations.end(),
                     [&](const TPUProfileViolation &item) {
                       return item.code == code;
                     });
}

void testTargetProfilesAndInvariants() {
  check(toolchain::pinnedLLVMMajor == 18, "unexpected pinned LLVM major");
  check(std::string_view(toolchain::mosaicTpuSchemaVersion) == "mosaic_tpu_v1",
        "unexpected pinned Mosaic TPU schema version");

  const auto abi = defaultMosaicTPUSchemaContract();
  check(abi.schemaVersion == "mosaic_tpu_v1" && abi.pinnedLLVMMajor == 18 &&
            abi.requirePureSCF && abi.forbidCFBranches && abi.forbidSIMTOps &&
            abi.forbidDirectHbmAccess,
        "Mosaic TPU ABI contract defaults drifted");

  const auto v4 = findTPUTargetProfile("tpu-v4");
  const auto v5e = findTPUTargetProfile("tpu-v5e");
  const auto v5p = findTPUTargetProfile("tpu-v5p");
  const auto v6e = findTPUTargetProfile("tpu-v6e");
  check(v4 && v5e && v5p && v6e, "all 4 TPU target profiles must resolve");
  check(!findTPUTargetProfile("tpu-v99").has_value(),
        "unknown TPU target profile must not resolve");

  check(v4->vmemBytes == 16u * 1024u * 1024u &&
            v4->smemBytes == 1u * 1024u * 1024u,
        "unexpected tpu-v4 scratchpad budgets");
  check(v5e->vmemBytes == 16u * 1024u * 1024u &&
            v5e->smemBytes == 1u * 1024u * 1024u,
        "unexpected tpu-v5e scratchpad budgets");
  check(v5p->vmemBytes == 32u * 1024u * 1024u &&
            v5p->smemBytes == 2u * 1024u * 1024u,
        "unexpected tpu-v5p scratchpad budgets");
  check(v6e->vmemBytes == 32u * 1024u * 1024u &&
            v6e->smemBytes == 2u * 1024u * 1024u,
        "unexpected tpu-v6e scratchpad budgets");

  // Memory-space direct dereference isolation: HBM & SemaphoreMem are never
  // directly dereferenceable.
  check(canDirectlyAccessTPUMemorySpace(TPUMemorySpace::Vmem),
        "VMEM must be directly accessible");
  check(canDirectlyAccessTPUMemorySpace(TPUMemorySpace::Smem),
        "SMEM must be directly accessible");
  check(canDirectlyAccessTPUMemorySpace(TPUMemorySpace::Cmem),
        "CMEM must be directly accessible");
  check(!canDirectlyAccessTPUMemorySpace(TPUMemorySpace::Hbm),
        "off-chip HBM must forbid direct dereference");
  check(!canDirectlyAccessTPUMemorySpace(TPUMemorySpace::RemoteHbm),
        "remote HBM must forbid direct dereference");
  check(!canDirectlyAccessTPUMemorySpace(TPUMemorySpace::SemaphoreMem),
        "semaphore memory must forbid direct dereference");

  // Directional DMA transfer rules.
  check(isValidTPUDMATransfer(TPUMemorySpace::Hbm, TPUMemorySpace::Vmem) &&
            isValidTPUDMATransfer(TPUMemorySpace::Vmem, TPUMemorySpace::Hbm) &&
            isValidTPUDMATransfer(TPUMemorySpace::Hbm, TPUMemorySpace::Smem) &&
            isValidTPUDMATransfer(TPUMemorySpace::Smem, TPUMemorySpace::Hbm) &&
            isValidTPUDMATransfer(TPUMemorySpace::Vmem,
                                  TPUMemorySpace::RemoteHbm) &&
            isValidTPUDMATransfer(TPUMemorySpace::RemoteHbm,
                                  TPUMemorySpace::Vmem),
        "legal TPU DMA directions must be accepted");
  check(!isValidTPUDMATransfer(TPUMemorySpace::Hbm, TPUMemorySpace::Hbm) &&
            !isValidTPUDMATransfer(TPUMemorySpace::Vmem, TPUMemorySpace::Vmem) &&
            !isValidTPUDMATransfer(TPUMemorySpace::Hbm,
                                   TPUMemorySpace::SemaphoreMem),
        "illegal TPU DMA directions must be rejected");

  // MXU dtype support across TPU generations.
  check(supportsMXUDtype(*v4, TPUDtype::BF16, TPUDtype::F32),
        "tpu-v4 must support bf16 -> f32 MXU");
  check(supportsMXUDtype(*v4, TPUDtype::I8, TPUDtype::I32),
        "tpu-v4 must support i8 -> i32 MXU");
  check(!supportsMXUDtype(*v4, TPUDtype::F16, TPUDtype::F32),
        "tpu-v4 must reject native f16 MXU");
  check(supportsMXUDtype(*v5e, TPUDtype::F16, TPUDtype::F32),
        "tpu-v5e must support f16 -> f32 MXU");
  check(!supportsMXUDtype(*v5e, TPUDtype::F8E4M3FN, TPUDtype::F32),
        "tpu-v5e must reject fp8 MXU");
  check(supportsMXUDtype(*v5p, TPUDtype::F8E4M3FN, TPUDtype::F32) &&
            supportsMXUDtype(*v6e, TPUDtype::F8E4M3FN, TPUDtype::F32),
        "tpu-v5p and tpu-v6e must support fp8 -> f32 MXU");
  check(!supportsMXUDtype(*v6e, TPUDtype::I8, TPUDtype::F32),
        "i8 MXU operands cannot accumulate directly into f32");

  // (8, 128) VREG sublane x lane alignment.
  check(isTileAlignedToVREG(8, 128, *v5e) &&
            isTileAlignedToVREG(128, 256, *v5e),
        "multiples of (8, 128) must pass VREG alignment");
  check(!isTileAlignedToVREG(0, 128, *v5e) &&
            !isTileAlignedToVREG(4, 128, *v5e) &&
            !isTileAlignedToVREG(8, 64, *v5e),
        "misaligned or zero-extent tiles must fail VREG alignment");

  // VMEM / SMEM peak budgets.
  check(fitsWithinVMEMBudget(*v5e, 16u * 1024u * 1024u) &&
            !fitsWithinVMEMBudget(*v5e, 16u * 1024u * 1024u + 1u),
        "tpu-v5e VMEM ceiling check failed");
  check(fitsWithinVMEMBudget(*v6e, 32u * 1024u * 1024u) &&
            !fitsWithinVMEMBudget(*v6e, 32u * 1024u * 1024u + 1u),
        "tpu-v6e VMEM ceiling check failed");
  check(fitsWithinSMEMBudget(*v5e, 1u * 1024u * 1024u) &&
            !fitsWithinSMEMBudget(*v5e, 1u * 1024u * 1024u + 1u),
        "tpu-v5e SMEM ceiling check failed");

  // Ping-pong credit conservation (C >= 2).
  check(!holdsPingPongCreditConservation(1, 1, 0, 0),
        "capacity-1 ping-pong buffer must be rejected");
  check(holdsPingPongCreditConservation(2, 2, 0, 0) &&
            holdsPingPongCreditConservation(2, 0, 1, 1),
        "valid capacity-2 ping-pong credit states must pass");
  check(!holdsPingPongCreditConservation(2, 1, 1, 1) &&
            !holdsPingPongCreditConservation(2, 1, 0, 0),
        "unbalanced ping-pong credits must fail");

  // Scope MXU eligibility.
  check(scopeAllowsMXUCompute(TPUExecutionScope::TensorCore),
        "Tpu::TensorCore must allow MXU compute");
  check(!scopeAllowsMXUCompute(TPUExecutionScope::VectorUnit),
        "Tpu::VectorUnit must forbid MXU compute");
}

void testValidTPUModules(const char *contextsPath) {
  for (const bool optimize : {false, true}) {
    const auto contextsModule =
        lowerSource(readFile(contextsPath), "contexts.mtr", optimize);
    const auto contextsReport =
        validateTPUVerificationProfile(contextsModule, tpuV5eProfile());
    check(contextsReport.accepted() && contextsReport.checkedContexts == 1,
          "contexts.mtr Tpu::TensorCore must pass TPU-0 profile check");

    const std::string tpuSource = R"(
context Tpu::TensorCore grants {
  dma_copy<tpu::hbm, tpu::vmem>,
  dma_copy<tpu::vmem, tpu::hbm>,
  dma_copy<tpu::hbm, tpu::smem>,
  await_completion<tpu::LocalDma>,
  tensor_compute<bf16>,
  vector_compute<f32>,
  semaphore_signal<tpu::core>
} tc;
context Tpu::VectorUnit grants {
  dma_copy<tpu::hbm, tpu::vmem>,
  vector_compute<f32>,
  tpu_vmem
} vpu;
context Tpu::Loop tloop;

procedure tpu_tc_step(@cx: tc; n: index) -> index {
  index acc = 0;
  for<@cx: tloop> (index i) in 0..n {
    acc = acc + i;
  }
  return acc;
}

procedure tpu_vpu_step(@cx: vpu; x: f32) -> f32 {
  return x + 1.0;
}
)";
    const auto tpuModule = lowerSource(tpuSource, "valid_tpu.mtr", optimize);
    const auto tpuReport =
        validateTPUVerificationProfile(tpuModule, tpuV6eProfile());
    check(tpuReport.accepted() && tpuReport.checkedContexts == 3 &&
              tpuReport.checkedCallables == 2,
          "valid TPU TensorCore/VectorUnit/Loop module must pass TPU-0 check");
  }
}

void testTPUProfileRejections() {
  // 1. Tpu::VectorUnit cannot declare MXU tensor_compute grant.
  {
    const std::string badVpu = R"(
context Tpu::VectorUnit grants {
  tensor_compute<bf16>
} bad_vpu;
procedure p(@cx: bad_vpu; x: f32) -> f32 { return x; }
)";
    const auto module = lowerSource(badVpu, "bad_vpu.mtr", false);
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.vector_unit_forbids_mxu"),
          "Tpu::VectorUnit with tensor_compute must be rejected");
  }

  // 2. Illegal DMA transfer direction (hbm -> hbm).
  {
    const std::string badDma = R"(
context Tpu::TensorCore grants {
  dma_copy<tpu::hbm, tpu::hbm>
} bad_dma;
procedure p(@cx: bad_dma; x: f32) -> f32 { return x; }
)";
    const auto module = lowerSource(badDma, "bad_dma.mtr", false);
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.invalid_dma_transfer_spaces"),
          "HBM-to-HBM DMA grant must be rejected");
  }

  // 3. Tpu::SparseCore reports Unsupported under mosaic_tpu_v1.
  {
    const std::string sparseCore = R"(
context Tpu::SparseCore grants {
  dma_copy<tpu::hbm, tpu::vmem>
} sc;
procedure p(@cx: sc; x: f32) -> f32 { return x; }
)";
    const auto module = lowerSource(sparseCore, "sparse_core.mtr", false);
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Unsupported &&
              hasViolationCode(report,
                               "tpu.profile.unsupported_sparsecore_scope"),
          "Tpu::SparseCore must report unsupported in mosaic_tpu_v1");
  }

  // 4. Grant-bearing Tpu::Loop context rejected (mutated GraphIR node).
  {
    const std::string loopSrc = R"(
context Tpu::TensorCore grants {
  vector_compute<f32>
} tc;
context Tpu::Loop tloop;
procedure p(@cx: tc; n: index) -> index {
  index s = 0;
  for<@cx: tloop> (index i) in 0..n { s = s + i; }
  return s;
}
)";
    auto module = lowerSource(loopSrc, "grant_loop.mtr", false);
    graphir::ContextMetadataRef loopCtx;
    for (const auto &ctx : module.contexts()) {
      if (ctx && ctx->name() == "Tpu::Loop") loopCtx = ctx;
    }
    check(static_cast<bool>(loopCtx), "expected Tpu::Loop metadata");
    module.addNode(graphir::NodeKind::Grant, "vector_compute<f32>", {}, loopCtx,
                   {});
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.grant_bearing_loop_context"),
          "grant-bearing Tpu::Loop must be rejected");
  }

  // 5. GPU SIMT builtin inside TPU callable rejected.
  {
    const std::string tpuProc = R"(
context Tpu::TensorCore grants {
  vector_compute<f32>
} tc;
procedure p(@cx: tc; x: f32) -> f32 { return x; }
)";
    auto module = lowerSource(tpuProc, "simt_in_tpu.mtr", false);
    graphir::CallableOperation simtCall;
    simtCall.kind = graphir::CallableOperationKind::Call;
    simtCall.name = "gpu::barrier";
    simtCall.attributes["callee_kind"] = "gpu_builtin";
    module.procedureGraphs().front().body().insert(
        module.procedureGraphs().front().body().begin(), std::move(simtCall));
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.simt_op_in_tpu_callable"),
          "GPU SIMT intrinsic inside TPU callable must be rejected");
  }

  // 6. Non-TPU loop context (Gpu::Loop) inside TPU callable rejected both at
  // Sema and by the GraphIR TPU profile verifier.
  {
    const std::string wrongLoop = R"(
context Tpu::TensorCore grants {
  vector_compute<f32>
} tc;
context Gpu::Loop gloop;
procedure p(@cx: tc; n: index) -> index {
  index s = 0;
  for<@cx: gloop> (index i) in 0..n { s = s + i; }
  return s;
}
)";
    bool semaRejected = false;
    try {
      (void)lowerSource(wrongLoop, "wrong_loop_sema.mtr", false);
    } catch (const std::exception &) {
      semaRejected = true;
    }
    check(semaRejected,
          "Sema must reject Gpu::Loop inside a Tpu::TensorCore procedure");

    const std::string mutatedLoopSrc = R"(
context Tpu::TensorCore grants {
  vector_compute<f32>
} tc;
context Tpu::Loop tloop;
context Gpu::Loop gloop;
procedure p(@cx: tc; n: index) -> index {
  index s = 0;
  for<@cx: tloop> (index i) in 0..n { s = s + i; }
  return s;
}
)";
    auto module = lowerSource(mutatedLoopSrc, "wrong_loop_ir.mtr", false);
    graphir::ContextMetadataRef gpuLoopCtx;
    for (const auto &ctx : module.contexts()) {
      if (ctx && ctx->name() == "Gpu::Loop") gpuLoopCtx = ctx;
    }
    check(static_cast<bool>(gpuLoopCtx), "expected Gpu::Loop metadata");
    for (auto &op : module.procedureGraphs().front().body()) {
      if (op.kind == graphir::CallableOperationKind::For) {
        op.loopContext = gpuLoopCtx;
      }
    }
    const auto report = validateTPUVerificationProfile(module, tpuV5eProfile());
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.invalid_tpu_loop_context"),
          "GraphIR TPU profile must reject mutated Gpu::Loop in TPU callable");
  }

  // 7. Invalid TPU target profile config (direct HBM access enabled) rejected.
  {
    const std::string minimal =
        "context Tpu::TensorCore grants { tpu_vmem } tc;\n";
    const auto module = lowerSource(minimal, "bad_cfg.mtr", false);
    auto badProfile = tpuV5eProfile();
    badProfile.allowDirectHbmAccess = true;
    const auto report = validateTPUVerificationProfile(module, badProfile);
    check(!report.accepted() &&
              report.status == VerificationStatus::Rejected &&
              hasViolationCode(report, "tpu.profile.invalid_configuration"),
          "invalid TPU profile permitting direct HBM access must be rejected");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "expected contexts.mtr fixture path");
    testTargetProfilesAndInvariants();
    testValidTPUModules(argv[1]);
    testTPUProfileRejections();
    std::cout << "TPUVerificationProfileTests passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "TPUVerificationProfileTests failed: " << error.what() << '\n';
    return 1;
  }
}
