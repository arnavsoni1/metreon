#pragma once

#include "metreon/Basic/SourceLocation.h"
#include "metreon/GraphIR/Graph.h"
#include "metreon/Verification/Behavioral.h"
#include "metreon/Verification/TPUProfile.h"

#include <cstddef>
#include <string>
#include <vector>

namespace metreon::verification {

struct TPUVerificationViolation {
  std::string gate; // "T1", "T2", "T3", or "T4"
  std::string code;
  std::string callableName;
  std::string subject;
  std::string message;
  SourceLocation location;
};

struct TPUArenaMemberPlan {
  std::string callableName;
  std::string bufferName;
  std::string memorySpace; // "tpu::vmem" or "tpu::smem"
  std::string lifetime;
  std::size_t rows = 0;
  std::size_t cols = 0;
  std::size_t elemBytes = 0;
  std::size_t rawBytes = 0;
  std::size_t alignedBytes = 0;
  std::size_t assignedOffsetBytes = 0;
};

struct TPUCallableArenaPlan {
  std::string callableName;
  std::size_t staticPoolVmemBytes = 0;
  std::size_t staticPoolSmemBytes = 0;
  std::size_t dynamicPeakVmemBytes = 0;
  std::size_t dynamicNaiveVmemBytes = 0;
  std::size_t dynamicPeakSmemBytes = 0;
  std::size_t dynamicNaiveSmemBytes = 0;
  std::size_t totalPeakVmemBytes = 0;
  std::size_t totalPeakSmemBytes = 0;
  std::size_t effectiveVmemBudgetBytes = 0;
  std::size_t effectiveSmemBudgetBytes = 0;
  std::vector<TPUArenaMemberPlan> members;
};

struct TPUAutoAwaitInsertion {
  std::string callableName;
  std::string lifetime;
  std::string reason; // "scope_exit", "early_return", or "abort_unwind"
  SourceLocation location;
};

struct TPUVerificationReport {
  std::string profileId;
  VerificationStatus status = VerificationStatus::StaticChecked;
  VerificationStatus behavioralStatus = VerificationStatus::StaticChecked;
  std::size_t checkedContexts = 0;
  std::size_t checkedCallables = 0;
  std::size_t checkedDMAs = 0;
  std::size_t checkedTiles = 0;
  std::size_t checkedSemaphores = 0;
  std::size_t checkedPipelines = 0;
  std::vector<TPUCallableArenaPlan> arenaPlans;
  std::vector<TPUAutoAwaitInsertion> autoAwaitInsertions;
  std::vector<CompatibilityCertificate> certificates;
  std::vector<TPUVerificationViolation> violations;

  [[nodiscard]] bool accepted() const noexcept {
    if (!violations.empty()) return false;
    if (status == VerificationStatus::Rejected ||
        isIndeterminateOrUnsupported(status)) {
      return false;
    }
    if (behavioralStatus == VerificationStatus::Rejected ||
        isIndeterminateOrUnsupported(behavioralStatus)) {
      return false;
    }
    return true;
  }
};

// Gate T1: Nominal Tpu::* context identity, directional DMA grants, MXU/VPU
// capability enforcement, and strict prohibition of direct HBM / semaphore_mem
// loads and stores.
void verifyTPUMemoryAndContext(const graphir::Module &module,
                               const TPUTargetProfile &profile,
                               TPUVerificationReport &report);

// Gate T2: Path-sensitive resource ownership typestate, per-slot & per-semaphore
// DMA read/write loan hazard checking, stale/unissued wait detection, and
// leaked-DMA checks across branches, loop backedges, early returns, and Class 2
// abortive handler unwinds.
void verifyTPUDMALoansAndOwnership(const graphir::Module &module,
                                   const TPUTargetProfile &profile,
                                   TPUVerificationReport &report);

// Gate T3: 2D (8, 128) VREG tile alignment, static slice/index bounds, MXU
// operand/accumulator dtype legality, dynamic loop allocation rejection, and
// 2D-tiled VMEM/SMEM interval-colored arena planning with hard profile budget
// enforcement (closing GraphIR portion of G7).
void verifyTPUCapacityAndTiling(const graphir::Module &module,
                                const TPUTargetProfile &profile,
                                TPUVerificationReport &report);

// Gate T4: Double-buffered ping-pong capacity (C >= 2), finite-state bounded
// queue product deadlock/drain verification, and core/chip semaphore
// signal-wait balance verification.
void verifyTPUPingPongAndSemaphores(const graphir::Module &module,
                                    const TPUTargetProfile &profile,
                                    TPUVerificationReport &report,
                                    std::size_t maxExploredStates = 4096);

// Runs all 4 pre-erasure TPU verification gates (T1..T4) in order.
TPUVerificationReport
verifyTPUModule(const graphir::Module &module,
                const TPUTargetProfile &profile = tpuV5eProfile(),
                std::size_t maxExploredStates = 4096);

// Materializes explicit `tpu::wait_dma` (`LoanRelease`, `auto_await = "true"`)
// operations on normal exits, early returns, and Class 2 abortive unwind edges
// of structured `auto_await` TPU `@exec` (`TpuDmaStream`) scopes in GraphIR.
// Returns the number of materialized `LoanRelease` operations.
std::size_t elaborateGraphIRTPUAutoAwaits(graphir::Module &module);

} // namespace metreon::verification
