#pragma once

#include "metreon/Basic/SourceLocation.h"
#include "metreon/GraphIR/Graph.h"
#include "metreon/Verification/GPUProfile.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace metreon::verification {

enum class TPUGeneration {
  V4,
  V5e,
  V5p,
  V6e,
};

enum class TPUExecutionScope {
  TensorCore,
  VectorUnit,
  CoreGroup,
  Chip,
  SparseCore,
};

enum class TPUMemorySpace {
  Hbm,
  Vmem,
  Smem,
  Cmem,
  SemaphoreMem,
  RemoteHbm,
};

enum class TPUDtype {
  BF16,
  F16,
  F32,
  I32,
  I8,
  F8E4M3FN,
};

struct MosaicTPUSchemaContract {
  std::string_view schemaVersion = "mosaic_tpu_v1";
  int pinnedLLVMMajor = 18;
  std::string_view entryOp = "func.func";
  std::string_view coreTypeAttr = "tpu.core_type";
  std::string_view iterationBoundsAttr = "tpu.iteration_bounds";
  std::string_view dimensionSemanticsAttr = "tpu.dimension_semantics";
  std::string_view windowParamsAttr = "tpu.window_params";
  std::string_view hbmArgMemorySpace = "hbm";
  std::string_view scratchAllocOp = "memref.alloca";
  std::string_view semaphoreAllocOp = "tpu.sem_alloc";
  std::string_view dmaEnqueueOp = "tpu.enqueue_dma";
  std::string_view dmaWaitOp = "tpu.wait_dma";
  std::string_view dmaWaitV2Op = "tpu.wait_dma2";
  bool requirePureSCF = true;
  bool forbidCFBranches = true;
  bool forbidSIMTOps = true;
  bool forbidDirectHbmAccess = true;
};

struct TPUTargetProfile {
  std::string_view profileId = "tpu.mosaic.v5e.v1";
  std::string_view targetName = "tpu-v5e";
  TPUGeneration generation = TPUGeneration::V5e;
  int pinnedLLVMMajor = 18;
  std::size_t indexBits = 64;
  std::size_t vmemBytes = 16u * 1024u * 1024u;
  std::size_t smemBytes = 1u * 1024u * 1024u;
  std::size_t tileSublanes = 8;
  std::size_t tileLanes = 128;
  std::size_t minPingPongCapacity = 2;
  bool supportsF16MXU = true;
  bool supportsFP8MXU = false;
  bool allowDirectHbmAccess = false;
  std::string_view mosaicSchemaVersion = "mosaic_tpu_v1";
};

struct TPUProfileViolation {
  std::string code;
  std::string subject;
  std::string message;
  SourceLocation location;
};

struct TPUProfileReport {
  std::string profileId;
  std::string schemaVersion;
  VerificationStatus status = VerificationStatus::StaticChecked;
  std::size_t checkedContexts = 0;
  std::size_t checkedCallables = 0;
  std::vector<TPUProfileViolation> violations;

  [[nodiscard]] bool accepted() const noexcept {
    return status == VerificationStatus::StaticChecked && violations.empty();
  }
};

constexpr MosaicTPUSchemaContract defaultMosaicTPUSchemaContract() noexcept {
  return MosaicTPUSchemaContract{};
}

constexpr TPUTargetProfile tpuV4Profile() noexcept {
  TPUTargetProfile profile;
  profile.profileId = "tpu.mosaic.v4.v1";
  profile.targetName = "tpu-v4";
  profile.generation = TPUGeneration::V4;
  profile.vmemBytes = 16u * 1024u * 1024u;
  profile.smemBytes = 1u * 1024u * 1024u;
  profile.supportsF16MXU = false;
  profile.supportsFP8MXU = false;
  return profile;
}

constexpr TPUTargetProfile tpuV5eProfile() noexcept {
  TPUTargetProfile profile;
  profile.profileId = "tpu.mosaic.v5e.v1";
  profile.targetName = "tpu-v5e";
  profile.generation = TPUGeneration::V5e;
  profile.vmemBytes = 16u * 1024u * 1024u;
  profile.smemBytes = 1u * 1024u * 1024u;
  profile.supportsF16MXU = true;
  profile.supportsFP8MXU = false;
  return profile;
}

constexpr TPUTargetProfile tpuV5pProfile() noexcept {
  TPUTargetProfile profile;
  profile.profileId = "tpu.mosaic.v5p.v1";
  profile.targetName = "tpu-v5p";
  profile.generation = TPUGeneration::V5p;
  profile.vmemBytes = 32u * 1024u * 1024u;
  profile.smemBytes = 2u * 1024u * 1024u;
  profile.supportsF16MXU = true;
  profile.supportsFP8MXU = true;
  return profile;
}

constexpr TPUTargetProfile tpuV6eProfile() noexcept {
  TPUTargetProfile profile;
  profile.profileId = "tpu.mosaic.v6e.v1";
  profile.targetName = "tpu-v6e";
  profile.generation = TPUGeneration::V6e;
  profile.vmemBytes = 32u * 1024u * 1024u;
  profile.smemBytes = 2u * 1024u * 1024u;
  profile.supportsF16MXU = true;
  profile.supportsFP8MXU = true;
  return profile;
}

std::optional<TPUTargetProfile>
findTPUTargetProfile(std::string_view targetName) noexcept;

const char *tpuGenerationName(TPUGeneration generation) noexcept;
const char *tpuExecutionScopeName(TPUExecutionScope scope) noexcept;
const char *tpuMemorySpaceName(TPUMemorySpace space) noexcept;
const char *tpuDtypeName(TPUDtype dtype) noexcept;

std::optional<TPUExecutionScope>
classifyTPUContextExecutionScope(std::string_view contextName) noexcept;

std::optional<TPUMemorySpace>
parseTPUMemorySpace(std::string_view spaceName) noexcept;

bool canDirectlyAccessTPUMemorySpace(TPUMemorySpace space) noexcept;
bool isValidTPUDMATransfer(TPUMemorySpace source,
                           TPUMemorySpace destination) noexcept;
bool scopeAllowsMXUCompute(TPUExecutionScope scope) noexcept;
bool supportsMXUDtype(const TPUTargetProfile &profile, TPUDtype operand,
                      TPUDtype accumulator) noexcept;
bool isTileAlignedToVREG(std::size_t rows, std::size_t cols,
                         const TPUTargetProfile &profile = tpuV5eProfile()) noexcept;
bool fitsWithinVMEMBudget(const TPUTargetProfile &profile,
                          std::size_t peakBytes) noexcept;
bool fitsWithinSMEMBudget(const TPUTargetProfile &profile,
                          std::size_t peakBytes) noexcept;
bool holdsPingPongCreditConservation(std::size_t capacity,
                                     std::size_t freeSlots,
                                     std::size_t inFlightDma,
                                     std::size_t readyCompute) noexcept;

TPUProfileReport validateTPUVerificationProfile(
    const graphir::Module &module,
    const TPUTargetProfile &profile = tpuV5eProfile());

} // namespace metreon::verification
