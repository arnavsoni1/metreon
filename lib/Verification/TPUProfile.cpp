#include "metreon/Verification/TPUProfile.h"
#include "metreon/Verification/Toolchain.h"

#include <cctype>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace metreon::verification {
namespace {

bool startsWith(std::string_view text, std::string_view prefix) noexcept {
  return text.size() >= prefix.size() &&
         text.substr(0, prefix.size()) == prefix;
}

std::string_view trimWhitespace(std::string_view text) noexcept {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

std::string_view stripGenericArguments(std::string_view typeName) noexcept {
  const auto angle = typeName.find('<');
  return angle == std::string_view::npos ? typeName : typeName.substr(0, angle);
}

std::vector<std::string_view>
splitTopLevelGenericArguments(std::string_view grantName) {
  std::vector<std::string_view> args;
  const auto open = grantName.find('<');
  if (open == std::string_view::npos) return args;
  const auto close = grantName.rfind('>');
  if (close == std::string_view::npos || close <= open) return args;

  std::string_view inside = grantName.substr(open + 1, close - open - 1);
  std::size_t depth = 0;
  std::size_t start = 0;
  for (std::size_t i = 0; i < inside.size(); ++i) {
    if (inside[i] == '<') {
      ++depth;
    } else if (inside[i] == '>' && depth > 0) {
      --depth;
    } else if (inside[i] == ',' && depth == 0) {
      args.push_back(trimWhitespace(inside.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (start <= inside.size()) {
    const auto tail = trimWhitespace(inside.substr(start));
    if (!tail.empty()) args.push_back(tail);
  }
  return args;
}

void recordViolation(TPUProfileReport &report, VerificationStatus failureStatus,
                     std::string code, std::string subject, std::string message,
                     SourceLocation location) {
  if (report.status == VerificationStatus::StaticChecked ||
      (report.status == VerificationStatus::Unsupported &&
       failureStatus == VerificationStatus::Rejected)) {
    report.status = failureStatus;
  }
  report.violations.push_back(TPUProfileViolation{
      std::move(code), std::move(subject), std::move(message), location});
}

void validateTPUContexts(const graphir::Module &module,
                         TPUProfileReport &report) {
  std::map<std::size_t, std::vector<const graphir::Node *>> grantsByContext;
  for (const auto &node : module.nodes()) {
    if (node.kind != graphir::NodeKind::Grant || !node.context) continue;
    try {
      const auto ordinal = module.contextOrdinal(node.context);
      grantsByContext[ordinal].push_back(&node);
    } catch (const std::logic_error &error) {
      recordViolation(report, VerificationStatus::Rejected,
                      "tpu.profile.foreign_grant_context", node.name,
                      error.what(), node.location);
    }
  }

  for (const auto &context : module.contexts()) {
    if (!context) {
      recordViolation(report, VerificationStatus::Rejected,
                      "tpu.profile.null_context", "<null>",
                      "GraphIR module contains a null context metadata entry",
                      {});
      continue;
    }
    std::size_t ordinal = 0;
    try {
      module.requireContextUse(context, graphir::ContextUse::MetadataAttachment);
      ordinal = module.contextOrdinal(context);
    } catch (const std::logic_error &error) {
      recordViolation(report, VerificationStatus::Rejected,
                      "tpu.profile.foreign_context", context->name(),
                      error.what(), context->location());
      continue;
    }

    if (context->isRuntimeMaterializable() ||
        context->permits(graphir::ContextUse::RuntimeStore) ||
        context->permits(graphir::ContextUse::Cast) ||
        context->permits(graphir::ContextUse::Transmute) ||
        context->permits(graphir::ContextUse::CrossThreadSend) ||
        context->permits(graphir::ContextUse::RuntimeCapture)) {
      recordViolation(report, VerificationStatus::Rejected,
                      "tpu.profile.materializable_context", context->name(),
                      "execution context evidence must remain compile-time metadata",
                      context->location());
    }

    const auto baseName = stripGenericArguments(context->name());
    if (!startsWith(baseName, "Tpu::")) continue;

    ++report.checkedContexts;
    const auto grantsIt = grantsByContext.find(ordinal);
    const std::size_t grantCount =
        grantsIt != grantsByContext.end() ? grantsIt->second.size() : 0;

    if (baseName == "Tpu::Loop") {
      if (context->genericArity() != 0 || context->name() != baseName) {
        recordViolation(report, VerificationStatus::Rejected,
                        "tpu.profile.generic_loop_context", context->name(),
                        "TPU loop evidence contexts cannot declare generic parameters",
                        context->location());
      }
      if (grantCount != 0) {
        recordViolation(report, VerificationStatus::Rejected,
                        "tpu.profile.grant_bearing_loop_context",
                        context->name(),
                        "TPU loop evidence contexts cannot grant execution capabilities",
                        context->location());
      }
      continue;
    }

    const auto scope = classifyTPUContextExecutionScope(context->name());
    if (!scope) {
      recordViolation(report, VerificationStatus::Rejected,
                      "tpu.profile.unknown_tpu_scope", context->name(),
                      "unknown TPU execution context scope `" +
                          context->name() + "`",
                      context->location());
      continue;
    }

    if (*scope == TPUExecutionScope::SparseCore) {
      recordViolation(report, VerificationStatus::Unsupported,
                      "tpu.profile.unsupported_sparsecore_scope",
                      context->name(),
                      "Tpu::SparseCore is outside the mosaic_tpu_v1 TensorCore profile",
                      context->location());
      continue;
    }

    if (grantsIt == grantsByContext.end()) continue;
    for (const graphir::Node *grantNode : grantsIt->second) {
      const auto grantBase = stripGenericArguments(grantNode->name);
      if (grantBase == "tensor_compute" && !scopeAllowsMXUCompute(*scope)) {
        recordViolation(report, VerificationStatus::Rejected,
                        "tpu.profile.vector_unit_forbids_mxu",
                        grantNode->name,
                        "TPU scope `" + context->name() +
                            "` cannot declare MXU `tensor_compute` grants",
                        grantNode->location);
      } else if (grantBase == "dma_copy") {
        const auto args = splitTopLevelGenericArguments(grantNode->name);
        if (args.size() != 2) {
          recordViolation(report, VerificationStatus::Rejected,
                          "tpu.profile.invalid_dma_grant_arity",
                          grantNode->name,
                          "`dma_copy` requires exactly two TPU memory space arguments",
                          grantNode->location);
        } else {
          const auto src = parseTPUMemorySpace(args[0]);
          const auto dst = parseTPUMemorySpace(args[1]);
          if (!src || !dst || !isValidTPUDMATransfer(*src, *dst)) {
            recordViolation(report, VerificationStatus::Rejected,
                            "tpu.profile.invalid_dma_transfer_spaces",
                            grantNode->name,
                            "unsupported TPU DMA transfer direction `" +
                                grantNode->name + "`",
                            grantNode->location);
          }
        }
      }
    }
  }
}

void validateTPUCallable(const graphir::Module &module,
                         const graphir::CallableGraph &callable,
                         TPUProfileReport &report) {
  const auto domainIt = callable.attributes().find("execution_domain");
  const bool isTpuDomain =
      domainIt != callable.attributes().end() && domainIt->second == "Tpu";
  const bool hasTpuContext =
      callable.context() &&
      startsWith(stripGenericArguments(callable.context()->name()), "Tpu::");
  if (!isTpuDomain && !hasTpuContext) return;

  ++report.checkedCallables;
  graphir::walkCallableOperationsWithContext(
      callable.body(), callable.context(),
      [&](const graphir::CallableOperation &op,
          const graphir::ContextMetadataRef &effective) {
        if (effective) {
          try {
            module.requireContextUse(effective,
                                     graphir::ContextUse::MetadataAttachment);
          } catch (const std::logic_error &error) {
            recordViolation(report, VerificationStatus::Rejected,
                            "tpu.profile.foreign_op_context", callable.name(),
                            error.what(), op.location);
          }
          const auto base = stripGenericArguments(effective->name());
          if (!startsWith(base, "Tpu::")) {
            recordViolation(report, VerificationStatus::Rejected,
                            "tpu.profile.non_tpu_context_in_callable",
                            callable.name(),
                            "TPU callable cannot use non-TPU execution context `" +
                                effective->name() + "`",
                            op.location);
          }
        }

        if (op.loopContext) {
          const auto loopBase = stripGenericArguments(op.loopContext->name());
          if (loopBase != "Tpu::Loop" || op.loopContext->genericArity() != 0) {
            recordViolation(report, VerificationStatus::Rejected,
                            "tpu.profile.invalid_tpu_loop_context",
                            callable.name(),
                            "TPU loops require grant-free `Tpu::Loop` evidence",
                            op.location);
          }
        }

        if (op.kind == graphir::CallableOperationKind::Call) {
          const auto kindIt = op.attributes.find("callee_kind");
          if (kindIt != op.attributes.end() &&
              kindIt->second == "gpu_builtin") {
            recordViolation(report, VerificationStatus::Rejected,
                            "tpu.profile.simt_op_in_tpu_callable", op.name,
                            "GPU SIMT intrinsic `" + op.name +
                                "` is forbidden inside TPU callable `" +
                                callable.name() + "`",
                            op.location);
          }
        }
      });
}

} // namespace

std::optional<TPUTargetProfile>
findTPUTargetProfile(std::string_view targetName) noexcept {
  if (targetName == "tpu-v4") return tpuV4Profile();
  if (targetName == "tpu-v5e") return tpuV5eProfile();
  if (targetName == "tpu-v5p") return tpuV5pProfile();
  if (targetName == "tpu-v6e") return tpuV6eProfile();
  return std::nullopt;
}

const char *tpuGenerationName(TPUGeneration generation) noexcept {
  switch (generation) {
  case TPUGeneration::V4: return "tpu-v4";
  case TPUGeneration::V5e: return "tpu-v5e";
  case TPUGeneration::V5p: return "tpu-v5p";
  case TPUGeneration::V6e: return "tpu-v6e";
  }
  return "unknown";
}

const char *tpuExecutionScopeName(TPUExecutionScope scope) noexcept {
  switch (scope) {
  case TPUExecutionScope::TensorCore: return "tensor_core";
  case TPUExecutionScope::VectorUnit: return "vector_unit";
  case TPUExecutionScope::CoreGroup: return "core_group";
  case TPUExecutionScope::Chip: return "chip";
  case TPUExecutionScope::SparseCore: return "sparse_core";
  }
  return "unknown";
}

const char *tpuMemorySpaceName(TPUMemorySpace space) noexcept {
  switch (space) {
  case TPUMemorySpace::Hbm: return "hbm";
  case TPUMemorySpace::Vmem: return "vmem";
  case TPUMemorySpace::Smem: return "smem";
  case TPUMemorySpace::Cmem: return "cmem";
  case TPUMemorySpace::SemaphoreMem: return "semaphore_mem";
  case TPUMemorySpace::RemoteHbm: return "remote_hbm";
  }
  return "unknown";
}

const char *tpuDtypeName(TPUDtype dtype) noexcept {
  switch (dtype) {
  case TPUDtype::BF16: return "bf16";
  case TPUDtype::F16: return "f16";
  case TPUDtype::F32: return "f32";
  case TPUDtype::I32: return "i32";
  case TPUDtype::I8: return "i8";
  case TPUDtype::F8E4M3FN: return "f8e4m3fn";
  }
  return "unknown";
}

std::optional<TPUExecutionScope>
classifyTPUContextExecutionScope(std::string_view contextName) noexcept {
  const auto base = stripGenericArguments(contextName);
  if (base == "Tpu::TensorCore") return TPUExecutionScope::TensorCore;
  if (base == "Tpu::VectorUnit") return TPUExecutionScope::VectorUnit;
  if (base == "Tpu::CoreGroup") return TPUExecutionScope::CoreGroup;
  if (base == "Tpu::Chip") return TPUExecutionScope::Chip;
  if (base == "Tpu::SparseCore") return TPUExecutionScope::SparseCore;
  return std::nullopt;
}

std::optional<TPUMemorySpace>
parseTPUMemorySpace(std::string_view spaceName) noexcept {
  const auto trimmed = trimWhitespace(spaceName);
  if (trimmed == "hbm" || trimmed == "tpu::hbm") return TPUMemorySpace::Hbm;
  if (trimmed == "vmem" || trimmed == "tpu::vmem") return TPUMemorySpace::Vmem;
  if (trimmed == "smem" || trimmed == "tpu::smem") return TPUMemorySpace::Smem;
  if (trimmed == "cmem" || trimmed == "tpu::cmem") return TPUMemorySpace::Cmem;
  if (trimmed == "semaphore_mem" || trimmed == "tpu::semaphore_mem")
    return TPUMemorySpace::SemaphoreMem;
  if (trimmed == "remote_hbm" || trimmed == "tpu::remote_hbm")
    return TPUMemorySpace::RemoteHbm;
  return std::nullopt;
}

bool canDirectlyAccessTPUMemorySpace(TPUMemorySpace space) noexcept {
  switch (space) {
  case TPUMemorySpace::Vmem:
  case TPUMemorySpace::Smem:
  case TPUMemorySpace::Cmem:
    return true;
  case TPUMemorySpace::Hbm:
  case TPUMemorySpace::SemaphoreMem:
  case TPUMemorySpace::RemoteHbm:
    return false;
  }
  return false;
}

bool isValidTPUDMATransfer(TPUMemorySpace source,
                           TPUMemorySpace destination) noexcept {
  if ((source == TPUMemorySpace::Hbm && destination == TPUMemorySpace::Vmem) ||
      (source == TPUMemorySpace::Vmem && destination == TPUMemorySpace::Hbm)) {
    return true;
  }
  if ((source == TPUMemorySpace::Hbm && destination == TPUMemorySpace::Smem) ||
      (source == TPUMemorySpace::Smem && destination == TPUMemorySpace::Hbm)) {
    return true;
  }
  if ((source == TPUMemorySpace::Vmem &&
       destination == TPUMemorySpace::RemoteHbm) ||
      (source == TPUMemorySpace::RemoteHbm &&
       destination == TPUMemorySpace::Vmem)) {
    return true;
  }
  return false;
}

bool scopeAllowsMXUCompute(TPUExecutionScope scope) noexcept {
  return scope == TPUExecutionScope::TensorCore;
}

bool supportsMXUDtype(const TPUTargetProfile &profile, TPUDtype operand,
                      TPUDtype accumulator) noexcept {
  switch (operand) {
  case TPUDtype::BF16:
  case TPUDtype::F32:
    return accumulator == TPUDtype::F32;
  case TPUDtype::I8:
    return accumulator == TPUDtype::I32;
  case TPUDtype::F16:
    return profile.supportsF16MXU && accumulator == TPUDtype::F32;
  case TPUDtype::F8E4M3FN:
    return profile.supportsFP8MXU && accumulator == TPUDtype::F32;
  case TPUDtype::I32:
    return false;
  }
  return false;
}

bool isTileAlignedToVREG(std::size_t rows, std::size_t cols,
                         const TPUTargetProfile &profile) noexcept {
  if (rows == 0 || cols == 0 || profile.tileSublanes == 0 ||
      profile.tileLanes == 0) {
    return false;
  }
  return (rows % profile.tileSublanes == 0) && (cols % profile.tileLanes == 0);
}

bool fitsWithinVMEMBudget(const TPUTargetProfile &profile,
                          std::size_t peakBytes) noexcept {
  return profile.vmemBytes > 0 && peakBytes <= profile.vmemBytes;
}

bool fitsWithinSMEMBudget(const TPUTargetProfile &profile,
                          std::size_t peakBytes) noexcept {
  return profile.smemBytes > 0 && peakBytes <= profile.smemBytes;
}

bool holdsPingPongCreditConservation(std::size_t capacity,
                                     std::size_t freeSlots,
                                     std::size_t inFlightDma,
                                     std::size_t readyCompute) noexcept {
  if (capacity < 2) return false;
  if (freeSlots > capacity || inFlightDma > capacity ||
      readyCompute > capacity) {
    return false;
  }
  if (freeSlots > capacity - inFlightDma) return false;
  return (freeSlots + inFlightDma + readyCompute) == capacity;
}

TPUProfileReport validateTPUVerificationProfile(
    const graphir::Module &module, const TPUTargetProfile &profile) {
  TPUProfileReport report;
  report.profileId = std::string(profile.profileId);
  report.schemaVersion = std::string(profile.mosaicSchemaVersion);

  if (profile.pinnedLLVMMajor != toolchain::pinnedLLVMMajor ||
      profile.indexBits != 64 || profile.vmemBytes == 0 ||
      profile.smemBytes == 0 || profile.tileSublanes != 8 ||
      profile.tileLanes != 128 || profile.minPingPongCapacity < 2 ||
      profile.allowDirectHbmAccess || profile.mosaicSchemaVersion.empty()) {
    recordViolation(report, VerificationStatus::Rejected,
                    "tpu.profile.invalid_configuration", report.profileId,
                    "TPU verification profile parameters violate baseline bounds",
                    {});
    return report;
  }

  validateTPUContexts(module, report);

  for (const auto &procedure : module.procedureGraphs()) {
    validateTPUCallable(module, procedure, report);
  }
  for (const auto &kernel : module.kernelGraphs()) {
    validateTPUCallable(module, kernel, report);
  }

  return report;
}

} // namespace metreon::verification
