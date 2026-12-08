#pragma once

#include "metreon/MLIR/Import.h"
#include <cstdint>
#include <vector>

namespace metreon {
struct HostABI {
  std::string symbol;
  std::string kind;
  std::string kernel;
  std::uint64_t minThreadsPerBlock = 1;
  std::uint64_t maxThreadsPerBlock = 1024;
  bool requireWarpMultiple = false;
};
::mlir::FailureOr<::mlir::OwningOpRef<::mlir::ModuleOp>>
importHostExecution(const graphir::Module &source, ::mlir::MLIRContext &context,
                    bool enableStaticArenaPlanning = true);
::mlir::LogicalResult verifyHostContexts(::mlir::ModuleOp module);
::mlir::FailureOr<std::vector<HostABI>> lowerHostExecution(::mlir::ModuleOp module);
} // namespace metreon
