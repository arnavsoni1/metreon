#pragma once

#include "metreon/AST/Context.h"

#include <string>
#include <string_view>
#include <vector>

namespace metreon::sema {

// Built-in EFF-2 & EFF-4 Standard Allocator, Structured-Concurrency,
// Cross-Backend Compute, and Channel Effects/Handlers:
//   Effects:
//     - Alloc<S: AddressSpace> (@mem: Lifetime)
//     - GpuExec (@exec: Lifetime)
//     - TileTransfer { load(idx: index) -> f32; store(idx: index, val: f32) -> void; }
//     - TensorMath { fma(a,b,c) -> f32; silu(x) -> f32; swiglu(gate, up) -> f32; }
//     - Channel<P> { send(val: f32) -> void; recv() -> f32; }
//   Handlers (all Class 1 tail-resumptive):
//     - ScopedDropArena / StaticSlabArena / PreallocatedRingPool / PeakMemoryDryRun
//     - StructuredStream
//     - GpuGlobalTileTransfer / HostTileTransfer
//     - CudaTensorMath / RocdlTensorMath / CpuRefTensorMath
//     - DirectHostChannel / DirectGpuChannel
struct StdlibEffectRegistry {
  std::vector<ast::EffectDeclaration> effects;
  std::vector<ast::HandlerDeclaration> handlers;
};

const StdlibEffectRegistry &getStdlibEffectRegistry();

bool isBuiltinStdlibEffect(std::string_view name);
bool isBuiltinStdlibHandler(std::string_view name);
bool isBuiltinAllocatorHandler(std::string_view name);
bool isBuiltinComputeOrChannelHandler(std::string_view name);

// Infers canonical address space ("gpu::global" or "host") for a built-in
// allocator handler binding from explicit `<S>` type argument or alias name.
std::string resolveStdlibAllocatorSpace(const ast::HandlerBinding &binding);

// Returns the lowering policy tag for a built-in allocator handler:
//   "scoped_drop", "static_slab", "ring_pool", or "dry_run".
std::string stdlibAllocatorPolicy(std::string_view handlerName);

} // namespace metreon::sema
