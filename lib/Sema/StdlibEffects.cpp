#include "metreon/Sema/StdlibEffects.h"

#include "metreon/Parser/Parser.h"

namespace metreon::sema {
namespace {

const char *kStdlibEffectsSource = R"(
effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}

effect GpuExec (@exec: Lifetime) {
    op launch<K: Kernel>(grid: index, block: index) -> void;
    op upload<T>(dst: mut_view(@exec) gpu::span<T>, src: view(@exec) host::span<T>) -> void;
    op download<T>(src: view(@exec) gpu::span<T>, dst: mut_view(@exec) host::span<T>) -> void;
    op sync() -> void;
}

handler ScopedDropArena(@cx: Context, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

handler StaticSlabArena(@cx: Context, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

handler PreallocatedRingPool(@cx: Context, @mem: Lifetime; backing: mut_view(@mem) gpu::span<f32>)
    handles Alloc<gpu::global>(@mem)
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

handler PeakMemoryDryRun(@cx: Context, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

handler StructuredStream(@cx: Context, @exec: Lifetime)
    handles GpuExec(@exec)
    requires @cx allows {gpu_await}
{
    op launch<K: Kernel>(grid: index, block: index) {
        resume();
    }
    op upload<T>(dst: mut_view(@exec) gpu::span<T>, src: view(@exec) host::span<T>) {
        resume();
    }
    op download<T>(src: view(@exec) gpu::span<T>, dst: mut_view(@exec) host::span<T>) {
        resume();
    }
    op sync() {
        resume();
    }
}

effect TileTransfer {
    op load(idx: index) -> f32;
    op store(idx: index, val: f32) -> void;
}

effect TensorMath {
    op fma(a: f32, b: f32, c: f32) -> f32;
    op silu(x: f32) -> f32;
    op swiglu(gate: f32, up: f32) -> f32;
}

effect Channel<P> {
    op send(val: f32) -> void;
    op recv() -> f32;
}

handler GpuGlobalTileTransfer(@cx: Context; src: gpu::span<f32>, dst: gpu::span<f32>)
    handles TileTransfer
    requires @cx allows {gpu_load, gpu_store}
{
    op load(idx: index) {
        resume(gpu::load(@cx; src, idx));
    }
    op store(idx: index, val: f32) {
        gpu::store(@cx; dst, idx, val);
        resume();
    }
}

handler HostTileTransfer(@cx: Context; src: host::span<f32>, dst: host::span<f32>)
    handles TileTransfer
    requires @cx allows {host_memory}
{
    op load(idx: index) {
        resume(host::load(@cx; src, idx));
    }
    op store(idx: index, val: f32) {
        host::store(@cx; dst, idx, val);
        resume();
    }
}

handler CudaTensorMath()
    handles TensorMath
{
    op fma(a: f32, b: f32, c: f32) {
        resume(a * b + c);
    }
    op silu(x: f32) {
        f32 denom = 1.0 + x * x;
        f32 sig = 0.5 + 0.5 * x / denom;
        resume(x * sig);
    }
    op swiglu(gate: f32, up: f32) {
        f32 denom = 1.0 + gate * gate;
        f32 sig = 0.5 + 0.5 * gate / denom;
        resume(gate * sig * up);
    }
}

handler RocdlTensorMath()
    handles TensorMath
{
    op fma(a: f32, b: f32, c: f32) {
        resume(a * b + c);
    }
    op silu(x: f32) {
        f32 denom = 1.0 + x * x;
        f32 sig = 0.5 + 0.5 * x / denom;
        resume(x * sig);
    }
    op swiglu(gate: f32, up: f32) {
        f32 denom = 1.0 + gate * gate;
        f32 sig = 0.5 + 0.5 * gate / denom;
        resume(gate * sig * up);
    }
}

handler CpuRefTensorMath()
    handles TensorMath
{
    op fma(a: f32, b: f32, c: f32) {
        resume(a * b + c);
    }
    op silu(x: f32) {
        f32 denom = 1.0 + x * x;
        f32 sig = 0.5 + 0.5 * x / denom;
        resume(x * sig);
    }
    op swiglu(gate: f32, up: f32) {
        f32 denom = 1.0 + gate * gate;
        f32 sig = 0.5 + 0.5 * gate / denom;
        resume(gate * sig * up);
    }
}

handler DirectHostChannel(@cx: Context; buf: host::span<f32>, idx: index)
    handles Channel<f32>
    requires @cx allows {host_memory}
{
    op send(val: f32) {
        host::store(@cx; buf, idx, val);
        resume();
    }
    op recv() {
        resume(host::load(@cx; buf, idx));
    }
}

handler DirectGpuChannel(@cx: Context; buf: gpu::span<f32>, idx: index)
    handles Channel<f32>
    requires @cx allows {gpu_load, gpu_store}
{
    op send(val: f32) {
        gpu::store(@cx; buf, idx, val);
        resume();
    }
    op recv() {
        resume(gpu::load(@cx; buf, idx));
    }
}

effect TpuDma (@exec: Lifetime) {
    op enqueue<T>(src: view(@exec) tpu::hbm_span<T>, dst: mut_view(@exec) tpu::vmem_span<T>) -> void;
    op wait() -> void;
}

handler TpuVmemArena(@cx: Context, @mem: Lifetime)
    handles Alloc<tpu::vmem>(@mem)
    requires @cx allows {tpu_vmem}
{
    op alloc<T>(count: index) {
        own(@mem) tpu::vmem_tile<f32> tile = tpu::alloc_vmem(@cx, @mem; count);
        resume(tile);
    }
}

handler TpuSmemArena(@cx: Context, @mem: Lifetime)
    handles Alloc<tpu::smem>(@mem)
    requires @cx allows {tpu_smem}
{
    op alloc<T>(count: index) {
        own(@mem) tpu::smem_tile<f32> tile = tpu::alloc_smem(@cx, @mem; count);
        resume(tile);
    }
}

handler TpuDmaStream(@cx: Context, @exec: Lifetime)
    handles TpuDma(@exec)
    requires @cx allows {await_completion<tpu::LocalDma>}
{
    op enqueue<T>(src: view(@exec) tpu::hbm_span<T>, dst: mut_view(@exec) tpu::vmem_span<T>) {
        resume();
    }
    op wait() {
        resume();
    }
}

handler MosaicTpuTileTransfer(@cx: Context; src: tpu::vmem_span<f32>, dst: tpu::vmem_span<f32>)
    handles TileTransfer
    requires @cx allows {tpu_vmem}
{
    op load(idx: index) {
        resume(tpu::vmem_load(@cx; src, idx));
    }
    op store(idx: index, val: f32) {
        tpu::vmem_store(@cx; dst, idx, val);
        resume();
    }
}

handler MosaicTpuTensorMath()
    handles TensorMath
{
    op fma(a: f32, b: f32, c: f32) {
        resume(a * b + c);
    }
    op silu(x: f32) {
        f32 denom = 1.0 + x * x;
        f32 sig = 0.5 + 0.5 * x / denom;
        resume(x * sig);
    }
    op swiglu(gate: f32, up: f32) {
        f32 denom = 1.0 + gate * gate;
        f32 sig = 0.5 + 0.5 * gate / denom;
        resume(gate * sig * up);
    }
}
)";

StdlibEffectRegistry buildRegistry() {
  parser::Parser p(kStdlibEffectsSource);
  ast::Module mod = p.parseModule();
  StdlibEffectRegistry reg;
  reg.effects = std::move(mod.effects);
  reg.handlers = std::move(mod.handlers);
  return reg;
}

} // namespace

const StdlibEffectRegistry &getStdlibEffectRegistry() {
  static const StdlibEffectRegistry kRegistry = buildRegistry();
  return kRegistry;
}

bool isBuiltinStdlibEffect(std::string_view name) {
  return name == "Alloc" || name == "GpuExec" || name == "TpuDma" ||
         name == "TileTransfer" || name == "TensorMath" || name == "Channel";
}

bool isBuiltinStdlibHandler(std::string_view name) {
  return isBuiltinAllocatorHandler(name) || name == "StructuredStream" ||
         name == "TpuDmaStream" || isBuiltinComputeOrChannelHandler(name);
}

bool isBuiltinAllocatorHandler(std::string_view name) {
  return name == "ScopedDropArena" || name == "StaticSlabArena" ||
         name == "PreallocatedRingPool" || name == "PeakMemoryDryRun" ||
         name == "TpuVmemArena" || name == "TpuSmemArena";
}

bool isBuiltinComputeOrChannelHandler(std::string_view name) {
  return name == "GpuGlobalTileTransfer" || name == "HostTileTransfer" ||
         name == "MosaicTpuTileTransfer" || name == "CudaTensorMath" ||
         name == "RocdlTensorMath" || name == "CpuRefTensorMath" ||
         name == "MosaicTpuTensorMath" || name == "DirectHostChannel" ||
         name == "DirectGpuChannel";
}

std::string resolveStdlibAllocatorSpace(const ast::HandlerBinding &binding) {
  const std::string hName = binding.handlerName.str();
  if (hName == "TpuVmemArena") return "tpu::vmem";
  if (hName == "TpuSmemArena") return "tpu::smem";
  if (!binding.handlerTypeArguments.empty()) {
    const std::string sp = binding.handlerTypeArguments.front().str();
    if (sp == "host" || sp == "host::memory" || sp == "Host") return "host";
    if (sp == "tpu::hbm" || sp == "tpu::vmem" || sp == "tpu::smem") return sp;
    return sp;
  }
  if (binding.effectAlias.find("Host") != std::string::npos ||
      binding.effectAlias.find("host") != std::string::npos) {
    return "host";
  }
  if (binding.effectAlias.find("Vmem") != std::string::npos ||
      binding.effectAlias.find("vmem") != std::string::npos) {
    return "tpu::vmem";
  }
  if (binding.effectAlias.find("Smem") != std::string::npos ||
      binding.effectAlias.find("smem") != std::string::npos) {
    return "tpu::smem";
  }
  if (binding.effectAlias.find("Hbm") != std::string::npos ||
      binding.effectAlias.find("hbm") != std::string::npos) {
    return "tpu::hbm";
  }
  return "gpu::global";
}

std::string stdlibAllocatorPolicy(std::string_view handlerName) {
  if (handlerName == "ScopedDropArena") return "scoped_drop";
  if (handlerName == "StaticSlabArena") return "static_slab";
  if (handlerName == "PreallocatedRingPool") return "ring_pool";
  if (handlerName == "PeakMemoryDryRun") return "dry_run";
  if (handlerName == "TpuVmemArena") return "tpu_vmem_arena";
  if (handlerName == "TpuSmemArena") return "tpu_smem_arena";
  return "";
}

} // namespace metreon::sema
