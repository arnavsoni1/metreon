#ifndef METREON_MOSAIC_TPU_TYPES_TD
#define METREON_MOSAIC_TPU_TYPES_TD

include "MosaicTPUDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

def MosaicTPU_SemaphoreType
    : TypeDef<MosaicTPU_Dialect, "Semaphore", [MemRefElementTypeInterface]> {
  let mnemonic = "semaphore";
  let summary = "TPU core/chip barrier semaphore handle (`!tpu.semaphore`)";
}

def MosaicTPU_DMASemaphoreType
    : TypeDef<MosaicTPU_Dialect, "DMASemaphore", [MemRefElementTypeInterface]> {
  let mnemonic = "dma_semaphore";
  let summary = "TPU hardware DMA completion semaphore (`!tpu.dma_semaphore`)";
}

#endif // METREON_MOSAIC_TPU_TYPES_TD
