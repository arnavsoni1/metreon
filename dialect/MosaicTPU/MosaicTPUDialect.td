#ifndef METREON_MOSAIC_TPU_DIALECT_TD
#define METREON_MOSAIC_TPU_DIALECT_TD

include "mlir/IR/DialectBase.td"

def MosaicTPU_Dialect : Dialect {
  let name = "tpu";
  let cppNamespace = "::metreon::tpu";
  let summary = "Versioned Mosaic TPU target dialect (mosaic_tpu_v1)";
  let description = [{
    LLVM-18-compatible self-contained target dialect modeling the pinned
    `mosaic_tpu_v1` subset of upstream Mosaic TPU (`jaxlib/mosaic/dialect/tpu`):
    memory-space attributes, hardware DMA/barrier semaphore types, tile slice
    and DMA ops, VPU vector load/store/layout ops, and MXU systolic matmul.
  }];
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

#endif // METREON_MOSAIC_TPU_DIALECT_TD
