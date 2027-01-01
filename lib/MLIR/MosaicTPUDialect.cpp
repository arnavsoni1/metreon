#include "metreon/MLIR/MosaicTPUDialect.h"

#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include <optional>
#include <set>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "MosaicTPUEnums.cpp.inc"
#include "MosaicTPUDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "MosaicTPUTypes.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "MosaicTPUAttrs.cpp.inc"
#define GET_OP_CLASSES
#include "MosaicTPUOps.cpp.inc"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

using namespace mlir;

namespace metreon::tpu {

void MosaicTPUDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "MosaicTPUTypes.cpp.inc"
      >();
  addAttributes<
#define GET_ATTRDEF_LIST
#include "MosaicTPUAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "MosaicTPUOps.cpp.inc"
      >();
}

namespace {

std::optional<MemorySpace> getMemRefSpace(MemRefType memref) {
  if (!memref) return std::nullopt;
  if (auto sp = dyn_cast_or_null<MemorySpaceAttr>(memref.getMemorySpace()))
    return sp.getValue();
  return std::nullopt;
}

bool isSemaphoreMemRef(MemRefType memref, bool requireDmaSem) {
  if (!memref) return false;
  auto sp = getMemRefSpace(memref);
  if (!sp || *sp != MemorySpace::semaphore_mem) return false;
  Type elem = memref.getElementType();
  if (requireDmaSem)
    return isa<DMASemaphoreType, SemaphoreType>(elem);
  return isa<SemaphoreType, DMASemaphoreType>(elem);
}

bool isDereferenceableTPUSpace(std::optional<MemorySpace> sp) {
  if (!sp) return false;
  return *sp == MemorySpace::vmem || *sp == MemorySpace::smem ||
         *sp == MemorySpace::cmem;
}

} // namespace

LogicalResult SemAllocOp::verify() {
  auto mr = dyn_cast<MemRefType>(getResult().getType());
  if (!mr) return emitOpError("result must be a memref");
  auto sp = getMemRefSpace(mr);
  if (!sp || *sp != MemorySpace::semaphore_mem) {
    return emitOpError(
        "result memref must reside in `#tpu.memory_space<semaphore_mem>`");
  }
  if (!isa<SemaphoreType, DMASemaphoreType>(mr.getElementType())) {
    return emitOpError(
        "result element type must be `!tpu.semaphore` or `!tpu.dma_semaphore`");
  }
  return success();
}

LogicalResult MemRefSliceOp::verify() {
  auto src = dyn_cast<MemRefType>(getMemRef().getType());
  auto dst = dyn_cast<MemRefType>(getResult().getType());
  if (!src || !dst) return emitOpError("source and result must be memrefs");
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and result element types must match");
  if (src.getMemorySpace() != dst.getMemorySpace())
    return emitOpError("source and result memory spaces must match");
  if (static_cast<int64_t>(getBaseIdx().size()) != src.getRank())
    return emitOpError("base_idx count must equal source memref rank");
  return success();
}

LogicalResult EnqueueDMAOp::verify() {
  auto src = dyn_cast<MemRefType>(getSource().getType());
  auto dst = dyn_cast<MemRefType>(getTarget().getType());
  auto sem = dyn_cast<MemRefType>(getSem().getType());
  if (!src || !dst || !sem)
    return emitOpError("source, target, and semaphore must be memrefs");
  if (!isSemaphoreMemRef(sem, /*requireDmaSem=*/true))
    return emitOpError(
        "DMA semaphore must reside in `#tpu.memory_space<semaphore_mem>`");
  auto srcSp = getMemRefSpace(src);
  auto dstSp = getMemRefSpace(dst);
  if (!srcSp || !dstSp)
    return emitOpError("DMA source and target must carry `#tpu.memory_space<...>`");
  if (*srcSp == MemorySpace::semaphore_mem ||
      *dstSp == MemorySpace::semaphore_mem) {
    return emitOpError("DMA cannot read from or write to `semaphore_mem`");
  }
  // Local HBM -> HBM DMA is forbidden unless remote ICI device_id is provided.
  if (*srcSp == MemorySpace::hbm && *dstSp == MemorySpace::hbm &&
      !getDeviceId()) {
    return emitOpError("local HBM-to-HBM DMA is forbidden on TPU");
  }
  if (getSendSem()) {
    auto ssem = dyn_cast<MemRefType>(getSendSem().getType());
    if (!isSemaphoreMemRef(ssem, /*requireDmaSem=*/true))
      return emitOpError("send_sem must reside in `semaphore_mem`");
  }
  return success();
}

LogicalResult WaitDMAOp::verify() {
  auto sem = dyn_cast<MemRefType>(getSem().getType());
  if (!isSemaphoreMemRef(sem, /*requireDmaSem=*/true))
    return emitOpError(
        "wait_dma semaphore must reside in `#tpu.memory_space<semaphore_mem>`");
  return success();
}

LogicalResult WaitDMA2Op::verify() {
  auto sem = dyn_cast<MemRefType>(getSem().getType());
  if (!isSemaphoreMemRef(sem, /*requireDmaSem=*/true))
    return emitOpError(
        "wait_dma2 semaphore must reside in `#tpu.memory_space<semaphore_mem>`");
  return success();
}

LogicalResult SemSignalOp::verify() {
  auto sem = dyn_cast<MemRefType>(getSem().getType());
  if (!isSemaphoreMemRef(sem, /*requireDmaSem=*/false))
    return emitOpError(
        "sem_signal operand must reside in `#tpu.memory_space<semaphore_mem>`");
  return success();
}

LogicalResult SemWaitOp::verify() {
  auto sem = dyn_cast<MemRefType>(getSem().getType());
  if (!isSemaphoreMemRef(sem, /*requireDmaSem=*/false))
    return emitOpError(
        "sem_wait operand must reside in `#tpu.memory_space<semaphore_mem>`");
  return success();
}

LogicalResult VectorLoadOp::verify() {
  auto base = dyn_cast<MemRefType>(getBase().getType());
  auto vec = dyn_cast<VectorType>(getResult().getType());
  if (!base || !vec)
    return emitOpError("vector_load requires a memref base and vector result");
  auto sp = getMemRefSpace(base);
  if (!isDereferenceableTPUSpace(sp)) {
    return emitOpError(
        "tpu.vector_load forbids off-chip HBM or semaphore_mem; "
        "base must reside in `#tpu.memory_space<vmem|smem|cmem>`");
  }
  if (static_cast<int64_t>(getIndices().size()) != base.getRank())
    return emitOpError("index count must match base memref rank");
  if (base.getElementType() != vec.getElementType())
    return emitOpError("vector_load element type must match base memref");
  return success();
}

LogicalResult VectorStoreOp::verify() {
  auto base = dyn_cast<MemRefType>(getBase().getType());
  auto vec = dyn_cast<VectorType>(getValueToStore().getType());
  if (!base || !vec)
    return emitOpError("vector_store requires a vector value and memref base");
  auto sp = getMemRefSpace(base);
  if (!sp || (*sp != MemorySpace::vmem && *sp != MemorySpace::smem)) {
    return emitOpError(
        "tpu.vector_store forbids off-chip HBM, cmem, and semaphore_mem; "
        "base must reside in `#tpu.memory_space<vmem|smem>`");
  }
  if (static_cast<int64_t>(getIndices().size()) != base.getRank())
    return emitOpError("index count must match base memref rank");
  if (base.getElementType() != vec.getElementType())
    return emitOpError("vector_store element type must match base memref");
  return success();
}

LogicalResult MatmulOp::verify() {
  auto lhs = dyn_cast<VectorType>(getLhs().getType());
  auto rhs = dyn_cast<VectorType>(getRhs().getType());
  auto acc = dyn_cast<VectorType>(getAcc().getType());
  auto res = dyn_cast<VectorType>(getResult().getType());
  if (!lhs || !rhs || !acc || !res)
    return emitOpError("tpu.matmul operands and result must be vector types");
  if (lhs.getRank() < 2 || rhs.getRank() < 2 || acc.getRank() < 2)
    return emitOpError("tpu.matmul requires rank >= 2 vector tiles");
  if (res != acc)
    return emitOpError("tpu.matmul result type must match accumulator type");
  return success();
}

LogicalResult TransposeOp::verify() {
  auto src = dyn_cast<VectorType>(getVector().getType());
  auto dst = dyn_cast<VectorType>(getResult().getType());
  if (!src || !dst) return emitOpError("requires vector operand and result");
  auto perm = getPermutation();
  if (static_cast<int64_t>(perm.size()) != src.getRank() ||
      src.getRank() != dst.getRank()) {
    return emitOpError("permutation length must match vector rank");
  }
  std::set<int64_t> seen;
  for (int64_t d : perm) {
    if (d < 0 || d >= src.getRank() || !seen.insert(d).second)
      return emitOpError("permutation must be a bijection over [0, rank)");
  }
  return success();
}

LogicalResult RelayoutOp::verify() {
  auto src = dyn_cast<VectorType>(getInput().getType());
  auto dst = dyn_cast<VectorType>(getResult().getType());
  if (!src || !dst || src.getElementType() != dst.getElementType())
    return emitOpError("tpu.relayout requires matching vector element types");
  return success();
}

LogicalResult RotateOp::verify() {
  auto src = dyn_cast<VectorType>(getValue().getType());
  auto dst = dyn_cast<VectorType>(getResult().getType());
  if (!src || !dst || src != dst)
    return emitOpError("tpu.rotate operand and result vector types must match");
  if (getDimension() < 0 || getDimension() >= src.getRank())
    return emitOpError("tpu.rotate dimension out of range");
  return success();
}

LogicalResult IotaOp::verify() {
  auto dst = dyn_cast<VectorType>(getOutput().getType());
  if (!dst) return emitOpError("tpu.iota result must be a vector");
  if (auto dim = getDimension();
      dim && static_cast<int64_t>(*dim) >= dst.getRank())
    return emitOpError("tpu.iota dimension out of range");
  return success();
}

LogicalResult RepeatOp::verify() {
  auto src = dyn_cast<VectorType>(getOperand().getType());
  auto dst = dyn_cast<VectorType>(getOutput().getType());
  if (!src || !dst || src.getRank() != dst.getRank() ||
      src.getElementType() != dst.getElementType()) {
    return emitOpError("tpu.repeat requires matching rank and element type");
  }
  if (static_cast<int64_t>(getDimension()) >= src.getRank() || getTimes() == 0)
    return emitOpError("tpu.repeat dimension or repeat factor invalid");
  return success();
}

LogicalResult BitcastVregOp::verify() {
  auto src = dyn_cast<VectorType>(getInput().getType());
  auto dst = dyn_cast<VectorType>(getOutput().getType());
  if (!src || !dst)
    return emitOpError("tpu.bitcast_vreg requires vector operand and result");
  return success();
}

} // namespace metreon::tpu
