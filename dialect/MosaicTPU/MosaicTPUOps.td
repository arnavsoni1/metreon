#ifndef METREON_MOSAIC_TPU_OPS_TD
#define METREON_MOSAIC_TPU_OPS_TD

include "MosaicTPUDialect.td"
include "MosaicTPUTypes.td"
include "MosaicTPUAttrs.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class MosaicTPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<MosaicTPU_Dialect, mnemonic, traits>;

def MosaicTPU_SemAllocOp : MosaicTPU_Op<"sem_alloc", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocate a hardware DMA or barrier semaphore in `semaphore_mem`";
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_MemRefSliceOp : MosaicTPU_Op<"memref_slice", [Pure]> {
  let summary = "Slice a static tile window out of a TPU memref";
  let arguments = (ins AnyMemRef:$mem_ref, Variadic<Index>:$base_idx);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat =
      "$mem_ref `[` $base_idx `]` attr-dict `:` type($mem_ref) `to` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_EnqueueDMAOp : MosaicTPU_Op<"enqueue_dma", [
    AttrSizedOperandSegments,
    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Enqueue an asynchronous TPU DMA transfer";
  let arguments = (ins
      AnyMemRef:$source,
      AnyMemRef:$target,
      AnyMemRef:$sem,
      Optional<AnyMemRef>:$send_sem,
      Optional<I32>:$device_id,
      Optional<I32>:$core_id,
      DefaultValuedAttr<I32Attr, "0">:$priority);
  let assemblyFormat =
      "$source `:` type($source) `to` $target `:` type($target) "
      "`sem` $sem `:` type($sem) "
      "(`send_sem` $send_sem^ `:` type($send_sem))? "
      "(`device_id` $device_id^)? (`core_id` $core_id^)? attr-dict";
  let hasVerifier = 1;
}

def MosaicTPU_WaitDMAOp : MosaicTPU_Op<"wait_dma", [
    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Await completion of an asynchronous TPU DMA transfer";
  let arguments = (ins AnyMemRef:$sem, AnyMemRef:$ref);
  let assemblyFormat =
      "$sem `:` type($sem) `,` $ref `:` type($ref) attr-dict";
  let hasVerifier = 1;
}

def MosaicTPU_WaitDMA2Op : MosaicTPU_Op<"wait_dma2", [
    AttrSizedOperandSegments,
    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Await completion of a TPU DMA transfer (v2 src+dst schema)";
  let arguments = (ins
      AnyMemRef:$sem,
      AnyMemRef:$src,
      AnyMemRef:$dst,
      Optional<I32>:$device_id,
      Optional<I32>:$core_id);
  let assemblyFormat =
      "$sem `:` type($sem) `,` $src `:` type($src) `,` $dst `:` type($dst) "
      "(`device_id` $device_id^)? (`core_id` $core_id^)? attr-dict";
  let hasVerifier = 1;
}

def MosaicTPU_SemSignalOp : MosaicTPU_Op<"sem_signal", [
    AttrSizedOperandSegments,
    MemoryEffects<[MemWrite]>]> {
  let summary = "Increment a TPU core or chip barrier semaphore";
  let arguments = (ins
      AnyMemRef:$sem,
      I32:$amount,
      Optional<I32>:$device_id,
      Optional<I32>:$core_id);
  let assemblyFormat =
      "$sem `:` type($sem) `,` $amount "
      "(`device_id` $device_id^)? (`core_id` $core_id^)? attr-dict";
  let hasVerifier = 1;
}

def MosaicTPU_SemWaitOp : MosaicTPU_Op<"sem_wait", [
    MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Wait until a TPU semaphore reaches the requested count";
  let arguments = (ins AnyMemRef:$sem, I32:$amount);
  let assemblyFormat = "$sem `:` type($sem) `,` $amount attr-dict";
  let hasVerifier = 1;
}

def MosaicTPU_VectorLoadOp : MosaicTPU_Op<"vector_load", [
    MemoryEffects<[MemRead]>]> {
  let summary = "Load a 2D/1D vector register tile from on-chip VMEM/SMEM/CMEM";
  let arguments = (ins AnyMemRef:$base, Variadic<Index>:$indices);
  let results = (outs AnyVector:$result);
  let assemblyFormat =
      "$base `[` $indices `]` attr-dict `:` type($base) `,` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_VectorStoreOp : MosaicTPU_Op<"vector_store", [
    MemoryEffects<[MemWrite]>]> {
  let summary = "Store a 2D/1D vector register tile to on-chip VMEM/SMEM";
  let arguments = (ins AnyVector:$valueToStore, AnyMemRef:$base,
                       Variadic<Index>:$indices);
  let assemblyFormat =
      "$valueToStore `,` $base `[` $indices `]` attr-dict `:` "
      "type($base) `,` type($valueToStore)";
  let hasVerifier = 1;
}

def MosaicTPU_MatmulOp : MosaicTPU_Op<"matmul", [Pure]> {
  let summary = "Systolic MXU matrix multiply-accumulate (`acc + lhs @ rhs`)";
  let arguments = (ins
      AnyVector:$lhs,
      AnyVector:$rhs,
      AnyVector:$acc,
      OptionalAttr<MosaicTPU_DotDimensionNumbersAttr>:$dimension_numbers);
  let results = (outs AnyVector:$result);
  let assemblyFormat =
      "$lhs `,` $rhs `,` $acc attr-dict `:` "
      "`(` type($lhs) `,` type($rhs) `,` type($acc) `)` `->` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_TransposeOp : MosaicTPU_Op<"transpose", [Pure]> {
  let summary = "Permute dimensions of a TPU VREG tile";
  let arguments = (ins AnyVector:$vector, DenseI64ArrayAttr:$permutation);
  let results = (outs AnyVector:$result);
  let assemblyFormat =
      "$vector `permutation` $permutation attr-dict `:` type($vector) `to` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_RelayoutOp : MosaicTPU_Op<"relayout", [Pure]> {
  let summary = "Explicitly change VREG sublane/lane tiling layout";
  let arguments = (ins AnyVector:$input);
  let results = (outs AnyVector:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_RotateOp : MosaicTPU_Op<"rotate", [Pure]> {
  let summary = "Rotate a TPU vector tile along a dimension";
  let arguments = (ins
      AnyVector:$value,
      SI32Attr:$amount,
      SI32Attr:$dimension,
      OptionalAttr<SI32Attr>:$stride,
      OptionalAttr<SI32Attr>:$stride_dimension);
  let results = (outs AnyVector:$result);
  let assemblyFormat =
      "$value `by` $amount `dim` $dimension attr-dict `:` type($value) `to` type($result)";
  let hasVerifier = 1;
}

def MosaicTPU_IotaOp : MosaicTPU_Op<"iota", [Pure]> {
  let summary = "Generate an iota index vector along a TPU VREG dimension";
  let arguments = (ins OptionalAttr<I32Attr>:$dimension);
  let results = (outs AnyVector:$output);
  let assemblyFormat = "attr-dict `:` type($output)";
  let hasVerifier = 1;
}

def MosaicTPU_RepeatOp : MosaicTPU_Op<"repeat", [Pure]> {
  let summary = "Repeat a TPU vector along a dimension";
  let arguments = (ins AnyVector:$operand, I32Attr:$dimension, I32Attr:$times);
  let results = (outs AnyVector:$output);
  let assemblyFormat =
      "$operand `dim` $dimension `times` $times attr-dict `:` type($operand) `to` type($output)";
  let hasVerifier = 1;
}

def MosaicTPU_BitcastVregOp : MosaicTPU_Op<"bitcast_vreg", [Pure]> {
  let summary = "Bitcast a TPU vector register between bit-compatible element types";
  let arguments = (ins AnyVector:$input);
  let results = (outs AnyVector:$output);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($output)";
  let hasVerifier = 1;
}

#endif // METREON_MOSAIC_TPU_OPS_TD
