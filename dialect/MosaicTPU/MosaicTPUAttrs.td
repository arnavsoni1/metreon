#ifndef METREON_MOSAIC_TPU_ATTRS_TD
#define METREON_MOSAIC_TPU_ATTRS_TD

include "MosaicTPUDialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

def MosaicTPU_MemorySpaceEnum : I32EnumAttr<"MemorySpace",
    "TPU physical memory space", [
  I32EnumAttrCase<"hbm", 0>,
  I32EnumAttrCase<"vmem", 1>,
  I32EnumAttrCase<"smem", 2>,
  I32EnumAttrCase<"cmem", 3>,
  I32EnumAttrCase<"semaphore_mem", 4>
]> {
  let cppNamespace = "::metreon::tpu";
  let genSpecializedAttr = 0;
}

def MosaicTPU_MemorySpaceAttr
    : EnumAttr<MosaicTPU_Dialect, MosaicTPU_MemorySpaceEnum, "memory_space"> {
  let assemblyFormat = "`<` $value `>`";
}

def MosaicTPU_CoreTypeEnum : I32EnumAttr<"CoreType",
    "TPU core execution unit type", [
  I32EnumAttrCase<"tc", 0>,
  I32EnumAttrCase<"sc_scalar_subcore", 1>,
  I32EnumAttrCase<"sc_vector_subcore", 2>
]> {
  let cppNamespace = "::metreon::tpu";
  let genSpecializedAttr = 0;
}

def MosaicTPU_CoreTypeAttr
    : EnumAttr<MosaicTPU_Dialect, MosaicTPU_CoreTypeEnum, "core_type"> {
  let assemblyFormat = "`<` $value `>`";
}

def MosaicTPU_DimensionSemanticsEnum : I32EnumAttr<"DimensionSemantics",
    "TPU kernel grid dimension semantics", [
  I32EnumAttrCase<"parallel", 0>,
  I32EnumAttrCase<"arbitrary", 1>
]> {
  let cppNamespace = "::metreon::tpu";
  let genSpecializedAttr = 0;
}

def MosaicTPU_DimensionSemanticsAttr
    : EnumAttr<MosaicTPU_Dialect, MosaicTPU_DimensionSemanticsEnum,
               "dimension_semantics"> {
  let assemblyFormat = "`<` $value `>`";
}

def MosaicTPU_BracketedI64ArrayParam : ArrayRefParameter<"int64_t"> {
  let parser = [{
    [&]() -> ::mlir::FailureOr<::llvm::SmallVector<int64_t>> {
      ::llvm::SmallVector<int64_t> vals;
      if ($_parser.parseLSquare()) return ::mlir::failure();
      if (::mlir::failed($_parser.parseOptionalRSquare())) {
        do {
          int64_t v = 0;
          if ($_parser.parseInteger(v)) return ::mlir::failure();
          vals.push_back(v);
        } while (::mlir::succeeded($_parser.parseOptionalComma()));
        if ($_parser.parseRSquare()) return ::mlir::failure();
      }
      return vals;
    }()
  }];
  let printer = [{
    $_printer << "[";
    ::llvm::interleaveComma($_self, $_printer);
    $_printer << "]";
  }];
}

def MosaicTPU_DotDimensionNumbersAttr
    : AttrDef<MosaicTPU_Dialect, "DotDimensionNumbers"> {
  let mnemonic = "dot_dimension_numbers";
  let summary = "Contraction, batch, and output dim order for `tpu.matmul`";
  let parameters = (ins
    MosaicTPU_BracketedI64ArrayParam:$lhs_contracting_dims,
    MosaicTPU_BracketedI64ArrayParam:$rhs_contracting_dims,
    MosaicTPU_BracketedI64ArrayParam:$lhs_batch_dims,
    MosaicTPU_BracketedI64ArrayParam:$rhs_batch_dims,
    MosaicTPU_BracketedI64ArrayParam:$output_dim_order
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

#endif // METREON_MOSAIC_TPU_ATTRS_TD
