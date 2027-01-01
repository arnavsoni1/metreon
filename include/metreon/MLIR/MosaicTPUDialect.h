#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "MosaicTPUEnums.h.inc"
#include "MosaicTPUDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "MosaicTPUTypes.h.inc"
#define GET_ATTRDEF_CLASSES
#include "MosaicTPUAttrs.h.inc"
#define GET_OP_CLASSES
#include "MosaicTPUOps.h.inc"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
