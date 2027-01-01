include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS MosaicTPUDialect.td)
mlir_tablegen(MosaicTPUDialect.h.inc -gen-dialect-decls -dialect=tpu)
mlir_tablegen(MosaicTPUDialect.cpp.inc -gen-dialect-defs -dialect=tpu)

set(LLVM_TARGET_DEFINITIONS MosaicTPUTypes.td)
mlir_tablegen(MosaicTPUTypes.h.inc -gen-typedef-decls -typedefs-dialect=tpu)
mlir_tablegen(MosaicTPUTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=tpu)

set(LLVM_TARGET_DEFINITIONS MosaicTPUAttrs.td)
mlir_tablegen(MosaicTPUAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=tpu)
mlir_tablegen(MosaicTPUAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=tpu)
mlir_tablegen(MosaicTPUEnums.h.inc -gen-enum-decls)
mlir_tablegen(MosaicTPUEnums.cpp.inc -gen-enum-defs)

set(LLVM_TARGET_DEFINITIONS MosaicTPUOps.td)
mlir_tablegen(MosaicTPUOps.h.inc -gen-op-decls
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUDialect.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUTypes.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUAttrs.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUOps.td")
mlir_tablegen(MosaicTPUOps.cpp.inc -gen-op-defs
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUDialect.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUTypes.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUAttrs.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/MosaicTPUOps.td")

add_public_tablegen_target(MetreonMosaicTPUIncGen)
add_dependencies(metreon_mlir MetreonMosaicTPUIncGen)

add_library(metreon_mosaic_tpu_dialect ../../lib/MLIR/MosaicTPUDialect.cpp)
add_dependencies(metreon_mosaic_tpu_dialect MetreonMosaicTPUIncGen)
target_include_directories(metreon_mosaic_tpu_dialect PUBLIC
    "${PROJECT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(metreon_mosaic_tpu_dialect SYSTEM PUBLIC
    ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
target_link_libraries(metreon_mosaic_tpu_dialect PUBLIC
    MLIRIR MLIRSideEffectInterfaces)
add_dependencies(metreon_mlir metreon_mosaic_tpu_dialect)
