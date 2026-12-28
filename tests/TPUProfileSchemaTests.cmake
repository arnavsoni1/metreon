file(READ "${SCHEMA_DIR}/MetreonTPUProfiles.json" tpu_profiles)

function(expect_field variable record field expected)
    string(JSON actual GET "${${variable}}" "${record}" "${field}")
    if(NOT "${actual}" STREQUAL "${expected}")
        message(FATAL_ERROR "${record}.${field}: expected ${expected}, got ${actual}")
    endif()
endfunction()

expect_field(tpu_profiles Metreon_TpuV4Profile profile_id "tpu.mosaic.v4.v1")
expect_field(tpu_profiles Metreon_TpuV4Profile target_name "tpu-v4")
expect_field(tpu_profiles Metreon_TpuV4Profile vmem_bytes 16777216)
expect_field(tpu_profiles Metreon_TpuV4Profile smem_bytes 1048576)
expect_field(tpu_profiles Metreon_TpuV4Profile tile_sublanes 8)
expect_field(tpu_profiles Metreon_TpuV4Profile tile_lanes 128)
expect_field(tpu_profiles Metreon_TpuV4Profile min_ping_pong_capacity 2)
expect_field(tpu_profiles Metreon_TpuV4Profile allow_direct_hbm_access 0)
expect_field(tpu_profiles Metreon_TpuV4Profile pinned_llvm_major 18)
expect_field(tpu_profiles Metreon_TpuV4Profile seq_eligible 0)
expect_field(tpu_profiles Metreon_TpuV4Profile gpu_eligible 0)
expect_field(tpu_profiles Metreon_TpuV4Profile mosaic_schema_version "mosaic_tpu_v1")

expect_field(tpu_profiles Metreon_TpuV5eProfile profile_id "tpu.mosaic.v5e.v1")
expect_field(tpu_profiles Metreon_TpuV5eProfile vmem_bytes 16777216)
expect_field(tpu_profiles Metreon_TpuV5eProfile smem_bytes 1048576)

expect_field(tpu_profiles Metreon_TpuV5pProfile profile_id "tpu.mosaic.v5p.v1")
expect_field(tpu_profiles Metreon_TpuV5pProfile vmem_bytes 33554432)
expect_field(tpu_profiles Metreon_TpuV5pProfile smem_bytes 2097152)

expect_field(tpu_profiles Metreon_TpuV6eProfile profile_id "tpu.mosaic.v6e.v1")
expect_field(tpu_profiles Metreon_TpuV6eProfile vmem_bytes 33554432)
expect_field(tpu_profiles Metreon_TpuV6eProfile smem_bytes 2097152)

expect_field(tpu_profiles Metreon_TpuLoopEvidence context_name "Tpu::Loop")
expect_field(tpu_profiles Metreon_TpuLoopEvidence runtime_materializable 0)
expect_field(tpu_profiles Metreon_TpuLoopEvidence grants_execution_authority 0)
expect_field(tpu_profiles Metreon_TpuVectorUnit context_name "Tpu::VectorUnit")
expect_field(tpu_profiles Metreon_TpuVectorUnit mxu_eligible 0)
expect_field(tpu_profiles Metreon_TpuVectorUnit seq_eligible 0)
expect_field(tpu_profiles Metreon_TpuVectorUnit gpu_eligible 0)
expect_field(tpu_profiles Metreon_TpuCoreGroup context_name "Tpu::CoreGroup")
expect_field(tpu_profiles Metreon_TpuCoreGroup seq_eligible 0)
expect_field(tpu_profiles Metreon_TpuChip context_name "Tpu::Chip")
expect_field(tpu_profiles Metreon_TpuChip seq_eligible 0)

expect_field(tpu_profiles Metreon_MosaicTpuAbiContract schema_version "mosaic_tpu_v1")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract pinned_llvm_major 18)
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract entry_op "func.func")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract core_type_attr "tpu.core_type")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract iteration_bounds_attr "tpu.iteration_bounds")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract dimension_semantics_attr "tpu.dimension_semantics")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract window_params_attr "tpu.window_params")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract dma_enqueue_op "tpu.enqueue_dma")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract dma_wait_op "tpu.wait_dma")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract dma_wait_v2_op "tpu.wait_dma2")
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract require_pure_scf 1)
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract forbid_cf_branches 1)
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract forbid_simt_ops 1)
expect_field(tpu_profiles Metreon_MosaicTpuAbiContract forbid_direct_hbm_access 1)

function(reject_schema input expected)
    execute_process(
        COMMAND "${TABLEGEN}" -I "${DIALECT_DIR}" -dump-json
            "${INPUT_DIR}/${input}.td" -o "${SCHEMA_DIR}/${input}.json"
        RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(result EQUAL 0 OR NOT stderr MATCHES "${expected}")
        message(FATAL_ERROR "invalid TPU schema ${input}: ${result} ${stdout} ${stderr}")
    endif()
endfunction()

reject_schema(InvalidTPUHbmDirectAccess
    "TPU off-chip HBM cannot be directly dereferenced; DMA is mandatory")
reject_schema(InvalidTPUTileGeometry
    "TPU VREG tile geometry must be \\(8, 128\\) sublanes x lanes")
reject_schema(InvalidTPULoopGrant
    "loop evidence contexts cannot grant execution capabilities")
reject_schema(InvalidTpuVectorUnitToSeq
    "external accelerator context cannot be lowered to seq")
