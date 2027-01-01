file(MAKE_DIRECTORY "${WORK_DIR}/tmp/mosaic-tpu")
get_filename_component(stem "${INPUT}" NAME_WLE)
set(artifact "${WORK_DIR}/tmp/mosaic-tpu/${stem}.mosaic.mlir")

if(NOT MOSAIC_TPU_ENABLED)
    file(WRITE "${artifact}" "previous mosaic artifact\n")
    execute_process(COMMAND "${COMPILER}" --emit=mosaic-tpu --target=tpu-v5e "${INPUT}"
        WORKING_DIRECTORY "${WORK_DIR}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    file(READ "${artifact}" after)
    if(result EQUAL 0 OR NOT error MATCHES "METREON_ENABLE_MOSAIC_TPU=ON" OR
       NOT after STREQUAL "previous mosaic artifact\n")
        message(FATAL_ERROR "disabled mosaic-tpu emission failed to preserve artifact: rc=${result} err=${error}")
    endif()
    return()
endif()

# 1. File, stdin, and --no-optimization emission modes (tpu-v5e).
foreach(mode file stdin no_optimization)
    set(input "${INPUT}")
    set(output_stem "${stem}")
    set(extra)
    if(mode STREQUAL stdin)
        set(input "-")
        set(output_stem stdin)
    elseif(mode STREQUAL no_optimization)
        set(extra --no-optimization)
    endif()
    execute_process(COMMAND "${COMPILER}" --emit=mosaic-tpu --target=tpu-v5e ${extra} "${input}"
        INPUT_FILE "${INPUT}" WORKING_DIRECTORY "${WORK_DIR}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0 OR NOT error STREQUAL "" OR
       NOT output STREQUAL "Mosaic TPU MLIR written to tmp/mosaic-tpu/${output_stem}.mosaic.mlir\n")
        message(FATAL_ERROR "mosaic-tpu (${mode}) emission failed: rc=${result} out=${output} err=${error}")
    endif()
    set(current "${WORK_DIR}/tmp/mosaic-tpu/${output_stem}.mosaic.mlir")

    # Round-trip parse and BlockSpec pass via metreon-opt.
    execute_process(COMMAND "${INSPECTOR}" --metreon-tpu-pipeline-lowering "${current}"
        -o "${WORK_DIR}/roundtrip_${mode}.mlir"
        RESULT_VARIABLE result ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "mosaic-tpu (${mode}) failed metreon-opt roundtrip: ${error}")
    endif()

    # Real LLVM FileCheck verification when FileCheck is installed.
    if(FILECHECK AND EXISTS "${FILECHECK}")
        execute_process(COMMAND "${FILECHECK}" "${CHECK_FILE}" --input-file "${current}"
            RESULT_VARIABLE result OUTPUT_VARIABLE fc_out ERROR_VARIABLE fc_err)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "FileCheck failed for ${mode}: ${fc_out} ${fc_err}")
        endif()
    endif()
endforeach()

# 2. Explicit -o path + --target=tpu-v6e + --mosaic-wait-dma2 schema variant.
set(custom_out "${WORK_DIR}/custom/v6e_wait2.mosaic.mlir")
execute_process(COMMAND "${COMPILER}" --emit mosaic-tpu --target tpu-v6e --mosaic-wait-dma2
    -o "${custom_out}" "${INPUT}"
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT result EQUAL 0 OR NOT error STREQUAL "" OR NOT EXISTS "${custom_out}")
    message(FATAL_ERROR "custom -o / wait_dma2 emission failed: rc=${result} out=${output} err=${error}")
endif()
file(READ "${custom_out}" v6e_text)
if(NOT v6e_text MATCHES "tpu\\.target = \"tpu-v6e\"" OR
   NOT v6e_text MATCHES "tpu\\.wait_dma2" OR
   v6e_text MATCHES "tpu\\.wait_dma ")
    message(FATAL_ERROR "expected tpu-v6e + tpu.wait_dma2 in ${custom_out}")
endif()
execute_process(COMMAND "${INSPECTOR}" "${custom_out}" -o "${WORK_DIR}/roundtrip_v6e.mlir"
    RESULT_VARIABLE result ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "tpu-v6e wait_dma2 MLIR failed metreon-opt roundtrip: ${error}")
endif()

# 3. Target-separation CLI rejections must fail closed without overwriting artifacts.
file(READ "${artifact}" before_err)
execute_process(COMMAND "${COMPILER}" --emit=gpu --target=tpu-v5e "${INPUT}"
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result ERROR_VARIABLE error)
if(result EQUAL 0 OR NOT error MATCHES "requires --emit=mosaic-tpu")
    message(FATAL_ERROR "expected --emit=gpu --target=tpu-v5e to fail: rc=${result} err=${error}")
endif()

execute_process(COMMAND "${COMPILER}" --emit=mosaic-tpu --target=cuda "${INPUT}"
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result ERROR_VARIABLE error)
if(result EQUAL 0 OR NOT error MATCHES "Mosaic TPU target must be")
    message(FATAL_ERROR "expected --emit=mosaic-tpu --target=cuda to fail: rc=${result} err=${error}")
endif()

# 4. Verification failure (capacity-1 ping-pong) must preserve existing .mosaic.mlir.
file(MAKE_DIRECTORY "${WORK_DIR}/invalid")
set(invalid_mtr "${WORK_DIR}/invalid/${stem}.mtr")
file(WRITE "${invalid_mtr}" "
context Tpu::TensorCore grants { dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>, tpu_vmem } tc;
context Tpu::Loop tloop;
protocol P roles producer, consumer {
    state Open { producer -> consumer: tile(k: index) => Open; producer -> consumer: stop => End; }
    state End final;
}
pipeline BadCap(input a: tpu::hbm_span<bf16, 2, 128, 128>, output c: tpu::hbm_span<f32, 128, 128>) {
    edge q: channel<P> { initial Open; capacity 1; storage tpu::vmem; scope tpu::core; delivery uniform<Block>; backpressure cooperative; }
    stage p(@cx: tc; x: tpu::hbm_span<bf16, 2, 128, 128>, ch: P::producer<Open>) -> void {
        for<@cx: tloop> (index k) in 0..2 { channel::send::tile(ch, k); }
        channel::send::stop(ch);
        return;
    }
    stage cons(@cx: tc; ch: P::consumer<Open>, y: tpu::hbm_span<f32, 128, 128>) -> void {
        for<@cx: tloop> (index k) in 0..2 { index v = channel::recv::tile(ch); }
        channel::recv::stop(ch);
        return;
    }
    topology { a => p.x; p.ch =>[q] cons.ch; cons.y => c; }
    schedule s { kernel w = fuse(p, cons) { blocks 1; } }
}
")
execute_process(COMMAND "${COMPILER}" --emit=mosaic-tpu --target=tpu-v5e "${invalid_mtr}"
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
file(READ "${artifact}" after_err)
if(result EQUAL 0 OR NOT output STREQUAL "" OR NOT before_err STREQUAL after_err OR
   NOT error MATCHES "tpu\\.t4\\.insufficient_ping_pong_capacity")
    message(FATAL_ERROR "invalid TPU pipeline did not fail closed or overwrote output: rc=${result} err=${error}")
endif()
