file(MAKE_DIRECTORY "${WORK_DIR}" "${WORK_DIR}/standalone")
file(READ "${INPUT}" source)

function(compile_pipeline text extra_flag)
    file(WRITE "${WORK_DIR}/workgroup_spsc_pipeline.mtr" "${text}")
    set(cmd "${COMPILER}" --arch sm_89)
    if(NOT "${extra_flag}" STREQUAL "")
        list(APPEND cmd "${extra_flag}")
    endif()
    list(APPEND cmd workgroup_spsc_pipeline.mtr)
    execute_process(COMMAND ${cmd}
        WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT result EQUAL 0 OR NOT stdout STREQUAL "Executable written to workgroup_spsc_pipeline\n" OR NOT stderr STREQUAL "")
        message(FATAL_ERROR "Pipeline AoT compilation failed (${extra_flag}): ${result} ${stdout} ${stderr}")
    endif()
    file(READ "${WORK_DIR}/workgroup_spsc_pipeline" magic OFFSET 0 LIMIT 4 HEX)
    if(NOT magic STREQUAL "7f454c46")
        message(FATAL_ERROR "compiler did not produce an ELF executable for GPU pipeline")
    endif()
endfunction()

function(run_standalone_pipeline label)
    # Copy only the linked executable; zero sidecars or PTX JIT allowed.
    file(COPY_FILE "${WORK_DIR}/workgroup_spsc_pipeline" "${WORK_DIR}/standalone/program")
    file(CHMOD "${WORK_DIR}/standalone/program" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./program
        WORKING_DIRECTORY "${WORK_DIR}/standalone" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr
        TIMEOUT 30)
    if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
        message(FATAL_ERROR "standalone GPU workgroup pipeline failed (${label}) with PTX JIT disabled: ${result} ${stdout} ${stderr}")
    endif()
    message(STATUS "AoT GPU workgroup SPSC pipeline verified (${label})")
endfunction()

# 1. Execute capacity-2 SPSC workgroup pipeline under both default optimizations and --no-optimization.
compile_pipeline("${source}" "")
run_standalone_pipeline("capacity=2, optimized")

compile_pipeline("${source}" "--no-optimization")
run_standalone_pipeline("capacity=2, --no-optimization")

# 2. Execute capacity-1 SPSC workgroup pipeline (5 ring-buffer messages over a 1-slot shared ring!).
string(REPLACE "capacity 2;" "capacity 1;" cap1_source "${source}")
compile_pipeline("${cap1_source}" "")
run_standalone_pipeline("capacity=1, optimized")

compile_pipeline("${cap1_source}" "--no-optimization")
run_standalone_pipeline("capacity=1, --no-optimization")

# 3. Confirm runtime output check in `main` detects altered consumer math (`v0 * 2.0` -> `v0 * 3.0`).
string(REPLACE "v0 * 2.0 + bias" "v0 * 3.0 + bias" mutated "${source}")
compile_pipeline("${mutated}" "")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./workgroup_spsc_pipeline
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr
    TIMEOUT 30)
if(NOT result EQUAL 1 OR NOT stdout STREQUAL "" OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "host main did not detect altered GPU pipeline consumer output: ${result} ${stdout} ${stderr}")
endif()

# 4. Verify CLI `--emit=ptx` emits both `.ptx` and `.abi.json` with pipeline manifest bounds.
file(WRITE "${WORK_DIR}/workgroup_spsc_pipeline.mtr" "${source}")
execute_process(COMMAND "${COMPILER}" --emit=ptx --arch sm_89 workgroup_spsc_pipeline.mtr
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "pipeline --emit=ptx failed: ${result} ${stdout} ${stderr}")
endif()
file(READ "${WORK_DIR}/tmp/ptx/workgroup_spsc_pipeline.ptx" ptx_text)
file(READ "${WORK_DIR}/tmp/ptx/workgroup_spsc_pipeline.abi.json" abi_text)
if(NOT ptx_text MATCHES "[.]entry WorkgroupSPSC" OR NOT ptx_text MATCHES "fence[.]acq_rel[.]cta" OR
   NOT abi_text MATCHES "\"min_threads_per_block\": 64")
    message(FATAL_ERROR "pipeline PTX or ABI manifest missing expected symbols/bounds")
endif()

# 5. Verify compile-time CLI rejection preserves the last good executable across optimization flags.
compile_pipeline("${source}" "")
file(SHA256 "${WORK_DIR}/workgroup_spsc_pipeline" good_sha)
string(REPLACE "if (tid == 32) {" "{" racy "${source}")
file(WRITE "${WORK_DIR}/racy_pipeline.mtr" "${racy}")
foreach(opt_flag "" "--no-optimization")
    set(bad_cmd "${COMPILER}" --arch sm_89)
    if(NOT "${opt_flag}" STREQUAL "")
        list(APPEND bad_cmd "${opt_flag}")
    endif()
    list(APPEND bad_cmd racy_pipeline.mtr -o workgroup_spsc_pipeline)
    execute_process(COMMAND ${bad_cmd}
        WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE bad_res ERROR_VARIABLE bad_err)
    file(SHA256 "${WORK_DIR}/workgroup_spsc_pipeline" after_sha)
    if(bad_res EQUAL 0 OR NOT "${good_sha}" STREQUAL "${after_sha}")
        message(FATAL_ERROR "racy GPU pipeline was accepted or overwrote good binary (${opt_flag}): ${bad_err}")
    endif()
endforeach()
