cmake_minimum_required(VERSION 3.20)

project(MetreonCompiler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

option(METREON_ENABLE_MLIR "Build the Metreon MLIR dialect and GraphIR lowering" OFF)
option(METREON_TEST_CUDA_EXECUTION "Run integration tests on an actual CUDA GPU" OFF)
set(METREON_PINNED_LLVM_MAJOR "18" CACHE STRING
    "Pinned LLVM/MLIR major version for GPU verification and lowering")
option(METREON_ALLOW_UNPINNED_MLIR
    "Allow configuring MLIR with an unpinned LLVM/MLIR major version" OFF)
option(METREON_ENABLE_FORMAL_TOOLS
    "Build and enforce certified Rocq/Coq GPU proof-assistant verification" ON)
option(METREON_ENABLE_MOSAIC_TPU
    "Enable Mosaic TPU (tpu dialect) verification and lowering" OFF)

if(METREON_TEST_CUDA_EXECUTION AND NOT METREON_ENABLE_MLIR)
    message(FATAL_ERROR "METREON_TEST_CUDA_EXECUTION requires METREON_ENABLE_MLIR=ON")
endif()

set(METREON_MLIR_ENABLED_BOOL false)
set(METREON_ALLOW_UNPINNED_MLIR_BOOL false)
set(METREON_ENABLE_FORMAL_TOOLS_BOOL true)
set(METREON_ENABLE_MOSAIC_TPU_BOOL false)
set(METREON_MOSAIC_TPU_SCHEMA_VERSION "mosaic_tpu_v1")
set(METREON_MOSAIC_TPU_OPT_PATH "")
set(METREON_CONFIGURED_LLVM_MAJOR "none")
set(METREON_PROOF_ASSISTANT "")
set(METREON_SMT_SOLVER "")

if(METREON_ALLOW_UNPINNED_MLIR)
    set(METREON_ALLOW_UNPINNED_MLIR_BOOL true)
endif()
if(METREON_ENABLE_MOSAIC_TPU)
    set(METREON_ENABLE_MOSAIC_TPU_BOOL true)
endif()

find_program(METREON_MOSAIC_TPU_OPT NAMES mosaic-opt)
if(METREON_MOSAIC_TPU_OPT)
    set(METREON_MOSAIC_TPU_OPT_PATH "${METREON_MOSAIC_TPU_OPT}")
endif()

find_program(METREON_COQC NAMES coqc rocq)
find_program(METREON_OCAMLOPT NAMES ocamlopt ocamlopt.opt)
find_program(METREON_FOUND_SMT_SOLVER NAMES z3 cvc5)
if(NOT METREON_COQC OR NOT METREON_OCAMLOPT)
    message(FATAL_ERROR
        "Metreon requires Rocq/Coq (`coqc`/`rocq`) and OCaml (`ocamlopt`) to compile "
        "and run mandatory certified GPU validators during compilation")
endif()
set(METREON_PROOF_ASSISTANT "${METREON_COQC}")
if(METREON_FOUND_SMT_SOLVER)
    set(METREON_SMT_SOLVER "${METREON_FOUND_SMT_SOLVER}")
endif()

set(METREON_ROCQ_SRC "${CMAKE_CURRENT_SOURCE_DIR}/formal/rocq")
get_filename_component(METREON_ROCQ_BUILD_TAG "${CMAKE_CURRENT_BINARY_DIR}" NAME)
set(METREON_ROCQ_BIN "${CMAKE_CURRENT_SOURCE_DIR}/tmp/formal-rocq/${METREON_ROCQ_BUILD_TAG}")
set(METREON_ROCQ_TEST_DIR "${METREON_ROCQ_BIN}/witnesses")
set(METREON_ROCQ_VALIDATOR "${METREON_ROCQ_BIN}/metreon-rocq-validator")
set(METREON_ROCQ_AUDIT_LOG "${METREON_ROCQ_BIN}/axiom_audit.log")
set(METREON_ROCQ_VFILES
    "${METREON_ROCQ_SRC}/protocol/BoundedQueueValidator.v"
    "${METREON_ROCQ_SRC}/memory/MemorySafetyValidator.v"
    "${METREON_ROCQ_SRC}/effects/EffectSoundnessValidator.v"
    "${METREON_ROCQ_SRC}/gpu/ContextTypestate.v"
    "${METREON_ROCQ_SRC}/gpu/SIMTUniformity.v"
    "${METREON_ROCQ_SRC}/gpu/MemoryAccessProtocol.v"
    "${METREON_ROCQ_SRC}/gpu/AtomicRingBuffer.v"
    "${METREON_ROCQ_SRC}/gpu/TranslationValidation.v"
    "${METREON_ROCQ_SRC}/gpu/AxiomAudit.v"
    "${METREON_ROCQ_SRC}/gpu/ExtractValidator.v"
    "${METREON_ROCQ_SRC}/gpu/validator_main.ml"
)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tmp/formal-rocq")
add_custom_command(
    OUTPUT "${METREON_ROCQ_VALIDATOR}" "${METREON_ROCQ_AUDIT_LOG}"
    COMMAND ${CMAKE_COMMAND} -E remove_directory "${METREON_ROCQ_BIN}"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${METREON_ROCQ_SRC}" "${METREON_ROCQ_BIN}"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/protocol/BoundedQueueValidator.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/memory/MemorySafetyValidator.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/effects/EffectSoundnessValidator.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/gpu/ContextTypestate.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/gpu/SIMTUniformity.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/gpu/MemoryAccessProtocol.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/gpu/AtomicRingBuffer.v"
    COMMAND "${METREON_COQC}" -Q "${METREON_ROCQ_BIN}" Metreon "${METREON_ROCQ_BIN}/gpu/TranslationValidation.v"
    COMMAND bash -c "\"${METREON_COQC}\" -Q \"${METREON_ROCQ_BIN}\" Metreon \"${METREON_ROCQ_BIN}/gpu/AxiomAudit.v\" > \"${METREON_ROCQ_AUDIT_LOG}\""
    COMMAND bash -c "cd \"${METREON_ROCQ_BIN}\" && \"${METREON_COQC}\" -Q \"${METREON_ROCQ_BIN}\" Metreon \"${METREON_ROCQ_BIN}/gpu/ExtractValidator.v\""
    COMMAND "${METREON_OCAMLOPT}" -I "${METREON_ROCQ_BIN}"
        "${METREON_ROCQ_BIN}/validator_core.mli"
        "${METREON_ROCQ_BIN}/validator_core.ml"
        "${METREON_ROCQ_BIN}/gpu/validator_main.ml"
        -o "${METREON_ROCQ_VALIDATOR}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tmp/formal-rocq"
    DEPENDS ${METREON_ROCQ_VFILES}
    COMMENT "Compiling Rocq GPU verification proofs in tmp/formal-rocq and extracting metreon-rocq-validator"
    VERBATIM
)
add_custom_target(metreon_rocq_gpu_validator ALL
    DEPENDS "${METREON_ROCQ_VALIDATOR}" "${METREON_ROCQ_AUDIT_LOG}")

if(METREON_ENABLE_MLIR)
    # LLVM's package configuration performs C dependency checks.
    enable_language(C)
    find_package(MLIR REQUIRED CONFIG)

    if(NOT "${LLVM_VERSION_MAJOR}" STREQUAL "${METREON_PINNED_LLVM_MAJOR}"
       AND NOT METREON_ALLOW_UNPINNED_MLIR)
        message(FATAL_ERROR
            "Metreon GPU verification pins LLVM/MLIR ${METREON_PINNED_LLVM_MAJOR}.x, "
            "found ${LLVM_PACKAGE_VERSION} (pass -DMETREON_ALLOW_UNPINNED_MLIR=ON to override)")
    endif()
    set(METREON_MLIR_ENABLED_BOOL true)
    set(METREON_CONFIGURED_LLVM_MAJOR "${LLVM_VERSION_MAJOR}")

    list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}" "${MLIR_CMAKE_DIR}")
    include(TableGen)
    include(AddLLVM)
    include(AddMLIR)

    add_subdirectory(dialect)
endif()

configure_file(cmake/VerificationToolchain.h.in
    include/metreon/Verification/Toolchain.h @ONLY)

function(metreon_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /WX)
    else()
        target_compile_options(
            ${target}
            PRIVATE -Wall -Wextra -Wpedantic -Werror
        )
    endif()
endfunction()

add_library(metreon_frontend
    lib/GraphIR/Behavioral.cpp
    lib/GraphIR/ControlFlow.cpp
    lib/GraphIR/Graph.cpp
    lib/GraphIR/Composition.cpp
    lib/GraphIR/Lowering.cpp
    lib/GraphIR/Passes.cpp
    lib/GraphIR/Passes/DeadTransitionElimination.cpp
    lib/GraphIR/Passes/StateChainCollapse.cpp
    lib/GraphIR/Passes/ContextHoisting.cpp
    lib/GraphIR/Passes/FusionLegality.cpp
    lib/GraphIR/Passes/HandlerSpecialization.cpp
    lib/GraphIR/Passes/AbortiveHandlerLowering.cpp
    lib/GraphIR/Passes/OneShotCoroutineLowering.cpp
    lib/Lexer/Lexer.cpp
    lib/Parser/Parser.cpp
    lib/Parser/CompositionParser.cpp
    lib/Sema/ContextValidator.cpp
    lib/Sema/CallableValidator.cpp
    lib/Sema/CompositionValidator.cpp
    lib/Sema/EffectValidator.cpp
    lib/Sema/StdlibEffects.cpp
    lib/Verification/GPUProfile.cpp
    lib/Verification/TPUProfile.cpp
    lib/Verification/TPUVerification.cpp
    lib/Verification/GPUOwnershipAndLoans.cpp
    lib/Verification/GPUMemoryAccessProtocol.cpp
    lib/Verification/Behavioral.cpp
    lib/Verification/CertifiedWitness.cpp
    lib/Verification/EffectSoundnessWitness.cpp
)

target_include_directories(metreon_frontend
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_BINARY_DIR}/include
)

metreon_enable_warnings(metreon_frontend)
add_dependencies(metreon_frontend metreon_rocq_gpu_validator)

if(METREON_ENABLE_MLIR)
    metreon_enable_warnings(metreon_dialect)
    add_library(metreon_mlir_import lib/MLIR/Import.cpp)
    target_link_libraries(metreon_mlir_import PUBLIC metreon_frontend metreon_dialect)
    metreon_enable_warnings(metreon_mlir_import)
    add_dependencies(metreon_mlir metreon_mlir_import)
    add_library(metreon_resource_dialect_lowering lib/MLIR/ResourceDialectLowering.cpp)
    target_link_libraries(metreon_resource_dialect_lowering PUBLIC metreon_mlir_import
        MLIRFuncDialect MLIRArithDialect MLIRMemRefDialect MLIRSCFDialect)
    metreon_enable_warnings(metreon_resource_dialect_lowering)
    add_dependencies(metreon_mlir metreon_resource_dialect_lowering)
    add_library(metreon_resource_soa_lowering lib/MLIR/ResourceSoALowering.cpp)
    target_link_libraries(metreon_resource_soa_lowering PUBLIC metreon_resource_dialect_lowering
        MLIRGPUDialect MLIRPass MLIRTransforms)
    metreon_enable_warnings(metreon_resource_soa_lowering)
    add_dependencies(metreon_mlir metreon_resource_soa_lowering)
    add_library(metreon_resource_scf_lowering lib/MLIR/ResourceToSCFLowering.cpp)
    target_link_libraries(metreon_resource_scf_lowering PUBLIC metreon_resource_soa_lowering
        MLIRSCFDialect)
    metreon_enable_warnings(metreon_resource_scf_lowering)
    add_dependencies(metreon_mlir metreon_resource_scf_lowering)
    add_library(metreon_scalar_lowering lib/MLIR/ScalarLowering.cpp)
    target_link_libraries(metreon_scalar_lowering PUBLIC metreon_mlir_import
        MLIRFuncDialect MLIRArithDialect MLIRControlFlowDialect MLIRMemRefDialect)
    metreon_enable_warnings(metreon_scalar_lowering)
    add_library(metreon_host_lowering lib/MLIR/HostLowering.cpp)
    target_link_libraries(metreon_host_lowering PUBLIC metreon_scalar_lowering
        MLIRFuncDialect MLIRArithDialect MLIRControlFlowDialect MLIRMemRefDialect
        MLIRFuncToLLVM MLIRArithToLLVM MLIRControlFlowToLLVM MLIRMemRefToLLVM)
    metreon_enable_warnings(metreon_host_lowering)
    add_dependencies(metreon_mlir metreon_host_lowering)
    add_library(metreon_gpu_lowering lib/MLIR/GPULowering.cpp lib/MLIR/GPUVerification.cpp)
    target_link_libraries(metreon_gpu_lowering PUBLIC metreon_scalar_lowering
        MLIRGPUDialect MLIRAffineDialect MLIRSCFDialect MLIRUBDialect
        MLIRControlFlowToSCF MLIRMemRefDialect MLIRTransforms)
    metreon_enable_warnings(metreon_gpu_lowering)
    add_dependencies(metreon_mlir metreon_gpu_lowering)
    add_library(metreon_device_execution lib/MLIR/DeviceExecution.cpp lib/MLIR/NVVMBackend.cpp lib/MLIR/ROCDLBackend.cpp)
    target_include_directories(metreon_device_execution PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include)
    target_link_libraries(metreon_device_execution PUBLIC metreon_gpu_lowering metreon_resource_scf_lowering
        MLIRAffineToStandard MLIRSCFToControlFlow MLIRUBToLLVM MLIRMemRefTransforms
        MLIRGPUToNVVMTransforms MLIRFuncToLLVM MLIRArithToLLVM MLIRControlFlowToLLVM MLIRMemRefToLLVM
        MLIRNVVMToLLVMIRTranslation MLIRLLVMToLLVMIRTranslation MLIRBuiltinToLLVMIRTranslation MLIRTargetLLVMIRExport
        MLIRGPUToROCDLTransforms MLIRROCDLToLLVMIRTranslation LLVM)
    metreon_enable_warnings(metreon_device_execution)
    add_dependencies(metreon_mlir metreon_device_execution)
    add_library(metreon_drop_elaboration
        lib/MLIR/DropElaboration.cpp
        lib/MLIR/StaticArenaPlanner.cpp
        lib/MLIR/MemorySafetyWitness.cpp
        lib/MLIR/TPUVerification.cpp)
    target_link_libraries(metreon_drop_elaboration PUBLIC metreon_mlir_import
        MLIRFuncDialect MLIRArithDialect MLIRControlFlowDialect MLIRMemRefDialect MLIRPass)
    metreon_enable_warnings(metreon_drop_elaboration)
    add_dependencies(metreon_mlir metreon_drop_elaboration)
    add_library(metreon_aot lib/MLIR/HostExecution.cpp lib/CodeGen/AOT.cpp)
    target_link_libraries(metreon_aot PUBLIC metreon_device_execution metreon_drop_elaboration)
    target_include_directories(metreon_aot PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include)
    metreon_enable_warnings(metreon_aot)
    add_dependencies(metreon_mlir metreon_aot)
    if(METREON_ENABLE_MOSAIC_TPU)
        metreon_enable_warnings(metreon_mosaic_tpu_dialect)
        add_library(metreon_mosaic_tpu_support lib/MLIR/MosaicTPUSupport.cpp)
        target_link_libraries(metreon_mosaic_tpu_support PUBLIC
            metreon_mlir_import metreon_mosaic_tpu_dialect
            MLIRFuncDialect MLIRSCFDialect MLIRArithDialect MLIRMathDialect
            MLIRMemRefDialect MLIRVectorDialect)
        metreon_enable_warnings(metreon_mosaic_tpu_support)
        add_dependencies(metreon_mlir metreon_mosaic_tpu_support)

        add_library(metreon_mosaic_tpu_lowering
            lib/MLIR/ResourceToTPUMemRef.cpp
            lib/MLIR/MetreonToMosaicTPU.cpp
            lib/MLIR/TPUPipelineLowering.cpp)
        target_link_libraries(metreon_mosaic_tpu_lowering PUBLIC
            metreon_mosaic_tpu_support metreon_drop_elaboration
            MLIRControlFlowDialect MLIRControlFlowToSCF MLIRPass MLIRTransforms)
        metreon_enable_warnings(metreon_mosaic_tpu_lowering)
        add_dependencies(metreon_mlir metreon_mosaic_tpu_lowering)
    endif()
    # Tools and import library used by the compiler's link step. metreonc itself
    # has no CUDA/HIP dependency and never initializes a GPU.
    find_package(CUDAToolkit QUIET)
    find_program(METREON_PTXAS NAMES ptxas HINTS "${CUDAToolkit_BIN_DIR}" /usr/local/cuda/bin)
    find_library(METREON_CUDA_DRIVER_LIBRARY NAMES cuda HINTS
        "${CUDAToolkit_LIBRARY_DIR}" "${CUDAToolkit_LIBRARY_DIR}/stubs" /usr/lib/wsl/lib)
    find_program(METREON_AMDGPU_LINKER NAMES ld.lld-${LLVM_VERSION_MAJOR} ld.lld
        HINTS "${LLVM_TOOLS_BINARY_DIR}" /opt/rocm/llvm/bin)
    find_library(METREON_HIP_LIBRARY NAMES amdhip64 HINTS /opt/rocm/lib /opt/rocm/lib64)
    find_file(METREON_ROCM_OCKL NAMES ockl.bc HINTS /opt/rocm/amdgcn/bitcode /opt/rocm/lib/bitcode)
    find_file(METREON_ROCM_ABI500 NAMES oclc_abi_version_500.bc HINTS /opt/rocm/amdgcn/bitcode /opt/rocm/lib/bitcode)
    configure_file(cmake/Toolchain.h.in include/metreon/CodeGen/Toolchain.h @ONLY)
endif()

add_executable(metreonc tools/metreonc.cpp)
target_link_libraries(metreonc PRIVATE metreon_frontend)
if(METREON_ENABLE_MLIR)
    target_link_libraries(metreonc PRIVATE metreon_mlir_import metreon_host_lowering metreon_gpu_lowering metreon_device_execution metreon_aot)
    target_compile_definitions(metreonc PRIVATE METREON_ENABLE_MLIR=1)
    if(METREON_ENABLE_MOSAIC_TPU)
        target_link_libraries(metreonc PRIVATE metreon_mosaic_tpu_lowering)
        target_compile_definitions(metreonc PRIVATE METREON_ENABLE_MOSAIC_TPU=1)
    endif()
    add_executable(metreon-opt tools/metreon-opt.cpp)
    target_link_libraries(metreon-opt PRIVATE metreon_dialect MLIROptLib MLIRLLVMDialect
        MLIRGPUDialect MLIRAffineDialect MLIRSCFDialect MLIRFuncDialect MLIRArithDialect MLIRUBDialect
        MLIRMemRefDialect MLIRControlFlowDialect MLIRNVVMDialect MLIRROCDLDialect)
    if(METREON_ENABLE_MOSAIC_TPU)
        target_link_libraries(metreon-opt PRIVATE metreon_mosaic_tpu_lowering MLIRVectorDialect MLIRMathDialect)
        target_compile_definitions(metreon-opt PRIVATE METREON_ENABLE_MOSAIC_TPU=1)
    endif()
    metreon_enable_warnings(metreon-opt)
endif()
metreon_enable_warnings(metreonc)

if(BUILD_TESTING)
    add_executable(metreon_structured_cfg_tests tests/StructuredControlFlowTests.cpp)
    target_link_libraries(metreon_structured_cfg_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_structured_cfg_tests)
    add_test(NAME metreon.graphir.structured_cfg COMMAND metreon_structured_cfg_tests
        ${CMAKE_CURRENT_SOURCE_DIR}/examples/loops_and_conditionals.mtr)
    set(metreon_mlir_cli_options -DMLIR_ENABLED=OFF)
    if(METREON_ENABLE_MLIR)
        add_executable(metreon_rocdl_tests tests/ROCDLLoweringTests.cpp)
        target_link_libraries(metreon_rocdl_tests PRIVATE metreon_device_execution MLIRParser)
        metreon_enable_warnings(metreon_rocdl_tests)
        set(metreon_rocdl_test_options)
        if(METREON_ROCM_OCKL AND METREON_ROCM_ABI500)
            set(metreon_rocdl_test_options codegen)
        endif()
        add_test(NAME metreon.amdgpu.rocdl COMMAND metreon_rocdl_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr ${metreon_rocdl_test_options})
        find_program(METREON_LLVM_MC NAMES llvm-mc-${LLVM_VERSION_MAJOR} llvm-mc HINTS "${LLVM_TOOLS_BINARY_DIR}")
        find_program(METREON_LLVM_READOBJ NAMES llvm-readobj-${LLVM_VERSION_MAJOR} llvm-readobj HINTS "${LLVM_TOOLS_BINARY_DIR}")
        find_program(METREON_LLVM_OBJCOPY NAMES llvm-objcopy-${LLVM_VERSION_MAJOR} llvm-objcopy HINTS "${LLVM_TOOLS_BINARY_DIR}")
        if(METREON_ROCM_OCKL AND METREON_ROCM_ABI500 AND METREON_AMDGPU_LINKER AND METREON_HIP_LIBRARY AND
           METREON_LLVM_MC AND METREON_LLVM_READOBJ AND METREON_LLVM_OBJCOPY)
            add_test(NAME metreon.amdgpu.aot.offline COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc> -DINSPECTOR=$<TARGET_FILE:metreon-opt>
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/amd
                -DMC=${METREON_LLVM_MC} -DREADOBJ=${METREON_LLVM_READOBJ} -DOBJCOPY=${METREON_LLVM_OBJCOPY}
                -DAMD_LINKER=${METREON_AMDGPU_LINKER}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/AMDGPUCliTests.cmake)
        endif()
        add_executable(metreon_drop_elaboration_tests tests/DropElaborationTests.cpp)
        target_link_libraries(metreon_drop_elaboration_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_drop_elaboration_tests)
        add_test(NAME metreon.mlir.drop_elaboration COMMAND metreon_drop_elaboration_tests)

        add_executable(metreon_static_arena_tests tests/StaticArenaPlannerTests.cpp)
        target_link_libraries(metreon_static_arena_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_static_arena_tests)
        add_test(NAME metreon.mlir.static_arena_planner COMMAND metreon_static_arena_tests)

        add_executable(metreon_rocq_memory_witness_tests tests/RocqMemoryWitnessTests.cpp)
        target_link_libraries(metreon_rocq_memory_witness_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_rocq_memory_witness_tests)
        add_test(NAME metreon.rocq.memory_safety_witness COMMAND metreon_rocq_memory_witness_tests)

        add_executable(metreon_handler_specialization_tests tests/HandlerSpecializationTests.cpp)
        target_link_libraries(metreon_handler_specialization_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_handler_specialization_tests)
        add_test(NAME metreon.eff.handler_specialization COMMAND metreon_handler_specialization_tests)

        add_executable(metreon_stdlib_effect_handlers_tests tests/StdlibEffectHandlersTests.cpp)
        target_link_libraries(metreon_stdlib_effect_handlers_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_stdlib_effect_handlers_tests)
        add_test(NAME metreon.eff.stdlib_handlers COMMAND metreon_stdlib_effect_handlers_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/stdlib/effects.mtr)

        add_executable(metreon_class2_class3_handlers_tests tests/Class2And3HandlersTests.cpp)
        target_link_libraries(metreon_class2_class3_handlers_tests PRIVATE metreon_aot metreon_host_lowering MLIRParser)
        metreon_enable_warnings(metreon_class2_class3_handlers_tests)
        add_test(NAME metreon.eff.class2_class3_handlers COMMAND metreon_class2_class3_handlers_tests)

        add_executable(metreon_cross_backend_rocq_effects_tests tests/CrossBackendAndRocqEffectsTests.cpp)
        target_link_libraries(metreon_cross_backend_rocq_effects_tests PRIVATE metreon_aot metreon_host_lowering MLIRParser)
        metreon_enable_warnings(metreon_cross_backend_rocq_effects_tests)
        add_test(NAME metreon.eff.cross_backend_and_rocq COMMAND metreon_cross_backend_rocq_effects_tests
            ${METREON_ROCQ_AUDIT_LOG})

        add_executable(metreon_host_execution_tests tests/HostExecutionTests.cpp)
        target_link_libraries(metreon_host_execution_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_host_execution_tests)
        add_test(NAME metreon.aot.host.contexts COMMAND metreon_host_execution_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)
        add_executable(metreon_device_execution_tests tests/DeviceExecutionTests.cpp)
        target_link_libraries(metreon_device_execution_tests PRIVATE metreon_device_execution MLIRParser)
        metreon_enable_warnings(metreon_device_execution_tests)
        add_test(NAME metreon.gpu.device.lowering COMMAND metreon_device_execution_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)
        add_test(NAME metreon.gpu.device.cli COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=$<TARGET_FILE:metreonc> -DINSPECTOR=$<TARGET_FILE:metreon-opt>
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/device
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/DeviceExecutionCliTests.cmake)
        if(METREON_TEST_CUDA_EXECUTION)
            add_test(NAME metreon.gpu.device.execution COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc>
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/cuda
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/AOTGPUExecutionTests.cmake)
            set_tests_properties(metreon.gpu.device.execution PROPERTIES LABELS "gpu;cuda" TIMEOUT 120)
            add_test(NAME metreon.gpu.pipeline.execution COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc>
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/workgroup_spsc_pipeline.mtr
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/cuda-pipeline
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/AOTGPUPipelineExecutionTests.cmake)
            set_tests_properties(metreon.gpu.pipeline.execution PROPERTIES LABELS "gpu;cuda" TIMEOUT 120)
            add_test(NAME metreon.gpu.lifetime.execution COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc>
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/LifetimeVectorScale.mtr
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/cuda-lifetime
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/AOTLifetimeExecutionTests.cmake)
            set_tests_properties(metreon.gpu.lifetime.execution PROPERTIES LABELS "gpu;cuda" TIMEOUT 120)
        endif()
        add_executable(metreon_gpu_lowering_tests tests/GPULoweringTests.cpp)
        target_link_libraries(metreon_gpu_lowering_tests PRIVATE metreon_gpu_lowering MLIRParser)
        metreon_enable_warnings(metreon_gpu_lowering_tests)
        add_test(NAME metreon.gpu.control_flow.import COMMAND metreon_gpu_lowering_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/GPUControlFlow.mtr)
        add_executable(metreon_gpu_mlir_verification_tests tests/GPUMLIRVerificationTests.cpp)
        target_link_libraries(metreon_gpu_mlir_verification_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_mlir_verification_tests)
        add_test(NAME metreon.gpu.mlir_verification COMMAND metreon_gpu_mlir_verification_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)
        add_executable(metreon_gpu_simt_drf_mlir_tests tests/GPUSIMTAndDRFMLIRTests.cpp)
        target_link_libraries(metreon_gpu_simt_drf_mlir_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_simt_drf_mlir_tests)
        add_test(NAME metreon.gpu.mlir_simt_drf COMMAND metreon_gpu_simt_drf_mlir_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)
        add_executable(metreon_gpu_pipeline_protocol_mlir_tests tests/GPUPipelineProtocolMLIRTests.cpp)
        target_link_libraries(metreon_gpu_pipeline_protocol_mlir_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_pipeline_protocol_mlir_tests)
        add_test(NAME metreon.gpu.mlir_pipeline_protocols COMMAND metreon_gpu_pipeline_protocol_mlir_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr)
        add_executable(metreon_gpu_ring_buffer_async_codegen_tests tests/GPURingBufferAndAsyncCodegenTests.cpp)
        target_link_libraries(metreon_gpu_ring_buffer_async_codegen_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_ring_buffer_async_codegen_tests)
        add_test(NAME metreon.gpu.ring_buffer_async_codegen COMMAND metreon_gpu_ring_buffer_async_codegen_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr)
        add_executable(metreon_gpu_pipeline_aot_regression_tests tests/GPUPipelineAOTRegressionTests.cpp)
        target_link_libraries(metreon_gpu_pipeline_aot_regression_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_pipeline_aot_regression_tests)
        add_test(NAME metreon.gpu.pipeline.aot_regression COMMAND metreon_gpu_pipeline_aot_regression_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/workgroup_spsc_pipeline.mtr)
        add_executable(metreon_host_lowering_tests tests/HostLoweringTests.cpp)
        target_link_libraries(metreon_host_lowering_tests PRIVATE metreon_host_lowering MLIRParser)
        metreon_enable_warnings(metreon_host_lowering_tests)
        add_test(NAME metreon.host.llvm.import COMMAND metreon_host_lowering_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/HostControlFlow.mtr)

        find_program(METREON_MLIR_TRANSLATE NAMES mlir-translate-${LLVM_VERSION_MAJOR} mlir-translate
            HINTS "${MLIR_INSTALL_PREFIX}/bin" "${LLVM_TOOLS_BINARY_DIR}")
        find_program(METREON_LLI NAMES lli-${LLVM_VERSION_MAJOR} lli HINTS "${LLVM_TOOLS_BINARY_DIR}")
        find_program(METREON_MLIR_OPT NAMES mlir-opt-${LLVM_VERSION_MAJOR} mlir-opt
            HINTS "${MLIR_INSTALL_PREFIX}/bin" "${LLVM_TOOLS_BINARY_DIR}")
        if(METREON_MLIR_OPT AND METREON_MLIR_TRANSLATE AND METREON_LLI)
            add_test(NAME metreon.gpu.control_flow.serial_semantics COMMAND ${CMAKE_COMMAND}
                -DEXPORTER=$<TARGET_FILE:metreon_gpu_lowering_tests>
                -DOPT=${METREON_MLIR_OPT} -DTRANSLATE=${METREON_MLIR_TRANSLATE} -DLLI=${METREON_LLI}
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/GPUControlFlow.mtr
                "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/gpu serial semantics"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GPUSerialSemanticsTests.cmake)
        endif()
        if(METREON_MLIR_TRANSLATE AND METREON_LLI)
            add_test(NAME metreon.host.llvm.execution COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc>
                -DTRANSLATE=${METREON_MLIR_TRANSLATE} -DLLI=${METREON_LLI}
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/HostControlFlow.mtr
                "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/host execution"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/HostLLVMExecutionTests.cmake)
        endif()
        add_executable(metreon_mlir_import_tests tests/MLIRImportTests.cpp)
        target_link_libraries(metreon_mlir_import_tests PRIVATE metreon_mlir_import MLIRParser)
        metreon_enable_warnings(metreon_mlir_import_tests)
        add_test(NAME metreon.mlir.import COMMAND metreon_mlir_import_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/resources.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/accumulators.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/procedures.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/kernel_variables.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/optimizations.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/loops_and_conditionals.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr)
        add_executable(metreon_mlir_resource_dialect_tests tests/MLIRResourceDialectLoweringTests.cpp)
        target_link_libraries(metreon_mlir_resource_dialect_tests PRIVATE metreon_resource_dialect_lowering)
        metreon_enable_warnings(metreon_mlir_resource_dialect_tests)
        add_test(NAME metreon.mlir.resource_dialect_lowering COMMAND metreon_mlir_resource_dialect_tests)
        add_executable(metreon_mlir_resource_soa_tests tests/MLIRResourceSoALoweringTests.cpp)
        target_link_libraries(metreon_mlir_resource_soa_tests PRIVATE metreon_resource_soa_lowering MLIRParser)
        metreon_enable_warnings(metreon_mlir_resource_soa_tests)
        add_test(NAME metreon.mlir.resource_soa_lowering COMMAND metreon_mlir_resource_soa_tests)
        add_executable(metreon_mlir_resource_scf_tests tests/MLIRResourceToSCFLoweringTests.cpp)
        target_link_libraries(metreon_mlir_resource_scf_tests PRIVATE metreon_resource_scf_lowering MLIRParser)
        metreon_enable_warnings(metreon_mlir_resource_scf_tests)
        add_test(NAME metreon.mlir.resource_scf_lowering COMMAND metreon_mlir_resource_scf_tests)
        add_executable(metreon_gpu_resource_execution_tests tests/GPUResourceExecutionTests.cpp)
        target_link_libraries(metreon_gpu_resource_execution_tests PRIVATE metreon_aot MLIRParser)
        metreon_enable_warnings(metreon_gpu_resource_execution_tests)
        add_test(NAME metreon.gpu.resource_execution COMMAND metreon_gpu_resource_execution_tests)

        add_executable(metreon_tpu_target_separation_tests tests/TPUTargetSeparationTests.cpp)
        target_link_libraries(metreon_tpu_target_separation_tests PRIVATE metreon_aot metreon_host_lowering MLIRParser)
        if(METREON_ENABLE_MOSAIC_TPU)
            target_link_libraries(metreon_tpu_target_separation_tests PRIVATE metreon_mosaic_tpu_support)
            target_compile_definitions(metreon_tpu_target_separation_tests PRIVATE METREON_ENABLE_MOSAIC_TPU=1)
        else()
            target_compile_definitions(metreon_tpu_target_separation_tests PRIVATE METREON_ENABLE_MOSAIC_TPU=0)
        endif()
        metreon_enable_warnings(metreon_tpu_target_separation_tests)
        add_test(NAME metreon.tpu.target_separation COMMAND metreon_tpu_target_separation_tests)

        find_program(METREON_FILECHECK NAMES FileCheck-${LLVM_VERSION_MAJOR} FileCheck
            HINTS "${LLVM_TOOLS_BINARY_DIR}" /usr/bin)
        if(METREON_ENABLE_MOSAIC_TPU)
            add_executable(metreon_mosaic_tpu_lowering_tests tests/MosaicTPULoweringTests.cpp)
            target_link_libraries(metreon_mosaic_tpu_lowering_tests PRIVATE
                metreon_mosaic_tpu_lowering MLIRParser)
            metreon_enable_warnings(metreon_mosaic_tpu_lowering_tests)
            add_test(NAME metreon.tpu.mosaic_lowering COMMAND metreon_mosaic_tpu_lowering_tests)

            add_executable(metreon_mosaic_tpu_pipeline_tests tests/MosaicTPUPipelineTests.cpp)
            target_link_libraries(metreon_mosaic_tpu_pipeline_tests PRIVATE
                metreon_mosaic_tpu_lowering MLIRParser MLIRPass)
            metreon_enable_warnings(metreon_mosaic_tpu_pipeline_tests)
            add_test(NAME metreon.tpu.mosaic_pipeline COMMAND metreon_mosaic_tpu_pipeline_tests
                ${CMAKE_CURRENT_SOURCE_DIR}/examples/tpu_double_buffer_gemm.mtr
                $<TARGET_FILE:metreon-opt>)
        endif()

        set(metreon_mlir_cli_options -DMLIR_ENABLED=ON -DINSPECTOR=$<TARGET_FILE:metreon-opt>)
    endif()
    set(metreon_mosaic_cli_options -DMOSAIC_TPU_ENABLED=OFF)
    if(METREON_ENABLE_MLIR AND METREON_ENABLE_MOSAIC_TPU)
        set(metreon_mosaic_cli_options
            -DMOSAIC_TPU_ENABLED=ON
            -DINSPECTOR=$<TARGET_FILE:metreon-opt>
            -DFILECHECK=${METREON_FILECHECK})
    endif()
    add_test(NAME metreon.tpu.mosaic_cli COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:metreonc>
        -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/tpu_double_buffer_gemm.mtr
        -DCHECK_FILE=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/TPUDoubleBufferGemm.filecheck
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/mosaic tpu"
        ${metreon_mosaic_cli_options}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/MosaicTPUCliTests.cmake)
    add_test(NAME metreon.mlir.cli COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:metreonc>
        -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/procedures.mtr
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/mlir output"
        ${metreon_mlir_cli_options}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/MLIRCliTests.cmake)
    add_test(NAME metreon.aot.cli COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:metreonc>
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/aot
        ${metreon_mlir_cli_options}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/AOTCliTests.cmake)
    add_test(NAME metreon.host.llvm.cli COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:metreonc>
        -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/HostControlFlow.mtr
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/host llvm"
        ${metreon_mlir_cli_options}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/HostLLVMCliTests.cmake)
    add_test(NAME metreon.gpu.control_flow.cli COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:metreonc>
        -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs/GPUControlFlow.mtr
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/gpu control flow"
        ${metreon_mlir_cli_options}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GPUControlFlowCliTests.cmake)

    add_executable(metreon_accelerator_context_tests tests/AcceleratorContextTests.cpp)
    target_link_libraries(metreon_accelerator_context_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_accelerator_context_tests)
    add_test(NAME metreon.frontend.accelerator_contexts
        COMMAND metreon_accelerator_context_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/contexts.mtr)

    add_executable(metreon_gpu_verification_profile_tests
        tests/GPUVerificationProfileTests.cpp)
    target_link_libraries(metreon_gpu_verification_profile_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_verification_profile_tests)
    add_test(NAME metreon.gpu.verification.profile
        COMMAND metreon_gpu_verification_profile_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/contexts.mtr)

    add_executable(metreon_tpu_verification_profile_tests
        tests/TPUVerificationProfileTests.cpp)
    target_link_libraries(metreon_tpu_verification_profile_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_tpu_verification_profile_tests)
    add_test(NAME metreon.tpu.verification.profile
        COMMAND metreon_tpu_verification_profile_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/contexts.mtr)

    add_executable(metreon_tpu_graphir_tests tests/TPUGraphIRTests.cpp)
    if(METREON_ENABLE_MLIR)
        target_link_libraries(metreon_tpu_graphir_tests PRIVATE metreon_mlir_import)
        target_compile_definitions(metreon_tpu_graphir_tests PRIVATE METREON_ENABLE_MLIR=1)
    else()
        target_link_libraries(metreon_tpu_graphir_tests PRIVATE metreon_frontend)
        target_compile_definitions(metreon_tpu_graphir_tests PRIVATE METREON_ENABLE_MLIR=0)
    endif()
    metreon_enable_warnings(metreon_tpu_graphir_tests)
    add_test(NAME metreon.tpu.graphir COMMAND metreon_tpu_graphir_tests)

    add_executable(metreon_tpu_verification_tests tests/TPUVerificationTests.cpp)
    if(METREON_ENABLE_MLIR)
        target_link_libraries(metreon_tpu_verification_tests PRIVATE metreon_drop_elaboration MLIRParser)
        target_compile_definitions(metreon_tpu_verification_tests PRIVATE METREON_ENABLE_MLIR=1)
    else()
        target_link_libraries(metreon_tpu_verification_tests PRIVATE metreon_frontend)
        target_compile_definitions(metreon_tpu_verification_tests PRIVATE METREON_ENABLE_MLIR=0)
    endif()
    metreon_enable_warnings(metreon_tpu_verification_tests)
    add_test(NAME metreon.tpu.verification COMMAND metreon_tpu_verification_tests)

    add_executable(metreon_gpu_behavioral_bridge_tests
        tests/GPUBehavioralBridgeTests.cpp)
    target_link_libraries(metreon_gpu_behavioral_bridge_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_behavioral_bridge_tests)
    add_test(NAME metreon.gpu.behavioral_bridge
        COMMAND metreon_gpu_behavioral_bridge_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)

    add_executable(metreon_gpu_ownership_loan_tests
        tests/GPUOwnershipAndLoanTests.cpp)
    target_link_libraries(metreon_gpu_ownership_loan_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_ownership_loan_tests)
    add_test(NAME metreon.gpu.ownership_loans
        COMMAND metreon_gpu_ownership_loan_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/procedures.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/contexts.mtr)

    add_executable(metreon_gpu_access_protocol_tests
        tests/GPUMemoryAccessProtocolTests.cpp)
    target_link_libraries(metreon_gpu_access_protocol_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_access_protocol_tests)
    add_test(NAME metreon.gpu.access_protocol
        COMMAND metreon_gpu_access_protocol_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr)

    add_executable(metreon_gpu_bounded_queue_tests
        tests/GPUBoundedQueueTests.cpp)
    target_link_libraries(metreon_gpu_bounded_queue_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_bounded_queue_tests)
    add_test(NAME metreon.gpu.bounded_queues
        COMMAND metreon_gpu_bounded_queue_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr)

    add_executable(metreon_gpu_pipeline_source_tests
        tests/GPUPipelineSourceTests.cpp)
    target_link_libraries(metreon_gpu_pipeline_source_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_pipeline_source_tests)
    add_test(NAME metreon.gpu.pipeline.source
        COMMAND metreon_gpu_pipeline_source_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/workgroup_spsc_pipeline.mtr)

    add_executable(metreon_gpu_certified_witness_tests
        tests/GPUCertifiedWitnessTests.cpp)
    target_link_libraries(metreon_gpu_certified_witness_tests
        PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_gpu_certified_witness_tests)
    add_test(NAME metreon.gpu.certified_witness_export
        COMMAND metreon_gpu_certified_witness_tests
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
            ${CMAKE_CURRENT_SOURCE_DIR}/examples/workgroup_spsc_pipeline.mtr)

    add_test(NAME metreon.gpu.rocq.witness_validator
        COMMAND ${CMAKE_COMMAND}
            -DROCQ_DIR=${METREON_ROCQ_SRC}
            -DAUDIT_LOG=${METREON_ROCQ_AUDIT_LOG}
            -DEXPORTER=$<TARGET_FILE:metreon_gpu_certified_witness_tests>
            -DVALIDATOR=${METREON_ROCQ_VALIDATOR}
            -DVECTOR_ADD=${CMAKE_CURRENT_SOURCE_DIR}/examples/vector_add.mtr
            -DWORKGROUP_SPSC=${CMAKE_CURRENT_SOURCE_DIR}/examples/workgroup_spsc_pipeline.mtr
            -DWORK_DIR=${METREON_ROCQ_TEST_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GPURocqValidatorTests.cmake)

    if(NOT METREON_ENABLE_MLIR)
        find_program(METREON_STANDALONE_TABLEGEN
            NAMES llvm-tblgen-${METREON_PINNED_LLVM_MAJOR} llvm-tblgen
            HINTS /usr/lib/llvm-${METREON_PINNED_LLVM_MAJOR}/bin)
        if(METREON_STANDALONE_TABLEGEN)
            file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/dialect")
            add_custom_command(
                OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonGPUProfiles.json"
                COMMAND "${METREON_STANDALONE_TABLEGEN}"
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/dialect"
                    -dump-json
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonGPUProfiles.td"
                    -o "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonGPUProfiles.json"
                DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonGPUProfiles.td"
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonHardwareProfiles.td"
                VERBATIM)
            add_custom_target(metreon_standalone_gpu_schemas ALL
                DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonGPUProfiles.json")
            add_test(NAME metreon.dialect.gpu_schemas
                COMMAND ${CMAKE_COMMAND}
                    -DSCHEMA_DIR=${CMAKE_CURRENT_BINARY_DIR}/dialect
                    -DTABLEGEN=${METREON_STANDALONE_TABLEGEN}
                    -DDIALECT_DIR=${CMAKE_CURRENT_SOURCE_DIR}/dialect
                    -DINPUT_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GPUProfileSchemaTests.cmake)
            add_custom_command(
                OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonTPUProfiles.json"
                COMMAND "${METREON_STANDALONE_TABLEGEN}"
                    -I "${CMAKE_CURRENT_SOURCE_DIR}/dialect"
                    -dump-json
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonTPUProfiles.td"
                    -o "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonTPUProfiles.json"
                DEPENDS
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonTPUProfiles.td"
                    "${CMAKE_CURRENT_SOURCE_DIR}/dialect/MetreonHardwareProfiles.td"
                VERBATIM)
            add_custom_target(metreon_standalone_tpu_schemas ALL
                DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/dialect/MetreonTPUProfiles.json")
            add_test(NAME metreon.dialect.tpu_schemas
                COMMAND ${CMAKE_COMMAND}
                    -DSCHEMA_DIR=${CMAKE_CURRENT_BINARY_DIR}/dialect
                    -DTABLEGEN=${METREON_STANDALONE_TABLEGEN}
                    -DDIALECT_DIR=${CMAKE_CURRENT_SOURCE_DIR}/dialect
                    -DINPUT_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/Inputs
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/TPUProfileSchemaTests.cmake)
        endif()
    endif()

    add_executable(metreon_optimization_tests tests/OptimizationTests.cpp)
    target_link_libraries(metreon_optimization_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_optimization_tests)
    add_test(NAME metreon.graphir.optimizations COMMAND metreon_optimization_tests)
    add_test(NAME metreon.graphir.optimizations.cli
        COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=$<TARGET_FILE:metreonc>
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/optimizations.mtr
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/optimizations
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/OptimizationCliTests.cmake)

    add_executable(metreon_composition_tests tests/CompositionTests.cpp)
    target_link_libraries(metreon_composition_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_composition_tests)
    add_test(NAME metreon.frontend.compositions
        COMMAND metreon_composition_tests ${CMAKE_CURRENT_SOURCE_DIR}/examples/protocols_and_pipelines.mtr)
    add_executable(metreon_control_flow_tests tests/ControlFlowTests.cpp)
    target_link_libraries(metreon_control_flow_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_control_flow_tests)
    add_test(NAME metreon.graphir.cfg COMMAND metreon_control_flow_tests)

    function(metreon_add_graphir_cli_test name input expected)
        add_test(NAME ${name}
            COMMAND ${CMAKE_COMMAND}
                -DCOMPILER=$<TARGET_FILE:metreonc>
                -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/${input}.mtr
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/${name}
                "-DEXPECTED=${expected}"
                ${ARGN}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GraphIRCliTests.cmake)
    endfunction()
    metreon_add_graphir_cli_test(metreon.frontend.pipeline.cli protocols_and_pipelines
        "graphir.pipeline.*TiledGemm")
    metreon_add_graphir_cli_test(metreon.frontend.control_flow.cli loops_and_conditionals
        "graphir.cfg.cond_br.*true.*false")
    metreon_add_graphir_cli_test(metreon.graphir.file.stdin procedures
        "graphir.cfg.procedure" -DSTDIN_INPUT=ON)
    metreon_add_graphir_cli_test(metreon.graphir.file.explicit procedures
        "graphir.cfg.procedure")
    add_test(NAME metreon.graphir.file.failures
        COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=$<TARGET_FILE:metreonc>
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/failures
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GraphIRCliFailureTests.cmake)
    add_test(NAME metreon.graphir.file.working_directory
        COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=$<TARGET_FILE:metreonc>
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/examples/procedures.mtr
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli-tests/caller directory"
            -DEXPECTED=graphir.cfg.procedure
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/GraphIRCliTests.cmake)

    add_executable(metreon_callable_tests tests/CallableTests.cpp)
    target_link_libraries(metreon_callable_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_callable_tests)
    add_test(NAME metreon.frontend.callables
        COMMAND metreon_callable_tests ${CMAKE_CURRENT_SOURCE_DIR}/examples/procedures.mtr)
    metreon_add_graphir_cli_test(metreon.frontend.procedure.cli procedures
        "graphir.call.*CopySlot::complete.*callee_kind.*transition")

    add_executable(metreon_lifetime_syntax_tests tests/LifetimeSyntaxTests.cpp)
    if(METREON_ENABLE_MLIR)
        target_link_libraries(metreon_lifetime_syntax_tests PRIVATE metreon_mlir_import)
        target_compile_definitions(metreon_lifetime_syntax_tests PRIVATE METREON_ENABLE_MLIR=1)
    else()
        target_link_libraries(metreon_lifetime_syntax_tests PRIVATE metreon_frontend)
        target_compile_definitions(metreon_lifetime_syntax_tests PRIVATE METREON_ENABLE_MLIR=0)
    endif()
    metreon_enable_warnings(metreon_lifetime_syntax_tests)
    add_test(NAME metreon.frontend.lifetimes COMMAND metreon_lifetime_syntax_tests)

    add_executable(metreon_effect_handler_tests tests/EffectHandlerTests.cpp)
    target_link_libraries(metreon_effect_handler_tests PRIVATE metreon_frontend)
    metreon_enable_warnings(metreon_effect_handler_tests)
    add_test(NAME metreon.frontend.effect_handlers COMMAND metreon_effect_handler_tests)

    add_executable(metreon_frontend_tests tests/FrontendTests.cpp)
    target_link_libraries(metreon_frontend_tests PRIVATE metreon_frontend)

    metreon_enable_warnings(metreon_frontend_tests)

    add_test(NAME metreon.frontend.unit COMMAND metreon_frontend_tests)
    metreon_add_graphir_cli_test(metreon.frontend.cli contexts
        "graphir.context_metadata.*context_key")
    metreon_add_graphir_cli_test(metreon.frontend.resource.cli resources
        "graphir.type_check.*required.*gpu_await.*result.*valid")
    metreon_add_graphir_cli_test(metreon.frontend.accumulator.cli accumulators
        "graphir.resource_state.*accumulator.*device")
    metreon_add_graphir_cli_test(metreon.frontend.kernel.cli kernel_variables
        "graphir.variable_decl.*initializer.kind.*infinity")
endif()
