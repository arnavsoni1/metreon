file(MAKE_DIRECTORY "${WORK_DIR}")

# 1. Verify zero `Admitted` or unproven axioms in Rocq proofs and AxiomAudit output.
file(GLOB_RECURSE rocq_sources "${ROCQ_DIR}/*.v")
foreach(vfile ${rocq_sources})
    file(READ "${vfile}" text)
    if(text MATCHES "Admitted\\." OR text MATCHES "(^|\n)[ \t]*Axiom[ \t]+" OR text MATCHES "(^|\n)[ \t]*Parameter[ \t]+")
        message(FATAL_ERROR "Forbidden axiom or Admitted found in ${vfile}")
    endif()
endforeach()

file(READ "${AUDIT_LOG}" audit_text)
if(NOT audit_text MATCHES "Closed under the global context")
    message(FATAL_ERROR "AxiomAudit did not report closed theorems: ${audit_text}")
endif()
if(audit_text MATCHES "Axioms:")
    message(FATAL_ERROR "AxiomAudit reported unproven axioms:\n${audit_text}")
endif()

# 2. Export real compiler-generated positive & negative GPU witnesses.
execute_process(
    COMMAND "${EXPORTER}" "${VECTOR_ADD}" "${WORKGROUP_SPSC}" --export-dir "${WORK_DIR}"
    RESULT_VARIABLE exp_res OUTPUT_VARIABLE exp_out ERROR_VARIABLE exp_err)
if(NOT exp_res EQUAL 0)
    message(FATAL_ERROR "Certified witness export failed: ${exp_out} ${exp_err}")
endif()

# 3. Run extracted Rocq/OCaml validator on all positive witnesses (must certify!).
foreach(pos pos_vector_add pos_workgroup_spsc pos_seeded_cycle pos_async_loan)
    execute_process(
        COMMAND "${VALIDATOR}" "${WORK_DIR}/${pos}.sexp"
        RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT res EQUAL 0 OR NOT out MATCHES "status=rocq-certified")
        message(FATAL_ERROR "Extracted Rocq validator rejected positive witness ${pos}: res=${res} out=${out} err=${err}")
    endif()
    message(STATUS "Rocq validator certified ${pos}: ${out}")
endforeach()

# 4. Run extracted Rocq/OCaml validator on all injected negative witnesses (must reject!).
set(neg_cases
    "neg_context_wrong_launch:context=false"
    "neg_context_pre_wait_loan:context=false"
    "neg_simt_divergent_barrier:simt=false"
    "neg_drf_unsync_ww_race:drf=false"
    "neg_queue_credit_violation:queues=false"
    "neg_queue_relaxed_pub:queues=false"
    "neg_translation_sext_abi:translation=false"
)
foreach(entry ${neg_cases})
    string(REPLACE ":" ";" pair "${entry}")
    list(GET pair 0 name)
    list(GET pair 1 expected)
    execute_process(
        COMMAND "${VALIDATOR}" "${WORK_DIR}/${name}.sexp"
        RESULT_VARIABLE res OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(res EQUAL 0 OR NOT out MATCHES "${expected}" OR NOT out MATCHES "status=rejected")
        message(FATAL_ERROR "Extracted Rocq validator failed to reject ${name} (expected ${expected}): res=${res} out=${out} err=${err}")
    endif()
    message(STATUS "Rocq validator rejected ${name}: ${out}")
endforeach()
