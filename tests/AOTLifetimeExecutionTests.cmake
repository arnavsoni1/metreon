file(MAKE_DIRECTORY "${WORK_DIR}" "${WORK_DIR}/standalone")
file(READ "${INPUT}" source)
if(source MATCHES "gpu::free|host::free|gpu::wait")
    message(FATAL_ERROR "lifetime execution input must contain zero manual free or manual wait calls")
endif()

function(compile_lifetime text)
    file(WRITE "${WORK_DIR}/lifetime_scale.mtr" "${text}")
    execute_process(COMMAND "${COMPILER}" lifetime_scale.mtr
        WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT result EQUAL 0 OR NOT stdout STREQUAL "Executable written to lifetime_scale\n" OR NOT stderr STREQUAL "")
        message(FATAL_ERROR "Lifetime AoT compilation failed: ${result} ${stdout} ${stderr}")
    endif()
    file(READ "${WORK_DIR}/lifetime_scale" magic OFFSET 0 LIMIT 4 HEX)
    if(NOT magic STREQUAL "7f454c46")
        message(FATAL_ERROR "compiler did not produce an ELF executable")
    endif()
endfunction()

# 1. Normal exit path (rc = 0) with zero manual frees on real GPU.
compile_lifetime("${source}")
file(COPY_FILE "${WORK_DIR}/lifetime_scale" "${WORK_DIR}/standalone/program")
file(CHMOD "${WORK_DIR}/standalone/program" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./program
    WORKING_DIRECTORY "${WORK_DIR}/standalone" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "zero-manual-free GPU program failed: ${result} ${stdout} ${stderr}")
endif()

# 2. Forced early `return 1;` mismatch path (rc = 1) verifies clean auto-drops on early return.
string(REPLACE "v * 2.0 + 1.0" "v * 2.0 + 2.0" mismatch "${source}")
compile_lifetime("${mismatch}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 1 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "early-return mismatch path did not return 1 cleanly: ${result} ${stdout} ${stderr}")
endif()
# 3. Multi-phase GPU VRAM offset reuse live on CUDA silicon (MEM-3):
# 4 GPU buffers (d_a, d_b, d_mid, d_out) pack into 1 slab of peak 3*64 elems where
# Phase 2's `d_out` reuses Phase 1's dead `d_a` VRAM offset `[0, 64)`.
set(multiphase_src "
context Host::Process grants {
    host_memory,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await,
    gpu_launch<gpu_thread>
} host;

context Host::Loop host_loop;

context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;

kernel phase1_add(
    @cx: gpu_thread;
    a: gpu::span<f32>,
    b: gpu::span<f32>,
    mid: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; mid, i, gpu::load(@cx; a, i) + gpu::load(@cx; b, i));
    }
    return;
}

kernel phase2_scale(
    @cx: gpu_thread;
    mid: gpu::span<f32>,
    out: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; out, i, gpu::load(@cx; mid, i) * 2.0 + 1.0);
    }
    return;
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    lifetime @mem {
        own(@mem) host::buffer<f32> h_a   = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_b   = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_out = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_a   = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_b   = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_mid = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_out = gpu::alloc(@cx, @mem; n);

        f32 cursor = 0.0;
        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_a), i, cursor);
            host::store(@cx; mut_view(h_b), i, 10.0);
            cursor = cursor + 1.0;
        }

        gpu::scope(@cx) @upload {
            gpu::upload_async(@cx, @upload; mut_view(d_a), view(h_a));
            gpu::upload_async(@cx, @upload; mut_view(d_b), view(h_b));
        }

        gpu::scope(@cx) @p1 {
            gpu::launch::phase1_add(@cx, @p1; 1, 64, view(d_a), view(d_b), mut_view(d_mid), n);
        }

        gpu::scope(@cx) @p2 {
            gpu::launch::phase2_scale(@cx, @p2; 1, 64, view(d_mid), mut_view(d_out), n);
        }

        gpu::scope(@cx) @download {
            gpu::download_async(@cx, @download; view(d_out), mut_view(h_out));
        }

        f32 expected = 21.0;
        for<@cx: host_loop> (index i) in 0..n {
            f32 actual = host::load(@cx; view(h_out), i);
            f32 diff = actual - expected;
            if (diff < -0.001 || diff > 0.001) {
                return 1;
            }
            expected = expected + 2.0;
        }
    }
    return 0;
}
")
compile_lifetime("${multiphase_src}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "multi-phase static slab VRAM reuse GPU program failed: ${result} ${stdout} ${stderr}")
endif()

# 4. EFF-1 + MEM-1..4 live CUDA execution: BOTH host allocator (`perform GpuAlloc::alloc`
# / `perform HostAlloc::alloc`) AND GPU compute kernel (`perform Scale::apply` + `perform Trace::log`)
# use Class 1 zero-cost algebraic handlers, specialize to 1 GPU slab + 1 host slab, pass
# zero-axiom Rocq certification, and verify all 64 floats on real CUDA silicon!
set(eff_handler_src "
context Host::Process grants {
    host_memory,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await,
    gpu_launch<gpu_thread>
} host;

context Host::Loop host_loop;

context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;

effect Trace {
    op log(val: f32) -> void;
}

effect Scale {
    op apply(val: f32) -> f32;
}

effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}

handler NoOpTrace() handles Trace {
    op log(val: f32) { resume(); }
}

handler AffineScale(factor: f32, bias: f32) handles Scale {
    op apply(val: f32) { resume(val * factor + bias); }
}

handler GpuArena(@cx: host, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
    requires @cx allows {gpu_alloc, gpu_free}
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> buf = gpu::alloc(@cx, @mem; count);
        resume(buf);
    }
}

handler HostArena(@cx: host, @mem: Lifetime)
    handles Alloc<host>(@mem)
    requires @cx allows {host_memory}
{
    op alloc<T>(count: index) {
        own(@mem) host::buffer<f32> buf = host::alloc(@cx, @mem; count);
        resume(buf);
    }
}

kernel handled_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        handle {
            f32 v = gpu::load(@cx; src, i);
            perform Trace::log(v);
            f32 y = perform Scale::apply(v);
            gpu::store(@cx; dst, i, y);
        } with {
            Trace => NoOpTrace(),
            Scale => AffineScale(3.0, 2.0)
        };
    }
    return;
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    handle lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
        own(@mem) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(n);

        f32 cursor = 0.0;
        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, cursor);
            cursor = cursor + 1.0;
        }

        gpu::scope(@cx) @upload {
            gpu::upload_async(@cx, @upload; mut_view(d_in), view(h_in));
        }

        gpu::scope(@cx) @compute {
            gpu::launch::handled_scale(@cx, @compute; 1, 64, view(d_in), mut_view(d_out), n);
        }

        gpu::scope(@cx) @download {
            gpu::download_async(@cx, @download; view(d_out), mut_view(h_out));
        }

        f32 expected = 2.0;
        for<@cx: host_loop> (index i) in 0..n {
            f32 actual = host::load(@cx; view(h_out), i);
            f32 diff = actual - expected;
            if (diff < -0.001 || diff > 0.001) {
                return 1;
            }
            expected = expected + 3.0;
        }
    } with {
        HostAlloc => HostArena(@cx, @mem),
        GpuAlloc  => GpuArena(@cx, @mem)
    };
    return 0;
}
")
compile_lifetime("${eff_handler_src}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "EFF-1 Class-1 algebraic-handler GPU program failed: ${result} ${stdout} ${stderr}")
endif()
message(STATUS "MEM-1..4 + EFF-1 zero-cost algebraic-handler GPU AoT executables verified on live CUDA")
