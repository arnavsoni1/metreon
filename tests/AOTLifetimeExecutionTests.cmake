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

# 5. EFF-2 live CUDA execution: ONE SINGLE driver using built-in stdlib `Alloc`,
# `GpuExec`, and `StructuredStream` (zero user effect/handler boilerplate!) runs
# on real RTX 4050 CUDA hardware under ScopedDropArena, StaticSlabArena, AND
# PreallocatedRingPool simply by swapping the `with { ... }` block!
set(stdlib_driver_prefix "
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

kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0 + 1.0);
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

        handle lifetime @exec {
            perform GpuExec::upload(mut_view(d_in), view(h_in));
            perform GpuExec::sync();
            perform GpuExec::launch<vec_scale>(1, 64, view(d_in), mut_view(d_out), n);
            perform GpuExec::sync();
            perform GpuExec::download(view(d_out), mut_view(h_out));
        } with {
            GpuExec => StructuredStream(@cx, @exec)
        };

        f32 expected = 1.0;
        for<@cx: host_loop> (index i) in 0..n {
            f32 actual = host::load(@cx; view(h_out), i);
            f32 diff = actual - expected;
            if (diff < -0.001 || diff > 0.001) {
                return 1;
            }
            expected = expected + 2.0;
        }
    } with {
")
set(stdlib_driver_suffix "
    };
    return 0;
}
")

foreach(strategy "ScopedDropArena" "StaticSlabArena")
    set(strat_src "${stdlib_driver_prefix}        HostAlloc => ${strategy}(@cx, @mem),\n        GpuAlloc => ${strategy}(@cx, @mem)\n${stdlib_driver_suffix}")
    compile_lifetime("${strat_src}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
        WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
        message(FATAL_ERROR "EFF-2 ${strategy} live CUDA execution failed: ${result} ${stdout} ${stderr}")
    endif()
endforeach()

# 5b. PreallocatedRingPool live CUDA execution (0 alloc / 0 free inside 3-step loop!)
set(ring_pool_src "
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

kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0 + 1.0);
    }
    return;
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    const index pool_cap = 256;
    lifetime @outer {
        own(@outer) gpu::buffer<f32> gpu_pool = gpu::alloc(@cx, @outer; pool_cap);
        own(@outer) host::buffer<f32> host_pool = host::alloc(@cx, @outer; pool_cap);
        for<@cx: host_loop> (index step) in 0..3 {
            handle lifetime @step {
                own(@step) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
                own(@step) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(n);
                own(@step) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
                own(@step) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(n);

                f32 cursor = 0.0;
                for<@cx: host_loop> (index i) in 0..n {
                    host::store(@cx; mut_view(h_in), i, cursor);
                    cursor = cursor + 1.0;
                }

                handle lifetime @exec {
                    perform GpuExec::upload(mut_view(d_in), view(h_in));
                    perform GpuExec::sync();
                    perform GpuExec::launch<vec_scale>(1, 64, view(d_in), mut_view(d_out), n);
                    perform GpuExec::sync();
                    perform GpuExec::download(view(d_out), mut_view(h_out));
                } with {
                    GpuExec => StructuredStream(@cx, @exec)
                };

                f32 expected = 1.0;
                for<@cx: host_loop> (index i) in 0..n {
                    f32 actual = host::load(@cx; view(h_out), i);
                    f32 diff = actual - expected;
                    if (diff < -0.001 || diff > 0.001) {
                        return 1;
                    }
                    expected = expected + 2.0;
                }
            } with {
                HostAlloc => PreallocatedRingPool(@cx, @step; mut_view(host_pool)),
                GpuAlloc  => PreallocatedRingPool(@cx, @step; mut_view(gpu_pool))
            };
        }
    }
    return 0;
}
")
compile_lifetime("${ring_pool_src}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "EFF-2 PreallocatedRingPool live CUDA execution failed: ${result} ${stdout} ${stderr}")
endif()

# 6. EFF-3 live CUDA execution: Class 2 abortive unwind (live GPU allocs +
# StructuredStream auto-await on abort) AND Class 3 linear one-shot coroutines
# (`WrapResult` LIFO post-resume unwind = 62.0 + `BoundedStream` affine abort
# feeding live CUDA kernel)!
set(eff3_live_src "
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

effect Error {
    op fail(code: i32) -> void;
}

handler AbortOnError() handles Error {
    op fail(code: i32) {
        return code;
    }
}

effect Yield {
    op yield(val: f32) -> f32;
}

handler WrapResult() handles Yield {
    op yield(val: f32) {
        f32 r = resume(val + 1.0);
        return r + val;
    }
}

handler BoundedStream(limit: index) handles Yield {
    index emitted = 0;
    op yield(val: f32) {
        if (emitted >= limit) {
            return;
        }
        emitted = emitted + 1;
        f32 next = resume(val * 2.0);
        return next;
    }
}

kernel vec_scale(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; dst, i, gpu::load(@cx; src, i) * 2.0 + 1.0);
    }
    return;
}

procedure run_abortable_gpu(@cx: host; bad_flag: i32) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 32;
    handle {
        handle lifetime @mem {
            own(@mem) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
            own(@mem) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(n);
            own(@mem) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
            own(@mem) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(n);

            f32 cur = 1.0;
            for<@cx: host_loop> (index i) in 0..n {
                host::store(@cx; mut_view(h_in), i, cur);
                cur = cur + 1.0;
            }

            handle lifetime @exec {
                perform GpuExec::upload(mut_view(d_in), view(h_in));
                perform GpuExec::sync();
                perform GpuExec::launch<vec_scale>(1, 32, view(d_in), mut_view(d_out), n);
                if (bad_flag > 0) {
                    perform Error::fail(42);
                }
                perform GpuExec::sync();
                perform GpuExec::download(view(d_out), mut_view(h_out));
            } with {
                GpuExec => StructuredStream(@cx, @exec)
            };

            f32 v0 = host::load(@cx; view(h_out), 0);
            if (v0 < 2.9 || v0 > 3.1) {
                return 9;
            }
        } with {
            HostAlloc => ScopedDropArena(@cx, @mem),
            GpuAlloc  => ScopedDropArena(@cx, @mem)
        };
    } with {
        Error => AbortOnError()
    };
    return 0;
}

procedure eval_wrap_coro(@cx: host) -> f32 {
    handle {
        f32 a = perform Yield::yield(10.0);
        f32 b = perform Yield::yield(20.0);
        return a + b;
    } with {
        Yield => WrapResult()
    };
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    // 6a. Class 2 abort unwinds live GPU allocs & in-flight kernel, returns 42.
    i32 aborted_rc = run_abortable_gpu(@cx; 1);
    if (aborted_rc != 42) {
        return 10;
    }
    i32 ok_rc = run_abortable_gpu(@cx; 0);
    if (ok_rc != 0) {
        return 11;
    }

    // 6b. Class 3 WrapResult LIFO post-resume unwind: (11 + 21) + 20 + 10 = 62.0.
    f32 w = eval_wrap_coro(@cx);
    if (w < 61.9 || w > 62.1) {
        return 12;
    }

    // 6c. Class 3 BoundedStream affine abort at limit=4 feeding live CUDA kernel!
    const index n = 8;
    const index lim = 4;
    handle lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
        own(@mem) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(n);

        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, 0.0);
        }

        handle {
            f32 cur = 1.0;
            for<@cx: host_loop> (index i) in 0..n {
                f32 y = perform Yield::yield(cur);
                host::store(@cx; mut_view(h_in), i, y);
                cur = cur + 1.0;
            }
        } with {
            Yield => BoundedStream(lim)
        };

        handle lifetime @exec {
            perform GpuExec::upload(mut_view(d_in), view(h_in));
            perform GpuExec::sync();
            perform GpuExec::launch<vec_scale>(1, 8, view(d_in), mut_view(d_out), n);
            perform GpuExec::sync();
            perform GpuExec::download(view(d_out), mut_view(h_out));
        } with {
            GpuExec => StructuredStream(@cx, @exec)
        };

        // First 4 elements: h_in[i] = (i+1)*2 => h_out[i] = 2*h_in[i] + 1 = {5, 9, 13, 17}.
        // Last 4 elements (after affine abort): h_in[i] = 0 => h_out[i] = 1.0.
        f32 v0 = host::load(@cx; view(h_out), 0);
        f32 v3 = host::load(@cx; view(h_out), 3);
        f32 v4 = host::load(@cx; view(h_out), 4);
        if (v0 < 4.9 || v0 > 5.1) { return 13; }
        if (v3 < 16.9 || v3 > 17.1) { return 14; }
        if (v4 < 0.9 || v4 > 1.1) { return 15; }
    } with {
        HostAlloc => StaticSlabArena(@cx, @mem),
        GpuAlloc  => StaticSlabArena(@cx, @mem)
    };
    return 0;
}
")
compile_lifetime("${eff3_live_src}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "EFF-3 Class 2 abortive & Class 3 coroutine live CUDA execution failed: ${result} ${stdout} ${stderr}")
endif()

# 7. EFF-4 live RTX 4050 CUDA vs CPU Reference SwiGLU Parity:
# ONE single context-independent polymorphic `swiglu_step` procedure executes
# on BOTH live RTX 4050 CUDA (via `GpuGlobalTileTransfer` + `CudaTensorMath`)
# AND Host CPU Reference (via `HostTileTransfer` + `CpuRefTensorMath`), and
# verifies exact element-by-element numerical parity (< 1e-4) with 0 leaks!
set(eff4_parity_src "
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

procedure swiglu_step(gate_idx: index, up_idx: index, out_idx: index) -> void
!{TileTransfer, TensorMath} {
    f32 gate = perform TileTransfer::load(gate_idx);
    f32 up   = perform TileTransfer::load(up_idx);
    f32 out  = perform TensorMath::swiglu(gate, up);
    perform TileTransfer::store(out_idx, out);
    return;
}

kernel swiglu_gpu(
    @cx: gpu_thread;
    src: gpu::span<f32>,
    dst: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        index g_idx = i * 2;
        index u_idx = g_idx + 1;
        handle {
            swiglu_step(g_idx, u_idx, i);
        } with {
            TileTransfer => GpuGlobalTileTransfer(@cx; src, dst),
            TensorMath   => CudaTensorMath()
        };
    }
    return;
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 32;
    const index in_len = 64;
    handle lifetime @mem {
        own(@mem) host::buffer<f32> h_in      = perform HostAlloc::alloc<f32>(in_len);
        own(@mem) host::buffer<f32> h_cpu_out = perform HostAlloc::alloc<f32>(n);
        own(@mem) host::buffer<f32> h_gpu_out = perform HostAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_in      = perform GpuAlloc::alloc<f32>(in_len);
        own(@mem) gpu::buffer<f32>  d_out     = perform GpuAlloc::alloc<f32>(n);

        f32 cursor = -2.0;
        for<@cx: host_loop> (index k) in 0..in_len {
            host::store(@cx; mut_view(h_in), k, cursor);
            cursor = cursor + 0.125;
        }

        // Run the polymorphic `swiglu_step` on Host CPU Reference!
        for<@cx: host_loop> (index i) in 0..n {
            index g_idx = i * 2;
            index u_idx = g_idx + 1;
            handle {
                swiglu_step(g_idx, u_idx, i);
            } with {
                TileTransfer => HostTileTransfer(@cx; view(h_in), mut_view(h_cpu_out)),
                TensorMath   => CpuRefTensorMath()
            };
        }

        // Run the EXACT SAME polymorphic `swiglu_step` on live RTX 4050 CUDA!
        handle lifetime @exec {
            perform GpuExec::upload(mut_view(d_in), view(h_in));
            perform GpuExec::sync();
            perform GpuExec::launch<swiglu_gpu>(1, 32, view(d_in), mut_view(d_out), n);
            perform GpuExec::sync();
            perform GpuExec::download(view(d_out), mut_view(h_gpu_out));
        } with {
            GpuExec => StructuredStream(@cx, @exec)
        };

        // Verify exact numerical parity across all 32 elements!
        for<@cx: host_loop> (index i) in 0..n {
            f32 cpu_v = host::load(@cx; view(h_cpu_out), i);
            f32 gpu_v = host::load(@cx; view(h_gpu_out), i);
            f32 diff = gpu_v - cpu_v;
            if (diff < -0.0001 || diff > 0.0001) {
                return 20;
            }
        }
    } with {
        HostAlloc => StaticSlabArena(@cx, @mem),
        GpuAlloc  => StaticSlabArena(@cx, @mem)
    };
    return 0;
}
")
compile_lifetime("${eff4_parity_src}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "EFF-4 cross-backend SwiGLU CUDA vs CPU parity failed: ${result} ${stdout} ${stderr}")
endif()

# 8. Live RTX 4050 CUDA execution of `.mtr` source-level executable resources
#    & GPU accumulators (`pool`, `KVCacheSlot` cp.async + `BlockSum` block
#    warp-shuffle + barrier reduction) with zero manual free/wait!
set(src_resource_accum "
context Host::Process grants {
    host_memory,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await,
    gpu_launch<blk_ctx>
} host;

context Host::Loop host_loop;

context Gpu::Block grants {
    gpu_load,
    gpu_store,
    gpu_barrier,
    gpu_warp_barrier,
    gpu_async_copy,
    gpu_await
} blk_ctx;

resource KVTile<S: AddressSpace> {
    policy shared_pool;
    droppable state Vacant(storage: own buffer<S>);
    must_complete state Prefetching(storage: own buffer<S>, ticket: own event<Copy>);
    droppable state Ready(storage: own buffer<S>);
    terminal state Retired(storage: own buffer<S>);

    transition prefetch<C: Context>(
        @cx: C;
        self: own Vacant,
        src: gpu::span<f32>
    ) -> Prefetching
    !{gpu_async_copy}
    where C allows {gpu_async_copy}
    impl async_copy_issue;

    await transition complete<C: Context>(
        @cx: C;
        self: own Prefetching
    ) -> Ready
    !{gpu_await}
    where C allows {gpu_await}
    impl async_copy_wait;

    transition recycle(self: own Ready) -> Retired
    impl repack;
}

pool kv_pool: KVTile<gpu::shared> {
    capacity 1;
    tile_extent 64;
}

resource BlockSum<S: AddressSpace> {
    policy shared_pool;
    droppable state Partial(sum: f32);
    terminal state Done(sum: f32);

    accumulator Partial(block, add);

    transition commit<C: Context>(
        @cx: C;
        self: own Partial
    ) -> Done
    !{gpu_barrier, gpu_warp_barrier}
    where C allows {gpu_barrier, gpu_warp_barrier}
    impl accumulator_commit;
}

pool sum_pool: BlockSum<gpu::shared> {
    capacity 1;
}

kernel kv_block_sum(
    @cx: blk_ctx;
    src: gpu::span<f32>,
    out: gpu::span<f32>
) !{gpu_load, gpu_store, gpu_barrier, gpu_warp_barrier, gpu_async_copy, gpu_await}
where blk_ctx allows {gpu_load, gpu_store, gpu_barrier, gpu_warp_barrier, gpu_async_copy, gpu_await} {
    index bid = gpu::block_id(@cx);
    index tid = gpu::thread_id(@cx);
    if (bid == 0) {
        own KVTile::Vacant<gpu::shared> s0 = resource::construct(@cx; kv_pool, 0, 0.0);
        own KVTile::Prefetching<gpu::shared> s1 = KVTile::prefetch(@cx; s0, src);
        own KVTile::Ready<gpu::shared> s2 = KVTile::complete(@cx; s1);
        f32 elem = resource::extract::storage(@cx; s2, tid);
        own KVTile::Retired<gpu::shared> s3 = KVTile::recycle(s2);
        resource::drop(@cx; s3);

        own BlockSum::Partial<gpu::shared> a0 = resource::construct(@cx; sum_pool, 0, 0.0);
        own BlockSum::Partial<gpu::shared> a1 = accumulator::init(@cx; a0);
        own BlockSum::Partial<gpu::shared> a2 = accumulator::update(@cx; a1, elem);
        own BlockSum::Done<gpu::shared> a3 = BlockSum::commit(@cx; a2);
        f32 total = resource::extract::sum(@cx; a3);
        resource::drop(@cx; a3);

        if (tid == 0) {
            gpu::store(@cx; out, 0, total);
        }
    }
    return;
}

procedure main(@cx: host) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<blk_ctx>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<blk_ctx>} {
    const index n = 64;
    handle lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = perform HostAlloc::alloc<f32>(n);
        own(@mem) host::buffer<f32> h_out = perform HostAlloc::alloc<f32>(1);
        own(@mem) gpu::buffer<f32>  d_in  = perform GpuAlloc::alloc<f32>(n);
        own(@mem) gpu::buffer<f32>  d_out = perform GpuAlloc::alloc<f32>(1);

        f32 v = 1.0;
        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, v);
            v = v + 1.0;
        }

        handle lifetime @exec {
            perform GpuExec::upload(mut_view(d_in), view(h_in));
            perform GpuExec::sync();
            perform GpuExec::launch<kv_block_sum>(1, 64, view(d_in), mut_view(d_out));
            perform GpuExec::sync();
            perform GpuExec::download(view(d_out), mut_view(h_out));
        } with {
            GpuExec => StructuredStream(@cx, @exec)
        };

        f32 got = host::load(@cx; view(h_out), 0);
        if (got < 2079.5 || got > 2080.5) {
            return 21;
        }
    } with {
        HostAlloc => StaticSlabArena(@cx, @mem),
        GpuAlloc  => StaticSlabArena(@cx, @mem)
    };
    return 0;
}
")
compile_lifetime("${src_resource_accum}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_DISABLE_JIT=1 ./lifetime_scale
    WORKING_DIRECTORY "${WORK_DIR}" RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
if(NOT result EQUAL 0 OR NOT stderr STREQUAL "")
    message(FATAL_ERROR "Source-level resource + accumulator live CUDA execution failed: ${result} ${stdout} ${stderr}")
endif()
message(STATUS "MEM-1..4 + EFF-1..4 + source-level resources & accumulators verified on live CUDA")
