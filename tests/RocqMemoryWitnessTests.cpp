#include "metreon/GraphIR/Lowering.h"
#include "metreon/MLIR/Dialect.h"
#include "metreon/MLIR/HostExecution.h"
#include "metreon/MLIR/MemorySafetyWitness.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Verification/CertifiedWitness.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::graphir::Module parseAndLower(const std::string &source) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  return metreon::graphir::lowerModule(ast, "rocq-memory-witness-test.mtr");
}

const char *kHeader = R"(
context Host::Process grants {
    host_memory,
    host_io,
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
        f32 v = gpu::load(@cx; src, i);
        gpu::store(@cx; dst, i, v * 2.0 + 1.0);
    }
    return;
}

kernel phase12_attn(
    @cx: gpu_thread;
    q_last: gpu::span<f32>,
    k_cache: gpu::span<f32>,
    v_cache: gpu::span<f32>,
    hidden: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        f32 v = gpu::load(@cx; q_last, i) + gpu::load(@cx; k_cache, i) + gpu::load(@cx; v_cache, i);
        gpu::store(@cx; hidden, i, v);
    }
    return;
}

kernel phase3_lm_head(
    @cx: gpu_thread;
    hidden: gpu::span<f32>,
    logits: gpu::span<f32>,
    n: index
) !{gpu_load, gpu_store}
where gpu_thread allows {gpu_load, gpu_store} {
    index i = gpu::global_id(@cx);
    if (i < n) {
        gpu::store(@cx; logits, i, gpu::load(@cx; hidden, i));
    }
    return;
}
)";

// Positive Test 1: Multi-phase SLM static slab arena (`5*n -> 4*n`) certified by Rocq.
void testRocqCertifiesMultiPhaseSlmSlab() {
  const std::string source = std::string(kHeader) + R"(
procedure slm_phases(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>}
where host allows {gpu_alloc, gpu_free, gpu_await, gpu_launch<gpu_thread>} {
    lifetime @mem {
        own(@mem) gpu::buffer<f32> d_q_last  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_k_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_v_cache = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_hidden  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_logits  = gpu::alloc(@cx, @mem; n);

        gpu::scope(@cx) @phase12 {
            gpu::launch::phase12_attn(
                @cx, @phase12; 1, 64,
                view(d_q_last), view(d_k_cache), view(d_v_cache),
                mut_view(d_hidden), n
            );
        }

        gpu::scope(@cx) @phase3 {
            gpu::launch::phase3_lm_head(
                @cx, @phase3; 1, 64,
                view(d_hidden), mut_view(d_logits), n
            );
        }
    }
    return 0;
}
)";
  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(mod), "importHostExecution failed on slm_phases");

  const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
  check(res.certified,
        "Rocq validator rejected valid multi-phase SLM static slab: " +
            res.validatorOutput + "\nWitness:\n" + res.witness);
}

// Positive Test 2: Constant Host + GPU slabs with early `return 1`, loop-local
// break/continue drops, and factory ownership transfers all certified by Rocq!
void testRocqCertifiesComplexControlFlowAndBudgets() {
  const std::string source = std::string(kHeader) + R"(
procedure make_gpu(@cx: host, @m: Lifetime; n: index) -> own(@m) gpu::buffer<f32>
!{gpu_alloc}
where host allows {gpu_alloc} {
    own(@m) gpu::buffer<f32> buf = gpu::alloc(@cx, @m; n);
    return buf;
}

procedure consume_gpu(@cx: host, @m: Lifetime; b: own(@m) gpu::buffer<f32>) -> void
!{gpu_free}
where host allows {gpu_free} {
    return;
}

procedure driver(@cx: host; flag: i32) -> i32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    lifetime @mem {
        own(@mem) host::buffer<f32> h_in  = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_out = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_in  = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32>  d_out = gpu::alloc(@cx, @mem; n);

        for<@cx: host_loop> (index i) in 0..n {
            host::store(@cx; mut_view(h_in), i, 2.0);
        }

        gpu::scope(@cx) @upload {
            gpu::upload_async(@cx, @upload; mut_view(d_in), view(h_in));
        }

        gpu::scope(@cx) @compute {
            gpu::launch::vec_scale(@cx, @compute; 1, 64, view(d_in), mut_view(d_out), n);
        }

        gpu::scope(@cx) @download {
            gpu::download_async(@cx, @download; view(d_out), mut_view(h_out));
        }

        if (flag != 0) {
            return 1;
        }
    }

    for<@cx: host_loop> (index iter) in 0..4 {
        lifetime @iter_mem {
            own(@iter_mem) gpu::buffer<f32> tmp = make_gpu(@cx, @iter_mem; n);
            if (iter == 1) {
                continue;
            }
            if (iter == 2) {
                consume_gpu(@cx, @iter_mem; tmp);
                break;
            }
        }
    }
    return 0;
}
)";
  const auto graph = parseAndLower(source);
  mlir::MLIRContext ctx;
  auto mod = metreon::importHostExecution(graph, ctx);
  check(mlir::succeeded(mod), "importHostExecution failed on complex driver");

  // Exact budgets (512B GPU slab, 256B host slab) must certify.
  const auto resOk = metreon::certifyMLIRMemoryWithRocq(**mod, 512, 256);
  check(resOk.certified,
        "Rocq validator rejected valid complex CFG + exact budget witness: " +
            resOk.validatorOutput + "\nWitness:\n" + resOk.witness);

  // Tight GPU budget (256B on a 512B GPU slab) MUST be rejected by Rocq (`slabs=false`).
  const auto resOverBudget = metreon::certifyMLIRMemoryWithRocq(**mod, 256, 256);
  check(!resOverBudget.certified &&
            resOverBudget.validatorOutput.find("slabs=false") != std::string::npos,
        "Rocq validator failed to reject over-budget GPU slab: " +
            resOverBudget.validatorOutput);
}

// Negative Tests: Tampered MLIR and tampered raw witnesses MUST be rejected by Rocq!
void testRocqRejectsAllTamperedWitnesses() {
  const std::string baseSource = std::string(kHeader) + R"(
procedure two_bufs(@cx: host) -> f32
!{host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_free, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    const index n = 64;
    f32 out = 0.0;
    lifetime @mem {
        own(@mem) host::buffer<f32> h = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_a = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_b = gpu::alloc(@cx, @mem; n);
        gpu::scope(@cx) @up {
            gpu::upload_async(@cx, @up; mut_view(d_a), view(h));
        }
        gpu::scope(@cx) @exec {
            gpu::launch::vec_scale(@cx, @exec; 1, 64, view(d_a), mut_view(d_b), n);
        }
        out = host::load(@cx; view(h), 0);
    }
    return out;
}
)";
  const auto graph = parseAndLower(baseSource);

  // Baseline MUST certify.
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    check(mlir::succeeded(mod), "baseline two_bufs failed");
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(res.certified, "baseline two_bufs failed Rocq certification: " + res.validatorOutput);
  }

  // Neg 1: Missing drop (memory leak) -> Rocq rejects (`cfg=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    mlir::Operation *drop = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (!drop && hi->hasAttr("metreon.auto_drop")) drop = hi;
    });
    check(drop != nullptr, "expected auto_drop");
    drop->erase();
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject memory leak: " + res.validatorOutput);
  }

  // Neg 2: Duplicate drop (double-free) -> Rocq rejects (`cfg=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    mlir::Operation *drop = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (!drop && hi->hasAttr("metreon.auto_drop")) drop = hi;
    });
    mlir::OpBuilder b(drop);
    b.setInsertionPointAfter(drop);
    b.clone(*drop);
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject double-free: " + res.validatorOutput);
  }

  // Neg 3: Pre-await async UAF (`gpu::free` moved before `gpu::wait`) -> Rocq rejects (`cfg=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    mlir::Operation *gpuFree = nullptr, *waitOp = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::free") gpuFree = hi;
      if (hi.getKind() == "gpu::wait") waitOp = hi;
    });
    check(gpuFree && waitOp, "expected gpu::free and gpu::wait");
    gpuFree->moveBefore(waitOp);
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject pre-await async UAF: " + res.validatorOutput);
  }

  // Neg 4: Synchronous UAF (`host::free` moved before `host::load`) -> Rocq rejects (`cfg=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    mlir::Operation *hostFree = nullptr, *hostLoad = nullptr;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "host::free") hostFree = hi;
      if (hi.getKind() == "host::load") hostLoad = hi;
    });
    check(hostFree && hostLoad, "expected host::free and host::load");
    hostFree->moveBefore(hostLoad);
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject synchronous UAF: " + res.validatorOutput);
  }

  // Neg 5: Overlapping co-live slab slices -> Rocq rejects (`cfg=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    std::vector<metreon::HostIntrinsicOp> slices;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::slab_slice") slices.push_back(hi);
    });
    check(slices.size() == 2, "expected 2 gpu::slab_slice ops");
    mlir::OpBuilder b(&ctx);
    slices[1]->setAttr("metreon.slab_offset_units", b.getI64IntegerAttr(0));
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject overlapping co-live slab slices: " + res.validatorOutput);
  }

  // Neg 6: Out-of-bounds slab slice -> Rocq rejects (`slices=false`).
  {
    mlir::MLIRContext ctx;
    auto mod = metreon::importHostExecution(graph, ctx);
    metreon::HostIntrinsicOp slice;
    (*mod)->walk([&](metreon::HostIntrinsicOp hi) {
      if (hi.getKind() == "gpu::slab_slice") slice = hi;
    });
    mlir::OpBuilder b(&ctx);
    slice->setAttr("metreon.slab_offset_units", b.getI64IntegerAttr(96));
    const auto res = metreon::certifyMLIRMemoryWithRocq(**mod);
    check(!res.certified && res.validatorOutput.find("slices=false") != std::string::npos,
          "Rocq failed to reject out-of-bounds slab slice: " + res.validatorOutput);
  }

  // Neg 7: Forged raw S-expression trying to smuggle a `live` buffer into a
  // `freed` block invariant across a CFG edge without calling `free` -> Rocq rejects!
  {
    const std::string forgedWitness = R"(
(metreon_memory_witness_v1 (
  (function 0 ()
    (slabs ())
    (slices ())
    (blocks (
      (block 0 () () ((alloc 1)) (1) false)
      (block 1 ((1 freed)) () () () true)
    )))
))
)";
    const auto res = metreon::verification::certifyMemoryWitnessWithRocq(forgedWitness);
    check(!res.certified && res.validatorOutput.find("cfg=false") != std::string::npos,
          "Rocq failed to reject forged CFG edge weakening live -> freed: " +
              res.validatorOutput);
  }
}

} // namespace

int main() {
  try {
    testRocqCertifiesMultiPhaseSlmSlab();
    testRocqCertifiesComplexControlFlowAndBudgets();
    testRocqRejectsAllTamperedWitnesses();
    std::cout << "MEM-4 zero-axiom Rocq memory-safety witness certification checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
