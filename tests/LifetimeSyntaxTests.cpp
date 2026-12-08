#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/Parser/Parser.h"
#if METREON_ENABLE_MLIR
#include "metreon/MLIR/Import.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#endif

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

metreon::graphir::Module lower(const std::string &source) {
  metreon::parser::Parser parser(source);
  const auto ast = parser.parseModule();
  return metreon::graphir::lowerModule(ast, "lifetime-syntax-test.mtr");
}

void rejects(const std::string &source, const std::string &expectedCode,
             const std::string &caseName) {
  try {
    static_cast<void>(lower(source));
  } catch (const metreon::DiagnosticError &error) {
    if (error.diagnostic().code != expectedCode) {
      throw std::runtime_error(
          "case `" + caseName + "`: expected diagnostic `" + expectedCode +
          "`, got `" + error.diagnostic().code + "` (" +
          error.diagnostic().message + ")");
    }
    return;
  }
  throw std::runtime_error("case `" + caseName +
                           "`: expected rejection with `" + expectedCode +
                           "`, but input was accepted");
}

const char *kPreamble = R"(
context Host::Process grants {
    host_memory,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await,
    gpu_launch<gpu_thread>
} host;

context Gpu::Thread grants {
    gpu_load,
    gpu_store
} gpu_thread;

context Tpu::TensorCore grants {
    dma_copy<tpu::hbm, tpu::vmem>,
    await_completion<tpu::LocalDma>,
    tensor_compute<bf16>
} tpu_core;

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
        gpu::store(@cx; dst, i, v * 2.0);
    }
    return;
}
)";

void testPositiveHostGpuTpuLifetimes() {
  const std::string source = std::string(kPreamble) + R"(
resource KVCacheSlot<S: AddressSpace> (@slot: Lifetime) {
    state Vacant(storage: own(@slot) buffer<S>);
    state Prefetching(storage: own(@slot) buffer<S>, ticket: own(@slot) event<Copy>);
    state Ready(storage: own(@slot) buffer<S>);

    transition prefetch<C: Context>(
        @cx: C,
        @src: Lifetime;
        self: own(@slot) Vacant,
        src_buf: view(@src) gpu::span<f32>
    ) -> Prefetching
    !{gpu_async_copy}
    where C allows {gpu_async_copy},
          @src outlives @slot;

    await transition complete<C: Context>(
        @cx: C;
        self: own(@slot) Prefetching
    ) -> Ready
    !{gpu_await}
    where C allows {gpu_await};
}

procedure read_both(
    @cx: host,
    @a: Lifetime,
    @b: Lifetime;
    x: view(@a) host::span<f32>,
    y: view(@b) host::span<f32>
) -> f32
!{host_memory}
where host allows {host_memory},
      @a outlives @b {
    return host::load(@cx; x, 0) + host::load(@cx; y, 0);
}

procedure narrow_view(
    @cx: host,
    @outer: Lifetime,
    @inner: Lifetime;
    v: view(@outer) gpu::span<f32>
) -> view(@inner) gpu::span<f32>
where @outer outlives @inner {
    return v;
}

procedure gpu_pipeline_driver(@cx: host; n: index) -> f32
!{host_memory, gpu_alloc, gpu_copy, gpu_await, gpu_launch<gpu_thread>}
where host allows {host_memory, gpu_alloc, gpu_copy, gpu_await, gpu_launch<gpu_thread>} {
    f32 out = 0.0;
    lifetime @mem {
        own(@mem) host::buffer<f32> h_in = host::alloc(@cx, @mem; n);
        own(@mem) host::buffer<f32> h_out = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_in = gpu::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d_out = gpu::alloc(@cx, @mem; n);

        // Multiple simultaneous shared views of the same buffer are legal.
        out = read_both(@cx, @mem, @mem; view(h_in), view(h_in));

        // Nested async execution lifetime `@exec` strictly inside `@mem`.
        lifetime @exec {
            view(@exec) gpu::span<f32> narrowed =
                narrow_view(@cx, @mem, @exec; view(d_in));
            gpu::upload_async(@cx, @exec; mut_view(d_in), view(h_in));
            gpu::wait(@cx, @exec);

            gpu::launch::vec_scale(@cx, @exec; 1, 64, narrowed, mut_view(d_out), n);
            gpu::wait(@cx, @exec);

            gpu::download_async(@cx, @exec; view(d_out), mut_view(h_out));
            gpu::wait(@cx, @exec);
        }
        out = out + host::load(@cx; view(h_out), 0);
    }
    return out;
}

procedure tpu_dma_driver(@cx: tpu_core; n: index) -> void
!{dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>}
where tpu_core allows {dma_copy<tpu::hbm, tpu::vmem>, await_completion<tpu::LocalDma>} {
    lifetime @tpu_mem {
        own(@tpu_mem) tpu::hbm_buffer<bf16> src = tpu::alloc_hbm(@cx, @tpu_mem; n);
        own(@tpu_mem) tpu::vmem_tile<bf16> dst = tpu::alloc_vmem(@cx, @tpu_mem; n);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(src), mut_view(dst));
            tpu::wait_dma(@cx, @dma);
        }
    }
    return;
}
)";

  const auto graph = lower(source);

  // Verify GraphIR captured lifetime parameters, outlives attributes, and LoanEdges.
  bool foundReadBoth = false;
  bool foundGpuDriver = false;
  bool foundTpuDriver = false;
  for (const auto &proc : graph.procedureGraphs()) {
    if (proc.name() == "read_both") {
      foundReadBoth = true;
      std::size_t lifeParams = 0;
      for (const auto &p : proc.parameters()) {
        if (p.isLifetimeEvidence) {
          check(!p.id.has_value(), "lifetime parameter must have no runtime value ID");
          ++lifeParams;
        }
      }
      check(lifeParams == 2, "expected 2 lifetime parameters on read_both");
      const auto outIt = proc.attributes().find("outlives");
      check(outIt != proc.attributes().end() && outIt->second == "@a outlives @b",
            "expected outlives attribute on read_both");
    }
    if (proc.name() == "gpu_pipeline_driver") {
      foundGpuDriver = true;
      check(!proc.loanEdges().empty(), "expected GPU LoanEdges in gpu_pipeline_driver");
    }
    if (proc.name() == "tpu_dma_driver") {
      foundTpuDriver = true;
      check(proc.loanEdges().size() == 2, "expected 2 TPU DMA LoanEdges (src + dst)");
    }
  }
  check(foundReadBoth && foundGpuDriver && foundTpuDriver,
        "missing expected lowered procedures in GraphIR");

  // Verify resource lifetime parameter metadata survived into GraphIR.
  bool foundSlot = false;
  for (const auto &res : graph.resourceGraphs()) {
    if (res.name() == "KVCacheSlot") {
      foundSlot = true;
      const auto it = res.attributes().find("lifetime_parameters");
      check(it != res.attributes().end() && it->second.find("@slot: Lifetime") != std::string::npos,
            "expected lifetime_parameters on KVCacheSlot ResourceGraph");
    }
  }
  check(foundSlot, "missing KVCacheSlot ResourceGraph");

#if METREON_ENABLE_MLIR
  // Verify MLIR import & verification with !metreon.owned<..., "life"> and !metreon.view<...>.
  mlir::MLIRContext mlirContext;
  auto imported = metreon::importGraphIR(graph, mlirContext);
  check(mlir::succeeded(imported), "failed to import lifetime GraphIR into Metreon MLIR");
  check(mlir::succeeded(mlir::verify(**imported)), "imported lifetime MLIR failed verification");

  std::string printed;
  llvm::raw_string_ostream os(printed);
  (*imported)->print(os);
  check(printed.find("!metreon.view<") != std::string::npos,
        "expected !metreon.view type in imported MLIR");
  check(printed.find("!metreon.owned<") != std::string::npos,
        "expected !metreon.owned type in imported MLIR");
  check(printed.find("lifetime_requirements") != std::string::npos,
        "expected lifetime_requirements attribute in imported MLIR");
  check(printed.find("outlives = \"@a outlives @b\"") != std::string::npos,
        "expected outlives attribute in imported MLIR");
#endif
}

void testNegativeDiagnostics() {
  const std::string base = kPreamble;

  // 1. Lifetimes strictly prohibited inside <...> angle brackets.
  rejects(base + R"(
procedure bad(@cx: host, @mem: Lifetime; x: gpu::buffer<f32, @mem>) -> void { return; }
)", "parse.lifetime_in_angle_brackets", "lifetime_in_type_angle_brackets");

  rejects(base + R"(
resource BadRes<S: AddressSpace, @slot: Lifetime> {
    state S0(buf: own buffer<S>);
}
)", "parse.lifetime_in_angle_brackets", "lifetime_in_generic_angle_brackets");

  rejects(base + R"(
resource BadRes2<S: AddressSpace, slot: Lifetime> {
    state S0(buf: own buffer<S>);
}
)", "parse.lifetime_in_angle_brackets", "bare_lifetime_in_generic_angle_brackets");

  // 2. Missing `@` in own(mem).
  rejects(base + R"(
procedure bad(@cx: host, @mem: Lifetime; x: own(mem) gpu::buffer<f32>) -> void { return; }
)", "parse.expected_lifetime_at", "missing_at_in_own");

  // 3. Unknown lifetime.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    own(@missing) gpu::buffer<f32> b = gpu::alloc(@cx, @missing; n);
    return;
}
)", "sema.unknown_lifetime", "unknown_lifetime");

  // 4. Cyclic outlives constraint.
  rejects(base + R"(
procedure bad(@cx: host, @a: Lifetime, @b: Lifetime) -> void
where @a outlives @b, @b outlives @a { return; }
)", "sema.cyclic_lifetime_outlives", "cyclic_outlives");

  // 5. Escaping view from local lifetime block.
  rejects(base + R"(
procedure bad(@cx: host, @ret: Lifetime; n: index) -> view(@ret) gpu::span<f32>
!{gpu_alloc} {
    lifetime @local {
        own(@local) gpu::buffer<f32> b = gpu::alloc(@cx, @local; n);
        return view(b);
    }
}
)", "sema.escaping_view", "escaping_local_view");

  // 6. Escaping view when @short does not outlive @long.
  rejects(base + R"(
procedure bad(
    @cx: host, @long: Lifetime, @short: Lifetime;
    v: view(@short) gpu::span<f32>
) -> view(@long) gpu::span<f32>
where @long outlives @short {
    return v;
}
)", "sema.escaping_view", "escaping_shorter_param_view");

  // 7. Unsatisfied outlives constraint at call site.
  rejects(base + R"(
procedure need_order(@cx: host, @a: Lifetime, @b: Lifetime) -> void
where @a outlives @b { return; }
procedure caller(@cx: host, @x: Lifetime, @y: Lifetime) -> void
where @y outlives @x {
    need_order(@cx, @x, @y);
    return;
}
)", "sema.outlives_constraint_unsatisfied", "unsatisfied_outlives_at_call");

  // 8. Use-after-move of owned buffer.
  rejects(base + R"(
procedure consume(@cx: host, @m: Lifetime; b: own(@m) gpu::buffer<f32>) -> void { return; }
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> b = gpu::alloc(@cx, @m; n);
        consume(@cx, @m; b);
        view(@m) gpu::span<f32> v = view(b);
    }
    return;
}
)", "sema.consumed_resource", "borrow_after_move");

  // 9. Move while actively borrowed.
  rejects(base + R"(
procedure consume(@cx: host, @m: Lifetime; b: own(@m) gpu::buffer<f32>) -> void { return; }
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> b = gpu::alloc(@cx, @m; n);
        view(@m) gpu::span<f32> v = view(b);
        consume(@cx, @m; b);
    }
    return;
}
)", "sema.move_while_borrowed", "move_while_borrowed");

  // 10. Move while actively async-loaned.
  rejects(base + R"(
procedure consume(@cx: host, @m: Lifetime; b: own(@m) gpu::buffer<f32>) -> void { return; }
procedure bad(@cx: host; n: index) -> void !{host_memory, gpu_alloc, gpu_copy, gpu_await} {
    lifetime @m {
        own(@m) host::buffer<f32> h = host::alloc(@cx, @m; n);
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
        lifetime @exec {
            gpu::upload_async(@cx, @exec; mut_view(d), view(h));
            consume(@cx, @m; d);
            gpu::wait(@cx, @exec);
        }
    }
    return;
}
)", "sema.move_while_loaned", "move_while_async_loaned");

  // 11. Double mutable borrow in same call.
  rejects(base + R"(
procedure two_mut(
    @cx: host, @m: Lifetime;
    a: mut_view(@m) gpu::span<f32>,
    b: mut_view(@m) gpu::span<f32>
) -> void { return; }
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
        two_mut(@cx, @m; mut_view(d), mut_view(d));
    }
    return;
}
)", "sema.double_mutable_borrow", "double_mut_borrow_same_call");

  // 12. Double mutable borrow via live variable.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
        mut_view(@m) gpu::span<f32> m1 = mut_view(d);
        mut_view(@m) gpu::span<f32> m2 = mut_view(d);
    }
    return;
}
)", "sema.double_mutable_borrow", "double_mut_borrow_live_var");

  // 13. Shared + mutable borrow conflict in same call.
  rejects(base + R"(
procedure mix(
    @cx: host, @m: Lifetime;
    a: view(@m) gpu::span<f32>,
    b: mut_view(@m) gpu::span<f32>
) -> void { return; }
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @m {
        own(@m) gpu::buffer<f32> d = gpu::alloc(@cx, @m; n);
        mix(@cx, @m; view(d), mut_view(d));
    }
    return;
}
)", "sema.mutable_borrow_conflict", "shared_and_mut_borrow_conflict");

  // 14. Writing through immutable view.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{host_memory} {
    lifetime @m {
        own(@m) host::buffer<f32> h = host::alloc(@cx, @m; n);
        host::store(@cx; view(h), 0, 1.0);
    }
    return;
}
)", "sema.write_to_immutable_view", "store_to_immutable_view");

  // 15. Reversed nesting: async loan `@exec` outlives buffer lifetime `@mem`.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{host_memory, gpu_alloc, gpu_copy, gpu_await} {
    lifetime @exec {
        lifetime @mem {
            own(@mem) host::buffer<f32> h = host::alloc(@cx, @mem; n);
            own(@mem) gpu::buffer<f32> d = gpu::alloc(@cx, @mem; n);
            gpu::upload_async(@cx, @exec; mut_view(d), view(h));
        }
        gpu::wait(@cx, @exec);
    }
    return;
}
)", "sema.loan_outlives_buffer", "reversed_nesting_gpu_loan");

  // 16. Unawaited GPU async loan when exiting `@exec`.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{host_memory, gpu_alloc, gpu_copy} {
    lifetime @mem {
        own(@mem) host::buffer<f32> h = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d = gpu::alloc(@cx, @mem; n);
        lifetime @exec {
            gpu::upload_async(@cx, @exec; mut_view(d), view(h));
        }
    }
    return;
}
)", "sema.active_async_loan", "unawaited_gpu_async_loan");

  // 17. Unawaited TPU DMA loan when exiting `@dma`.
  rejects(base + R"(
procedure bad(@cx: tpu_core; n: index) -> void !{dma_copy<tpu::hbm, tpu::vmem>} {
    lifetime @mem {
        own(@mem) tpu::hbm_buffer<bf16> src = tpu::alloc_hbm(@cx, @mem; n);
        own(@mem) tpu::vmem_tile<bf16> dst = tpu::alloc_vmem(@cx, @mem; n);
        lifetime @dma {
            tpu::enqueue_dma(@cx, @dma; view(src), mut_view(dst));
        }
    }
    return;
}
)", "sema.active_async_loan", "unawaited_tpu_dma_loan");

  // 18. Lifetime on scalar type rejected.
  rejects(base + R"(
procedure bad(@cx: host, @m: Lifetime; x: view(@m) f32) -> void { return; }
)", "sema.lifetime_on_scalar", "lifetime_on_scalar");

  // 19. Runtime materialization of lifetime rejected.
  rejects(base + R"(
procedure bad(@cx: host, @m: Lifetime) -> index {
    return @m;
}
)", "sema.runtime_lifetime_value", "runtime_lifetime_value");

  // 20. Reversed nesting with structured gpu::scope still rejected.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{host_memory, gpu_alloc, gpu_copy, gpu_await} {
    gpu::scope(@cx) @exec {
        lifetime @mem {
            own(@mem) host::buffer<f32> h = host::alloc(@cx, @mem; n);
            own(@mem) gpu::buffer<f32> d = gpu::alloc(@cx, @mem; n);
            gpu::upload_async(@cx, @exec; mut_view(d), view(h));
        }
    }
    return;
}
)", "sema.loan_outlives_buffer", "reversed_nesting_gpu_scope");

  // 21. gpu::scope requires gpu_await effect/grant.
  rejects(base + R"(
procedure bad(@cx: host; n: index) -> void !{gpu_alloc} {
    lifetime @mem {
        gpu::scope(@cx) @exec {
        }
    }
    return;
}
)", "sema.undeclared_effect", "gpu_scope_missing_await_effect");

  // 22. Breaking out of an unmanaged lifetime with active async loan rejected.
  rejects(base + R"(
context Host::Loop host_loop;
procedure bad(@cx: host; n: index) -> void !{host_memory, gpu_alloc, gpu_copy, gpu_await} {
    lifetime @mem {
        own(@mem) host::buffer<f32> h = host::alloc(@cx, @mem; n);
        own(@mem) gpu::buffer<f32> d = gpu::alloc(@cx, @mem; n);
        for<@cx: host_loop> (index i) in 0..2 {
            lifetime @exec {
                gpu::upload_async(@cx, @exec; mut_view(d), view(h));
                if (i == 0) {
                    break;
                }
                gpu::wait(@cx, @exec);
            }
        }
    }
    return;
}
)", "sema.active_async_loan", "break_out_of_unmanaged_async_loan");
}

} // namespace

int main() {
  try {
    testPositiveHostGpuTpuLifetimes();
    testNegativeDiagnostics();
    std::cout << "MEM-0 hybrid lifetime syntax, borrow, and async-loan checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
