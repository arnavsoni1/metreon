#include "metreon/Basic/Diagnostic.h"
#include "metreon/GraphIR/Lowering.h"
#include "metreon/Parser/Parser.h"
#include "metreon/Sema/CallableValidator.h"
#include "metreon/Sema/ContextValidator.h"
#include "metreon/Sema/EffectValidator.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

metreon::ast::Module parseSource(const std::string &source) {
  metreon::parser::Parser parser(source);
  return parser.parseModule();
}

void expectFailure(const std::string &source, const std::string &expectedCode,
                   const std::string &label) {
  try {
    const auto ast = parseSource(source);
    (void)metreon::graphir::lowerModule(ast, label + ".mtr");
  } catch (const metreon::DiagnosticError &err) {
    check(err.diagnostic().code == expectedCode,
          label + ": expected diagnostic `" + expectedCode + "`, got `" +
              err.diagnostic().code + "` (" + err.diagnostic().message + ")");
    return;
  }
  throw std::runtime_error(label + ": expected diagnostic `" + expectedCode +
                           "`, but compilation succeeded");
}

const char *kContextHeader = R"(
context Host::Process grants {
    host_memory,
    host_io,
    gpu_alloc,
    gpu_free,
    gpu_copy,
    gpu_await
} host;

context Host::Process grants {
    gpu_alloc
} no_free_host;

context Host::Loop host_loop;
)";

// Test 1: Positive — effect declarations, Class 1/2/3 handler stratification,
// handle lifetime @mem discharge, effect-row propagation across procedures,
// and buffer<T, gpu::global> normalization!
void testPositiveEffectsHandlersAndStratification() {
  const std::string source = std::string(kContextHeader) + R"(
effect Trace {
    op log(val: f32) -> void;
}

effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}

effect Error {
    op fail(code: i32) -> void;
}

effect Yield {
    op yield(val: f32) -> f32;
}

handler NoOpTrace()
    handles Trace
{
    op log(val: f32) {
        resume();
    }
}

handler StaticSlabArena(@cx: host, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
    requires @cx allows {gpu_alloc, gpu_free}
{
    op alloc<T>(count: index) {
        own(@mem) gpu::buffer<f32> slice = gpu::alloc(@cx, @mem; count);
        resume(slice);
    }
    return(result) {
        return result;
    }
}

handler AbortOnError()
    handles Error
{
    op fail(code: i32) {
        return code;
    }
}

handler StepGenerator()
    handles Yield
{
    op yield(val: f32) {
        f32 next = resume(val + 1.0);
        return next;
    }
}

procedure emit_trace(@cx: host; v: f32) -> void
!{Trace}
{
    perform Trace::log(v);
    return;
}

procedure run_all(@cx: host; n: index) -> i32
!{gpu_alloc, gpu_free}
where host allows {gpu_alloc, gpu_free} {
    // Discharges `Trace` from `emit_trace` (caller does NOT need `!{Trace}`).
    handle {
        emit_trace(@cx; 42.0);
    } with {
        Trace => NoOpTrace()
    };

    // Discharges `Alloc<gpu::global>(@mem)` tied to lexical lifetime `@mem`.
    handle lifetime @mem {
        own(@mem) gpu::buffer<f32> d = perform GpuAlloc::alloc<f32>(n);
    } with {
        GpuAlloc => StaticSlabArena(@cx, @mem)
    };

    // Discharges Class 2 abortive `Error` and Class 3 linear one-shot `Yield`.
    handle {
        perform Error::fail(7);
    } with {
        Error => AbortOnError()
    };

    handle {
        f32 y = perform Yield::yield(1.0);
        f32 z = y + 2.0;
    } with {
        Yield => StepGenerator()
    };

    return 0;
}
)";

  const auto ast = parseSource(source);
  check(ast.effects.size() == 4, "expected 4 parsed effects");
  check(ast.handlers.size() == 4, "expected 4 parsed handlers");

  metreon::sema::validateContexts(ast);
  const auto effAnalysis = metreon::sema::validateEffectsAndHandlers(ast);
  check(effAnalysis.handlerClasses.at(&ast.handlers[0]) ==
            metreon::sema::HandlerClass::Class1TailResumptive,
        "NoOpTrace must be classified as Class 1 (Tail-Resumptive)");
  check(effAnalysis.handlerClasses.at(&ast.handlers[1]) ==
            metreon::sema::HandlerClass::Class1TailResumptive,
        "StaticSlabArena must be classified as Class 1 (Tail-Resumptive)");
  check(effAnalysis.handlerClasses.at(&ast.handlers[2]) ==
            metreon::sema::HandlerClass::Class2Abortive,
        "AbortOnError must be classified as Class 2 (Abortive)");
  check(effAnalysis.handlerClasses.at(&ast.handlers[3]) ==
            metreon::sema::HandlerClass::Class3LinearOneShot,
        "StepGenerator must be classified as Class 3 (Linear One-Shot)");

  // Full GraphIR lowering (runs all Sema validators end-to-end).
  const auto graph = metreon::graphir::lowerModule(ast, "positive-effects.mtr");
  check(graph.procedureGraphs().size() == 2, "expected 2 lowered procedures");
}

// Test 2: Negative — Effect-row checking (unhandled `perform`, unhandled callee effect,
// missing handler context capability).
void testNegativeEffectRowChecks() {
  // 2a. Unhandled `perform` outside any `handle` and missing from `!{...}`.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
procedure bad(@cx: host) -> i32 {
    perform Trace::log(1.0);
    return 0;
}
)",
                "sema.unhandled_effect", "unhandled_perform");

  // 2b. Calling a procedure with `!{Trace}` without handling or declaring `Trace`.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
procedure helper(@cx: host) -> void !{Trace} {
    perform Trace::log(1.0);
    return;
}
procedure caller(@cx: host) -> i32 {
    helper(@cx);
    return 0;
}
)",
                "sema.unhandled_effect", "unhandled_callee_effect");

  // 2c. Installing handler whose `requires @cx allows {gpu_free}` is not granted by `@cx`.
  expectFailure(std::string(kContextHeader) + R"(
effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}
handler Slab(@cx: Context, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
    requires @cx allows {gpu_alloc, gpu_free}
{
    op alloc<T>(count: index) { resume(count); }
}
procedure bad_cap(@cx: no_free_host; n: index) -> i32
!{gpu_alloc}
where no_free_host allows {gpu_alloc} {
    handle lifetime @mem {
        own(@mem) gpu::buffer<f32> d = perform GpuAlloc::alloc<f32>(n);
    } with {
        GpuAlloc => Slab(@cx, @mem)
    };
    return 0;
}
)",
                "sema.missing_capability", "handler_missing_capability");
}

// Test 3: Negative — Multi-shot `resume`, nested `resume`, loop `resume`, and invalid `resume`.
void testNegativeMultishotAndInvalidResume() {
  // 3a. Sequential multi-shot `resume` (2 calls on same path).
  expectFailure(std::string(kContextHeader) + R"(
effect Choice { op flip() -> bool; }
handler Nondet() handles Choice {
    op flip() {
        resume(true);
        resume(false);
    }
}
)",
                "sema.multishot_resume", "sequential_multishot_resume");

  // 3b. `resume` inside a loop (potentially >= 2 calls).
  expectFailure(std::string(kContextHeader) + R"(
effect Yield { op yield(v: f32) -> void; }
handler BadLoop() handles Yield {
    op yield(v: f32) {
        for<@cx: host_loop> (index i) in 0..4 {
            resume();
        }
    }
}
)",
                "sema.multishot_resume", "loop_multishot_resume");

  // 3c. Nested `resume(resume(v))`.
  expectFailure(std::string(kContextHeader) + R"(
effect Yield { op yield(v: f32) -> f32; }
handler NestedResume() handles Yield {
    op yield(v: f32) {
        resume(resume(v));
    }
}
)",
                "sema.multishot_resume", "nested_multishot_resume");

  // 3d. `resume` inside `return` finalizer clause.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
handler BadReturn() handles Trace {
    op log(v: f32) { resume(); }
    return(r) {
        resume(r);
    }
}
)",
                "sema.resume_outside_op", "resume_in_return_clause");

  // 3e. `resume` called outside any handler.
  expectFailure(std::string(kContextHeader) + R"(
procedure bad_resume(@cx: host) -> i32 {
    resume(1);
    return 0;
}
)",
                "sema.resume_outside_handler", "resume_outside_handler");

  // 3f. Bare `resume` used as a first-class value.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
handler EscapeCont() handles Trace {
    op log(v: f32) {
        f32 x = resume;
    }
}
)",
                "sema.escaping_continuation", "escaping_continuation");
}

// Test 4: Negative — Second-class capability escape, escaping handle view,
// lifetimes in angle brackets, and missing handler ops.
void testNegativeEscapeAndStructuralChecks() {
  // 4a. Returning a second-class handler alias from `handle ... with`.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
handler NoOp() handles Trace { op log(v: f32) { resume(); } }
procedure escape_cap(@cx: host) -> i32 {
    handle {
        return Trace;
    } with {
        Trace => NoOp()
    };
}
)",
                "sema.escaping_handler_capability", "escape_handler_alias");

  // 4b. Using an `effect` as a procedure return type or resource field.
  expectFailure(std::string(kContextHeader) + R"(
effect Trace { op log(v: f32) -> void; }
resource BadHolder {
    state Holding(cap: Trace);
}
)",
                "sema.escaping_handler_capability", "effect_in_resource_field");

  // 4c. Returning a `view(@mem)` outside `handle lifetime @mem`.
  expectFailure(std::string(kContextHeader) + R"(
effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
}
handler Slab(@cx: host, @mem: Lifetime)
    handles Alloc<gpu::global>(@mem)
    requires @cx allows {gpu_alloc, gpu_free}
{
    op alloc<T>(count: index) { resume(count); }
}
procedure escape_view(@cx: host, @outer: Lifetime; n: index) -> view(@outer) gpu::span<f32>
!{gpu_alloc, gpu_free}
where host allows {gpu_alloc, gpu_free} {
    handle lifetime @inner {
        own(@inner) gpu::buffer<f32> d = perform GpuAlloc::alloc<f32>(n);
        return view(d);
    } with {
        GpuAlloc => Slab(@cx, @inner)
    };
}
)",
                "sema.escaping_view", "escaping_view_from_handle_lifetime");

  // 4d. Lifetime inside `<...>` on `effect` declaration rejected by parser.
  expectFailure(R"(
effect Alloc<@mem: Lifetime> {
    op alloc(n: index) -> i32;
}
)",
                "parse.lifetime_in_angle_brackets", "effect_lifetime_in_angle_brackets");

  // 4e. Missing `op` implementation in handler.
  expectFailure(R"(
effect Alloc<S: AddressSpace> (@mem: Lifetime) {
    op alloc<T>(count: index) -> own(@mem) buffer<T, S>;
    op alloc_zeroed<T>(count: index) -> own(@mem) buffer<T, S>;
}
handler Incomplete(@mem: Lifetime) handles Alloc<gpu::global>(@mem) {
    op alloc<T>(count: index) { resume(count); }
}
)",
                "sema.missing_handler_op", "missing_handler_op");
}

} // namespace

int main() {
  try {
    testPositiveEffectsHandlersAndStratification();
    testNegativeEffectRowChecks();
    testNegativeMultishotAndInvalidResume();
    testNegativeEscapeAndStructuralChecks();
    std::cout << "EFF-0 effect & handler grammar, effect-row, escape & stratification checks passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
