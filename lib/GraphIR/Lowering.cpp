#include "metreon/GraphIR/Lowering.h"
#include "metreon/GraphIR/Behavioral.h"
#include "metreon/GraphIR/Composition.h"
#include "metreon/Sema/CompositionValidator.h"

#include "metreon/Basic/Diagnostic.h"
#include "metreon/Sema/ContextValidator.h"
#include "metreon/Sema/CallableValidator.h"
#include "metreon/Sema/EffectValidator.h"
#include "metreon/Sema/StdlibEffects.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace metreon::graphir {

namespace {

using NodeMap = std::unordered_map<std::string, NodeId>;
using ContextMap = std::unordered_map<std::string, ContextMetadataRef>;
using ContextTypeMap =
    std::unordered_map<std::string, std::vector<ContextMetadataRef>>;
using ResourceStateMap =
    std::unordered_map<std::string, ResourceNodeId>;

const char *literalKindName(ast::LiteralKind kind) {
  switch (kind) {
  case ast::LiteralKind::Integer:
    return "integer";
  case ast::LiteralKind::Floating:
    return "floating";
  case ast::LiteralKind::Boolean:
    return "boolean";
  case ast::LiteralKind::Infinity:
    return "infinity";
  }
  return "unknown";
}

std::string joinTypeReferences(
    const std::vector<ast::TypeReference> &references) {
  std::ostringstream output;
  for (std::size_t index = 0; index < references.size(); ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << references[index].str();
  }
  return output.str();
}

std::string joinGenericParameters(
    const std::vector<ast::ContextParameter> &parameters) {
  std::ostringstream output;
  for (std::size_t index = 0; index < parameters.size(); ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << parameters[index].name << ": "
           << parameters[index].constraint.str();
  }
  return output.str();
}

std::string joinTransitionParameters(
    const std::vector<ast::TransitionParameter> &parameters,
    bool contextEvidenceOnly = false) {
  std::ostringstream output;
  bool first = true;
  for (const ast::TransitionParameter &parameter : parameters) {
    if (contextEvidenceOnly && !parameter.isContextEvidence) {
      continue;
    }
    if (!first) {
      output << ", ";
    }
    first = false;
    output << parameter.str();
  }
  return output.str();
}

std::string joinAllowsClauses(
    const std::vector<ast::AllowsClause> &clauses) {
  std::ostringstream output;
  for (std::size_t index = 0; index < clauses.size(); ++index) {
    if (index != 0) {
      output << "; ";
    }
    output << clauses[index].str();
  }
  return output.str();
}

std::string joinOutlivesClauses(
    const std::vector<ast::OutlivesClause> &clauses) {
  std::ostringstream output;
  for (std::size_t index = 0; index < clauses.size(); ++index) {
    if (index != 0) {
      output << "; ";
    }
    output << clauses[index].str();
  }
  return output.str();
}

bool isContextVariableReference(const ast::TypeReference &reference,
                                const NodeMap &variables) {
  return reference.arguments.empty() && reference.name.components.size() == 1 &&
         variables.find(reference.name.components.front()) != variables.end();
}

void addArgumentEdges(Module &graph, NodeId grantNode,
                      const ast::TypeReference &reference,
                      const std::string &argumentPath,
                      const NodeMap &variables) {
  if (isContextVariableReference(reference, variables)) {
    graph.addEdge(grantNode, variables.at(reference.name.components.front()),
                  EdgeKind::Argument, {{"path", argumentPath}});
  }

  for (std::size_t index = 0; index < reference.arguments.size(); ++index) {
    const std::string childPath =
        argumentPath.empty() ? std::to_string(index)
                             : argumentPath + "." + std::to_string(index);
    addArgumentEdges(graph, grantNode, reference.arguments[index], childPath,
                     variables);
  }
}

EdgeTarget getTransitionTarget(Module &graph,
                               const ast::TypeReference &targetReference,
                               const ContextMap &contextsByIdentifier,
                               const ContextTypeMap &contextsByType,
                               const NodeMap &variables,
                               ContextMap &externalContexts) {
  if (isContextVariableReference(targetReference, variables)) {
    return EdgeTarget{variables.at(targetReference.name.components.front())};
  }

  if (targetReference.arguments.empty() &&
      targetReference.name.components.size() == 1) {
    const auto declaredIdentifier = contextsByIdentifier.find(
        targetReference.name.components.front());
    if (declaredIdentifier != contextsByIdentifier.end()) {
      return EdgeTarget{declaredIdentifier->second};
    }
  }

  const std::string exactContextName = targetReference.str();
  auto declaredType = contextsByType.find(exactContextName);
  if (declaredType == contextsByType.end() &&
      !targetReference.arguments.empty()) {
    // A generic declaration is keyed by its base name, while a concrete
    // declaration is keyed by its full instantiated type. Prefer the exact
    // specialization and fall back to a generic declaration when one exists.
    declaredType = contextsByType.find(targetReference.name.str());
  }
  if (declaredType != contextsByType.end()) {
    if (declaredType->second.size() == 1) {
      return EdgeTarget{declaredType->second.front()};
    }
    throw DiagnosticError(
        {"sema.ambiguous_context_target",
         "context type `" + exactContextName +
             "` has multiple identifiers; use a context identifier as the "
             "transition target",
         targetReference.location});
  }

  const std::string externalName = targetReference.str();
  const auto external = externalContexts.find(externalName);
  if (external != externalContexts.end()) {
    return EdgeTarget{external->second};
  }

  ContextMetadataRef metadata = graph.addContextMetadata(
      externalName, "", targetReference.arguments.size(),
      ContextResolution::External, targetReference.location);
  externalContexts.emplace(externalName, metadata);
  return EdgeTarget{std::move(metadata)};
}

void lowerResources(const ast::Module &sourceModule, Module &module) {
  for (const ast::ResourceDeclaration &resource : sourceModule.resources) {
    std::map<std::string, std::string> resAttrs = {
        {"generic_arity", std::to_string(resource.parameters.size())},
        {"generic_parameters", joinGenericParameters(resource.parameters)}};
    if (!resource.lifetimeParameters.empty()) {
      resAttrs.emplace("lifetime_parameters",
                       joinTransitionParameters(resource.lifetimeParameters));
    }
    if (!resource.soaPolicy.empty()) {
      resAttrs.emplace("soa_policy", resource.soaPolicy);
    }
    ResourceGraph &graph = module.addResourceGraph(
        resource.name.str(), std::move(resAttrs), resource.location);
    ResourceStateMap states;
    std::unordered_map<std::string, std::string> accumulatorScopes;
    std::unordered_map<std::string, std::string> accumulatorOps;
    for (const ast::ResourceAccumulatorDeclaration &accumulator :
         resource.accumulators) {
      accumulatorScopes.emplace(accumulator.stateName, accumulator.scope.str());
      if (!accumulator.op.empty()) {
        accumulatorOps.emplace(accumulator.stateName, accumulator.op);
      }
    }

    for (const ast::ResourceStateDeclaration &state : resource.states) {
      std::map<std::string, std::string> attributes = {
          {"field_count", std::to_string(state.fields.size())}};
      if (!state.lifecycle.empty()) {
        attributes.emplace("lifecycle", state.lifecycle);
      }
      const auto accumulator = accumulatorScopes.find(state.name);
      if (accumulator != accumulatorScopes.end()) {
        attributes.emplace("accumulator", accumulator->second);
      }
      const auto accOp = accumulatorOps.find(state.name);
      if (accOp != accumulatorOps.end()) {
        attributes.emplace("accumulator_op", accOp->second);
      }
      for (std::size_t index = 0; index < state.fields.size(); ++index) {
        const std::string prefix = "field." + std::to_string(index) + ".";
        attributes.emplace(prefix + "name", state.fields[index].name);
        attributes.emplace(prefix + "type", state.fields[index].type.str());
      }
      const ResourceNodeId stateNode = graph.addState(
          state.name, std::move(attributes), state.location);
      states.emplace(state.name, stateNode);
    }
    // Resource validation defines the first declared state as the entry.
    if (!resource.states.empty()) graph.addEntryState(states.at(resource.states.front().name));

    for (const ast::ResourceTransitionDeclaration &transition :
         resource.transitions) {
      const ast::TransitionParameter *selfParameter = nullptr;
      for (const ast::TransitionParameter &parameter : transition.parameters) {
        if (parameter.name == "self") {
          selfParameter = &parameter;
          break;
        }
      }

      // Resource validation guarantees `self` and both state names exist.
      const std::string sourceState =
          selfParameter->type.reference.name.str();
      const std::string targetState = transition.resultState.name.str();
      std::map<std::string, std::string> attributes = {
          {"await", transition.isAwait ? "true" : "false"},
          {"context_evidence",
           joinTransitionParameters(transition.parameters, true)},
          {"effects", joinTypeReferences(transition.effects)},
          {"generic_parameters",
           joinGenericParameters(transition.genericParameters)},
          {"name", transition.name},
          {"parameters", joinTransitionParameters(transition.parameters)},
          {"source_type", selfParameter->type.str()},
          {"target_type", transition.resultState.str()},
          {"where", joinAllowsClauses(transition.allowsClauses)},
      };
      if (transition.isAwait) {
        attributes.emplace(
            "await_condition",
            transition.allowsClauses.empty()
                ? "declared by await modifier"
                : joinAllowsClauses(transition.allowsClauses));
      }
      if (!transition.implKind.empty()) {
        attributes.emplace("implementation.kind", transition.implKind);
      }

      graph.addTransition(states.at(sourceState), states.at(targetState),
                          std::move(attributes), transition.location);
    }
  }

  for (const ast::ResourcePoolDeclaration &pool : sourceModule.resourcePools) {
    std::int64_t addrSpace = 0;
    std::string memSpace;
    if (!pool.resourceType.arguments.empty()) {
      const std::string sp = pool.resourceType.arguments.front().str();
      if (sp == "gpu::shared") { addrSpace = 3; memSpace = "gpu::shared"; }
      else if (sp == "gpu::global") { addrSpace = 1; memSpace = "gpu::global"; }
      else if (sp == "gpu::private") { addrSpace = 5; memSpace = "gpu::private"; }
      else if (sp == "tpu::hbm" || sp == "tpu::vmem" ||
               sp == "tpu::smem" || sp == "tpu::semaphore_mem") {
        addrSpace = 0;
        memSpace = sp;
      } else {
        addrSpace = 0;
        memSpace = "host";
      }
    }
    if (memSpace.empty()) {
      for (const auto &res : sourceModule.resources) {
        if (res.name.str() != pool.resourceType.name.str()) continue;
        if (res.soaPolicy == "tpu_hbm_pool") memSpace = "tpu::hbm";
        else if (res.soaPolicy == "tpu_vmem_pool") memSpace = "tpu::vmem";
        else if (res.soaPolicy == "tpu_smem_pool") memSpace = "tpu::smem";
        else if (res.soaPolicy == "shared_pool") { addrSpace = 3; memSpace = "gpu::shared"; }
        else if (res.soaPolicy == "global_pool") { addrSpace = 1; memSpace = "gpu::global"; }
        break;
      }
    }
    module.addResourcePool(ResourcePoolDefinition{
        pool.name, "", pool.resourceType.name.str(), addrSpace, pool.capacity,
        pool.tileExtent, pool.location, memSpace, pool.tileShape});
  }
}

class CallableLowering {
public:
  CallableLowering(CallableGraph &graph, const ast::Module &sourceModule,
                   const sema::CallableAnalysis &analysis,
                   const sema::EffectAnalysis &effectAnalysis,
                   const ContextMap &contexts)
      : graph_(graph), sourceModule_(sourceModule), analysis_(analysis),
        effectAnalysis_(effectAnalysis), contexts_(contexts) {}

  void lower(const ast::CallableDeclaration &callable, bool isKernel) {
    std::function<void(const ast::Statement &)> assignments = [&](const auto &statement) {
      if (statement.kind == ast::StatementKind::Assignment) assigned_.insert(statement.variable.name);
      for (const auto &nested : statement.statements) assignments(nested);
      for (const auto &nested : statement.alternative) assignments(nested);
    };
    assignments(callable.body);
    const auto *context = analysis_.contexts.at(&callable);
    const auto metadata = context ? contexts_.at(context->identifier) : ContextMetadataRef{};
    std::map<std::string, std::string> sigAttrs = {
        {"return_type", callable.resultType.str()},
        {"effects", joinTypeReferences(callable.effects)},
        {"where", joinAllowsClauses(callable.allowsClauses)},
        {"execution_context", context ? context->identifier : "unspecified"},
        {"execution_domain", context ? context->name.components.front()
                                     : isKernel ? "Gpu" : "context_independent"}};
    if (!callable.outlivesClauses.empty()) {
      sigAttrs.emplace("outlives", joinOutlivesClauses(callable.outlivesClauses));
    }
    if (context && !context->name.components.empty() &&
        context->name.components.front() == "Tpu") {
      sigAttrs.emplace("tpu_core_type", "tc");
    }
    if (callable.tpuSchedule) {
      const auto &sched = *callable.tpuSchedule;
      if (!sched.iterationBounds.empty()) {
        std::ostringstream ss;
        for (std::size_t i = 0; i < sched.iterationBounds.size(); ++i) {
          if (i) ss << ", ";
          ss << sched.iterationBounds[i];
        }
        sigAttrs.emplace("tpu_iteration_bounds", ss.str());
      }
      if (!sched.dimensionSemantics.empty()) {
        std::ostringstream ss;
        for (std::size_t i = 0; i < sched.dimensionSemantics.size(); ++i) {
          if (i) ss << ", ";
          ss << sched.dimensionSemantics[i];
        }
        sigAttrs.emplace("tpu_dimension_semantics", ss.str());
      }
      if (!sched.windowParams.empty()) {
        std::ostringstream ss;
        for (std::size_t i = 0; i < sched.windowParams.size(); ++i) {
          if (i) ss << ", ";
          ss << sched.windowParams[i];
        }
        sigAttrs.emplace("tpu_window_params", ss.str());
      }
    }
    graph_.setSignature(std::move(sigAttrs), metadata);
    scopes_.emplace_back();
    std::vector<CallableOperation> prefix;
    for (const auto &parameter : callable.parameters) {
      auto id = graph_.addParameter(parameter.name, parameter.type.str(),
                                    parameter.isContextEvidence ? metadata : ContextMetadataRef{},
                                    parameter.location,
                                    parameter.isLifetimeEvidence);
      if (id) {
        const bool slot = mutableLocal(parameter.name, parameter.type);
        auto binding = *id;
        if (slot) {
          auto local = localOperation(parameter.name, parameter.type.str(), parameter.location, true);
          local.operands = {*id};
          binding = local.id;
          prefix.push_back(std::move(local));
        }
        scopes_.back().emplace(parameter.name, Binding{binding, slot});
      }
    }
    auto body = lowerBlock(callable.body, false);
    prefix.insert(prefix.end(), std::make_move_iterator(body.begin()), std::make_move_iterator(body.end()));
    graph_.setBody(std::move(prefix));
  }

private:
  struct Binding { CallableValueId id; bool slot; };
  bool mutableLocal(const std::string &name, const ast::ValueType &type) const {
    return assigned_.contains(name) && type.ownership == ast::OwnershipQualifier::None &&
        type.reference.arguments.empty();
  }
  Binding binding(const std::string &name) const {
    for (auto scope = scopes_.rbegin(); scope != scopes_.rend(); ++scope)
      if (const auto found = scope->find(name); found != scope->end()) return found->second;
    throw std::logic_error("validated local is missing during lowering");
  }
  CallableOperation localOperation(const std::string &name, const std::string &type,
                                   SourceLocation location, bool slot) {
    auto op = graph_.makeOperation(CallableOperationKind::Variable, name, location);
    op.attributes = {{"type", type}, {"initialized", "true"},
        {"mutability", "mutable"}, {"storage", "automatic"}};
    if (slot) op.attributes.emplace("mutable_local", "true");
    return op;
  }
  CallableValueId emit(CallableOperationKind kind, const std::string &type,
      std::vector<CallableValueId> operands, std::vector<CallableOperation> &body,
      SourceLocation location, const std::string &operation = {}) {
    auto op = graph_.makeOperation(kind, "", location);
    op.attributes.emplace("type", type);
    if (!operation.empty()) op.attributes.emplace("operator", operation);
    op.operands = std::move(operands);
    const auto id = op.id;
    body.push_back(std::move(op));
    return id;
  }
  std::optional<CallableValueId> lowerExpression(
      const ast::Expression &expression, std::vector<CallableOperation> &body) {
    const auto &info = analysis_.expressions.at(&expression);
    if (expression.kind == ast::ExpressionKind::ContextReference ||
        info.calleeKind == "resource_pool_ref") {
      return std::nullopt;
    }
    if (expression.kind == ast::ExpressionKind::Reference) {
      auto local = binding(expression.name.str());
      return local.slot ? emit(CallableOperationKind::Load, info.type.str(), {local.id}, body, expression.location) : local.id;
    }
    if (expression.kind == ast::ExpressionKind::Binary && (expression.op == "&&" || expression.op == "||")) {
      auto result = localOperation("$logical", "bool", expression.location, true);
      result.attributes.emplace("initializer.kind", "boolean");
      result.attributes.emplace("initializer.value", expression.op == "||" ? "true" : "false");
      const auto slot = result.id;
      body.push_back(std::move(result));
      auto control = graph_.makeOperation(CallableOperationKind::If, "", expression.location);
      control.attributes.emplace("origin", "short_circuit");
      control.operands = {lowerExpression(expression.arguments[0], control.condition).value()};
      auto &rhs = expression.op == "&&" ? control.body : control.alternative;
      auto value = lowerExpression(expression.arguments[1], rhs).value();
      emit(CallableOperationKind::Assign, "void", {slot, value}, rhs, expression.location);
      body.push_back(std::move(control));
      return emit(CallableOperationKind::Load, "bool", {slot}, body, expression.location);
    }
    if (expression.kind == ast::ExpressionKind::Call &&
        (info.calleeKind == "channel_send" || info.calleeKind == "channel_recv")) {
      const bool isSend = (info.calleeKind == "channel_send");
      const std::string endpointName = expression.arguments.at(0).name.str();
      std::vector<CallableValueId> payloadOperands;
      for (std::size_t idx = 1; idx < expression.arguments.size(); ++idx) {
        if (const auto id = lowerExpression(expression.arguments[idx], body)) {
          payloadOperands.push_back(*id);
        }
      }
      auto chanOp = makeChannelAction(
          graph_,
          {isSend ? ChannelDirection::Send : ChannelDirection::Receive,
           endpointName,
           info.calleeName,
           ChannelDeliveryMode::BlockingQueue,
           /*transfersOwnership=*/false,
           info.type.str(),
           std::move(payloadOperands),
           info.context ? contexts_.at(info.context->identifier)
                        : ContextMetadataRef{},
           expression.location});
      const auto id = chanOp.id;
      body.push_back(std::move(chanOp));
      return info.type.reference.name.str() == "void"
                 ? std::nullopt
                 : std::optional<CallableValueId>{id};
    }
    if (expression.kind == ast::ExpressionKind::Perform) {
      std::vector<CallableValueId> operands;
      for (const auto &argument : expression.arguments) {
        if (const auto id = lowerExpression(argument, body)) {
          operands.push_back(*id);
        }
      }
      auto operation = graph_.makeOperation(CallableOperationKind::Perform,
                                            expression.name.str(),
                                            expression.location);
      operation.attributes.emplace("type", info.type.str());
      const std::string opName = expression.name.components.back();
      ast::QualifiedName aliasQ = expression.name;
      aliasQ.components.pop_back();
      operation.attributes.emplace("alias", aliasQ.str());
      operation.attributes.emplace("operation", opName);
      if (!info.effects.empty()) {
        operation.attributes.emplace("effect", info.effects.front().name.str());
      } else {
        operation.attributes.emplace("effect", aliasQ.str());
      }
      if (info.lifetimeName) {
        operation.attributes.emplace("lifetime", *info.lifetimeName);
      }
      if (info.calleeKind == "loan_acquire" || info.calleeKind == "loan_release") {
        operation.attributes.emplace("resolved_callee", info.calleeName);
        operation.attributes.emplace("resolved_callee_kind", info.calleeKind);
        operation.attributes.emplace("effects", joinTypeReferences(info.effects));
        if (info.loanLifetime) {
          operation.attributes.emplace("loan_lifetime", *info.loanLifetime);
        }
        if (!info.dmaSrcSpace.empty()) {
          operation.attributes.emplace("dma_src_space", info.dmaSrcSpace);
        }
        if (!info.dmaDstSpace.empty()) {
          operation.attributes.emplace("dma_dst_space", info.dmaDstSpace);
        }
        if (!info.semaphoreDomain.empty()) {
          operation.attributes.emplace("semaphore_domain", info.semaphoreDomain);
        }
        if (!info.loanedBuffers.empty()) {
          std::ostringstream joined;
          for (std::size_t idx = 0; idx < info.loanedBuffers.size(); ++idx) {
            if (idx != 0) joined << ", ";
            joined << info.loanedBuffers[idx];
            graph_.addLoanEdge(LoanEdge{
                operation.id, info.loanedBuffers[idx],
                info.loanLifetime ? *info.loanLifetime : "",
                info.isMutableBorrow, expression.location});
          }
          operation.attributes.emplace("loaned_buffers", joined.str());
        }
      }
      if (info.context) {
        operation.context = contexts_.at(info.context->identifier);
      }
      operation.operands = std::move(operands);
      const auto id = operation.id;
      body.push_back(std::move(operation));
      return info.type.reference.name.str() == "void"
                 ? std::nullopt
                 : std::optional<CallableValueId>{id};
    }
    std::vector<CallableValueId> operands;
    for (const auto &argument : expression.arguments) {
      const auto id = lowerExpression(argument, body);
      if (id) {
        operands.push_back(*id);
      }
    }
    const bool isCall = expression.kind == ast::ExpressionKind::Call ||
                        expression.kind == ast::ExpressionKind::Perform;
    const bool arithmetic = expression.kind == ast::ExpressionKind::Binary || expression.kind == ast::ExpressionKind::Unary;
    CallableOperationKind opKind = CallableOperationKind::Literal;
    if (isCall) {
      if (info.calleeKind == "alloc_buffer") opKind = CallableOperationKind::Alloc;
      else if (info.calleeKind == "borrow_view") opKind = CallableOperationKind::BorrowView;
      else if (info.calleeKind == "loan_acquire") opKind = CallableOperationKind::LoanAcquire;
      else if (info.calleeKind == "loan_release") opKind = CallableOperationKind::LoanRelease;
      else if (info.calleeKind == "resource_construct") opKind = CallableOperationKind::ResourceConstruct;
      else if (info.calleeKind == "resource_extract") opKind = CallableOperationKind::ResourceFieldRead;
      else if (info.calleeKind == "resource_update") opKind = CallableOperationKind::ResourceFieldWrite;
      else if (info.calleeKind == "resource_drop") opKind = CallableOperationKind::ResourceDrop;
      else if (info.calleeKind == "accumulator_init") opKind = CallableOperationKind::AccumulatorInit;
      else if (info.calleeKind == "accumulator_update") opKind = CallableOperationKind::AccumulatorUpdate;
      else if (info.calleeKind == "accumulator_finalize") opKind = CallableOperationKind::AccumulatorFinalize;
      else if (info.tpuOpKind == "tile_slice") opKind = CallableOperationKind::TileSlice;
      else if (info.tpuOpKind == "tile_load") opKind = CallableOperationKind::TileLoad;
      else if (info.tpuOpKind == "tile_store") opKind = CallableOperationKind::TileStore;
      else if (info.tpuOpKind == "tensor_matmul") opKind = CallableOperationKind::TensorMatmul;
      else if (info.tpuOpKind == "tile_transpose") opKind = CallableOperationKind::TileTranspose;
      else if (info.tpuOpKind == "tile_relayout") opKind = CallableOperationKind::TileRelayout;
      else if (info.tpuOpKind == "vector_reduce") opKind = CallableOperationKind::VectorReduce;
      else if (info.tpuOpKind == "semaphore_signal") opKind = CallableOperationKind::SemaphoreSignal;
      else if (info.tpuOpKind == "semaphore_wait") opKind = CallableOperationKind::SemaphoreWait;
      else opKind = CallableOperationKind::Call;
    } else if (expression.kind == ast::ExpressionKind::Binary) {
      opKind = CallableOperationKind::Binary;
    } else if (expression.kind == ast::ExpressionKind::Unary) {
      opKind = CallableOperationKind::Unary;
    }
    auto operation = graph_.makeOperation(opKind,
                                          isCall ? (info.calleeName.empty() ? expression.name.str() : info.calleeName) : "",
                                          expression.location);
    operation.attributes.emplace("type", info.type.str());
    operation.operands = std::move(operands);
    if (isCall) {
      operation.attributes.emplace("callee_kind", info.calleeKind);
      operation.attributes.emplace("effects", joinTypeReferences(info.effects));
      operation.attributes.emplace("await", info.isAwait ? "true" : "false");
      if (!info.resourcePool.empty()) {
        operation.attributes.emplace("pool", info.resourcePool);
        operation.attributes.emplace("has_slot_index", "true");
      }
      if (!info.resourceField.empty()) {
        operation.attributes.emplace("field_name", info.resourceField);
      }
      if (!info.accumulatorScope.empty()) {
        operation.attributes.emplace("scope", info.accumulatorScope);
      }
      if (!info.accumulatorOp.empty()) {
        operation.attributes.emplace("op", info.accumulatorOp);
      }
      if (!info.dmaSrcSpace.empty()) {
        operation.attributes.emplace("dma_src_space", info.dmaSrcSpace);
      }
      if (!info.dmaDstSpace.empty()) {
        operation.attributes.emplace("dma_dst_space", info.dmaDstSpace);
      }
      if (!info.semaphoreDomain.empty()) {
        operation.attributes.emplace("semaphore_domain", info.semaphoreDomain);
      }
      if (!info.tileShape.empty()) {
        operation.attributes.emplace("tile_shape", info.tileShape);
      }
      if (!info.tpuDtype.empty()) {
        operation.attributes.emplace("dtype", info.tpuDtype);
      }
      if (!info.tpuAccumDtype.empty()) {
        operation.attributes.emplace("accum_dtype", info.tpuAccumDtype);
      }
      if (info.lifetimeName) {
        operation.attributes.emplace("lifetime", *info.lifetimeName);
      }
      if (info.borrowSource) {
        operation.attributes.emplace("borrow_source", *info.borrowSource);
        operation.attributes.emplace("mutability", info.isMutableBorrow ? "mutable" : "shared");
      }
      if (info.loanLifetime) {
        operation.attributes.emplace("loan_lifetime", *info.loanLifetime);
      }
      if (!info.loanedBuffers.empty()) {
        std::ostringstream joined;
        for (std::size_t idx = 0; idx < info.loanedBuffers.size(); ++idx) {
          if (idx != 0) joined << ", ";
          joined << info.loanedBuffers[idx];
          graph_.addLoanEdge(LoanEdge{
              operation.id, info.loanedBuffers[idx],
              info.loanLifetime ? *info.loanLifetime : "",
              info.isMutableBorrow, expression.location});
        }
        operation.attributes.emplace("loaned_buffers", joined.str());
      }
      if (info.context) {
        operation.context = contexts_.at(info.context->identifier);
      }
    } else if (arithmetic) {
      operation.attributes.emplace("operator", expression.op);
    } else {
      operation.attributes.emplace("kind", literalKindName(expression.literal.kind));
      operation.attributes.emplace("value", expression.literal.value);
    }
    const auto id = operation.id;
    body.push_back(std::move(operation));
    return info.type.reference.name.str() == "void" ? std::nullopt
                                                   : std::optional<CallableValueId>{id};
  }

  CallableOperation nestedBlock(const ast::Statement &block) {
    auto op = graph_.makeOperation(CallableOperationKind::Block, "", block.location);
    op.body = lowerBlock(block, true);
    return op;
  }

  CallableOperation control(const ast::Statement &statement) {
    const bool isIf = statement.kind == ast::StatementKind::If;
    auto kind = isIf ? CallableOperationKind::If : statement.kind == ast::StatementKind::Loop ? CallableOperationKind::Loop
        : statement.kind == ast::StatementKind::For ? CallableOperationKind::For
        : statement.kind == ast::StatementKind::While ? CallableOperationKind::While : CallableOperationKind::Until;
    auto op = graph_.makeOperation(kind, "", statement.location);
    if (!isIf) op.loopContext = contexts_.at(analysis_.loopContexts.at(&statement)->identifier);
    if (kind == CallableOperationKind::Until) op.attributes.emplace("stop_value", statement.stopValue ? "true" : "false");
    if (kind == CallableOperationKind::For) {
      scopes_.emplace_back();
      const auto type = statement.variable.type.str();
      const auto &iterable = *statement.expression;
      CallableValueId element;
      if (iterable.kind == ast::ExpressionKind::Range) {
        op.attributes.emplace("iteration_kind", "range");
        auto begin = lowerExpression(iterable.arguments[0], op.initialization).value();
        auto end = lowerExpression(iterable.arguments[1], op.initialization).value();
        auto index = localOperation("$range_index", type, statement.location, true);
        index.operands = {begin};
        const auto slot = index.id;
        op.initialization.push_back(std::move(index));
        auto current = emit(CallableOperationKind::Load, type, {slot}, op.condition, statement.location);
        op.operands = {emit(CallableOperationKind::Binary, "bool", {current, end}, op.condition, statement.location, "<")};
        element = emit(CallableOperationKind::Load, type, {slot}, op.body, statement.location);
        auto previous = emit(CallableOperationKind::Load, type, {slot}, op.step, statement.location);
        auto one = graph_.makeOperation(CallableOperationKind::Literal, "", statement.location);
        one.attributes = {{"type", type}, {"kind", "integer"}, {"value", "1"}};
        const auto oneId = one.id;
        op.step.push_back(std::move(one));
        auto next = emit(CallableOperationKind::Binary, type, {previous, oneId}, op.step, statement.location, "+");
        emit(CallableOperationKind::Assign, "void", {slot, next}, op.step, statement.location);
      } else {
        op.attributes.emplace("iteration_kind", "view");
        auto container = lowerExpression(iterable, op.initialization).value();
        auto iterator = emit(CallableOperationKind::IteratorInit, "iterator<" + type + ">", {container}, op.initialization, statement.location);
        op.operands = {emit(CallableOperationKind::IteratorHasNext, "bool", {iterator}, op.condition, statement.location)};
        element = emit(CallableOperationKind::IteratorValue, type, {iterator}, op.body, statement.location);
        emit(CallableOperationKind::IteratorAdvance, "void", {iterator}, op.step, statement.location);
      }
      auto variable = localOperation(statement.variable.name, type, statement.location, false);
      variable.attributes["mutability"] = "const";
      variable.operands = {element};
      scopes_.back().emplace(statement.variable.name, Binding{variable.id, false});
      op.body.push_back(std::move(variable));
    } else if (statement.expression) {
      op.operands = {lowerExpression(*statement.expression, op.condition).value()};
    }
    op.body.push_back(nestedBlock(statement.statements.at(0)));
    if (isIf && !statement.alternative.empty()) {
      const auto &alternative = statement.alternative.front();
      op.alternative.push_back(alternative.kind == ast::StatementKind::If ? control(alternative) : nestedBlock(alternative));
    }
    if (kind == CallableOperationKind::For) scopes_.pop_back();
    return op;
  }

  std::vector<CallableOperation> lowerBlock(const ast::Statement &block, bool nested) {
    if (nested) {
      scopes_.emplace_back();
    }
    std::vector<CallableOperation> body;
    for (const auto &statement : block.statements) {
      if (statement.kind == ast::StatementKind::If || statement.kind == ast::StatementKind::Loop ||
          statement.kind == ast::StatementKind::For || statement.kind == ast::StatementKind::While ||
          statement.kind == ast::StatementKind::Until) {
        body.push_back(control(statement));
        continue;
      }
      if (statement.kind == ast::StatementKind::Break || statement.kind == ast::StatementKind::Continue) {
        body.push_back(graph_.makeOperation(statement.kind == ast::StatementKind::Break
            ? CallableOperationKind::Break : CallableOperationKind::Continue, "", statement.location));
        continue;
      }
      if (statement.kind == ast::StatementKind::Assignment) {
        auto value = lowerExpression(*statement.expression, body).value();
        const auto target = binding(statement.variable.name);
        if (!target.slot) throw std::logic_error("assignment requires a mutable local slot");
        emit(CallableOperationKind::Assign, "void", {target.id, value}, body, statement.location);
        continue;
      }
      if (statement.kind == ast::StatementKind::Call) {
        lowerExpression(*statement.expression, body);
        continue;
      }
      if (statement.kind == ast::StatementKind::Block) {
        auto operation = graph_.makeOperation(CallableOperationKind::Block, "", statement.location);
        operation.body = lowerBlock(statement, true);
        body.push_back(std::move(operation));
        continue;
      }
      if (statement.kind == ast::StatementKind::Handle) {
        std::vector<HandlerBindingRecord> loweredBindings;
        for (const ast::HandlerBinding &b : statement.handlerBindings) {
          HandlerBindingRecord rec;
          rec.effectAlias = b.effectAlias;
          rec.handlerName = b.handlerName.str();
          rec.location = b.location;
          const ast::HandlerDeclaration *hDecl = nullptr;
          bool isBuiltin = false;
          for (const auto &cand : sourceModule_.handlers) {
            if (cand.name.str() == rec.handlerName) {
              hDecl = &cand;
              break;
            }
          }
          if (!hDecl) {
            for (const auto &cand : sema::getStdlibEffectRegistry().handlers) {
              if (cand.name.str() == rec.handlerName) {
                hDecl = &cand;
                isBuiltin = true;
                break;
              }
            }
          }
          if (hDecl) {
            rec.handledEffect = hDecl->handledEffect.name.str();
            rec.isBuiltinStdlib = isBuiltin;
            if (isBuiltin) {
              rec.handlerClass = "class1_tail_resumptive";
              if (sema::isBuiltinAllocatorHandler(rec.handlerName)) {
                rec.stdlibSpace = sema::resolveStdlibAllocatorSpace(b);
                rec.stdlibPolicy = sema::stdlibAllocatorPolicy(rec.handlerName);
              }
            } else if (auto cIt = effectAnalysis_.handlerClasses.find(hDecl);
                       cIt != effectAnalysis_.handlerClasses.end()) {
              rec.handlerClass = sema::handlerClassName(cIt->second);
            }
            for (std::size_t i = 0; i < hDecl->parameters.size() &&
                                    i < b.arguments.size(); ++i) {
              const auto &param = hDecl->parameters[i];
              const auto &arg = b.arguments[i];
              if (param.isLifetimeEvidence) {
                rec.lifetimeArgs[param.name] = arg.name.str();
              } else if (param.isContextEvidence) {
                if (auto eIt = analysis_.expressions.find(&arg);
                    eIt != analysis_.expressions.end() && eIt->second.context) {
                  rec.contextArg = contexts_.at(eIt->second.context->identifier);
                }
              } else {
                if (auto id = lowerExpression(arg, body)) {
                  rec.runtimeOperands.push_back(*id);
                }
              }
            }
          }
          loweredBindings.push_back(std::move(rec));
        }
        auto operation = graph_.makeOperation(CallableOperationKind::HandlerRegion,
                                              statement.lifetimeName,
                                              statement.location);
        if (!statement.lifetimeName.empty()) {
          operation.attributes.emplace("lifetime", statement.lifetimeName);
        }
        if (statement.isReturnHandle) {
          operation.attributes.emplace("return_handle", "true");
        }
        operation.handlerBindings = std::move(loweredBindings);
        operation.body = lowerBlock(statement.statements.at(0), true);
        body.push_back(std::move(operation));
        continue;
      }
      if (statement.kind == ast::StatementKind::LifetimeScope) {
        auto operation = graph_.makeOperation(CallableOperationKind::LifetimeScope,
                                              statement.lifetimeName, statement.location);
        operation.attributes.emplace("lifetime", statement.lifetimeName);
        if (statement.autoAwait) {
          operation.attributes.emplace("auto_await", "true");
          if (statement.expression) {
            if (auto it = analysis_.expressions.find(&*statement.expression);
                it != analysis_.expressions.end() && it->second.context) {
              operation.context = contexts_.at(it->second.context->identifier);
            }
          }
        }
        operation.body = lowerBlock(statement.statements.at(0), true);
        body.push_back(std::move(operation));
        continue;
      }
      if (statement.kind == ast::StatementKind::Return) {
        std::vector<CallableValueId> operands;
        if (statement.expression) {
          operands.push_back(lowerExpression(*statement.expression, body).value());
        }
        auto operation = graph_.makeOperation(CallableOperationKind::Return, "", statement.location);
        operation.operands = std::move(operands);
        body.push_back(std::move(operation));
        continue;
      }
      const auto &variable = statement.variable;
      std::vector<CallableValueId> operands;
      if (variable.initializer && variable.initializer->kind != ast::ExpressionKind::Literal) {
        operands.push_back(lowerExpression(*variable.initializer, body).value());
      }
      auto operation = graph_.makeOperation(CallableOperationKind::Variable,
                                            variable.name, variable.location);
      operation.attributes = {
          {"initialized", variable.initializer ? "true" : "false"},
          {"mutability", variable.isConstant ? "const" : "mutable"},
          {"storage", "automatic"}, {"type", variable.type.str()}};
      operation.operands = std::move(operands);
      if (variable.initializer && variable.initializer->kind == ast::ExpressionKind::Literal) {
        operation.attributes.emplace("initializer.kind", literalKindName(variable.initializer->literal.kind));
        operation.attributes.emplace("initializer.value", variable.initializer->literal.value);
      }
      const bool slot = !variable.isConstant && mutableLocal(variable.name, variable.type);
      if (slot) operation.attributes.emplace("mutable_local", "true");
      scopes_.back().emplace(variable.name, Binding{operation.id, slot});
      body.push_back(std::move(operation));
    }
    if (nested) {
      scopes_.pop_back();
    }
    return body;
  }

  CallableGraph &graph_;
  const ast::Module &sourceModule_;
  const sema::CallableAnalysis &analysis_;
  const sema::EffectAnalysis &effectAnalysis_;
  const ContextMap &contexts_;
  std::vector<std::unordered_map<std::string, Binding>> scopes_;
  std::unordered_set<std::string> assigned_;
};

class HandlerBodyLowering {
public:
  HandlerBodyLowering(HandlerGraph &handler, const ContextMap &contexts)
      : handler_(handler), contexts_(contexts) {}

  CallableOperation makeOp(CallableOperationKind kind, std::string name,
                           SourceLocation loc) {
    CallableOperation op;
    op.id = handler_.nextValueId++;
    op.kind = kind;
    op.name = std::move(name);
    op.location = loc;
    return op;
  }

  void lower(const ast::HandlerDeclaration &decl) {
    std::function<void(const ast::Statement &)> scanAssigns =
        [&](const ast::Statement &s) {
          if (s.kind == ast::StatementKind::Assignment) {
            assigned_.insert(s.variable.name);
          }
          for (const auto &child : s.statements) scanAssigns(child);
          for (const auto &child : s.alternative) scanAssigns(child);
        };
    for (const auto &stmt : decl.setupStatements) scanAssigns(stmt);
    for (const auto &opClause : decl.opClauses) scanAssigns(opClause.body);
    if (decl.returnClause) scanAssigns(decl.returnClause->body);

    scopes_.emplace_back();
    for (const auto &p : decl.parameters) {
      std::optional<CallableValueId> pid;
      ContextMetadataRef ctx;
      if (p.isContextEvidence) {
        if (auto it = contexts_.find(p.type.reference.name.str());
            it != contexts_.end()) {
          ctx = it->second;
        }
        contextParamName_ = p.name;
        defaultContext_ = ctx;
      } else if (!p.isLifetimeEvidence) {
        pid = handler_.nextValueId++;
        scopes_.back().emplace(p.name, LocalBinding{*pid, p.type.str(), false});
      }
      handler_.parameters.push_back(
          CallableParameter{pid, p.name, p.type.str(), ctx, p.location,
                            p.isLifetimeEvidence});
    }

    for (const auto &stmt : decl.setupStatements) {
      lowerStatement(stmt, handler_.setupBody);
    }

    for (const auto &opClause : decl.opClauses) {
      HandlerOpGraph opGraph;
      opGraph.name = opClause.name;
      opGraph.location = opClause.location;
      scopes_.emplace_back();
      for (const auto &p : opClause.parameters) {
        const CallableValueId pid = handler_.nextValueId++;
        opGraph.parameters.push_back(
            CallableParameter{pid, p.name, p.type.str(), {}, p.location, false});
        scopes_.back().emplace(p.name, LocalBinding{pid, p.type.str(), false});
      }
      lowerBlockInto(opClause.body, opGraph.body, false);
      scopes_.pop_back();
      handler_.operations.push_back(std::move(opGraph));
    }

    if (decl.returnClause) {
      handler_.returnParamName = decl.returnClause->parameterName;
      const CallableValueId rid = handler_.nextValueId++;
      handler_.returnParamId = rid;
      scopes_.emplace_back();
      scopes_.back().emplace(decl.returnClause->parameterName,
                             LocalBinding{rid, "i32", false});
      lowerBlockInto(decl.returnClause->body, handler_.returnBody, false);
      scopes_.pop_back();
    }
  }

private:
  struct LocalBinding {
    CallableValueId id = 0;
    std::string type;
    bool slot = false;
  };

  std::optional<LocalBinding> findLocal(const std::string &name) const {
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
      if (auto found = it->find(name); found != it->end()) return found->second;
    }
    return std::nullopt;
  }

  std::string inferExprType(const ast::Expression &expr) const {
    switch (expr.kind) {
    case ast::ExpressionKind::Literal:
      if (expr.literal.kind == ast::LiteralKind::Boolean) return "bool";
      if (expr.literal.kind == ast::LiteralKind::Integer) return "i32";
      return "f32";
    case ast::ExpressionKind::Reference:
      if (auto loc = findLocal(expr.name.str())) return loc->type;
      return "f32";
    case ast::ExpressionKind::Unary:
      return expr.arguments.empty() ? "f32" : inferExprType(expr.arguments[0]);
    case ast::ExpressionKind::Binary:
      if (expr.op == "==" || expr.op == "!=" || expr.op == "<" ||
          expr.op == "<=" || expr.op == ">" || expr.op == ">=" ||
          expr.op == "&&" || expr.op == "||") {
        return "bool";
      }
      if (!expr.arguments.empty()) {
        const auto lt = inferExprType(expr.arguments[0]);
        if (lt != "i32" || expr.arguments.size() < 2) return lt;
        return inferExprType(expr.arguments[1]);
      }
      return "f32";
    case ast::ExpressionKind::Call: {
      const std::string name = expr.name.str();
      if (name == "gpu::global_id" || name == "gpu::thread_id" ||
          name == "gpu::block_id" || name == "gpu::block_dim") return "index";
      if (name == "gpu::load" || name == "host::load") return "f32";
      if (name == "gpu::alloc" && expr.arguments.size() >= 2 &&
          expr.arguments[1].kind == ast::ExpressionKind::ContextReference)
        return "own(@" + expr.arguments[1].name.str() + ") gpu::buffer<f32>";
      if (name == "host::alloc" && expr.arguments.size() >= 2 &&
          expr.arguments[1].kind == ast::ExpressionKind::ContextReference)
        return "own(@" + expr.arguments[1].name.str() + ") host::buffer<f32>";
      return "void";
    }
    default:
      return "void";
    }
  }

  std::optional<CallableValueId> lowerExpression(
      const ast::Expression &expr, std::vector<CallableOperation> &out,
      const std::string &expectedType = "") {
    if (expr.kind == ast::ExpressionKind::ContextReference) return std::nullopt;
    if (expr.kind == ast::ExpressionKind::Reference) {
      auto loc = findLocal(expr.name.str());
      if (!loc) return std::nullopt;
      if (!loc->slot) return loc->id;
      auto op = makeOp(CallableOperationKind::Load, "", expr.location);
      op.attributes["type"] = loc->type;
      op.operands = {loc->id};
      const auto id = op.id;
      out.push_back(std::move(op));
      return id;
    }
    if (expr.kind == ast::ExpressionKind::Literal) {
      auto op = makeOp(CallableOperationKind::Literal, "", expr.location);
      op.attributes["type"] =
          expectedType.empty() ? inferExprType(expr) : expectedType;
      op.attributes["kind"] = literalKindName(expr.literal.kind);
      op.attributes["value"] = expr.literal.value;
      const auto id = op.id;
      out.push_back(std::move(op));
      return id;
    }
    if (expr.kind == ast::ExpressionKind::Unary) {
      auto operand = lowerExpression(expr.arguments.at(0), out, expectedType);
      auto op = makeOp(CallableOperationKind::Unary, "", expr.location);
      op.attributes["type"] =
          expectedType.empty() ? inferExprType(expr) : expectedType;
      op.attributes["operator"] = expr.op;
      if (operand) op.operands = {*operand};
      const auto id = op.id;
      out.push_back(std::move(op));
      return id;
    }
    if (expr.kind == ast::ExpressionKind::Binary) {
      const std::string ty =
          expectedType.empty() ? inferExprType(expr) : expectedType;
      std::string sideTy;
      if (ty == "bool" && expr.op != "&&" && expr.op != "||") {
        const auto &a0 = expr.arguments.at(0);
        const auto &a1 = expr.arguments.at(1);
        if (a0.kind != ast::ExpressionKind::Literal) sideTy = inferExprType(a0);
        else if (a1.kind != ast::ExpressionKind::Literal) sideTy = inferExprType(a1);
      } else {
        sideTy = ty;
      }
      auto lhs = lowerExpression(expr.arguments.at(0), out, sideTy);
      auto rhs = lowerExpression(expr.arguments.at(1), out, sideTy);
      auto op = makeOp(CallableOperationKind::Binary, "", expr.location);
      op.attributes["type"] = ty;
      op.attributes["operator"] = expr.op;
      if (lhs) op.operands.push_back(*lhs);
      if (rhs) op.operands.push_back(*rhs);
      const auto id = op.id;
      out.push_back(std::move(op));
      return id;
    }
    if (expr.kind == ast::ExpressionKind::Call) {
      const std::string name = expr.name.str();
      if (name == "resume") {
        auto op = makeOp(CallableOperationKind::Resume, "resume", expr.location);
        op.attributes["type"] = expectedType.empty() ? "void" : expectedType;
        for (const auto &arg : expr.arguments) {
          if (auto id = lowerExpression(arg, out)) op.operands.push_back(*id);
        }
        const auto id = op.id;
        out.push_back(std::move(op));
        return id;
      }
      std::vector<CallableValueId> operands;
      std::string lifeAttr;
      const bool isIndexedAccess =
          (name == "host::load" || name == "host::store" ||
           name == "gpu::load" || name == "gpu::store");
      std::size_t runtimeArgIdx = 0;
      for (std::size_t i = 0; i < expr.arguments.size(); ++i) {
        const auto &arg = expr.arguments[i];
        if (arg.kind == ast::ExpressionKind::ContextReference) {
          if (arg.name.str() != contextParamName_) lifeAttr = arg.name.str();
          continue;
        }
        const std::string argExpected =
            (isIndexedAccess && runtimeArgIdx == 1) ? "index" : "";
        if (auto id = lowerExpression(arg, out, argExpected)) operands.push_back(*id);
        ++runtimeArgIdx;
      }
      CallableOperationKind kind = CallableOperationKind::Call;
      std::string calleeKind = "host_builtin";
      if (name == "gpu::alloc" || name == "host::alloc") {
        kind = CallableOperationKind::Alloc;
        calleeKind = "alloc_buffer";
      } else if (name == "view" || name == "mut_view") {
        kind = CallableOperationKind::BorrowView;
        calleeKind = "borrow_view";
      } else if (name.starts_with("gpu::") &&
                 (name == "gpu::global_id" || name == "gpu::thread_id" ||
                  name == "gpu::block_id" || name == "gpu::block_dim" ||
                  name == "gpu::load" || name == "gpu::store" ||
                  name == "gpu::barrier" || name == "gpu::warp_barrier")) {
        calleeKind = "gpu_builtin";
      }
      auto op = makeOp(kind, name, expr.location);
      const std::string resTy =
          expectedType.empty() ? inferExprType(expr) : expectedType;
      op.attributes["type"] = resTy;
      op.attributes["callee_kind"] = calleeKind;
      op.attributes["await"] = "false";
      if (!lifeAttr.empty()) op.attributes["lifetime"] = lifeAttr;
      op.context = defaultContext_;
      op.operands = std::move(operands);
      const auto id = op.id;
      out.push_back(std::move(op));
      return resTy == "void" ? std::nullopt : std::optional<CallableValueId>{id};
    }
    if (expr.kind == ast::ExpressionKind::Perform) {
      std::vector<CallableValueId> operands;
      for (const auto &arg : expr.arguments) {
        if (auto id = lowerExpression(arg, out)) operands.push_back(*id);
      }
      auto op = makeOp(CallableOperationKind::Perform, expr.name.str(), expr.location);
      const std::string opName = expr.name.components.back();
      ast::QualifiedName aliasQ = expr.name;
      aliasQ.components.pop_back();
      op.attributes["alias"] = aliasQ.str();
      op.attributes["effect"] = aliasQ.str();
      op.attributes["operation"] = opName;
      op.attributes["type"] = expectedType.empty() ? "void" : expectedType;
      op.operands = std::move(operands);
      const auto id = op.id;
      out.push_back(std::move(op));
      return id;
    }
    return std::nullopt;
  }

  void lowerBlockInto(const ast::Statement &block,
                      std::vector<CallableOperation> &out, bool nested) {
    if (nested) scopes_.emplace_back();
    for (const auto &stmt : block.statements) lowerStatement(stmt, out);
    if (nested) scopes_.pop_back();
  }

  void lowerStatement(const ast::Statement &stmt,
                      std::vector<CallableOperation> &out) {
    if (stmt.kind == ast::StatementKind::Block) {
      auto op = makeOp(CallableOperationKind::Block, "", stmt.location);
      lowerBlockInto(stmt, op.body, true);
      out.push_back(std::move(op));
      return;
    }
    if (stmt.kind == ast::StatementKind::Call) {
      if (stmt.expression) lowerExpression(*stmt.expression, out);
      return;
    }
    if (stmt.kind == ast::StatementKind::Return) {
      if (stmt.expression &&
          stmt.expression->kind == ast::ExpressionKind::Call &&
          stmt.expression->name.str() == "resume") {
        lowerExpression(*stmt.expression, out);
        return;
      }
      auto op = makeOp(CallableOperationKind::Return, "", stmt.location);
      if (stmt.expression) {
        if (auto id = lowerExpression(*stmt.expression, out))
          op.operands.push_back(*id);
      }
      out.push_back(std::move(op));
      return;
    }
    if (stmt.kind == ast::StatementKind::Assignment) {
      if (auto loc = findLocal(stmt.variable.name)) {
        if (stmt.expression) {
          if (auto valId = lowerExpression(*stmt.expression, out, loc->type)) {
            auto op = makeOp(CallableOperationKind::Assign, "", stmt.location);
            op.attributes["type"] = "void";
            op.operands = {loc->id, *valId};
            out.push_back(std::move(op));
          }
        }
      }
      return;
    }
    if (stmt.kind == ast::StatementKind::Variable) {
      const auto &v = stmt.variable;
      const bool isSlot = assigned_.contains(v.name);
      std::vector<CallableValueId> operands;
      if (v.initializer && v.initializer->kind != ast::ExpressionKind::Literal) {
        if (auto id = lowerExpression(*v.initializer, out, v.type.str()))
          operands.push_back(*id);
      }
      auto op = makeOp(CallableOperationKind::Variable, v.name, v.location);
      op.attributes = {
          {"initialized", v.initializer ? "true" : "false"},
          {"mutability", v.isConstant ? "const" : "mutable"},
          {"storage", "automatic"},
          {"type", v.type.str()}};
      if (isSlot) op.attributes["mutable_local"] = "true";
      op.operands = std::move(operands);
      if (v.initializer && v.initializer->kind == ast::ExpressionKind::Literal) {
        op.attributes["initializer.kind"] = literalKindName(v.initializer->literal.kind);
        op.attributes["initializer.value"] = v.initializer->literal.value;
      }
      scopes_.back().emplace(v.name, LocalBinding{op.id, v.type.str(), isSlot});
      out.push_back(std::move(op));
      return;
    }
    if (stmt.kind == ast::StatementKind::If) {
      auto op = makeOp(CallableOperationKind::If, "", stmt.location);
      if (stmt.expression) {
        if (auto cid = lowerExpression(*stmt.expression, op.condition, "bool"))
          op.operands.push_back(*cid);
      }
      auto thenBlk = makeOp(CallableOperationKind::Block, "", stmt.statements.at(0).location);
      lowerBlockInto(stmt.statements.at(0), thenBlk.body, true);
      op.body.push_back(std::move(thenBlk));
      if (!stmt.alternative.empty()) {
        auto elseBlk = makeOp(CallableOperationKind::Block, "", stmt.alternative.front().location);
        if (stmt.alternative.front().kind == ast::StatementKind::If) {
          lowerStatement(stmt.alternative.front(), elseBlk.body);
        } else {
          lowerBlockInto(stmt.alternative.front(), elseBlk.body, true);
        }
        op.alternative.push_back(std::move(elseBlk));
      }
      out.push_back(std::move(op));
      return;
    }
  }

  HandlerGraph &handler_;
  const ContextMap &contexts_;
  std::string contextParamName_;
  ContextMetadataRef defaultContext_;
  std::unordered_set<std::string> assigned_;
  std::vector<std::unordered_map<std::string, LocalBinding>> scopes_;
};

void lowerHandlers(const ast::Module &sourceModule, Module &module,
                   const sema::EffectAnalysis &effectAnalysis,
                   const ContextMap &contexts) {
  for (const auto &decl : sourceModule.handlers) {
    HandlerGraph hg;
    hg.name = decl.name.str();
    hg.handledEffect = decl.handledEffect.name.str();
    hg.handlerClass =
        sema::handlerClassName(effectAnalysis.handlerClasses.at(&decl));
    hg.handledLifetimes = decl.handledLifetimes;
    hg.location = decl.location;
    HandlerBodyLowering(hg, contexts).lower(decl);
    module.addHandlerGraph(std::move(hg));
  }
}

void lowerCallables(const ast::Module &sourceModule, Module &module,
                    const sema::CallableAnalysis &analysis,
                    const sema::EffectAnalysis &effectAnalysis,
                    const ContextMap &contexts) {
  for (const auto &kernel : sourceModule.kernels) {
    auto &graph = module.addKernelGraph(kernel.name.str(), kernel.location);
    CallableLowering(graph, sourceModule, analysis, effectAnalysis, contexts).lower(kernel, true);
  }
  for (const auto &procedure : sourceModule.procedures) {
    auto &graph = module.addProcedureGraph(procedure.name.str(), procedure.location);
    CallableLowering(graph, sourceModule, analysis, effectAnalysis, contexts).lower(procedure, false);
  }
  for (const auto &pipeline : sourceModule.pipelines) {
    for (const auto &stage : pipeline.stages) {
      auto &graph = module.addStageGraph(stage.name.str(), stage.location);
      CallableLowering(graph, sourceModule, analysis, effectAnalysis, contexts).lower(stage, false);
    }
  }
}

bool contextHasGrant(const Module &module,
                     const ContextMetadataRef &context,
                     const std::string &requiredCapability) {
  for (const Node &node : module.nodes()) {
    if (node.kind == NodeKind::Grant && node.context &&
        node.context->hasSameIdentity(*context) &&
        node.name == requiredCapability) {
      return true;
    }
  }
  return false;
}

bool clauseUsesGenericContext(
    const ast::AllowsClause &clause,
    const ast::ResourceTransitionDeclaration &transition) {
  if (!clause.context.arguments.empty() ||
      clause.context.name.components.size() != 1) {
    return false;
  }
  const std::string &name = clause.context.name.components.front();
  for (const ast::ContextParameter &parameter :
       transition.genericParameters) {
    if (parameter.name == name) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> collectContextTemplateParameters(
    const ast::ResourceDeclaration &resource) {
  std::vector<std::string> parameters;
  std::unordered_set<std::string> seen;
  for (const ast::ResourceTransitionDeclaration &transition :
       resource.transitions) {
    for (const ast::AllowsClause &clause : transition.allowsClauses) {
      if (!clauseUsesGenericContext(clause, transition)) {
        continue;
      }
      const std::string name = clause.context.name.components.front();
      if (seen.insert(name).second) {
        parameters.push_back(name);
      }
    }
  }
  return parameters;
}

std::vector<std::string> collectRequiredCapabilities(
    const ast::ResourceTransitionDeclaration &transition,
    const std::string &contextParameter) {
  std::vector<std::string> capabilities;
  std::unordered_set<std::string> seen;
  for (const ast::AllowsClause &clause : transition.allowsClauses) {
    if (!clauseUsesGenericContext(clause, transition) ||
        clause.context.name.components.front() != contextParameter) {
      continue;
    }
    for (const ast::TypeReference &capability : clause.capabilities) {
      const std::string canonicalCapability = capability.str();
      if (seen.insert(canonicalCapability).second) {
        capabilities.push_back(canonicalCapability);
      }
    }
  }
  return capabilities;
}

void lowerResourceContextTemplates(const ast::Module &sourceModule,
                                   Module &module,
                                   const ContextMap &contextsByIdentifier) {
  for (const ast::ResourceDeclaration &resource : sourceModule.resources) {
    for (const std::string &contextParameter :
         collectContextTemplateParameters(resource)) {
      ResourceContextTemplate &resourceTemplate =
          module.addResourceContextTemplate(resource.name.str(),
                                            contextParameter,
                                            resource.location);

      // Only locally declared contexts are candidates. External context
      // metadata is intentionally unavailable for a local grant proof.
      for (const ast::ContextDeclaration &context : sourceModule.contexts) {
        const ContextMetadataRef &contextMetadata =
            contextsByIdentifier.at(context.identifier);
        ContextTemplateSpecialization &specialization =
            resourceTemplate.addSpecialization(contextMetadata);

        for (const ast::ResourceTransitionDeclaration &transition :
             resource.transitions) {
          std::vector<std::string> requiredCapabilities =
              collectRequiredCapabilities(transition, contextParameter);
          if (requiredCapabilities.empty()) {
            continue;
          }

          std::vector<std::string> missingCapabilities;
          for (const std::string &requiredCapability :
               requiredCapabilities) {
            // Grant node names are canonical TypeReference strings, so this
            // exact comparison includes all nested generic arguments.
            if (!contextHasGrant(module, contextMetadata,
                                 requiredCapability)) {
              missingCapabilities.push_back(requiredCapability);
            }
          }

          specialization.checks.push_back(ResourceTypeCheck{
              transition.name, std::move(requiredCapabilities),
              std::move(missingCapabilities), transition.location});
        }
      }
    }
  }
}

// Add typed entries while structured types and resolved expressions are
// available, in addition to each resource's validated initial state.
void lowerEntryStates(const ast::Module &source, Module &module,
                      const sema::CallableAnalysis &analysis) {
  std::map<std::string, std::pair<std::size_t, ResourceNodeId>> resources;
  std::map<std::string, std::pair<std::size_t, DefinitionReference>> protocols;
  for (std::size_t index = 0; index < module.resourceGraphs().size(); ++index) {
    const auto &graph = module.resourceGraphs()[index];
    for (const auto &state : graph.states())
      resources.emplace(graph.name() + "::" + state.name, std::pair{index, state.id});
  }
  for (std::size_t index = 0; index < module.protocolGraphs().size(); ++index) {
    for (const auto &member : module.protocolGraphs()[index].members) {
      const auto target = module.resourceGraphs()[member.graph].references()[member.member].target;
      protocols.emplace(module.definitionName(target), std::pair{index, target});
    }
  }
  const auto protocolEntry = [&](const std::string &name) {
    const auto found = protocols.find(name);
    if (found == protocols.end()) return;
    const auto [index, reference] = found->second;
    auto &entries = module.protocolGraphs()[index].entryStates;
    if (std::none_of(entries.begin(), entries.end(), [&](const auto &entry) {
          return entry.kind == reference.kind && entry.index == reference.index;
        }))
      entries.push_back(reference);
  };
  std::function<void(const ast::TypeReference &)> type;
  type = [&](const auto &reference) {
    const auto name = reference.name.str();
    if (const auto found = resources.find(name); found != resources.end()) {
      const auto [graph, state] = found->second;
      module.resourceGraphs()[graph].addEntryState(state);
    }
    protocolEntry(name);
    if (reference.name.components.size() > 1 && !reference.arguments.empty()) {
      auto owner = reference.name.components;
      owner.pop_back();
      protocolEntry(ast::QualifiedName{owner, reference.location}.str() + "::" +
                    reference.arguments.front().name.str());
    }
    for (const auto &argument : reference.arguments) type(argument);
  };
  std::function<void(const ast::Expression &)> expression;
  expression = [&](const auto &value) {
    if (const auto found = analysis.expressions.find(&value); found != analysis.expressions.end())
      type(found->second.type.reference);
    for (const auto &argument : value.arguments) expression(argument);
  };
  std::function<void(const ast::Statement &)> statement;
  statement = [&](const auto &value) {
    if (value.kind == ast::StatementKind::Variable) {
      type(value.variable.type.reference);
      if (value.variable.initializer) expression(*value.variable.initializer);
    }
    if (value.expression) expression(*value.expression);
    for (const auto &nested : value.statements) statement(nested);
    for (const auto &nested : value.alternative) statement(nested);
  };
  const auto callable = [&](const ast::CallableDeclaration &value) {
    for (const auto &parameter : value.parameters) type(parameter.type.reference);
    type(value.resultType.reference);
    statement(value.body);
  };
  for (const auto &kernel : source.kernels) callable(kernel);
  for (const auto &procedure : source.procedures) callable(procedure);
  for (const auto &resource : source.resources) {
    for (const auto &state : resource.states)
      for (const auto &field : state.fields) type(field.type.reference);
    for (const auto &transition : resource.transitions)
      for (const auto &parameter : transition.parameters) type(parameter.type.reference);
  }
  for (const auto &protocol : source.protocols)
    for (const auto &state : protocol.states)
      for (const auto &message : state.messages)
        for (const auto &field : message.payload) type(field.type.reference);
  for (const auto &pipeline : source.pipelines) {
    for (const auto &parameter : pipeline.parameters) type(parameter.type.reference);
    for (const auto &state : pipeline.states) type(state.type.reference);
    for (const auto &stage : pipeline.stages) callable(stage);
    for (const auto &edge : pipeline.edges) {
      for (const auto &property : edge.properties)
        if (property.name == "initial")
          protocolEntry(edge.type.arguments.front().name.str() + "::" + property.str());
    }
  }
}

} // namespace

Module lowerModule(const ast::Module &sourceModule, std::string sourceName, bool contextOnly) {
  sema::validateContexts(sourceModule);
  sema::validateResources(sourceModule);
  const auto effectAnalysis = sema::validateEffectsAndHandlers(sourceModule);
  sema::validateCompositions(sourceModule);
  const auto callableAnalysis = sema::validateCallables(sourceModule, contextOnly);

  Module graph(std::move(sourceName));
  ContextMap contextsByIdentifier;
  ContextTypeMap contextsByType;
  ContextMap externalContexts;

  for (const ast::ContextDeclaration &context : sourceModule.contexts) {
    const std::string name = context.typeName();
    ContextMetadataRef metadata = graph.addContextMetadata(
        name, context.identifier, context.genericArity(),
        ContextResolution::Declared, context.location);
    contextsByIdentifier.emplace(context.identifier, metadata);
    contextsByType[name].push_back(std::move(metadata));
  }

  for (const ast::ContextDeclaration &context : sourceModule.contexts) {
    const ContextMetadataRef &contextMetadata =
        contextsByIdentifier.at(context.identifier);
    NodeMap variables;

    for (const ast::ContextParameter &parameter : context.parameters) {
      const NodeId variableNode = graph.addNode(
          NodeKind::ContextVariable, parameter.name,
          {{"constraint", parameter.constraint.str()}}, contextMetadata,
          parameter.location);
      variables.emplace(parameter.name, variableNode);
    }

    for (const ast::GrantDeclaration &grant : context.grants) {
      const NodeId grantNode = graph.addNode(
          NodeKind::Grant, grant.capability.str(),
          {{"arity", std::to_string(grant.capability.arguments.size())},
           {"capability", grant.capability.name.str()}},
          contextMetadata, grant.location);

      for (std::size_t index = 0; index < grant.capability.arguments.size();
           ++index) {
        addArgumentEdges(graph, grantNode, grant.capability.arguments[index],
                         std::to_string(index), variables);
      }

      if (grant.capability.name.str() == "defer" &&
          grant.capability.arguments.size() == 1) {
        const ast::TypeReference &target = grant.capability.arguments.front();
        EdgeTarget targetEntity = getTransitionTarget(
            graph, target, contextsByIdentifier, contextsByType, variables,
            externalContexts);
        if (const NodeId *targetNode = std::get_if<NodeId>(&targetEntity)) {
          graph.addEdge(grantNode, *targetNode, EdgeKind::Transition,
                        {{"target_type", target.str()}});
        } else {
          graph.addContextEdge(
              grantNode, std::get<ContextMetadataRef>(std::move(targetEntity)),
              EdgeKind::Transition, {{"target_type", target.str()}});
        }
      }
    }
  }

  lowerHandlers(sourceModule, graph, effectAnalysis, contextsByIdentifier);
  lowerCallables(sourceModule, graph, callableAnalysis, effectAnalysis, contextsByIdentifier);
  lowerResources(sourceModule, graph);
  lowerCompositions(sourceModule, graph);
  lowerResourceContextTemplates(sourceModule, graph, contextsByIdentifier);
  lowerEntryStates(sourceModule, graph, callableAnalysis);

  return graph;
}

Module lowerContexts(const ast::Module &sourceModule, std::string sourceName) {
  return lowerModule(sourceModule, std::move(sourceName));
}

} // namespace metreon::graphir
