#include "metreon/Sema/ContextValidator.h"
#include "metreon/Sema/CallableValidator.h"

#include "metreon/Basic/Diagnostic.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metreon::sema {

namespace {

bool isSimpleTypeNamed(const ast::TypeReference &type,
                       const std::string &name) {
  return type.arguments.empty() && type.name.components.size() == 1 &&
         type.name.components.front() == name;
}

bool hasOwnedEventEvidence(const ast::ResourceStateDeclaration &state) {
  for (const ast::ResourceField &field : state.fields) {
    if (field.type.ownership == ast::OwnershipQualifier::Own &&
        field.type.reference.name.str() == "event" &&
        !field.type.reference.arguments.empty()) {
      return true;
    }
  }
  return false;
}

bool hasAwaitCapabilityEvidence(
    const ast::ResourceTransitionDeclaration &transition) {
  for (const ast::TransitionParameter &evidence : transition.parameters) {
    if (!evidence.isContextEvidence || evidence.name != "cx" ||
        evidence.type.ownership != ast::OwnershipQualifier::None ||
        !evidence.type.reference.arguments.empty() ||
        evidence.type.reference.name.components.size() != 1) {
      continue;
    }

    const std::string &contextName =
        evidence.type.reference.name.components.front();
    bool isContextParameter = false;
    for (const ast::ContextParameter &parameter :
         transition.genericParameters) {
      if (parameter.name == contextName &&
          isSimpleTypeNamed(parameter.constraint, "Context")) {
        isContextParameter = true;
        break;
      }
    }
    if (!isContextParameter) {
      continue;
    }

    for (const ast::AllowsClause &clause : transition.allowsClauses) {
      if (!isSimpleTypeNamed(clause.context, contextName)) {
        continue;
      }
      for (const ast::TypeReference &capability : clause.capabilities) {
        if (isSimpleTypeNamed(capability, "gpu_await")) {
          return true;
        }
        if (capability.name.str() == "await_completion" &&
            capability.arguments.size() == 1) {
          const std::string arg = capability.arguments[0].str();
          if (arg == "tpu::LocalDma" || arg == "tpu::RemoteDma") {
            return true;
          }
        }
      }
    }
  }
  return false;
}

} // namespace

void validateContexts(const ast::Module &module) {
  // Validate top-level `type` alias declarations (uniqueness & acyclicity).
  std::unordered_map<std::string, const ast::TypeAliasDeclaration *> aliasesByName;
  for (const ast::TypeAliasDeclaration &alias : module.typeAliases) {
    const std::string aliasName = alias.name.str();
    if (!aliasesByName.emplace(aliasName, &alias).second) {
      throw DiagnosticError({"sema.duplicate_type_alias",
                             "duplicate type alias `" + aliasName + "`",
                             alias.location});
    }
    std::unordered_set<std::string> paramNames;
    for (const ast::ContextParameter &param : alias.parameters) {
      if (!paramNames.insert(param.name).second) {
        throw DiagnosticError({"sema.duplicate_type_alias_parameter",
                               "duplicate parameter `" + param.name +
                                   "` in type alias `" + aliasName + "`",
                               param.location});
      }
    }
  }
  for (const ast::TypeAliasDeclaration &alias : module.typeAliases) {
    std::unordered_set<std::string> visiting;
    std::function<void(const ast::TypeReference &, SourceLocation)> checkCycle =
        [&](const ast::TypeReference &ref, SourceLocation loc) {
          const std::string n = ref.name.str();
          if (visiting.contains(n)) {
            throw DiagnosticError({"sema.cyclic_type_alias",
                                   "cyclic type alias involving `" + n + "`",
                                   loc});
          }
          if (auto it = aliasesByName.find(n); it != aliasesByName.end()) {
            visiting.insert(n);
            checkCycle(it->second->target, it->second->location);
            visiting.erase(n);
          }
          for (const auto &arg : ref.arguments) checkCycle(arg, loc);
        };
    visiting.insert(alias.name.str());
    checkCycle(alias.target, alias.location);
  }

  std::unordered_set<std::string> contextIdentifiers;

  for (const ast::ContextDeclaration &context : module.contexts) {
    const std::string contextName = context.typeName();
    if (!context.name.components.empty() && context.name.components.back() == "Loop" &&
        !context.grants.empty())
      throw DiagnosticError({"sema.loop_context_grants", "loop contexts cannot declare grants", context.location});
    if (!contextIdentifiers.insert(context.identifier).second) {
      throw DiagnosticError(
          {"sema.duplicate_context_identifier",
           "duplicate context identifier `" + context.identifier + "`",
           context.identifierLocation});
    }

    std::unordered_set<std::string> parameterNames;
    for (const ast::ContextParameter &parameter : context.parameters) {
      if (!parameterNames.insert(parameter.name).second) {
        throw DiagnosticError(
            {"sema.duplicate_context_variable",
             "duplicate context variable `" + parameter.name + "` in `" +
                 context.identifier + "` of type `" + contextName + "`",
             parameter.location});
      }
    }

    std::unordered_set<std::string> grantNames;
    for (const ast::GrantDeclaration &grant : context.grants) {
      const std::string grantName = grant.capability.str();
      if (!grantNames.insert(grantName).second) {
        throw DiagnosticError({"sema.duplicate_grant",
                               "duplicate grant `" + grantName + "` in `" +
                                   context.identifier + "` of type `" +
                                   contextName + "`",
                               grant.location});
      }

      if (grant.capability.name.str() == "defer" &&
          grant.capability.arguments.size() != 1) {
        throw DiagnosticError(
            {"sema.defer_arity",
             "`defer` requires exactly one target context argument",
             grant.location});
      }
    }
  }
}

void validateResources(const ast::Module &module) {
  std::unordered_set<std::string> secondClassCapabilities;
  for (const ast::EffectDeclaration &eff : module.effects) {
    secondClassCapabilities.insert(eff.name.str());
  }
  for (const ast::HandlerDeclaration &h : module.handlers) {
    secondClassCapabilities.insert(h.name.str());
  }
  auto rejectSecondClassType = [&](auto &&self, const ast::TypeReference &ref,
                                   SourceLocation loc) -> void {
    if (secondClassCapabilities.contains(ref.name.str())) {
      throw DiagnosticError(
          {"sema.escaping_handler_capability",
           "second-class effect or handler capability `" + ref.name.str() +
               "` cannot be stored in a resource state field",
           loc});
    }
    for (const ast::TypeReference &arg : ref.arguments) {
      self(self, arg, loc);
    }
  };

  std::unordered_set<std::string> resourceNames;
  std::unordered_map<std::string, const ast::ResourceDeclaration *> resourcesByName;

  for (const ast::ResourceDeclaration &resource : module.resources) {
    const std::string resourceName = resource.name.str();
    if (!resourceNames.insert(resourceName).second) {
      throw DiagnosticError({"sema.duplicate_resource",
                             "duplicate resource declaration `" +
                                 resourceName + "`",
                             resource.location});
    }
    resourcesByName.emplace(resourceName, &resource);
    if (!resource.soaPolicy.empty() && resource.soaPolicy != "shared_pool" &&
        resource.soaPolicy != "global_pool" &&
        resource.soaPolicy != "local_slot" &&
        resource.soaPolicy != "tpu_hbm_pool" &&
        resource.soaPolicy != "tpu_vmem_pool" &&
        resource.soaPolicy != "tpu_smem_pool") {
      throw DiagnosticError({"sema.invalid_soa_policy",
                             "invalid resource SoA policy `" +
                                 resource.soaPolicy +
                                 "`; expected `shared_pool`, `global_pool`, "
                                 "`local_slot`, `tpu_hbm_pool`, "
                                 "`tpu_vmem_pool`, or `tpu_smem_pool`",
                             resource.location});
    }

    std::unordered_set<std::string> resourceParameterNames;
    for (const ast::ContextParameter &parameter : resource.parameters) {
      if (!resourceParameterNames.insert(parameter.name).second) {
        throw DiagnosticError(
            {"sema.duplicate_resource_variable",
             "duplicate resource variable `" + parameter.name + "` in `" +
                 resourceName + "`",
             parameter.location});
      }
    }

    std::unordered_set<std::string> resourceLifetimeNames;
    for (const ast::TransitionParameter &lifetimeParam :
         resource.lifetimeParameters) {
      if (!resourceLifetimeNames.insert(lifetimeParam.name).second ||
          resourceParameterNames.contains(lifetimeParam.name)) {
        throw DiagnosticError(
            {"sema.duplicate_lifetime",
             "duplicate lifetime parameter `@" + lifetimeParam.name + "` in `" +
                 resourceName + "`",
             lifetimeParam.location});
      }
    }

    std::unordered_set<std::string> stateNames;
    std::unordered_map<std::string, SourceLocation> stateLocations;
    std::unordered_map<std::string, const ast::ResourceStateDeclaration *>
        statesByName;
    for (const ast::ResourceStateDeclaration &state : resource.states) {
      if (!stateNames.insert(state.name).second) {
        throw DiagnosticError({"sema.duplicate_resource_state",
                               "duplicate state `" + state.name + "` in `" +
                                   resourceName + "`",
                               state.location});
      }
      stateLocations.emplace(state.name, state.location);
      statesByName.emplace(state.name, &state);

      std::unordered_set<std::string> fieldNames;
      for (const ast::ResourceField &field : state.fields) {
        if (!fieldNames.insert(field.name).second) {
          throw DiagnosticError(
              {"sema.duplicate_resource_field",
               "duplicate field `" + field.name + "` in state `" +
                   state.name + "`",
               field.location});
        }
        if (field.type.lifetime &&
            !resourceLifetimeNames.contains(*field.type.lifetime)) {
          throw DiagnosticError(
              {"sema.unknown_lifetime",
               "unknown lifetime `@" + *field.type.lifetime + "` on field `" +
                   field.name + "` in `" + resourceName + "`",
               field.location});
        }
        rejectSecondClassType(rejectSecondClassType, field.type.reference,
                              field.location);
      }
    }

    const std::unordered_set<std::string> allowedAccumulatorScopes = {
        "thread", "warp", "block", "device", "cluster", "host::pinned",
        "tpu::mxu", "tpu::vreg", "tpu::vmem", "tpu::smem"};
    std::unordered_set<std::string> accumulatedStates;
    for (const ast::ResourceAccumulatorDeclaration &accumulator :
         resource.accumulators) {
      const auto stateLocation = stateLocations.find(accumulator.stateName);
      if (stateLocation == stateLocations.end()) {
        throw DiagnosticError(
            {"sema.unknown_accumulator_state",
             "accumulator refers to unknown state `" + accumulator.stateName +
                 "` in `" + resourceName + "`",
             accumulator.stateLocation});
      }
      if (stateLocation->second.offset >= accumulator.location.offset) {
        throw DiagnosticError(
            {"sema.accumulator_before_state",
             "state `" + accumulator.stateName +
                 "` must be declared before its accumulator",
             accumulator.stateLocation});
      }
      if (!accumulatedStates.insert(accumulator.stateName).second) {
        throw DiagnosticError(
            {"sema.duplicate_state_accumulator",
             "state `" + accumulator.stateName +
                 "` has more than one accumulator in `" + resourceName + "`",
             accumulator.stateLocation});
      }

      const std::string scope = accumulator.scope.str();
      if (allowedAccumulatorScopes.find(scope) ==
          allowedAccumulatorScopes.end()) {
        throw DiagnosticError(
            {"sema.invalid_accumulator_scope",
             "invalid accumulator scope `" + scope +
                 "`; expected thread, warp, block, device, cluster, or "
                 "host::pinned",
             accumulator.scope.location});
      }
      if (!accumulator.op.empty() && accumulator.op != "add" &&
          accumulator.op != "mul" && accumulator.op != "min" &&
          accumulator.op != "max") {
        throw DiagnosticError(
            {"sema.invalid_accumulator_op",
             "invalid accumulator op `" + accumulator.op +
                 "`; expected `add`, `mul`, `min`, or `max`",
             accumulator.location});
      }
    }

    std::unordered_map<std::string, std::vector<std::string>>
        transitionsByState;
    for (const ast::ResourceTransitionDeclaration &transition :
         resource.transitions) {
      std::unordered_set<std::string> genericParameterNames;
      for (const ast::ContextParameter &parameter :
           transition.genericParameters) {
        if (!genericParameterNames.insert(parameter.name).second) {
          throw DiagnosticError(
              {"sema.duplicate_transition_variable",
               "duplicate transition variable `" + parameter.name +
                   "` in transition `" + transition.name + "`",
               parameter.location});
        }
      }

      std::unordered_set<std::string> parameterNames;
      std::unordered_set<std::string> transitionLifetimes = resourceLifetimeNames;
      const ast::TransitionParameter *selfParameter = nullptr;
      for (const ast::TransitionParameter &parameter : transition.parameters) {
        if (!parameterNames.insert(parameter.name).second) {
          throw DiagnosticError(
              {"sema.duplicate_transition_parameter",
               "duplicate parameter `" + parameter.name +
                   "` in transition `" + transition.name + "`",
               parameter.location});
        }
        if (parameter.isLifetimeEvidence) {
          if (!transitionLifetimes.insert(parameter.name).second) {
            throw DiagnosticError(
                {"sema.duplicate_lifetime",
                 "duplicate lifetime parameter `@" + parameter.name +
                     "` in transition `" + transition.name + "`",
                 parameter.location});
          }
          continue;
        }
        if (parameter.type.lifetime &&
            !transitionLifetimes.contains(*parameter.type.lifetime)) {
          throw DiagnosticError(
              {"sema.unknown_lifetime",
               "unknown lifetime `@" + *parameter.type.lifetime +
                   "` on parameter `" + parameter.name + "` in transition `" +
                   transition.name + "`",
               parameter.location});
        }
        if (parameter.name == "self") {
          selfParameter = &parameter;
        }
      }
      for (const ast::OutlivesClause &clause : transition.outlivesClauses) {
        if (!transitionLifetimes.contains(clause.longer) ||
            !transitionLifetimes.contains(clause.shorter)) {
          throw DiagnosticError(
              {"sema.unknown_lifetime",
               "outlives clause `" + clause.str() +
                   "` references an undeclared lifetime in transition `" +
                   transition.name + "`",
               clause.location});
        }
      }

      if (selfParameter == nullptr) {
        throw DiagnosticError(
            {"sema.missing_transition_self",
             "resource transition `" + transition.name +
                 "` requires a `self` state parameter",
             transition.location});
      }
      if (selfParameter->type.ownership != ast::OwnershipQualifier::Own) {
        throw DiagnosticError(
            {"sema.transition_self_not_owned",
             "resource transition `" + transition.name +
                 "` must consume `self` with `own`",
             selfParameter->location});
      }

      const std::string sourceState =
          selfParameter->type.reference.name.str();
      if (stateNames.find(sourceState) == stateNames.end()) {
        throw DiagnosticError(
            {"sema.unknown_transition_source",
             "transition `" + transition.name + "` refers to unknown state `" +
                 sourceState + "`",
             selfParameter->location});
      }

      const std::string targetState = transition.resultState.name.str();
      if (stateNames.find(targetState) == stateNames.end()) {
        throw DiagnosticError(
            {"sema.unknown_transition_target",
             "transition `" + transition.name + "` refers to unknown state `" +
                 targetState + "`",
             transition.resultState.location});
      }

      transitionsByState[sourceState].push_back(targetState);

      if (!transition.implKind.empty() &&
          transition.implKind != "async_copy_issue" &&
          transition.implKind != "async_copy_wait" &&
          transition.implKind != "repack" &&
          transition.implKind != "accumulator_commit" &&
          transition.implKind != "tpu_dma_issue" &&
          transition.implKind != "tpu_dma_wait" &&
          transition.implKind != "tpu_matmul" &&
          transition.implKind != "tpu_semaphore") {
        throw DiagnosticError(
            {"sema.invalid_transition_impl",
             "invalid transition implementation kind `" + transition.implKind +
                 "`; expected `async_copy_issue`, `async_copy_wait`, "
                 "`repack`, `accumulator_commit`, `tpu_dma_issue`, "
                 "`tpu_dma_wait`, `tpu_matmul`, or `tpu_semaphore`",
             transition.location});
      }

      if (transition.isAwait) {
        const ast::ResourceStateDeclaration &source =
            *statesByName.at(sourceState);
        if (!hasOwnedEventEvidence(source)) {
          throw DiagnosticError(
              {"sema.await_missing_event_evidence",
               "await transition `" + transition.name + "` in `" +
                   resourceName + "` requires its source state `" +
                   sourceState + "` to contain an `own event<...>` field",
               transition.location});
        }
        if (!hasAwaitCapabilityEvidence(transition)) {
          throw DiagnosticError(
              {"sema.await_missing_capability_evidence",
               "await transition `" + transition.name + "` in `" +
                   resourceName +
                   "` requires `@cx: C` evidence for a `C: Context` "
                   "parameter and `where C allows {gpu_await}` or "
                   "`where C allows {await_completion<tpu::LocalDma|tpu::RemoteDma>}`",
               transition.location});
        }
      }
    }

    if (!resource.states.empty()) {
      std::unordered_set<std::string> reachableStates;
      std::vector<std::string> worklist = {resource.states.front().name};
      reachableStates.insert(resource.states.front().name);

      for (std::size_t index = 0; index < worklist.size(); ++index) {
        const auto outgoing = transitionsByState.find(worklist[index]);
        if (outgoing == transitionsByState.end()) {
          continue;
        }
        for (const std::string &target : outgoing->second) {
          if (reachableStates.insert(target).second) {
            worklist.push_back(target);
          }
        }
      }

      for (const ast::ResourceStateDeclaration &state : resource.states) {
        if (reachableStates.find(state.name) == reachableStates.end()) {
          throw DiagnosticError(
              {"sema.unreachable_resource_state",
               "state `" + state.name + "` in resource `" + resourceName +
                   "` is unreachable from entry state `" +
                   resource.states.front().name + "`",
               state.location});
        }
      }
    }
  }

  std::unordered_set<std::string> poolNames;
  for (const ast::ResourcePoolDeclaration &pool : module.resourcePools) {
    if (!poolNames.insert(pool.name).second) {
      throw DiagnosticError({"sema.duplicate_resource_pool",
                             "duplicate resource pool `" + pool.name + "`",
                             pool.location});
    }
    const std::string targetName = pool.resourceType.name.str();
    const auto found = resourcesByName.find(targetName);
    if (found == resourcesByName.end()) {
      throw DiagnosticError({"sema.unknown_resource_pool_target",
                             "resource pool `" + pool.name +
                                 "` targets unknown resource `" + targetName +
                                 "`",
                             pool.resourceType.location});
    }
    if (pool.resourceType.arguments.size() != found->second->parameters.size()) {
      throw DiagnosticError({"sema.resource_pool_arity",
                             "resource pool `" + pool.name +
                                 "` generic arity disagrees with resource `" +
                                 targetName + "`",
                             pool.resourceType.location});
    }
    if (pool.capacity && *pool.capacity <= 0) {
      throw DiagnosticError({"sema.invalid_resource_pool_property",
                             "resource pool `" + pool.name +
                                 "` capacity must be positive",
                             pool.location});
    }
    if (pool.tileExtent && *pool.tileExtent <= 0) {
      throw DiagnosticError({"sema.invalid_resource_pool_property",
                             "resource pool `" + pool.name +
                                 "` tile_extent must be positive",
                             pool.location});
    }
    for (std::int64_t dim : pool.tileShape) {
      if (dim <= 0) {
        throw DiagnosticError({"sema.invalid_resource_pool_property",
                               "resource pool `" + pool.name +
                                   "` tile_shape dimensions must be positive",
                               pool.location});
      }
    }
  }
}

void validateKernels(const ast::Module &module) {
  static_cast<void>(validateCallables(module));
}

} // namespace metreon::sema
