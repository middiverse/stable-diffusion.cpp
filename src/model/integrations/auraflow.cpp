#include "model/diffusion/auraflow.hpp"
#include "conditioning/conditioner.hpp"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_auraflow(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        result.conditioner = std::make_shared<AuraFlowEmbedder>(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                                tensor_storage_map,
                                                                weight_manager,
                                                                tokenizers);
    }
    if (ctx.build_diffusion) {
        result.diffusion = std::make_shared<AuraFlow::AuraFlowRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                      tensor_storage_map,
                                                                      "model.diffusion_model",
                                                                      weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& auraflow_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version                        = VERSION_AURAFLOW;
            definition.geometry                       = {2, 4, 3};
            definition.name                           = "AuraFlow";
            definition.id                             = "auraflow";
            definition.traits.is_dit                  = true;
            definition.sampling                       = {FLOW_PRED, 1.73f};
            definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.build                          = build_auraflow;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}
