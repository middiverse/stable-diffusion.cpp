#ifndef __SD_MODEL_DIFFUSION_AURAFLOW_HPP__
#define __SD_MODEL_DIFFUSION_AURAFLOW_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/mmdit.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

// Ref: https://github.com/cloneofsimo/minRF (original AuraFlow layout, also used by ComfyUI)
// Ref: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/auraflow_transformer_2d.py

namespace AuraFlow {
    constexpr int AURAFLOW_GRAPH_SIZE = 20480;
    constexpr int TIME_EMBED_DIM      = 256;
    constexpr int64_t HEAD_DIM        = 256;
    constexpr float NORM_EPS          = 1e-5f;

    struct AuraFlowConfig {
        int64_t in_channels   = 4;
        int64_t patch_size    = 2;
        int64_t hidden_size   = 3072;
        int64_t num_heads     = 12;
        int64_t cond_seq_dim  = 2048;
        int64_t ffn_dim       = 8192;
        int64_t max_side      = 32;
        int64_t num_registers = 8;
        int num_double_layers = 4;
        int num_single_layers = 32;

        static AuraFlowConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            AuraFlowConfig config;
            auto find = [&](const std::string& suffix) -> const TensorStorage* {
                auto it = weights.find(prefix + "." + suffix);
                return it == weights.end() ? nullptr : &it->second;
            };
            if (auto w = find("init_x_linear.weight")) {
                config.hidden_size = w->ne[1];
                config.in_channels = w->ne[0] / (config.patch_size * config.patch_size);
            }
            config.num_heads = std::max<int64_t>(1, config.hidden_size / HEAD_DIM);
            if (auto w = find("cond_seq_linear.weight")) {
                config.cond_seq_dim = w->ne[0];
            }
            if (auto w = find("double_layers.0.mlpX.c_fc1.weight")) {
                config.ffn_dim = w->ne[1];
            } else if (auto w = find("single_layers.0.mlp.c_fc1.weight")) {
                config.ffn_dim = w->ne[1];
            }
            if (auto w = find("positional_encoding")) {
                // The table covers a square grid of patches.
                config.max_side = static_cast<int64_t>(std::lround(std::sqrt(static_cast<double>(w->ne[1]))));
            }
            if (auto w = find("register_tokens")) {
                config.num_registers = w->ne[1];
            }
            auto count = [&](const std::string& group) {
                int layers                     = 0;
                const std::string block_prefix = prefix + "." + group + ".";
                for (const auto& [name, _] : weights) {
                    if (starts_with(name, block_prefix)) {
                        layers = std::max(layers, atoi(name.substr(block_prefix.size()).c_str()) + 1);
                    }
                }
                return layers;
            };
            config.num_double_layers = count("double_layers");
            config.num_single_layers = count("single_layers");
            LOG_VERBOSE("auraflow: double = %d, single = %d, hidden = %" PRId64 ", heads = %" PRId64 ", grid = %" PRId64,
                        config.num_double_layers, config.num_single_layers, config.hidden_size, config.num_heads, config.max_side);
            return config;
        }
    };

    // Affine-free LayerNorm, as in the reference.
    static ggml_tensor* norm(GGMLRunnerContext* ctx, ggml_tensor* x) {
        return ggml_norm(ctx->ggml_ctx, x, NORM_EPS);
    }

    static ggml_tensor* gate(GGMLRunnerContext* ctx, ggml_tensor* y, ggml_tensor* g) {
        // y: [N, L, C], g: [N, C]
        g = ggml_reshape_3d(ctx->ggml_ctx, g, g->ne[0], 1, g->ne[1]);
        return ggml_mul(ctx->ggml_ctx, y, g);
    }

    class MLP : public GGMLBlock {
    public:
        MLP(int64_t dim, int64_t hidden) {
            blocks["c_fc1"]  = std::make_shared<Linear>(dim, hidden, false);
            blocks["c_fc2"]  = std::make_shared<Linear>(dim, hidden, false);
            blocks["c_proj"] = std::make_shared<Linear>(hidden, dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto a = std::dynamic_pointer_cast<Linear>(blocks["c_fc1"])->forward(ctx, x);
            auto b = std::dynamic_pointer_cast<Linear>(blocks["c_fc2"])->forward(ctx, x);
            x      = ggml_swiglu_split(ctx->ggml_ctx, a, b);
            return std::dynamic_pointer_cast<Linear>(blocks["c_proj"])->forward(ctx, x);
        }
    };

    // Projections for one stream: q, k, v, o. "w1*" or "w2*" in the weights.
    struct Heads {
        ggml_tensor* q;
        ggml_tensor* k;
        ggml_tensor* v;
    };

    class Attention : public GGMLBlock {
        int64_t num_heads;
        int streams;

        Heads project(GGMLRunnerContext* ctx, ggml_tensor* x, int stream) {
            // x: [N, L, dim] -> q, k, v: [N, L, n_head, d_head], q and k normalised per head
            auto c      = ctx->ggml_ctx;
            auto name   = "w" + std::to_string(stream);
            auto linear = [&](const char* part) {
                return std::dynamic_pointer_cast<Linear>(blocks[name + part])->forward(ctx, x);
            };
            int64_t dim  = x->ne[0];
            int64_t L    = x->ne[1];
            int64_t N    = x->ne[2];
            int64_t head = dim / num_heads;
            auto split   = [&](ggml_tensor* t) { return ggml_reshape_4d(c, t, head, num_heads, L, N); };
            return {
                ggml_norm(c, split(linear("q")), NORM_EPS),
                ggml_norm(c, split(linear("k")), NORM_EPS),
                split(linear("v")),
            };
        }

        static ggml_tensor* flatten_heads(ggml_context* c, ggml_tensor* t) {
            // [N, L, n_head, d_head] -> [N * n_head, L, d_head]
            t = ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
            return ggml_reshape_3d(c, t, t->ne[0], t->ne[1], t->ne[2] * t->ne[3]);
        }

    public:
        Attention(int64_t dim, int64_t num_heads, int streams)
            : num_heads(num_heads), streams(streams) {
            for (int stream = 1; stream <= streams; ++stream) {
                auto name = "w" + std::to_string(stream);
                for (const char* part : {"q", "k", "v", "o"}) {
                    blocks[name + part] = std::make_shared<Linear>(dim, dim, false);
                }
            }
        }

        // Joint attention over [c, x]. With one stream, only c is used.
        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx, ggml_tensor* c_in, ggml_tensor* x_in) {
            auto c      = ctx->ggml_ctx;
            Heads heads = project(ctx, c_in, 1);
            int64_t Lc  = c_in->ne[1];
            if (streams == 2) {
                Heads x_heads = project(ctx, x_in, 2);
                heads.q       = ggml_concat(c, heads.q, x_heads.q, 2);
                heads.k       = ggml_concat(c, heads.k, x_heads.k, 2);
                heads.v       = ggml_concat(c, heads.v, x_heads.v, 2);
            }
            auto out = ggml_ext_attention_ext(ctx,
                                              flatten_heads(c, heads.q),
                                              flatten_heads(c, heads.k),
                                              heads.v,
                                              num_heads,
                                              nullptr,
                                              true,
                                              ctx->attn_type);  // [N, L, dim]
            auto o1  = std::dynamic_pointer_cast<Linear>(blocks["w1o"]);
            if (streams == 1) {
                return {o1->forward(ctx, out), nullptr};
            }
            auto o2    = std::dynamic_pointer_cast<Linear>(blocks["w2o"]);
            auto c_out = ggml_ext_slice(ctx, out, 1, 0, Lc);
            auto x_out = ggml_ext_slice(ctx, out, 1, Lc, out->ne[1]);
            return {o1->forward(ctx, c_out), o2->forward(ctx, x_out)};
        }
    };

    // Modulation for one stream: shift, scale and gate for attention, then for the MLP.
    static std::vector<ggml_tensor*> modulation(GGMLRunnerContext* ctx, std::shared_ptr<GGMLBlock> block, ggml_tensor* cond) {
        auto mod = std::dynamic_pointer_cast<Linear>(block)->forward(ctx, cond);
        return ggml_ext_chunk(ctx, mod, 6, 0);
    }

    class DoubleBlock : public GGMLBlock {
    public:
        DoubleBlock(int64_t dim, int64_t num_heads, int64_t ffn_dim, int64_t cond_dim) {
            blocks["attn"]   = std::make_shared<Attention>(dim, num_heads, 2);
            blocks["mlpC"]   = std::make_shared<MLP>(dim, ffn_dim);
            blocks["mlpX"]   = std::make_shared<MLP>(dim, ffn_dim);
            blocks["modC.1"] = std::make_shared<Linear>(cond_dim, 6 * dim, false);
            blocks["modX.1"] = std::make_shared<Linear>(cond_dim, 6 * dim, false);
        }

        // cond is already passed through SiLU.
        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx, ggml_tensor* c, ggml_tensor* x, ggml_tensor* cond) {
            auto cm   = modulation(ctx, blocks["modC.1"], cond);
            auto xm   = modulation(ctx, blocks["modX.1"], cond);
            auto attn = std::dynamic_pointer_cast<Attention>(blocks["attn"]);
            auto mlpC = std::dynamic_pointer_cast<MLP>(blocks["mlpC"]);
            auto mlpX = std::dynamic_pointer_cast<MLP>(blocks["mlpX"]);

            auto [c_attn, x_attn] = attn->forward(ctx,
                                                  modulate(ctx, norm(ctx, c), cm[0], cm[1]),
                                                  modulate(ctx, norm(ctx, x), xm[0], xm[1]));

            auto finish = [&](ggml_tensor* res, ggml_tensor* out, const std::vector<ggml_tensor*>& m, MLP* mlp) {
                auto h = norm(ctx, ggml_add(ctx->ggml_ctx, res, gate(ctx, out, m[2])));
                h      = mlp->forward(ctx, modulate(ctx, h, m[3], m[4]));
                return ggml_add(ctx->ggml_ctx, res, gate(ctx, h, m[5]));
            };
            return {finish(c, c_attn, cm, mlpC.get()), finish(x, x_attn, xm, mlpX.get())};
        }
    };

    class SingleBlock : public GGMLBlock {
    public:
        SingleBlock(int64_t dim, int64_t num_heads, int64_t ffn_dim, int64_t cond_dim) {
            blocks["attn"]    = std::make_shared<Attention>(dim, num_heads, 1);
            blocks["mlp"]     = std::make_shared<MLP>(dim, ffn_dim);
            blocks["modCX.1"] = std::make_shared<Linear>(cond_dim, 6 * dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* cx, ggml_tensor* cond) {
            auto m    = modulation(ctx, blocks["modCX.1"], cond);
            auto attn = std::dynamic_pointer_cast<Attention>(blocks["attn"]);
            auto mlp  = std::dynamic_pointer_cast<MLP>(blocks["mlp"]);

            auto out = attn->forward(ctx, modulate(ctx, norm(ctx, cx), m[0], m[1]), nullptr).first;
            auto h   = norm(ctx, ggml_add(ctx->ggml_ctx, cx, gate(ctx, out, m[2])));
            h        = mlp->forward(ctx, modulate(ctx, h, m[3], m[4]));
            return ggml_add(ctx->ggml_ctx, cx, gate(ctx, h, m[5]));
        }
    };

    class AuraFlowModel : public GGMLBlock {
        AuraFlowConfig config;

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensor_storage_map = {},
                         const std::string prefix                       = "") override {
            auto pe_type                  = get_type(prefix + "positional_encoding", tensor_storage_map, GGML_TYPE_F32);
            auto reg_type                 = get_type(prefix + "register_tokens", tensor_storage_map, GGML_TYPE_F32);
            params["positional_encoding"] = ggml_new_tensor_3d(ctx, pe_type, config.hidden_size, config.max_side * config.max_side, 1);
            params["register_tokens"]     = ggml_new_tensor_3d(ctx, reg_type, config.hidden_size, config.num_registers, 1);
        }

    public:
        AuraFlowModel() = default;
        AuraFlowModel(const AuraFlowConfig& config)
            : config(config) {
            int64_t dim                = config.hidden_size;
            int64_t patch              = config.patch_size * config.patch_size * config.in_channels;
            blocks["t_embedder.mlp.0"] = std::make_shared<Linear>(TIME_EMBED_DIM, dim);
            blocks["t_embedder.mlp.2"] = std::make_shared<Linear>(dim, dim);
            blocks["cond_seq_linear"]  = std::make_shared<Linear>(config.cond_seq_dim, dim, false);
            blocks["init_x_linear"]    = std::make_shared<Linear>(patch, dim);
            for (int i = 0; i < config.num_double_layers; ++i) {
                blocks["double_layers." + std::to_string(i)] =
                    std::make_shared<DoubleBlock>(dim, config.num_heads, config.ffn_dim, dim);
            }
            for (int i = 0; i < config.num_single_layers; ++i) {
                blocks["single_layers." + std::to_string(i)] =
                    std::make_shared<SingleBlock>(dim, config.num_heads, config.ffn_dim, dim);
            }
            blocks["modF.1"]       = std::make_shared<Linear>(dim, 2 * dim, false);
            blocks["final_linear"] = std::make_shared<Linear>(dim, patch, false);
        }

        // The learned table covers max_side x max_side patches. Smaller pictures use its centre.
        ggml_tensor* positions(GGMLRunnerContext* ctx, int64_t hp, int64_t wp) {
            auto c     = ctx->ggml_ctx;
            auto table = params["positional_encoding"];
            int64_t s  = config.max_side;
            GGML_ASSERT(hp <= s && wp <= s);
            int64_t from_h = (s - hp) / 2;
            int64_t from_w = (s - wp) / 2;
            size_t row     = table->nb[1];
            auto crop      = ggml_view_3d(c, table, config.hidden_size, wp, hp,
                                          row, row * s, row * (from_h * s + from_w));
            crop           = ggml_cont(c, crop);
            if (crop->type != GGML_TYPE_F32) {
                crop = ggml_cast(c, crop, GGML_TYPE_F32);
            }
            return ggml_reshape_3d(c, crop, config.hidden_size, wp * hp, 1);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timesteps,
                             ggml_tensor* context) {
            // x: [N, C, H, W] latent, context: [N, n_ctx, cond_seq_dim]
            auto c    = ctx->ggml_ctx;
            int64_t W = x->ne[0];
            int64_t H = x->ne[1];
            int64_t N = x->ne[3];
            int p     = static_cast<int>(config.patch_size);
            GGML_ASSERT(W % p == 0 && H % p == 0);
            int64_t wp = W / p;
            int64_t hp = H / p;

            auto img = DiT::patchify(ctx, x, p, p, true);  // [N, hp*wp, C*p*p]
            img      = std::dynamic_pointer_cast<Linear>(blocks["init_x_linear"])->forward(ctx, img);
            img      = ggml_add(c, img, positions(ctx, hp, wp));

            auto txt = std::dynamic_pointer_cast<Linear>(blocks["cond_seq_linear"])->forward(ctx, context);
            auto reg = params["register_tokens"];
            if (reg->type != GGML_TYPE_F32) {
                reg = ggml_cast(c, reg, GGML_TYPE_F32);
            }
            if (N > 1) {
                reg = ggml_repeat(c, reg, ggml_new_tensor_3d(c, GGML_TYPE_F32, config.hidden_size, config.num_registers, N));
            }
            txt = ggml_concat(c, reg, txt, 1);  // [N, registers + n_ctx, dim]

            auto t    = ggml_ext_timestep_embedding(ctx, timesteps, TIME_EMBED_DIM);
            auto cond = std::dynamic_pointer_cast<Linear>(blocks["t_embedder.mlp.0"])->forward(ctx, t);
            cond      = ggml_silu(c, cond);
            cond      = std::dynamic_pointer_cast<Linear>(blocks["t_embedder.mlp.2"])->forward(ctx, cond);
            cond      = ggml_silu(c, cond);  // every modulation starts with SiLU

            for (int i = 0; i < config.num_double_layers; ++i) {
                auto block         = std::dynamic_pointer_cast<DoubleBlock>(blocks["double_layers." + std::to_string(i)]);
                std::tie(txt, img) = block->forward(ctx, txt, img, cond);
                sd::ggml_graph_cut::mark_graph_cut(img, "auraflow.double_layers." + std::to_string(i), "img");
            }

            int64_t text_len = txt->ne[1];
            auto cx          = ggml_concat(c, txt, img, 1);
            for (int i = 0; i < config.num_single_layers; ++i) {
                auto block = std::dynamic_pointer_cast<SingleBlock>(blocks["single_layers." + std::to_string(i)]);
                cx         = block->forward(ctx, cx, cond);
                sd::ggml_graph_cut::mark_graph_cut(cx, "auraflow.single_layers." + std::to_string(i), "cx");
            }
            img = ggml_ext_slice(ctx, cx, 1, text_len, cx->ne[1]);

            // The final layer has no norm, only shift and scale.
            auto f = ggml_ext_chunk(ctx, std::dynamic_pointer_cast<Linear>(blocks["modF.1"])->forward(ctx, cond), 2, 0);
            img    = modulate(ctx, img, f[0], f[1]);
            img    = std::dynamic_pointer_cast<Linear>(blocks["final_linear"])->forward(ctx, img);  // [N, hp*wp, p*p*C]
            return DiT::unpatchify(ctx, img, hp, wp, p, p, false);                                  // [N, C, H, W]
        }
    };

    struct AuraFlowRunner : public DiffusionModelRunner {
        AuraFlowConfig config;
        AuraFlowModel model;

        AuraFlowRunner(ggml_backend_t backend,
                       const String2TensorStorage& tensor_storage_map      = {},
                       const std::string prefix                            = "",
                       std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(AuraFlowConfig::detect_from_weights(tensor_storage_map, prefix)) {
            model = AuraFlowModel(config);
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "auraflow";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor) {
            ggml_cgraph* gf        = new_graph_custom(AURAFLOW_GRAPH_SIZE);
            ggml_tensor* x         = make_input(x_tensor);
            ggml_tensor* timesteps = make_input(timesteps_tensor);
            GGML_ASSERT(!context_tensor.empty());
            ggml_tensor* context = make_input(context_tensor);

            int64_t side = config.max_side * config.patch_size;
            if (x->ne[0] > side || x->ne[1] > side) {
                LOG_ERROR("auraflow: the picture is larger than this model supports (%" PRId64 " latent pixels per side)", side);
            }

            auto runner_ctx  = get_context();
            ggml_tensor* out = model.forward(&runner_ctx, x, timesteps, context);
            ggml_build_forward_expand(gf, out);
            return gf;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context) {
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context);
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context));
        }
    };
}  // namespace AuraFlow

#endif  // __SD_MODEL_DIFFUSION_AURAFLOW_HPP__
