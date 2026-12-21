// In-process MLX backend for the two pinned Qwen3 0.6B checkpoints.
// Rust verifies the checkpoints and owns tokenization, truncation and batching.
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>

namespace {
namespace mx = mlx::core;
using mx::array;

// Both roles share the MLX runtime. Serialize entry from Rust engine threads.
std::mutex runtime;

array norm(const array& x, const array& weight) {
    return mx::fast::rms_norm(x, weight, 1e-6f);
}

std::vector<array> swiglu(const std::vector<array>& args) {
    return {args[0] * mx::sigmoid(args[0]) * args[1]};
}

struct Model {
    std::unordered_map<std::string, array> weights;
    std::optional<array> decision;

    Model(const char* path, int no, int yes) {
        if (!mx::metal::is_available()) throw std::runtime_error("MLX requires Metal");
        mx::set_cache_limit(256u << 20);
        auto tensors = mx::load_safetensors(path).first;
        std::vector<array> params;
        for (auto& [name, value] : tensors) {
            auto key = name.starts_with("model.") ? name.substr(6) : name;
            weights.emplace(key, value);
            params.push_back(value);
        }
        mx::eval(params);
        if (yes >= 0) {
            // Yuanbao ties the output projection to the input embeddings.
            const auto& table = weights.at("embed_tokens.weight");
            decision = mx::astype(mx::take(table, yes, 0), mx::float32)
                     - mx::astype(mx::take(table, no, 0), mx::float32);
            mx::eval(*decision);
        }
    }

    array predict(const array& tokens, const array& last) const {
        const int b = tokens.shape(0), n = tokens.shape(1);
        auto x = mx::take(weights.at("embed_tokens.weight"), tokens, 0);
        static const auto gated = mx::compile(swiglu, true);
        for (int i = 0; i < 28; ++i) {
            const auto prefix = "layers." + std::to_string(i) + ".";
            auto weight = [&](const char* name) -> const array& {
                return weights.at(prefix + name + ".weight");
            };
            auto linear = [&](const array& input, const char* name) {
                return mx::matmul(input, mx::transpose(weight(name)));
            };
            auto h = norm(x, weight("input_layernorm"));
            auto project = [&](const char* name, int heads) {
                return mx::reshape(linear(h, name), {b, n, heads, 128});
            };
            auto rotate = [&](const array& a, const char* name) {
                auto z = mx::transpose(norm(a, weight(name)), {0, 2, 1, 3});
                return mx::fast::rope(z, 128, false, 1000000.f, 1.f, 0);
            };
            auto q = rotate(project("self_attn.q_proj", 16), "self_attn.q_norm");
            auto k = rotate(project("self_attn.k_proj", 8), "self_attn.k_norm");
            auto v = mx::transpose(project("self_attn.v_proj", 8), {0, 2, 1, 3});
            auto a = mx::fast::scaled_dot_product_attention(
                q, k, v, 1.f / std::sqrt(128.f), -1, "causal");
            x = x + linear(mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {b, n, -1}),
                           "self_attn.o_proj");
            h = norm(x, weight("post_attention_layernorm"));
            auto ff = gated({linear(h, "mlp.gate_proj"), linear(h, "mlp.up_proj")});
            x = x + linear(ff.front(), "mlp.down_proj");
        }
        // Causal attention makes the last real token independent of right padding.
        auto hidden = mx::take(mx::reshape(norm(x, weights.at("norm.weight")), {-1, 1024}), last, 0);
        hidden = mx::astype(hidden, mx::float32);
        if (decision) return mx::matmul(hidden, *decision);
        return hidden / mx::linalg::norm(hidden, 2., -1, true);
    }
};

template <class F>
int checked(char* error, size_t size, F fn) noexcept {
    try {
        std::lock_guard lock(runtime);
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
    } catch (...) {
        std::snprintf(error, size, "unknown MLX error");
    }
    return -1;
}
} // namespace

extern "C" int memoryh_mlx_open_v1(const char* path, int no, int yes, Model** out,
                                   char* error, size_t size) noexcept {
    return checked(error, size, [&] { *out = new Model(path, no, yes); });
}

extern "C" int memoryh_mlx_predict_v1(const Model* model, const uint32_t* tokens,
                                      const uint32_t* last, int rows, int width,
                                      float* out, size_t count, char* error, size_t size) noexcept {
    return checked(error, size, [&] {
        auto result = mx::contiguous(model->predict(
            array(tokens, {rows, width}, mx::int32), array(last, {rows}, mx::int32)));
        if (result.size() != count) throw std::runtime_error("unexpected MLX result shape");
        mx::eval(result);
        std::copy_n(result.data<float>(), count, out);
    });
}

extern "C" void memoryh_mlx_close_v1(Model* model) noexcept {
    std::lock_guard lock(runtime);
    delete model;
}
