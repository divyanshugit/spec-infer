#include "deberta_engine.h"
#include "modernbert_engine.h"
#include "weight_loader.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

template <typename Engine>
void run_bench(Engine& eng, int iters) {
    std::vector<uint32_t> seq_lens = {32, 64, 128, 256, 512};
    for (uint32_t S : seq_lens) {
        std::vector<int32_t> ids(S);
        for (uint32_t i = 0; i < S; ++i) ids[i] = 100 + (i * 17) % 5000;
        float logits[2] = {0.0f, 0.0f};

        for (int w = 0; w < 10; ++w) eng.forward(ids.data(), S, logits);

        std::vector<double> times;
        times.reserve(iters);
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            eng.forward(ids.data(), S, logits);
            auto t1 = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times.begin(), times.end());
        double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double p50 = times[times.size() / 2];
        double p95 = times[static_cast<size_t>(times.size() * 0.95)];
        std::printf("S=%3u | p50=%6.3f ms | mean=%6.3f ms | p95=%6.3f ms | logits=[%.4f, %.4f]\n",
                    S, p50, mean, p95, logits[0], logits[1]);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <weights.bin> <shader_dir> [iters=50]\n", argv[0]);
        return 1;
    }
    std::string weights_path = argv[1];
    std::string shader_dir = argv[2];
    int iters = (argc >= 4) ? std::atoi(argv[3]) : 50;

    if (weights_path.find("deberta") != std::string::npos) {
        infopt::DebertaEngine eng(weights_path, shader_dir, 512);
        std::printf("Device: %s | DeBERTa-v3 H=%u I=%u L=%u heads=%u int8=%d\n",
                    eng.device_name().c_str(), eng.config().hidden_size, eng.config().intermediate_size,
                    eng.config().num_hidden_layers, eng.config().num_attention_heads, (int)eng.config().is_int8);
        run_bench(eng, iters);
    } else {
        infopt::ModernBertEngine eng(weights_path, shader_dir, 512);
        std::printf("Device: %s | ModernBERT H=%u I=%u L=%u heads=%u int8=%d\n",
                    eng.device_name().c_str(), eng.config().hidden_size, eng.config().intermediate_size,
                    eng.config().num_hidden_layers, eng.config().num_attention_heads, (int)eng.config().is_int8);
        run_bench(eng, iters);
    }
    return 0;
}
