#include "c_api.h"
#include "deberta_engine.h"
#include "modernbert_engine.h"
#include "qwen3_engine.h"
#include "xlmr_engine.h"

#include <cstdio>
#include <exception>

extern "C" {

infopt_handle_t infopt_modernbert_create(const char* weights_path, const char* shader_dir, uint32_t max_seq) {
    return infopt_modernbert_create_ex(weights_path, shader_dir, max_seq, max_seq, 1);
}

infopt_handle_t infopt_modernbert_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch) {
    try {
        return new infopt::ModernBertEngine(weights_path, shader_dir, max_seq, max_tokens, max_batch);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[infopt] modernbert create failed: %s\n", e.what());
        return nullptr;
    }
}

void infopt_modernbert_destroy(infopt_handle_t handle) {
    if (handle) delete static_cast<infopt::ModernBertEngine*>(handle);
}

void infopt_modernbert_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]) {
    static_cast<infopt::ModernBertEngine*>(handle)->forward(input_ids, seq_len, out_logits);
}

void infopt_modernbert_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits) {
    static_cast<infopt::ModernBertEngine*>(handle)->forward_batch(flat_ids, cu_seqlens, batch_size, out_logits);
}

size_t infopt_modernbert_allocated_bytes(infopt_handle_t handle) {
    return handle ? static_cast<infopt::ModernBertEngine*>(handle)->allocated_bytes() : 0;
}

infopt_handle_t infopt_deberta_create(const char* weights_path, const char* shader_dir, uint32_t max_seq) {
    return infopt_deberta_create_ex(weights_path, shader_dir, max_seq, max_seq, 1);
}

infopt_handle_t infopt_deberta_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch) {
    try {
        return new infopt::DebertaEngine(weights_path, shader_dir, max_seq, max_tokens, max_batch);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[infopt] deberta create failed: %s\n", e.what());
        return nullptr;
    }
}

void infopt_deberta_destroy(infopt_handle_t handle) {
    if (handle) delete static_cast<infopt::DebertaEngine*>(handle);
}

void infopt_deberta_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]) {
    static_cast<infopt::DebertaEngine*>(handle)->forward(input_ids, seq_len, out_logits);
}

void infopt_deberta_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits) {
    static_cast<infopt::DebertaEngine*>(handle)->forward_batch(flat_ids, cu_seqlens, batch_size, out_logits);
}

size_t infopt_deberta_allocated_bytes(infopt_handle_t handle) {
    return handle ? static_cast<infopt::DebertaEngine*>(handle)->allocated_bytes() : 0;
}

infopt_handle_t infopt_xlmr_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch) {
    try {
        return new infopt::XlmrEngine(weights_path, shader_dir, max_seq, max_tokens, max_batch);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[infopt] xlmr create failed: %s\n", e.what());
        return nullptr;
    }
}

void infopt_xlmr_destroy(infopt_handle_t handle) {
    if (handle) delete static_cast<infopt::XlmrEngine*>(handle);
}

void infopt_xlmr_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]) {
    static_cast<infopt::XlmrEngine*>(handle)->forward(input_ids, seq_len, out_logits);
}

void infopt_xlmr_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits) {
    static_cast<infopt::XlmrEngine*>(handle)->forward_batch(flat_ids, cu_seqlens, batch_size, out_logits);
}

size_t infopt_xlmr_allocated_bytes(infopt_handle_t handle) {
    return handle ? static_cast<infopt::XlmrEngine*>(handle)->allocated_bytes() : 0;
}

infopt_handle_t infopt_qwen3_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch) {
    try {
        return new infopt::Qwen3RerankerEngine(weights_path, shader_dir, max_seq, max_tokens, max_batch);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[infopt] qwen3 create failed: %s\n", e.what());
        return nullptr;
    }
}

void infopt_qwen3_destroy(infopt_handle_t handle) {
    if (handle) delete static_cast<infopt::Qwen3RerankerEngine*>(handle);
}

void infopt_qwen3_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]) {
    static_cast<infopt::Qwen3RerankerEngine*>(handle)->forward(input_ids, seq_len, out_logits);
}

void infopt_qwen3_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits) {
    static_cast<infopt::Qwen3RerankerEngine*>(handle)->forward_batch(flat_ids, cu_seqlens, batch_size, out_logits);
}

void infopt_qwen3_forward_batch_prefix(
    infopt_handle_t handle,
    const int32_t* prefix_ids, uint32_t prefix_len,
    const int32_t* suffix_flat_ids, const int32_t* cu_suffix_lens,
    uint32_t batch_size, float* out_logits
) {
    static_cast<infopt::Qwen3RerankerEngine*>(handle)->forward_batch_prefix(
        prefix_ids, prefix_len, suffix_flat_ids, cu_suffix_lens, batch_size, out_logits
    );
}

size_t infopt_qwen3_allocated_bytes(infopt_handle_t handle) {
    return handle ? static_cast<infopt::Qwen3RerankerEngine*>(handle)->allocated_bytes() : 0;
}

}  // extern "C"
