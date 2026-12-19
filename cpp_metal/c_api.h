#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* infopt_handle_t;

infopt_handle_t infopt_modernbert_create(const char* weights_path, const char* shader_dir, uint32_t max_seq);
infopt_handle_t infopt_modernbert_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch);
void infopt_modernbert_destroy(infopt_handle_t handle);
void infopt_modernbert_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);
void infopt_modernbert_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits);
size_t infopt_modernbert_allocated_bytes(infopt_handle_t handle);

infopt_handle_t infopt_deberta_create(const char* weights_path, const char* shader_dir, uint32_t max_seq);
infopt_handle_t infopt_deberta_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch);
void infopt_deberta_destroy(infopt_handle_t handle);
void infopt_deberta_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);
void infopt_deberta_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits);
size_t infopt_deberta_allocated_bytes(infopt_handle_t handle);

infopt_handle_t infopt_xlmr_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch);
void infopt_xlmr_destroy(infopt_handle_t handle);
void infopt_xlmr_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);
void infopt_xlmr_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits);
size_t infopt_xlmr_allocated_bytes(infopt_handle_t handle);

infopt_handle_t infopt_qwen3_create_ex(const char* weights_path, const char* shader_dir, uint32_t max_seq, uint32_t max_tokens, uint32_t max_batch);
void infopt_qwen3_destroy(infopt_handle_t handle);
void infopt_qwen3_forward(infopt_handle_t handle, const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);
void infopt_qwen3_forward_batch(infopt_handle_t handle, const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t batch_size, float* out_logits);
void infopt_qwen3_forward_batch_prefix(
    infopt_handle_t handle,
    const int32_t* prefix_ids, uint32_t prefix_len,
    const int32_t* suffix_flat_ids, const int32_t* cu_suffix_lens,
    uint32_t batch_size, float* out_logits
);
size_t infopt_qwen3_allocated_bytes(infopt_handle_t handle);

#ifdef __cplusplus
}
#endif
