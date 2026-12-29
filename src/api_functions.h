#ifndef KESTREL_NVIDIA_API_FUNCTIONS_H
#define KESTREL_NVIDIA_API_FUNCTIONS_H

#include "kestrel_dflash2_ext_v1.h"
#include "kestrel_dflash2_fast_ext_v1.h"
#include "kestrel_glimmer_ext_v1.h"
#include "kestrel_mistral5_ext_v1.h"
#include "kestrel_qwen4_ext_v1.h"
#include "kestrel_qwen4_moe_ring_ext_v1.h"
#include "kestrel_vision_ext_v1.h"
#include "types.h"

namespace kestrel_nvidia {

/* Backend-private pinned staging pool shared by async H2D upload paths. */
bool pinned_stage_acquire(size_t bytes, void** out_host, void** out_token);
KestrelStatus pinned_stage_commit(void* token, cudaStream_t stream);
void pinned_stage_abort(void* token);
void pinned_stage_release_all();

KestrelStatus api_plugin_release(KestrelPlugin* plugin);
KestrelStatus api_plugin_device_count(KestrelPlugin* plugin, uint32_t* out_count);
KestrelStatus api_plugin_device_caps(KestrelPlugin* plugin,
                                     uint32_t device_index,
                                     KestrelDeviceCaps* out);
KestrelStatus api_context_create(KestrelPlugin* plugin,
                                uint32_t device_index,
                                KestrelContext** out);
KestrelStatus api_context_destroy(KestrelContext* context);
KestrelStatus api_buffer_alloc(KestrelContext* context,
                              uint64_t bytes,
                              KestrelBuffer** out);
KestrelStatus api_buffer_free(KestrelBuffer* buffer);
KestrelStatus api_pinned_host_alloc(KestrelContext* context,
                                   uint64_t bytes,
                                   KestrelHostBuffer** out,
                                   void** out_ptr);
KestrelStatus api_pinned_host_free(KestrelHostBuffer* buffer);
KestrelStatus api_stream_create(KestrelContext* context, KestrelStream** out);
KestrelStatus api_stream_destroy(KestrelStream* stream);
KestrelStatus api_stream_sync(KestrelStream* stream);
KestrelStatus api_event_create(KestrelContext* context, KestrelEvent** out);
KestrelStatus api_event_destroy(KestrelEvent* event);
KestrelStatus api_event_record(KestrelEvent* event, KestrelStream* stream);
KestrelStatus api_stream_wait_event(KestrelStream* stream, KestrelEvent* event);
KestrelStatus api_event_elapsed_ns(KestrelEvent* start,
                                   KestrelEvent* end,
                                   uint64_t* out_ns);
KestrelStatus api_copy_h2d(KestrelStream* stream,
                          const void* src,
                          KestrelBuffer* dst,
                          uint64_t dst_offset,
                          uint64_t bytes);
KestrelStatus api_copy_d2h(KestrelStream* stream,
                          KestrelBuffer* src,
                          uint64_t src_offset,
                          void* dst,
                          uint64_t bytes);
KestrelStatus api_copy_d2d(KestrelStream* stream,
                          KestrelBuffer* dst,
                          uint64_t dst_offset,
                          KestrelBuffer* src,
                          uint64_t src_offset,
                          uint64_t bytes);
KestrelStatus api_memset_bytes(KestrelStream* stream,
                              KestrelBuffer* dst,
                              uint64_t dst_offset,
                              uint32_t value,
                              uint64_t bytes);
KestrelStatus api_prepare_weight(KestrelContext* context,
                                const KestrelWeightView* weight,
                                KestrelPreparedWeight** out);
KestrelStatus api_prepared_weight_destroy(KestrelPreparedWeight* weight);

KestrelStatus api_embedding_lookup(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelEmbeddingArgs* args);
KestrelStatus api_rms_norm(KestrelContext* context,
                          KestrelStream* stream,
                          const KestrelRmsNormArgs* args);
KestrelStatus api_add(KestrelContext* context,
                     KestrelStream* stream,
                     const KestrelAddArgs* args);
KestrelStatus api_silu_and_mul(KestrelContext* context,
                              KestrelStream* stream,
                              const KestrelSiluMulArgs* args);
KestrelStatus api_rope(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelRopeArgs* args);
KestrelStatus api_kv_cache_write(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelKvWriteArgs* args);
KestrelStatus api_paged_attention_prefill(KestrelContext* context,
                                         KestrelStream* stream,
                                         const KestrelAttentionArgs* args);
KestrelStatus api_paged_attention_decode(KestrelContext* context,
                                        KestrelStream* stream,
                                        const KestrelAttentionArgs* args);
KestrelStatus api_gemm(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelGemmArgs* args);
KestrelStatus api_argmax(KestrelContext* context,
                        KestrelStream* stream,
                        const KestrelArgmaxArgs* args);
KestrelStatus api_sample(KestrelContext* context,
                        KestrelStream* stream,
                        const KestrelSampleArgs* args);
KestrelStatus api_query_extension(KestrelPlugin* plugin,
                                 const char* name,
                                 uint32_t want_version,
                                 KestrelExtensionInfo* out);
KestrelStatus api_gdn_core(KestrelContext* context,
                          KestrelStream* stream,
                          const KestrelGdnCoreArgs* args);
KestrelStatus api_gdn_core_state_out(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelGdnCoreStateOutArgs* args);
KestrelStatus api_hyper_connection_pre(KestrelContext* context,
                                      KestrelStream* stream,
                                      const KestrelHyperConnectionPreArgs* args);
KestrelStatus api_hyper_connection_post(KestrelContext* context,
                                       KestrelStream* stream,
                                       const KestrelHyperConnectionPostArgs* args);
KestrelStatus api_moe_forward(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelMoeForwardArgs* args);
KestrelStatus api_ple_forward(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelPleForwardArgs* args);
KestrelStatus api_ple_forward_embedded(KestrelContext* context,
                                      KestrelStream* stream,
                                      const KestrelPleEmbeddedArgs* args);
KestrelStatus api_sigmoid_mul(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelSigmoidMulArgs* args);
KestrelStatus api_qsa_indexer(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelQsaIndexerArgs* args);
KestrelStatus api_qsa_attention(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelQsaAttentionArgs* args);
KestrelStatus api_dflash2_conv(KestrelContext* context,
                              KestrelStream* stream,
                              const KestrelDflash2ConvArgs* args);
KestrelStatus api_dflash2_attention(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelDflash2AttentionArgs* args);
KestrelStatus api_topk(KestrelContext* context,
                      KestrelStream* stream,
                      const KestrelTopkArgs* args);
KestrelStatus api_dflash2_selector(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelDflash2SelectorArgs* args);
KestrelStatus api_dflash2_table_gemm(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelDflash2TableGemmArgs* args);
KestrelStatus api_dflash2_topk_merge(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelDflash2TopkMergeArgs* args);
KestrelStatus api_wide_read(KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelMistral5WideReadArgs* args);
KestrelStatus api_wide_write(KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5WideWriteArgs* args);
KestrelStatus api_clamped_relu2(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5ClampedRelu2Args* args);
KestrelStatus api_gdp(KestrelContext* context,
                     KestrelStream* stream,
                     const KestrelMistral5GdpArgs* args);
KestrelStatus api_dsa_indexer(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelMistral5DsaIndexerArgs* args);
KestrelStatus api_dsa_attention(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelMistral5DsaAttentionArgs* args);
KestrelStatus api_latent_moe(KestrelContext* context,
                            KestrelStream* stream,
                            const KestrelMistral5LatentMoeArgs* args);
KestrelStatus api_latent_moe_route(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelMistral5LatentMoeRouteArgs* args);
KestrelStatus api_latent_moe_cached(KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelMistral5LatentMoeCachedArgs* args);
KestrelStatus api_expert_pool_create(KestrelContext* context,
                                    uint32_t max_slots,
                                    uint32_t gate_up_rows,
                                    uint32_t gate_up_cols,
                                    uint32_t down_rows,
                                    uint32_t down_cols,
                                    uint32_t quant_kind,
                                    uint32_t group_size,
                                    KestrelExpertPool** out);
KestrelStatus api_expert_pool_destroy(KestrelExpertPool* pool);
KestrelStatus api_expert_pool_upload(KestrelContext* context,
                                    KestrelStream* stream,
                                    KestrelExpertPool* pool,
                                    uint32_t slot,
                                    const KestrelHostQuantMatrix* gate_up,
                                    const KestrelHostQuantMatrix* down);
KestrelStatus api_expert_pool_upload_batch(KestrelContext* context,
                                          KestrelStream* stream,
                                          KestrelExpertPool* pool,
                                          const KestrelExpertUpload* uploads,
                                          uint64_t count);
KestrelStatus api_moe_route(KestrelContext* context,
                           KestrelStream* stream,
                           const KestrelMoeRouteArgs* args);
KestrelStatus api_moe_forward_cached(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelMoeForwardCachedArgs* args);
KestrelStatus api_moe_route_publish(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelMoeRoutePublishArgs* args);
KestrelStatus api_moe_ring_wait(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelMoeRingWaitArgs* args);
KestrelStatus api_moe_ring_raise(KestrelContext* context,
                                 KestrelStream* stream,
                                 const KestrelMoeRingRaiseArgs* args);
KestrelStatus api_moe_ring_support(KestrelContext* context,
                                   uint32_t* out_flags);
KestrelStatus api_moe_ring_poke(KestrelContext* context,
                                KestrelStream* stream);
KestrelStatus api_moe_forward_cached_resume(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelMoeForwardCachedArgs* args);
KestrelStatus api_stream_begin_capture(KestrelContext* context,
                                      KestrelStream* stream);
KestrelStatus api_stream_end_capture(KestrelContext* context,
                                    KestrelStream* stream,
                                    KestrelGraph** out);
KestrelStatus api_graph_launch(KestrelContext* context,
                              KestrelStream* stream,
                              KestrelGraph* graph);
KestrelStatus api_graph_destroy(KestrelGraph* graph);
KestrelStatus api_logit_softcap(KestrelContext* context,
                               KestrelStream* stream,
                               const KestrelGlimmerLogitSoftcapArgs* args);
KestrelStatus api_kv_write_quant(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelGlimmerKvWriteQuantArgs* args);
KestrelStatus api_paged_attention_quant(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelGlimmerPagedAttentionQuantArgs* args);
KestrelStatus api_vision_normalize_patchify(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelVisionNormalizePatchifyArgs* args);
KestrelStatus api_vision_layernorm(KestrelContext* context,
                                  KestrelStream* stream,
                                  const KestrelVisionLayernormArgs* args);
KestrelStatus api_vision_gelu(KestrelContext* context,
                             KestrelStream* stream,
                             const KestrelVisionGeluArgs* args);
KestrelStatus api_vision_rope_2d(KestrelContext* context,
                                KestrelStream* stream,
                                const KestrelVisionRope2dArgs* args);
KestrelStatus api_vision_varlen_sdpa(KestrelContext* context,
                                    KestrelStream* stream,
                                    const KestrelVisionVarlenSdpaArgs* args);
KestrelStatus api_vision_spatial_merge(
    KestrelContext* context,
    KestrelStream* stream,
    const KestrelVisionSpatialMergeArgs* args);
KestrelStatus api_vision_row_gather(KestrelContext* context,
                                   KestrelStream* stream,
                                   const KestrelVisionRowGatherArgs* args);
KestrelStatus api_vision_scatter_embed(KestrelContext* context,
                                      KestrelStream* stream,
                                      const KestrelVisionScatterEmbedArgs* args);

}  // namespace kestrel_nvidia

#endif /* KESTREL_NVIDIA_API_FUNCTIONS_H */
