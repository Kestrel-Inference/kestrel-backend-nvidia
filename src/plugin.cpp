#ifndef KESTREL_BACKEND_PLUGIN_BUILD
#define KESTREL_BACKEND_PLUGIN_BUILD 1
#endif

#include "api_functions.h"
#include "kestrel_dflash2_fast_ext_v1.h"
#include "kestrel_glimmer_ext_v1.h"
#include "kestrel_mistral5_ext_v1.h"
#include "kestrel_qwen4_moe_ext_v1.h"
#include "kestrel_qwen4_moe_ring_ext_v1.h"
#include "kestrel_vision_ext_v1.h"
#include "types.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>

namespace kestrel_nvidia {

namespace {

void write_fixed(char* dst, size_t dst_len, const char* src) {
    if (dst_len == 0) {
        return;
    }
    std::strncpy(dst, src, dst_len - 1);
    dst[dst_len - 1] = '\0';
}

KestrelStatus current_device_count(uint32_t* out) {
    int count = 0;
    cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess) {
        return cuda_to_status(error);
    }
    if (count < 0) {
        count = 0;
    }
    *out = static_cast<uint32_t>(count);
    return KESTREL_OK;
}

static_assert(sizeof(KestrelBackendApi) == KESTREL_BACKEND_API_SIZE,
              "KestrelBackendApi must match Kestrel ABI v1.0 (400 bytes)");
static_assert(sizeof(KestrelExpertUpload) == 136,
              "KestrelExpertUpload layout mismatch");
static_assert(alignof(KestrelExpertUpload) == 8,
              "KestrelExpertUpload alignment mismatch");
static_assert(sizeof(KestrelGdnCoreStateOutArgs) ==
                  KESTREL_GDN_STATE_OUT_ARGS_V1_SIZE,
              "KestrelGdnCoreStateOutArgs layout mismatch");
static_assert(sizeof(KestrelQwen4StateOpsExtensionV1) ==
                  KESTREL_QWEN4_STATE_EXT_V1_SIZE,
              "KestrelQwen4StateOpsExtensionV1 layout mismatch");
static_assert(sizeof(KestrelQwen4OpsExtensionV1) ==
                  KESTREL_QWEN4_OPS_EXT_V1_SIZE,
              "KestrelQwen4OpsExtensionV1 layout mismatch");
static_assert(sizeof(KestrelQwen4MoeExtensionV1) ==
                  KESTREL_QWEN4_MOE_EXT_V1_SIZE,
              "KestrelQwen4MoeExtensionV1 layout mismatch");
static_assert(sizeof(KestrelQwen4MoeRingExtensionV1) ==
                  KESTREL_QWEN4_MOE_RING_EXT_V1_SIZE,
              "KestrelQwen4MoeRingExtensionV1 layout mismatch");
static_assert(sizeof(KestrelQwen4QsaExtensionV1) ==
                  KESTREL_QWEN4_QSA_EXT_V1_SIZE,
              "KestrelQwen4QsaExtensionV1 layout mismatch");
static_assert(sizeof(KestrelDflash2ExtensionV1) == KESTREL_DFLASH2_EXT_V1_SIZE,
              "KestrelDflash2ExtensionV1 layout mismatch");
static_assert(sizeof(KestrelDflash2FastExtensionV1) ==
                  KESTREL_DFLASH2_FAST_EXT_V1_SIZE,
              "KestrelDflash2FastExtensionV1 layout mismatch");
static_assert(sizeof(KestrelDflash2TableGemmArgs) == 408,
              "KestrelDflash2TableGemmArgs layout mismatch");
static_assert(sizeof(KestrelDflash2TopkMergeArgs) == 1048,
              "KestrelDflash2TopkMergeArgs layout mismatch");
static_assert(sizeof(KestrelMistral5ExtensionV1) ==
                  KESTREL_MISTRAL5_EXT_V1_SIZE,
              "KestrelMistral5ExtensionV1 layout mismatch");
static_assert(alignof(KestrelMistral5ExtensionV1) == 8,
              "KestrelMistral5ExtensionV1 alignment mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, struct_size) == 0,
              "KestrelMistral5ExtensionV1 struct_size offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, version) == 4,
              "KestrelMistral5ExtensionV1 version offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, wide_read) == 8,
              "KestrelMistral5ExtensionV1 wide_read offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, wide_write) == 16,
              "KestrelMistral5ExtensionV1 wide_write offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, clamped_relu2) == 24,
              "KestrelMistral5ExtensionV1 clamped_relu2 offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, gdp) == 32,
              "KestrelMistral5ExtensionV1 gdp offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, dsa_indexer) == 40,
              "KestrelMistral5ExtensionV1 dsa_indexer offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, dsa_attention) == 48,
              "KestrelMistral5ExtensionV1 dsa_attention offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, latent_moe) == 56,
              "KestrelMistral5ExtensionV1 latent_moe offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, latent_moe_route) == 64,
              "KestrelMistral5ExtensionV1 latent_moe_route offset mismatch");
static_assert(offsetof(KestrelMistral5ExtensionV1, latent_moe_cached) == 72,
              "KestrelMistral5ExtensionV1 latent_moe_cached offset mismatch");
static_assert(sizeof(KestrelExtensionInfo) == KESTREL_EXTENSION_INFO_SIZE,
              "KestrelExtensionInfo layout mismatch");
static_assert(sizeof(KestrelGlimmerExtensionV1) ==
                  KESTREL_GLIMMER_EXT_V1_SIZE,
              "KestrelGlimmerExtensionV1 layout mismatch");
static_assert(alignof(KestrelGlimmerExtensionV1) == 8,
              "KestrelGlimmerExtensionV1 alignment mismatch");
static_assert(offsetof(KestrelGlimmerExtensionV1, struct_size) == 0,
              "KestrelGlimmerExtensionV1 struct_size offset mismatch");
static_assert(offsetof(KestrelGlimmerExtensionV1, version) == 4,
              "KestrelGlimmerExtensionV1 version offset mismatch");
static_assert(offsetof(KestrelGlimmerExtensionV1, logit_softcap) == 8,
              "KestrelGlimmerExtensionV1 logit_softcap offset mismatch");
static_assert(offsetof(KestrelGlimmerExtensionV1, kv_write_quant) == 16,
              "KestrelGlimmerExtensionV1 kv_write_quant offset mismatch");
static_assert(offsetof(KestrelGlimmerExtensionV1, paged_attention_quant) == 24,
              "KestrelGlimmerExtensionV1 paged_attention_quant offset mismatch");
static_assert(sizeof(KestrelGlimmerLogitSoftcapArgs) == 272,
              "KestrelGlimmerLogitSoftcapArgs layout mismatch");
static_assert(offsetof(KestrelGlimmerLogitSoftcapArgs, input) == 8,
              "KestrelGlimmerLogitSoftcapArgs input offset mismatch");
static_assert(offsetof(KestrelGlimmerLogitSoftcapArgs, out) == 136,
              "KestrelGlimmerLogitSoftcapArgs out offset mismatch");
static_assert(offsetof(KestrelGlimmerLogitSoftcapArgs, cap) == 264,
              "KestrelGlimmerLogitSoftcapArgs cap offset mismatch");
static_assert(offsetof(KestrelGlimmerLogitSoftcapArgs, multiplier) == 268,
              "KestrelGlimmerLogitSoftcapArgs multiplier offset mismatch");
static_assert(sizeof(KestrelGlimmerKvWriteQuantArgs) == 672,
              "KestrelGlimmerKvWriteQuantArgs layout mismatch");
static_assert(offsetof(KestrelGlimmerKvWriteQuantArgs, k_cache) == 264,
              "KestrelGlimmerKvWriteQuantArgs k_cache offset mismatch");
static_assert(offsetof(KestrelGlimmerKvWriteQuantArgs, num_tokens) == 648,
              "KestrelGlimmerKvWriteQuantArgs num_tokens offset mismatch");
static_assert(offsetof(KestrelGlimmerKvWriteQuantArgs, quant_kind) == 668,
              "KestrelGlimmerKvWriteQuantArgs quant_kind offset mismatch");
static_assert(sizeof(KestrelGlimmerPagedAttentionQuantArgs) == 936,
              "KestrelGlimmerPagedAttentionQuantArgs layout mismatch");
static_assert(offsetof(KestrelGlimmerPagedAttentionQuantArgs, query_lens) ==
                  776,
              "KestrelGlimmerPagedAttentionQuantArgs query_lens offset mismatch");
static_assert(offsetof(KestrelGlimmerPagedAttentionQuantArgs, softmax_scale) ==
                  904,
              "KestrelGlimmerPagedAttentionQuantArgs softmax_scale offset "
              "mismatch");
static_assert(offsetof(KestrelGlimmerPagedAttentionQuantArgs, sliding_window) ==
                  908,
              "KestrelGlimmerPagedAttentionQuantArgs sliding_window offset "
              "mismatch");
static_assert(offsetof(KestrelGlimmerPagedAttentionQuantArgs, quant_kind) ==
                  932,
              "KestrelGlimmerPagedAttentionQuantArgs quant_kind offset mismatch");
static_assert(sizeof(KestrelPluginInfo) == 192,
              "KestrelPluginInfo layout mismatch");
static_assert(sizeof(KestrelVisionApi) == KESTREL_VISION_EXT_V1_SIZE,
              "KestrelVisionApi layout mismatch");
static_assert(alignof(KestrelVisionApi) == 8,
              "KestrelVisionApi alignment mismatch");
static_assert(offsetof(KestrelVisionApi, struct_size) == 0,
              "KestrelVisionApi struct_size offset mismatch");
static_assert(offsetof(KestrelVisionApi, version) == 4,
              "KestrelVisionApi version offset mismatch");
static_assert(offsetof(KestrelVisionApi, abi_major) == 8,
              "KestrelVisionApi abi_major offset mismatch");
static_assert(offsetof(KestrelVisionApi, abi_minor) == 12,
              "KestrelVisionApi abi_minor offset mismatch");
static_assert(offsetof(KestrelVisionApi, normalize_patchify) == 16,
              "KestrelVisionApi normalize_patchify offset mismatch");
static_assert(offsetof(KestrelVisionApi, layernorm) == 24,
              "KestrelVisionApi layernorm offset mismatch");
static_assert(offsetof(KestrelVisionApi, gelu) == 32,
              "KestrelVisionApi gelu offset mismatch");
static_assert(offsetof(KestrelVisionApi, rope_2d) == 40,
              "KestrelVisionApi rope_2d offset mismatch");
static_assert(offsetof(KestrelVisionApi, varlen_sdpa) == 48,
              "KestrelVisionApi varlen_sdpa offset mismatch");
static_assert(offsetof(KestrelVisionApi, spatial_merge) == 56,
              "KestrelVisionApi spatial_merge offset mismatch");
static_assert(offsetof(KestrelVisionApi, row_gather) == 64,
              "KestrelVisionApi row_gather offset mismatch");
static_assert(offsetof(KestrelVisionApi, scatter_embed) == 72,
              "KestrelVisionApi scatter_embed offset mismatch");
static_assert(sizeof(KestrelVisionNormalizePatchifyArgs) == 304,
              "KestrelVisionNormalizePatchifyArgs layout mismatch");
static_assert(offsetof(KestrelVisionNormalizePatchifyArgs, mean) == 264,
              "KestrelVisionNormalizePatchifyArgs mean offset mismatch");
static_assert(offsetof(KestrelVisionNormalizePatchifyArgs, patch_dim) == 300,
              "KestrelVisionNormalizePatchifyArgs patch_dim offset mismatch");
static_assert(sizeof(KestrelVisionLayernormArgs) == 536,
              "KestrelVisionLayernormArgs layout mismatch");
static_assert(offsetof(KestrelVisionLayernormArgs, bias) == 264,
              "KestrelVisionLayernormArgs bias offset mismatch");
static_assert(offsetof(KestrelVisionLayernormArgs, eps) == 528,
              "KestrelVisionLayernormArgs eps offset mismatch");
static_assert(sizeof(KestrelVisionGeluArgs) == 272,
              "KestrelVisionGeluArgs layout mismatch");
static_assert(offsetof(KestrelVisionGeluArgs, count) == 264,
              "KestrelVisionGeluArgs count offset mismatch");
static_assert(sizeof(KestrelVisionRope2dArgs) == 536,
              "KestrelVisionRope2dArgs layout mismatch");
static_assert(offsetof(KestrelVisionRope2dArgs, sin) == 392,
              "KestrelVisionRope2dArgs sin offset mismatch");
static_assert(offsetof(KestrelVisionRope2dArgs, head_dim) == 532,
              "KestrelVisionRope2dArgs head_dim offset mismatch");
static_assert(sizeof(KestrelVisionVarlenSdpaArgs) == 672,
              "KestrelVisionVarlenSdpaArgs layout mismatch");
static_assert(offsetof(KestrelVisionVarlenSdpaArgs, cu_seqlens) == 520,
              "KestrelVisionVarlenSdpaArgs cu_seqlens offset mismatch");
static_assert(offsetof(KestrelVisionVarlenSdpaArgs, softmax_scale) == 648,
              "KestrelVisionVarlenSdpaArgs softmax_scale offset mismatch");
static_assert(offsetof(KestrelVisionVarlenSdpaArgs, head_dim) == 664,
              "KestrelVisionVarlenSdpaArgs head_dim offset mismatch");
static_assert(sizeof(KestrelVisionSpatialMergeArgs) == 536,
              "KestrelVisionSpatialMergeArgs layout mismatch");
static_assert(offsetof(KestrelVisionSpatialMergeArgs, cu_seqlens) == 392,
              "KestrelVisionSpatialMergeArgs cu_seqlens offset mismatch");
static_assert(offsetof(KestrelVisionSpatialMergeArgs, merge_size) == 532,
              "KestrelVisionSpatialMergeArgs merge_size offset mismatch");
static_assert(sizeof(KestrelVisionRowGatherArgs) == 392,
              "KestrelVisionRowGatherArgs layout mismatch");
static_assert(offsetof(KestrelVisionRowGatherArgs, dst) == 264,
              "KestrelVisionRowGatherArgs dst offset mismatch");
static_assert(sizeof(KestrelVisionScatterEmbedArgs) == 408,
              "KestrelVisionScatterEmbedArgs layout mismatch");
static_assert(offsetof(KestrelVisionScatterEmbedArgs, positions) == 136,
              "KestrelVisionScatterEmbedArgs positions offset mismatch");
static_assert(offsetof(KestrelVisionScatterEmbedArgs, hidden_size) == 400,
              "KestrelVisionScatterEmbedArgs hidden_size offset mismatch");

const KestrelQwen4OpsExtensionV1 kQwen4OpsExtension = {
    static_cast<uint32_t>(sizeof(KestrelQwen4OpsExtensionV1)),
    KESTREL_QWEN4_OPS_EXT_VERSION,
    &api_gdn_core,
    &api_hyper_connection_pre,
    &api_hyper_connection_post,
    &api_ple_forward,
    &api_ple_forward_embedded,
};

const KestrelQwen4MoeExtensionV1 kQwen4MoeExtension = {
    static_cast<uint32_t>(sizeof(KestrelQwen4MoeExtensionV1)),
    KESTREL_QWEN4_MOE_EXT_VERSION,
    &api_moe_forward_cached_resume,
};

const KestrelQwen4MoeRingExtensionV1 kQwen4MoeRingExtension = {
    static_cast<uint32_t>(sizeof(KestrelQwen4MoeRingExtensionV1)),
    KESTREL_QWEN4_MOE_RING_EXT_VERSION,
    &api_moe_route_publish,
    &api_moe_ring_wait,
    &api_moe_ring_raise,
    &api_moe_ring_support,
    &api_moe_ring_poke,
};

const KestrelQwen4QsaExtensionV1 kQwen4QsaExtension = {
    static_cast<uint32_t>(sizeof(KestrelQwen4QsaExtensionV1)),
    KESTREL_QWEN4_QSA_EXT_VERSION,
    &api_qsa_indexer,
    &api_qsa_attention,
};

const KestrelQwen4StateOpsExtensionV1 kQwen4StateExtension = {
    static_cast<uint32_t>(sizeof(KestrelQwen4StateOpsExtensionV1)),
    KESTREL_QWEN4_STATE_EXT_VERSION,
    &api_gdn_core_state_out,
};

const KestrelDflash2ExtensionV1 kDflash2Extension = {
    static_cast<uint32_t>(sizeof(KestrelDflash2ExtensionV1)),
    KESTREL_DFLASH2_EXT_VERSION,
    &api_dflash2_conv,
    &api_dflash2_attention,
    &api_dflash2_selector,
};

const KestrelDflash2FastExtensionV1 kDflash2FastExtension = {
    static_cast<uint32_t>(sizeof(KestrelDflash2FastExtensionV1)),
    KESTREL_DFLASH2_FAST_EXT_VERSION,
    &api_dflash2_table_gemm,
    &api_dflash2_topk_merge,
};

const KestrelMistral5ExtensionV1 kMistral5Extension = {
    static_cast<uint32_t>(sizeof(KestrelMistral5ExtensionV1)),
    KESTREL_MISTRAL5_EXT_VERSION,
    &api_wide_read,
    &api_wide_write,
    &api_clamped_relu2,
    &api_gdp,
    &api_dsa_indexer,
    &api_dsa_attention,
    &api_latent_moe,
    &api_latent_moe_route,
    &api_latent_moe_cached,
};

const KestrelGlimmerExtensionV1 kGlimmerExtension = {
    static_cast<uint32_t>(sizeof(KestrelGlimmerExtensionV1)),
    KESTREL_GLIMMER_EXT_VERSION,
    &api_logit_softcap,
    &api_kv_write_quant,
    &api_paged_attention_quant,
};

const KestrelVisionApi kVisionApi = {
    static_cast<uint32_t>(sizeof(KestrelVisionApi)),
    KESTREL_VISION_EXT_VERSION,
    KESTREL_VISION_EXT_ABI_MAJOR,
    KESTREL_VISION_EXT_ABI_MINOR,
    &api_vision_normalize_patchify,
    &api_vision_layernorm,
    &api_vision_gelu,
    &api_vision_rope_2d,
    &api_vision_varlen_sdpa,
    &api_vision_spatial_merge,
    &api_vision_row_gather,
    &api_vision_scatter_embed,
};

}  // namespace

static const KestrelBackendApi kBackendApi = {
    static_cast<uint32_t>(sizeof(KestrelBackendApi)),
    KESTREL_BACKEND_ABI_MAJOR,
    KESTREL_BACKEND_ABI_MINOR,
    0,
    &api_plugin_release,
    &api_plugin_device_count,
    &api_plugin_device_caps,
    &api_context_create,
    &api_context_destroy,
    &api_buffer_alloc,
    &api_buffer_free,
    &api_pinned_host_alloc,
    &api_pinned_host_free,
    &api_stream_create,
    &api_stream_destroy,
    &api_stream_sync,
    &api_event_create,
    &api_event_destroy,
    &api_event_record,
    &api_stream_wait_event,
    &api_event_elapsed_ns,
    &api_copy_h2d,
    &api_copy_d2h,
    &api_copy_d2d,
    &api_memset_bytes,
    &api_prepare_weight,
    &api_prepared_weight_destroy,
    &api_embedding_lookup,
    &api_rms_norm,
    &api_add,
    &api_silu_and_mul,
    &api_rope,
    &api_kv_cache_write,
    &api_paged_attention_prefill,
    &api_paged_attention_decode,
    &api_gemm,
    &api_argmax,
    &api_sample,
    &api_query_extension,
    &api_sigmoid_mul,
    &api_topk,
    &api_moe_forward,
    &api_moe_route,
    &api_expert_pool_create,
    &api_expert_pool_destroy,
    &api_expert_pool_upload,
    &api_moe_forward_cached,
    &api_stream_begin_capture,
    &api_stream_end_capture,
    &api_graph_launch,
    &api_graph_destroy,
    &api_expert_pool_upload_batch,
};

KestrelStatus api_query_extension(KestrelPlugin* plugin,
                                 const char* name,
                                 uint32_t want_version,
                                 KestrelExtensionInfo* out) {
    return guarded([&]() -> KestrelStatus {
        if (validate_plugin(plugin) != KESTREL_OK) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (name == nullptr || out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out->struct_size < KESTREL_EXTENSION_INFO_SIZE) {
            return KESTREL_ERR_INVALID_ARG;
        }
        KestrelExtensionInfo info{};
        info.struct_size = KESTREL_EXTENSION_INFO_SIZE;
        info.version = 0;
        info.vtable = nullptr;
        info.vtable_size = 0;
        info.reserved0 = 0;
        if (std::strcmp(name, KESTREL_QWEN4_OPS_EXT_NAME) == 0 &&
            want_version == KESTREL_QWEN4_OPS_EXT_VERSION) {
            info.version = KESTREL_QWEN4_OPS_EXT_VERSION;
            info.vtable = &kQwen4OpsExtension;
            info.vtable_size = static_cast<uint32_t>(sizeof(kQwen4OpsExtension));
        } else if (std::strcmp(name, KESTREL_QWEN4_MOE_EXT_NAME) == 0 &&
                   want_version == KESTREL_QWEN4_MOE_EXT_VERSION) {
            info.version = KESTREL_QWEN4_MOE_EXT_VERSION;
            info.vtable = &kQwen4MoeExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kQwen4MoeExtension));
        } else if (std::strcmp(name, KESTREL_QWEN4_MOE_RING_EXT_NAME) == 0 &&
                   want_version == KESTREL_QWEN4_MOE_RING_EXT_VERSION) {
            info.version = KESTREL_QWEN4_MOE_RING_EXT_VERSION;
            info.vtable = &kQwen4MoeRingExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kQwen4MoeRingExtension));
        } else if (std::strcmp(name, KESTREL_QWEN4_QSA_EXT_NAME) == 0 &&
                   want_version == KESTREL_QWEN4_QSA_EXT_VERSION) {
            info.version = KESTREL_QWEN4_QSA_EXT_VERSION;
            info.vtable = &kQwen4QsaExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kQwen4QsaExtension));
        } else if (std::strcmp(name, KESTREL_QWEN4_STATE_EXT_NAME) == 0 &&
                   want_version == KESTREL_QWEN4_STATE_EXT_VERSION) {
            info.version = KESTREL_QWEN4_STATE_EXT_VERSION;
            info.vtable = &kQwen4StateExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kQwen4StateExtension));
        } else if (std::strcmp(name, KESTREL_DFLASH2_EXT_NAME) == 0 &&
                   want_version == KESTREL_DFLASH2_EXT_VERSION) {
            info.version = KESTREL_DFLASH2_EXT_VERSION;
            info.vtable = &kDflash2Extension;
            info.vtable_size = static_cast<uint32_t>(sizeof(kDflash2Extension));
        } else if (std::strcmp(name, KESTREL_DFLASH2_FAST_EXT_NAME) == 0 &&
                   want_version == KESTREL_DFLASH2_FAST_EXT_VERSION) {
            info.version = KESTREL_DFLASH2_FAST_EXT_VERSION;
            info.vtable = &kDflash2FastExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kDflash2FastExtension));
        } else if (std::strcmp(name, KESTREL_MISTRAL5_EXT_NAME) == 0 &&
                   want_version == KESTREL_MISTRAL5_EXT_VERSION) {
            info.version = KESTREL_MISTRAL5_EXT_VERSION;
            info.vtable = &kMistral5Extension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kMistral5Extension));
        } else if (std::strcmp(name, KESTREL_GLIMMER_EXT_NAME) == 0 &&
                   want_version == KESTREL_GLIMMER_EXT_VERSION) {
            info.version = KESTREL_GLIMMER_EXT_VERSION;
            info.vtable = &kGlimmerExtension;
            info.vtable_size =
                static_cast<uint32_t>(sizeof(kGlimmerExtension));
        } else if (std::strcmp(name, KESTREL_VISION_EXT_NAME) == 0 &&
                   want_version == KESTREL_VISION_EXT_VERSION) {
            info.version = KESTREL_VISION_EXT_VERSION;
            info.vtable = &kVisionApi;
            info.vtable_size = static_cast<uint32_t>(sizeof(kVisionApi));
        } else {
            return KESTREL_ERR_UNSUPPORTED;
        }
        const uint32_t write_bytes = std::min<uint32_t>(
            out->struct_size, KESTREL_EXTENSION_INFO_SIZE);
        std::memcpy(out, &info, write_bytes);
        return KESTREL_OK;
    });
}

}  // namespace kestrel_nvidia

extern "C" KESTREL_BACKEND_API KestrelStatus kestrel_plugin_query_v1(
    uint32_t want_major,
    uint32_t want_minor,
    KestrelPluginInfo* out) {
    return kestrel_nvidia::guarded([&]() -> KestrelStatus {
        if (want_major != KESTREL_BACKEND_ABI_MAJOR ||
            want_minor != KESTREL_BACKEND_ABI_MINOR) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (out->struct_size < sizeof(KestrelPluginInfo)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        uint32_t count = 0;
        KestrelStatus status = kestrel_nvidia::current_device_count(&count);
        if (status != KESTREL_OK) {
            return status;
        }
        KestrelPluginInfo info{};
        info.struct_size = static_cast<uint32_t>(sizeof(KestrelPluginInfo));
        info.abi_major = KESTREL_BACKEND_ABI_MAJOR;
        info.abi_minor = KESTREL_BACKEND_ABI_MINOR;
        info.device_count = count;
        kestrel_nvidia::write_fixed(info.name, sizeof(info.name),
                                   kestrel_nvidia::kPluginName);
        kestrel_nvidia::write_fixed(info.plugin_version,
                                   sizeof(info.plugin_version),
                                   kestrel_nvidia::kPluginVersion);
        kestrel_nvidia::write_fixed(info.vendor, sizeof(info.vendor),
                                   kestrel_nvidia::kPluginVendor);
        kestrel_nvidia::write_fixed(info.arch, sizeof(info.arch),
                                   kestrel_nvidia::kPluginArch);
        info.feature_mask = kestrel_nvidia::kPluginFeatureMask;
        std::memcpy(out, &info, sizeof(info));
        out->struct_size = static_cast<uint32_t>(sizeof(KestrelPluginInfo));
        return KESTREL_OK;
    });
}

extern "C" KESTREL_BACKEND_API KestrelStatus kestrel_plugin_open_v1(
    uint32_t abi_major,
    uint32_t abi_minor,
    const KestrelPluginInfo* info,
    KestrelPlugin** plugin_out,
    const KestrelBackendApi** api_out) {
    return kestrel_nvidia::guarded([&]() -> KestrelStatus {
        if (abi_major != KESTREL_BACKEND_ABI_MAJOR ||
            abi_minor != KESTREL_BACKEND_ABI_MINOR) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        if (info == nullptr || plugin_out == nullptr || api_out == nullptr) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (info->struct_size < sizeof(KestrelPluginInfo)) {
            return KESTREL_ERR_INVALID_ARG;
        }
        if (info->abi_major != KESTREL_BACKEND_ABI_MAJOR ||
            info->abi_minor != KESTREL_BACKEND_ABI_MINOR) {
            return KESTREL_ERR_UNSUPPORTED;
        }
        uint32_t count = 0;
        KestrelStatus status = kestrel_nvidia::current_device_count(&count);
        if (status != KESTREL_OK) {
            return status;
        }
        KestrelPlugin* plugin = new KestrelPlugin();
        plugin->magic = kestrel_nvidia::kMagicPlugin;
        plugin->device_count = count;
        *plugin_out = plugin;
        *api_out = &kestrel_nvidia::kBackendApi;
        return KESTREL_OK;
    });
}
