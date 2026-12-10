/*
 * ch_llama_shim.c — narrow C shim over the pinned llama.cpp C API.
 *
 * Why a shim: llama.cpp's public API passes structs by value and grows fields
 * across revisions. Transcribing those layouts into Rust would be ABI
 * guessing. This shim is compiled against the *pinned revision's own headers*
 * (scripts/fetch-llama.sh), so struct usage is compile-time checked; the Rust
 * side only ever sees the stable pointer/int/float ABI below.
 *
 * Rules (ADR-001/ADR-005):
 *  - No remote access, no network, no substitutions.
 *  - CPU execution (n_gpu_layers = 0) in this build: deterministic across
 *    GPU families and free of shader-library coupling. GPU offload is a
 *    separately measured milestone.
 *  - Errors are returned as status ints plus a bounded message; nothing aborts.
 *
 * Shrink-wrapped surface for the Bawley reference backend:
 *   load/free, tokenize, token->piece, decode (append / reset), last-token
 *   logits, greedy sample, model description/size, meta values.
 */

#include "llama.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define CH_SHIM_VERSION 4

typedef struct ch_llama {
    struct llama_model   *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    struct llama_sampler *sampler;
    uint32_t n_ctx;
    int32_t  pos; /* next decode position in the (single) sequence */
    int      kv_f16; /* KV cache type actually configured */
    int      n_threads;
    int      backend_initialized;
} ch_llama;

static void ch_log_filter(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static void ch_set_err(char *err, int cap, const char *msg) {
    if (err == NULL || cap <= 0) {
        return;
    }
    snprintf(err, (size_t) cap, "%s", msg);
}

int ch_shim_version(void) {
    return CH_SHIM_VERSION;
}

const char *ch_llama_build_info(void) {
    return "llama.cpp pinned revision (see scripts/fetch-llama.sh)";
}

ch_llama *ch_load(const char *path, int n_ctx, int n_threads, int gpu_layers,
                  int kv_f16, int vocab_only, char *err, int err_cap) {
    if (path == NULL) {
        ch_set_err(err, err_cap, "null model path");
        return NULL;
    }
    /* Route llama.cpp logging through a filter that keeps WARN/ERROR and
     * drops INFO/DEBUG noise (Metal registration banners, loader chatter).
     * Real problems still reach stderr; product output stays clean. */
    static int log_filter_installed = 0;
    if (!log_filter_installed) {
        llama_log_set(ch_log_filter, NULL);
        log_filter_installed = 1;
    }
    llama_backend_init();

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = gpu_layers; /* 0 = CPU reference; >0 = Metal baseline */
    mparams.vocab_only   = vocab_only != 0; /* tokenizer reference loads vocab only */
    /* Pin to the CPU device: this prevents GPU backend initialization (Metal
     * shader compilation, device probing) for a CPU reference path, keeping
     * vocabulary-only loads and full loads quiet and fast. GPU offload is a
     * separately measured milestone. */
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t cpu_devs[2] = { cpu_dev, NULL };
    if (gpu_layers <= 0 && cpu_dev != NULL) {
        /* CPU-only reference/diagnostic path: pin the device list so no GPU
         * backend work happens. GPU offload (gpu_layers > 0) uses defaults. */
        mparams.devices = cpu_devs;
    }

    struct llama_model *model = llama_model_load_from_file(path, mparams);
    if (model == NULL) {
        ch_set_err(err, err_cap, "llama_model_load_from_file failed");
        return NULL;
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    if (vocab_only) {
        ch_llama *h = (ch_llama *) calloc(1, sizeof(ch_llama));
        if (h == NULL) {
            llama_model_free(model);
            ch_set_err(err, err_cap, "out of memory");
            return NULL;
        }
        h->model = model;
        h->ctx = NULL;
        h->vocab = vocab;
        h->sampler = NULL;
        h->n_ctx = 0;
        h->pos = 0;
        h->kv_f16 = 0;
        h->n_threads = 0;
        h->backend_initialized = 1;
        return h;
    }

    const uint32_t n_ctx_train = llama_model_n_ctx_train(model);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (n_ctx > 0) ? (uint32_t) n_ctx
                               : (n_ctx_train > 0 ? n_ctx_train : 512u);
    cparams.n_threads = (n_threads > 0) ? n_threads : 4;
    cparams.n_threads_batch = cparams.n_threads;
    /* Explicit KV cache type: the diagnostic comparison must know and match
     * cache precision on both sides. */
    cparams.type_k = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cparams.type_v = kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;

    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (ctx == NULL) {
        llama_model_free(model);
        ch_set_err(err, err_cap, "llama_init_from_model failed");
        return NULL;
    }

    struct llama_sampler *sampler =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    ch_llama *h = (ch_llama *) calloc(1, sizeof(ch_llama));
    if (h == NULL) {
        llama_sampler_free(sampler);
        llama_free(ctx);
        llama_model_free(model);
        ch_set_err(err, err_cap, "out of memory");
        return NULL;
    }
    h->model = model;
    h->ctx = ctx;
    h->vocab = vocab;
    h->sampler = sampler;
    h->n_ctx = llama_n_ctx(ctx);
    h->pos = 0;
    h->kv_f16 = kv_f16 ? 1 : 0;
    h->n_threads = cparams.n_threads;
    h->backend_initialized = 1;
    return h;
}

/* KV cache element type in use: 1 = f16, 0 = f32. */
int32_t ch_kv_type(const ch_llama *h) {
    return h ? h->kv_f16 : -1;
}

int32_t ch_n_threads(const ch_llama *h) {
    return h ? h->n_threads : -1;
}

void ch_free(ch_llama *h) {
    if (h == NULL) {
        return;
    }
    if (h->sampler) llama_sampler_free(h->sampler);
    if (h->ctx) llama_free(h->ctx);
    if (h->model) llama_model_free(h->model);
    if (h->backend_initialized) llama_backend_free();
    free(h);
}

int32_t ch_vocab_size(const ch_llama *h) {
    return h && h->vocab ? llama_vocab_n_tokens(h->vocab) : -1;
}

int32_t ch_bos(const ch_llama *h) {
    return h && h->vocab ? llama_vocab_bos(h->vocab) : -1;
}

int32_t ch_eos(const ch_llama *h) {
    return h && h->vocab ? llama_vocab_eos(h->vocab) : -1;
}

uint32_t ch_n_ctx(const ch_llama *h) {
    return h ? h->n_ctx : 0;
}

/* Tokenize text; returns token count (>=0) or a negative required capacity. */
int32_t ch_tokenize(const ch_llama *h, const char *text, int32_t text_len,
                    int add_special, int32_t *out, int32_t out_cap) {
    if (h == NULL || text == NULL || out == NULL || text_len < 0) {
        return -1;
    }
    return llama_tokenize(h->vocab, text, text_len, out, out_cap,
                          add_special != 0, /*parse_special=*/true);
}

/* Piece bytes for a token id; returns byte count written (no NUL). */
int32_t ch_token_to_piece(const ch_llama *h, int32_t id, char *buf, int32_t cap) {
    if (h == NULL || buf == NULL) {
        return -1;
    }
    return llama_token_to_piece(h->vocab, id, buf, cap, /*lstrip=*/0, /*special=*/false);
}

/* Append tokens at the current position. Returns 0 on success. */
int32_t ch_decode(ch_llama *h, const int32_t *ids, int32_t n) {
    if (h == NULL || h->ctx == NULL || ids == NULL || n <= 0) {
        return -1;
    }
    if ((uint32_t) (h->pos + n) > h->n_ctx) {
        return -2; /* context overflow, refused before decode */
    }
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i] = (llama_token) ids[i];
        batch.pos[i] = h->pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    batch.n_tokens = n;
    const int32_t rc = llama_decode(h->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        return -3; /* decode failed */
    }
    h->pos += n;
    return 0;
}

/* Forget all KV state; the next decode starts at position 0. */
int32_t ch_reset(ch_llama *h) {
    if (h == NULL || h->ctx == NULL) {
        return -1;
    }
    llama_memory_clear(llama_get_memory(h->ctx), true);
    llama_sampler_reset(h->sampler);
    h->pos = 0;
    return 0;
}

/* Copy the logits of the last decoded token into out; returns vocab size. */
int32_t ch_logits(ch_llama *h, float *out, int32_t cap) {
    if (h == NULL || h->ctx == NULL || out == NULL) {
        return -1;
    }
    const int32_t n = llama_vocab_n_tokens(h->vocab);
    if (cap < n) {
        return -n;
    }
    const float *logits = llama_get_logits_ith(h->ctx, -1);
    if (logits == NULL) {
        return -2;
    }
    memcpy(out, logits, (size_t) n * sizeof(float));
    return n;
}

/* Greedy sample from the last decoded token's logits. */
int32_t ch_sample_greedy(ch_llama *h, int32_t *out_token) {
    if (h == NULL || h->ctx == NULL || out_token == NULL) {
        return -1;
    }
    const llama_token id = llama_sampler_sample(h->sampler, h->ctx, -1);
    llama_sampler_accept(h->sampler, id);
    *out_token = (int32_t) id;
    return 0;
}

int32_t ch_model_desc(const ch_llama *h, char *buf, int32_t cap) {
    if (h == NULL || buf == NULL) {
        return -1;
    }
    return llama_model_desc(h->model, buf, (size_t) cap);
}

int32_t ch_meta(const ch_llama *h, const char *key, char *buf, int32_t cap) {
    if (h == NULL || key == NULL || buf == NULL) {
        return -1;
    }
    return llama_model_meta_val_str(h->model, key, buf, (size_t) cap);
}

uint64_t ch_model_size(const ch_llama *h) {
    return h ? llama_model_size(h->model) : 0;
}
