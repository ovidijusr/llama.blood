// Optional b13725 drafter. No target decode is performed by libllama.
// Loaded on demand by speculative generation and the resident worker.
#include <llama.h>
#include <stdlib.h>
#include <string.h>

static struct llama_context *draft;
static struct llama_batch_ext *batch;

static struct llama_model *m, *t;
static struct llama_context *target;
static void cleanup(void) {
  if (batch)
    llama_batch_ext_free(batch);
  if (draft)
    llama_free(draft);
  if (target)
    llama_free(target);
  if (m)
    llama_model_free(m);
  if (t)
    llama_model_free(t);
  llama_backend_free();
}

int muse_open(const char *target_path, const char *draft_path,
              unsigned capacity) {
  if (draft)
    return -1;
  llama_backend_init();
  struct llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  mp.load_mode = LLAMA_LOAD_MODE_MMAP;
  m = llama_model_load_from_file(draft_path, mp);
  atexit(cleanup);
  const int32_t taps[] = {2, 14, 26, 38, 50};
  if (!m || llama_model_n_embd(m) != 6656 ||
      llama_model_dflash_selector_top_k(m) != 16 ||
      llama_model_target_layer_ids_n(m) != 5 ||
      memcmp(taps, llama_model_target_layer_ids(m), sizeof taps))
    return -2;
  // The drafter references the target's embedding and output matrices.
  // Keep unused target blocks off Metal. Only embeddings and head feed the
  // drafter.
  static struct llama_model_tensor_buft_override blocks[2];
  blocks[0].pattern = "^blk[.]";
  blocks[0].buft = ggml_backend_cpu_buffer_type();
  mp.tensor_buft_overrides = blocks;
  mp.use_extra_bufts = false;
  t = llama_model_load_from_file(target_path, mp);
  if (!t || llama_model_n_embd(t) != 6656)
    return -3;
  struct llama_context_params cp = llama_context_default_params();
  cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.ctx_other = target = llama_init_from_model(t, cp);
  if (!cp.ctx_other)
    return -4;
  cp.n_ctx = capacity < 4096 ? 4096 : capacity;
  draft = llama_init_from_model(m, cp);
  if (!draft)
    return -5;
  llama_set_embeddings_nextn(draft, true, false);
  llama_set_causal_attn(draft, false);
  batch = llama_batch_ext_init(draft);
  return batch ? 0 : -6;
}

int muse_step(const float *features, unsigned n, unsigned pos, unsigned anchor,
              unsigned *out) {
  if (!draft || !batch || n > 512 || pos < n)
    return -1;
  if (pos == n)
    llama_memory_clear(llama_get_memory(draft), false);
  if (!n && !llama_memory_seq_rm(llama_get_memory(draft), 0, pos, -1))
    return -2;
  if (n) {
    if (!llama_memory_seq_rm(llama_get_memory(draft), 0, pos - n, -1))
      return -2;
    llama_batch_ext_clear(batch);
    for (unsigned i = 0; i < n; ++i) {
      llama_pos p = pos - n + i;
      struct llama_embd x = {features + i * 33280, 1, 33280};
      int idx = llama_batch_ext_add_embd(batch, 0, x);
      if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
          !llama_batch_ext_set_output_logits(batch, idx, false))
        return -3;
    }
    if (llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, batch))
      return -4;
  }
  if (!out)
    return 0;
  llama_batch_ext_clear(batch);
  for (unsigned i = 0; i < 8; ++i) {
    llama_pos p = pos + i;
    int idx = llama_batch_ext_add_token(batch, 0, i ? 201818 : anchor);
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p) ||
        !llama_batch_ext_set_output_logits(batch, idx, false))
      return -5;
  }
  if (llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, batch))
    return -6;
  const float *lattice = llama_get_embeddings_nextn(draft);
  if (!lattice)
    return -7;
  int prev = 0;
  for (unsigned i = 1; i < 8; i++) {
    const float *row = lattice + i * 6656, *scores = row + 16 + 16 * prev;
    prev = 0;
    for (int j = 1; j < 16; j++)
      if (scores[j] > scores[prev])
        prev = j;
    if (!(row[prev] >= 0 && row[prev] < 202048))
      return -8;
    out[i - 1] = (unsigned)row[prev];
  }
  return 0;
}
