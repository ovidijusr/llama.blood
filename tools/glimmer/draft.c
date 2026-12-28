// Optional b13725 drafter. No target decode is performed by libllama.
// Loaded on demand by speculative generation and the resident worker.
#include <llama.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static struct llama_context *draft;
static struct llama_batch_ext *batch;

static struct llama_model *m, *t;
static struct llama_context *target;
// A single native scheduler owns these contexts. Only the KV state and
// temporary batch are private. All lanes reference the same model tensors.
static struct llama_context *contexts[4];
static struct llama_batch_ext *batches[4];
static struct llama_context_params draft_params;

int muse_select(unsigned slot) {
  if (slot >= 4 || !m || !target)
    return -1;
  if (!contexts[slot]) {
    contexts[slot] = llama_init_from_model(m, draft_params);
    if (!contexts[slot])
      return -2;
    llama_set_embeddings_nextn(contexts[slot], true, false);
    llama_set_causal_attn(contexts[slot], false);
    batches[slot] = llama_batch_ext_init(contexts[slot]);
  }
  draft = contexts[slot];
  batch = batches[slot];
  return batch ? 0 : -3;
}

static void cleanup(void) {
  for (int i = 0; i < 4; i++) {
    if (batches[i]) llama_batch_ext_free(batches[i]);
    if (contexts[i]) llama_free(contexts[i]);
  }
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
  // Long prompt reuse can rewind beyond the active sliding window.
  cp.swa_full = getenv("BLOOD_LONG_PREFIX") != NULL;
  draft_params = cp;
  return muse_select(0);
}

// Best-first traversal maximizes the estimated number of accepted rows.
// Token IDs occupy 24 bits. The high byte holds parent + 1 (zero = chain).
static int propose_tree(const float *lattice, unsigned *out, float temperature,
                        int width) {
  struct node {
    float probability;
    int depth, index;
  } nodes[16] = {{1, 0, 0}};
  float expected = 1, narrow = 0;
  float frontier[16][16] = {0};
  for (int i = 0; i < width - 1; i++) {
    const struct node u = nodes[i];
    const float *scores = lattice + (u.depth + 1) * 6656 + 16 + 16 * u.index;
    float hi = scores[0], sum = 0;
    for (int j = 1; j < 16; j++)
      hi = fmaxf(hi, scores[j]);
    for (int j = 0; j < 16; j++)
      sum += frontier[i][j] = expf((scores[j] - hi) / temperature);
    // Discount each extra edge to limit overconfident deep proposals.
    // The target still verifies every token with greedy decoding.
    for (int j = 0; j < 16; j++)
      frontier[i][j] *= u.probability * 0.94f / sum;
    float best = -1;
    int parent = 0, choice = 0;
    for (int k = 0; k <= i; k++)
      for (int j = 0; j < 16; j++)
        if (frontier[k][j] > best) {
          best = frontier[k][j];
          parent = k;
          choice = j;
        }
    expected += best;
    if (i == 6)
      narrow = expected;
    frontier[parent][choice] = -1;
    int depth = nodes[parent].depth + 1;
    nodes[i + 1] = (struct node){best, depth, choice};
    float id = lattice[depth * 6656 + choice];
    if (!(id >= 0 && id < 202048) || best < 0)
      return -8;
    out[i] = (unsigned)id | ((unsigned)(parent + 1) << 24);
  }
  // The eight-row tree is a prefix of the wider best-first traversal.
  // After paying for the proposal, a wide target pass costs about 32%
  // more. A reserved non-token in the last slot requests the narrow path.
  if (width == 16 && expected < 1.32f * narrow)
    out[14] = UINT32_MAX;
  return 0;
}

static int step(unsigned width, const float *features, unsigned n, unsigned pos,
                unsigned anchor, unsigned *out) {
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
  for (unsigned i = 0; i < width; ++i) {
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
  const char *tree = getenv("BLOOD_TREE");
  if (tree && atof(tree) > 0)
    return propose_tree(lattice, out, (float)atof(tree), width);
  int prev = 0;
  for (unsigned i = 1; i < width; i++) {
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

int muse_step(const float *features, unsigned n, unsigned pos, unsigned anchor,
              unsigned *out) {
  return step(8, features, n, pos, anchor, out);
}
int muse_step16(const float *features, unsigned n, unsigned pos,
                unsigned anchor, unsigned *out) {
  return step(16, features, n, pos, anchor, out);
}
