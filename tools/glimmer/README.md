# Muse Glimmer 1.5 30B on Apple Silicon

This branch runs the target in Blood and Metal. It reads the original
`Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf` directly, including Q5_K attention
gates. It validates the 52-layer local/global pattern and implements embedding
normalization, per-head Q/K normalization, local RoPE, gated attention,
post-sublayer norms and logit softcapping. CUDA is unsupported for Glimmer.

## Build and smoke test

Use Blood 0.0.22, Xcode and an Apple Silicon Mac. Run from the repository root.
Set MODEL and DRAFT to absolute paths. The plain target needs only Blood and Metal.

```sh
export MODEL="$PWD/models/Muse-Glimmer-1.5-30B-UD-Q6_K_XL.gguf"
export DRAFT="$PWD/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
tools/glimmer/build.sh
./blood_cpp selfcheck
./blood_cpp generate "$MODEL" --prompt 'The capital of France is' -n 24 --json
```

For speculative generation set LLAMA_LIB_DIR to the directory containing the
macOS arm64 libllama and ggml dylibs from [b13725](https://github.com/ggml-org/llama.cpp/releases/tag/b13725).
The script fetches that tag's headers once. Rebuild if you move the libraries.

```sh
LLAMA_LIB_DIR=/absolute/path/to/llama-b13725 tools/glimmer/build.sh
./blood_cpp generate "$MODEL" --prompt 'The capital of France is' -n 24 \
  --dflash "$DRAFT" --draft-module "$PWD/build/draft.dylib" --json
python3 tools/glimmer/check.py "$MODEL" "$DRAFT"
```

The optional plugin uses libllama for the DFlash-2 model and access to shared
target embeddings and output weights. It keeps unused target blocks off Metal.
Blood collects residuals at layers 2, 14, 26, 38 and 50 and by default verifies seven
proposals plus an anchor in one causal batch. It commits matching guesses and
the first target correction, or one bonus token if every guess matches.
Different reduction orders can change a close greedy decision. The smoke test
checks one fixed continuation and cache replay. Use task scores for promotion.

## Resident worker

`tools/glimmer/worker.py --model "$MODEL" --tokenizer /path/to/tokenizer.json`
uses Hugging Face tokenizers with DecodeStream. Place the draft beside the
target with the filename above. Send one JSON object per line and wait for
the done record before sending another. For example

```json
{"prompt":"The capital of France is","max_new_tokens":24,"temperature":0}
```

This interface accepts greedy text and single-token stops. Supply rendered
prompt segments without the initial BOS for chat. The caller owns the Muse
chat template and tool parsing. The raw CLI chat templates do not cover Muse.
There is one shared prefix cache per worker, no named sessions, image input
or cancellation. The worker reserves 131072 tokens plus verification space.
The full context allocation has been tested. Retrieval has been checked at
roughly 5000 tokens.

## Optimized M5 profile

Rebuild the plugin alongside the executable. Use the same environment for
the CLI and the worker. Unset the flags to use plain chain verification.

```sh
export BLOOD_M5_PROMPT=1 BLOOD_TREE=0.9 BLOOD_ADAPTIVE=1
python3 tools/glimmer/check.py "$MODEL" "$DRAFT"
```

* `BLOOD_M5_PROMPT` enables Metal 4 tensor operations on Apple family 10
  using a macOS 26+ SDK. The 64-row kernel reads float activations directly.
  For eligible prefill chunks of 256–512 rows the 128-row kernel uses a
  256-element inner tile. It packs activations to half once per input,
  then shares them across projections. Both kernels unpack Q6_K or Q8_0
  into half weights and accumulate in float. The worker resets the cache
  across the 256-token prompt boundary. For long suffixes it rounds shared
  prefix reuse down to eight tokens so full attention tiles stay aligned.
  The last layer stops after the KV write during prefill.
* A positive `BLOOD_TREE` gives the selector temperature for ranking proposed
  paths. The recommended 0.9 slightly favors higher-scoring branches.
  A value of 1 uses the selector scores without rescaling. The
  target always decodes greedily. Each row attends to its ancestors and
  itself, with RoPE positions assigned by depth. The worker compacts only
  the verified path in the KV cache and residual taps.
* `BLOOD_ADAPTIVE` enables 16-row verification after two full eight-row
  passes. The worker switches back when a wide pass commits fewer than 11
  rows. A new request starts at eight rows. The larger batch requires the
  updated plugin. Fixed 16-row verification was slower on ordinary prose.

## Iteration and profiling

Run GPU tests serially. The matrix and verification checks need no model
weights. The matrix check covers 28 combinations of format, input precision
and row count against a scalar CPU reference, including partial tiles.
The verification check compares batched attention with the streaming
Metal reference for 8 and 16 rows, chains and trees, local and global
layers, and seven prefix lengths. The synthetic timing sweep prints format, SIMD
groups, input width, output width and median microseconds per dispatch.

```sh
clang -O3 -fobjc-arc -framework Metal -framework Foundation tools/glimmer/check_prompt.m -o build/check_prompt
build/check_prompt
clang -O3 -fobjc-arc -framework Metal -framework Foundation tools/glimmer/check_verify.m -o build/check_verify
build/check_verify
clang -O3 -fobjc-arc -framework Metal -framework Foundation tools/glimmer/sweep.m -o build/sweep
build/sweep
BLOOD_PROFILE=1 ./blood_cpp generate "$MODEL" --prompt 'Explain how a telescope works.' -n 192 \
  --dflash "$DRAFT" --draft-module "$PWD/build/draft.dylib" --json 2>build/profile.log
python3 tools/glimmer/timings.py build/profile.log
```

The timing report uses the next accepted count to measure the previous
pass. It omits terminal passes. Context buckets are under 256, 256–1024
and above 1024 tokens. GPU time comes from Metal command-buffer timestamps.
Queue and synchronization time is elapsed host wait minus GPU execution.
Encoding excludes the draft, cache compaction, tokenization and HTTP work.
Run the complete score suite after changes to precision, caching or batching.

## Local benchmark, 27–28 December 2026

Apple M5 Max, 64 GB, Metal, same UD-Q6_K_XL target and Q4_K_M DFlash-2
draft, greedy decoding and 131072 tokens allocated. Warm speed and first
output are medians of three 192-token runs. Suite times are from one full
run per configuration and exclude model loading. The original Blood row
is from the earlier baseline. All comparisons used the same test order.

| Engine | Warm tokens/s | First output | General | Coding | Coding tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Blood | 39.21 | 77 ms | 69.486 s | 253.535 s | 48.81 |
| llama.cpp b13725 | 43.62 | 175 ms | 50.115 s | 199.559 s | 62.32 |
| Blood at 0e500b6 | 44.79 | 75 ms | 50.074 s | 186.954 s | 66.55 |
| Packed prompts, tree 1.0 | 45.68 | 75 ms | 46.735 s | 181.095 s | 68.30 |
| Packed prompts, tree 0.9 | 46.04 | 73 ms | 46.812 s | 180.787 s | 68.46 |

All runs scored 17/17 general and 518/520 across 13 coding tasks.
Tree 0.9 kept every previously passing case. It finished all 30 tasks
faster than the full llama.cpp control. Total scored time was 227.599 s
versus 249.674 s. Including setup, warmup, speed samples and grading, the
full harness took 251.246 s versus 274.207 s. The 4978-token lookup took
6.535 s to first output versus 6.893 s on llama.cpp and 8.572 s at 0e500b6.

Small individual leads can reverse. The closest win was 9 ms. Indexing
took 2.950 s versus 2.995 s for the full control and 2.946 s in a separate
control repeat. First output was faster on 16 of 17 general cases. The
first request after the long lookup took 71 ms longer to start.

The 0.9 selector was chosen after a four-case screen. These are local
tuning results. The private suites are separate from the public smoke and
numerical checks. Longer contexts remain unverified. An independent
unprofiled repeat at tree 1.0 measured 46.711 s general versus 49.665 s
for llama.cpp and 6.584 s versus 6.830 s to first output on retrieval.
