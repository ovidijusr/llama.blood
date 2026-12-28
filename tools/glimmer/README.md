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

This interface defaults to greedy text and single-token stops. Supply rendered
prompt segments without the initial BOS for chat. The caller owns the Muse
chat template and tool parsing. The raw CLI chat templates do not cover Muse.
There is one shared prefix cache per worker, no named sessions, image input
or cancellation. The worker reserves 131072 tokens plus verification space.
For quick local tests use `--context 32768` or `BLOOD_CONTEXT=32768`.
That saves 4.875 GiB in shared target K/V buffers. The supported range
is 2048–131072. The worker rejects requests whose input including BOS
plus requested output exceeds the configured context. It never silently
shortens a request. Use the default for full comparisons.

The full context allocation has been tested. Retrieval has been checked at
roughly 5000 tokens.

When requests switch between short and long inputs, the worker can restore
one saved short prefill. It reserves about 45 MiB for target KV and the
five draft inputs for up to 255 tokens. It saves only fresh short prefills
of at least 64 tokens, before generation. A restore requires at least 64
identical leading token IDs. It rebuilds the draft cache from that exact
prefix. Sending a reset invalidates both the live prefix and the snapshot.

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
  The last layer stops after the KV write during prefill. Eight-row Q6_K
  expansion products with 6656 inputs and 19968 outputs use four SIMD
  groups per threadgroup on M5. For Q8_0 prefill batches spanning
  three 64-row tiles (129–192 rows), the original Metal kernel keeps
  its reduction order. This can change the greedy continuation and
  increases cold prefill time on some prompts.
* A positive `BLOOD_TREE` gives the selector temperature for ranking proposed
  paths. The recommended 0.9 slightly favors higher-scoring branches.
  At 1 the selector logits are unchanged. After normalization each
  additional edge discounts the estimated path probability by 6%.
  By default the target decodes greedily. Each row attends to its ancestors and
  itself, with RoPE positions assigned by depth. The worker compacts only
  the verified path in the KV cache and residual taps.
* `BLOOD_ADAPTIVE` enables 16-row verification after two full eight-row
  passes. With tree proposals, the drafter sums estimated path probabilities
  for both widths. If the wider tree predicts less than 32% more accepted
  rows, the verifier uses its eight-row prefix. The worker also switches
  back when a wide pass commits fewer than 11 rows. A new request starts at eight rows. The larger batch requires the
  updated plugin. Fixed 16-row verification was slower on ordinary prose.

### Optional approximate verification

For the resident Glimmer worker, set `BLOOD_DRAFT_MARGIN=0.15` or pass
`--draft-margin 0.15` to try approximate decoding. The default is zero
(exact verification). The allowed range is 0 through 1. The standalone
`generate` command remains greedy when run with DFlash.

When no child matches the target's top token, the worker can accept the
highest-scoring proposed child if its scaled logit is less than the margin
below the winner, before softcapping. It checks only the selected path.
This can change the answer even at temperature zero. It can also increase
the answer length, so measure total time as well as tokens per second.

Verification stays exact for the first 128 output tokens and the last
128 tokens of the requested budget, rounded out to full verification
blocks. The worker preserves model control tokens and uses exact verification
throughout requests that specify ordinary vocabulary IDs as stops.

## Iteration and profiling

Run GPU tests serially. The matrix and verification checks need no model
weights. The matrix check covers 28 combinations of format, input precision
and row count against a scalar CPU reference, including partial tiles.
The matrix check also covers the four-group Q6_K expansion kernel.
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

## Earlier local benchmark, 27–28 December 2026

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

## Repeat runs with the short prompt cache, 28 December 2026

Same machine, weights, flags and test order as the earlier tree 0.9 run.
Each row used a fresh process. Times exclude startup, warmup and grading.

| Engine | Warm tokens/s | First output | General | Coding | Coding tokens/s | Coding checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp A | 43.55 | 175 ms | 49.805 s | 191.224 s | 62.93 | 478/520 |
| Blood A | 46.76 | 73 ms | 46.236 s | 179.242 s | 69.05 | 518/520 |
| llama.cpp B | 43.81 | 174 ms | 49.582 s | 190.411 s | 63.20 | 478/520 |
| Blood B | 46.27 | 74 ms | 46.237 s | 179.534 s | 68.94 | 518/520 |

All four runs passed 17/17 general cases. Both Blood runs retained all
518 originally passing coding IDs. Both fresh controls lost 40 checks on
one task. The chat template includes the current date. The speed prompt
and all ten standalone coding prompts had matching token IDs across
engines on the new date. The cause of the changed answers is unresolved.

Comparing the slowest Blood time with the fastest llama.cpp time per case,
Blood finished 29/30 tasks sooner and reached first output sooner on all
17 general cases. Coding first output was not measured. The smallest
completion lead was 15 ms. The remaining parser task took 21.55–21.60 s
for 1317 generated tokens on Blood and 17.45–17.75 s for 1106 on llama.cpp.
Both answers passed. Different output lengths account for most of the gap.

## Three-tile Q8 and discounted draft paths, 28 December 2026

Two fresh Blood processes ran the complete low-effort suite against both
b13725 controls from the preceding table. All four runs used a 131072-token
context, the same test order and the same template date.

| Run | Warm tokens/s | Warm first output | General | Coding | Scored total | Coding checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blood A | 45.89 | 73 ms | 46.013 s | 173.783 s | 219.796 s | 518/520 |
| Blood B | 45.66 | 73 ms | 46.098 s | 172.509 s | 218.607 s | 518/520 |

Both runs passed 17/17 general tasks and retained every original coding
pass. The slower Blood run for each task beat the faster llama.cpp run
on all 30 completion times and all 17 measured first-output times. The
smallest lead was 28 ms. Across the scored suite the slowest Blood total
was 8.42% below the fastest control total, 239.993 s. Including loading,
warmup, throughput samples and grading, Blood took 242.541–243.942 s.

The parser task took 16.10–16.20 s for 1105 tokens with all 40 checks
passing. Most of the improvement over the previous Blood build came
from a shorter greedy continuation following the change in Q8 reduction
order. The tradeoff was a slower cold warmup request, about 630–650 ms
to first output compared with about 420 ms previously. These are local
tuning results on two repeats. They do not predict every prompt or load.

### Higher-effort coding

A separate full quality run used the same build and weights, with
`reasoning_effort` set to `medium` on all coding requests through the
Muse chat adapter. General requests stayed at low effort. The original
grader returned 17/17 general and 520/520 coding across 13 tasks, with
one attempt each. Coding took 388.856 s, about 2.25 times the low-effort
coding time. This run is excluded from the speed comparison. The raw
worker takes rendered tokens, so the chat client sets reasoning effort.

### Long conversations

Set `BLOOD_LONG_PREFIX=1` for repeated long text prompts. Rebuild the
draft module and worker together. The draft context retains full sliding
window storage for rewinds. Above 2048 tokens the worker reuses only
matching complete 512-token prefill chunks and recomputes the tail.
Unset the flag to reproduce the earlier benchmark configuration.
With the flag set, check.py compares a changed suffix and a repeated
long prompt against fresh generation after a reset.

## Concurrent Glimmer requests

The default one-slot worker keeps the original synchronous protocol. For
two to four conversations use a multiplexed Muse client and set
`BLOOD_SLOTS` and `BLOOD_CONTEXT` before starting the worker. Context is per
slot, including BOS and the requested output budget. The maximum is 131072
per slot and 262144 combined. Two slots of 65536 or four of 32768 keep the
target KV allocation near 6.5 GiB. Separate DFlash contexts also use memory.
Rebuild both the executable and draft library before using this mode.

One worker owns all model tensors. It selects a free slot by longest exact
token prefix, with least recent use breaking ties. A slot retains the
prompt across requests until eviction or exit. This is automatic cache
affinity, without a permanent agent identifier or a disk checkpoint.
A conversation can miss if another request occupies its best slot.
Long prefixes rewind to complete 512-token tiles. The anchor remains live.
Only matching token IDs can reuse previously committed prompt positions.

Prompt processing yields between tiles. When two active requests reach
the same full tile with identical history, the worker can compute it once,
copy the target K/V and replay the residuals into the other drafter.
A leader can yield one tile once to let a follower catch up. Partial
tiles and divergent branches are processed independently.

The scheduler rotates through ready streams in pairs. Two narrow draft
trees share a 16-row target dispatch with separate masks, offsets, positions,
draft state and accepted paths. Adaptive wide rounds run separately.
Cancellation takes effect at a scheduling boundary. The log reports slot
index, reused and shared tokens, paired rounds and elapsed decode time.
Shared tokens are part of the current prefill, separate from prior cache hits.
Throughput and per-request latency should be measured separately.

Run the four-client check in the Muse Python environment with the model
and tokenizer paths as positional arguments. Use the same proposal and
margin settings as the intended server.

```sh
BLOOD_M5_PROMPT=1 BLOOD_ADAPTIVE=1 BLOOD_TREE=0.9 BLOOD_DRAFT_MARGIN=0.15 \
  python tools/glimmer/check_pool.py "$MODEL" "$TOKENIZER"
```
