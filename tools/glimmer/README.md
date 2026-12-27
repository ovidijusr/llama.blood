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
Blood collects residuals at layers 2, 14, 26, 38 and 50 and verifies seven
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

## Iteration

Run the small smoke test before a full evaluation. Run GPU timings serially.
For prompt experiments on an M5 with macOS 26+ and a matching SDK, set
`BLOOD_M5_PROMPT=1` before launch to try the Metal 4 tensor kernels with half
operands and float accumulation. For isolated verifier timings run

```sh
clang -O3 -fobjc-arc -framework Metal -framework Foundation tools/glimmer/sweep.m -o build/sweep
build/sweep
```

Columns are weight format, SIMD groups per workgroup, input width, output
width and median microseconds per dispatch. Synthetic weights measure timing only.

## M5 Max results

On a 64 GB M5 Max with 131072 context, greedy text and seven DFlash-2 proposals,
the final build with `BLOOD_M5_PROMPT=1` passed 17/17 general checks and 518/520
coding checks across 13 tasks. The private b13725 control passed the same
individual checks. All three repository tasks passed 40/40 each. No prompts,
answers or hidden tests from that suite are included here.

The warm median across three repeated 192-token requests was 39.21 tokens/s
with 77 ms to first output. The control reached 42.05 tokens/s with 180 ms to
first output. General and coding wall times were 69.49 s and 253.54 s versus
51.63 s and 198.64 s for the control. This build remains experimental.

Tensor operations apply to Q6_K and Q8_0 prefill batches of at least 256
tokens. Smaller batches use the original float path. Reusing the faster
half-input path on short prompts lost 40 coding checks in the full sequence
even when an isolated reproduction passed. The worker discards cached prefixes
when crossing the 256-token boundary. Always retest a mixed workload.
