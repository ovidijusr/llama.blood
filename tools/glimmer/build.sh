#!/bin/bash
# Build the native target and the optional DFlash-2 plugin on macOS.
set -euo pipefail
cd "$(dirname "$0")/../.."
blood="${BLOOD:-blood}"
"$blood" pkg fetch
"$blood" build bcpp.main --release -o blood_cpp
if [[ -z "${LLAMA_LIB_DIR:-}" ]]; then exit 0; fi
lib=$(cd "$LLAMA_LIB_DIR" && pwd)
inc=build/b13725/include
mkdir -p "$inc"
for header in include/llama.h ggml/include/{ggml,ggml-cpu,ggml-backend,ggml-opt,gguf,ggml-alloc}.h; do
    dest="$inc/${header##*/}"
    if [[ ! -s "$dest" ]]; then
        curl -fsSL --retry 2 "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13725/$header" -o "$dest.tmp"
        mv "$dest.tmp" "$dest"
    fi
done
clang -dynamiclib -Wall -Wextra -O3 -I"$inc" tools/glimmer/draft.c \
    -L"$lib" -lllama -lggml-base -Wl,-rpath,"$lib" -o build/draft.dylib
