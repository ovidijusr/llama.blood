#!/usr/bin/env python3
"""Bridge the local Muse JSONL protocol to the Blood token stream."""

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream


def emit(**obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def prepare(tok, req, context=131072):
    stop = req.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    stops = {tok.token_to_id(t) for t in stop}
    if (
        req.get("temperature")
        or None in stops
        or len(stops) > 32767
        or req.get("session_id")
    ):
        raise ValueError("Expected greedy stateless text and single-token stops")
    ids = [200000]
    for segment in req.get("prompt_segments", [{"text": req.get("prompt", "")}]):
        if "ids" in segment:
            ids.extend(segment["ids"])
        elif "text" in segment:
            ids.extend(tok.encode(segment["text"], add_special_tokens=False).ids)
        else:
            raise ValueError("Text only")
    limit = req["max_new_tokens"]
    if (
        type(limit) is not int
        or not 0 < limit <= context - len(ids)
        or any(type(t) is not int or not 0 <= t < 202048 for t in ids)
    ):
        raise ValueError("Invalid token or context length")
    return ids, limit, stops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument(
        "--context", type=int, default=os.getenv("BLOOD_CONTEXT", "131072")
    )
    parser.add_argument(
        "--draft-margin", type=float, default=os.getenv("BLOOD_DRAFT_MARGIN", "0"),
        help="allow approximate draft verification in scaled logits (default 0, exact)",
    )
    parser.add_argument("--slots", type=int, choices=range(1, 5), default=os.getenv("BLOOD_SLOTS", "1"))
    args = parser.parse_args()
    if args.context * args.slots > 262144:
        parser.error("combined context exceeds 262144 tokens")
    if not 0 <= args.draft_margin <= 1:
        parser.error("--draft-margin must be between 0 and 1")
    if not 2048 <= args.context <= 131072:
        parser.error("--context must be between 2048 and 131072")
    tok = Tokenizer.from_file(args.tokenizer)
    root = Path(__file__).resolve().parents[2]
    cmd = [
        root / "blood_cpp",
        "muse-worker",
        args.model,
        args.model.with_name("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        root / "build/draft.dylib",
        str(args.context),
        str(args.draft_margin),
    ]
    if args.slots > 1:
        cmd[1] = "muse-pool"
        cmd.append(str(args.slots))
        os.environ["BLOOD_LONG_PREFIX"] = "1"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        if p.stdout.readline() != b"ready\n":
            raise RuntimeError("Blood startup failed")
        if args.slots > 1:
            from pool import serve
            return serve(p, args.slots, args.context, tok, prepare, emit)
        emit(
            ready=True,
            max_named_sessions=0,
            supports_cancel=False,
            supports_image=False,
        )
        for line in sys.stdin:
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise TypeError("Expected a JSON object")
                if req.get("op") in ("close", "reset"):
                    p.stdin.write(bytes(8))
                    p.stdin.flush()
                    if p.stdout.readline() != b"reset\n":
                        raise RuntimeError("Cache reset failed")
                    emit(**{"closed" if req["op"] == "close" else "reset": True})
                    continue
                ids, limit, stops = prepare(tok, req, args.context)
            except (TypeError, ValueError, KeyError) as err:
                emit(error=str(err))
                continue
            # The high 15 bits encodes the number of optional stop IDs.
            header = limit | len(stops) << 17
            p.stdin.write(
                struct.pack(
                    f"<{len(ids) + 2 + len(stops)}I", header, len(ids), *ids, *stops
                )
            )
            p.stdin.flush()
            generated = []
            decoder = DecodeStream(skip_special_tokens=False)
            while True:
                block = json.loads(p.stdout.readline())
                if isinstance(block, dict):
                    break
                for token in block:
                    generated.append(token)
                    text = decoder.step(tok, token)
                    if text:
                        emit(token=text)
            emit(
                **block,
                completion_tokens=len(generated),
                prompt_tokens=len(ids),
                generated_token_ids=generated,
                finish_reason="stop" if block["stopped"] else "length",
                prefilled_prompt_tokens=len(ids) - block["reused_prompt_tokens"],
                decode_tok_s=1000 * len(generated) / max(0.001, block["decode_ms"]),
            )


if __name__ == "__main__":
    main()
