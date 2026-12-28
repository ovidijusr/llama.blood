"""Small end-to-end greedy and cache checks using real GGUF files."""

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "blood_cpp"
MODULE = ROOT / "build/draft.dylib"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()
    prompt = "The capital of France is"
    cmd = [BIN, "generate", args.model, "--prompt", prompt, "-n", "24", "--json"]
    plain = json.loads(subprocess.check_output(cmd))
    fast = json.loads(
        subprocess.check_output(
            [*cmd, "--dflash", args.draft, "--draft-module", MODULE]
        )
    )
    if plain["tokens"] != fast["tokens"] or len(fast["tokens"]) != 24:
        raise RuntimeError("Greedy smoke prompt diverged")
    with subprocess.Popen(
        [BIN, "muse-worker", args.model, args.draft, MODULE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as p:
        if p.stdout.readline() != b"ready\n":
            raise RuntimeError("Worker startup failed")

        def run(ids, limit, expected_reuse, stops=()):
            p.stdin.write(
                struct.pack(
                    f"<{len(ids) + 2 + len(stops)}I",
                    limit | len(stops) << 17,
                    len(ids),
                    *ids,
                    *stops,
                )
            )
            p.stdin.flush()
            tokens = []
            while True:
                block = json.loads(p.stdout.readline())
                if isinstance(block, dict):
                    if (
                        block["reused_prompt_tokens"] != expected_reuse
                        or not block["done"]
                    ):
                        raise RuntimeError(block)
                    return tokens
                tokens.extend(block)

        ids = plain["prompt_ids"]
        expected = plain["tokens"]
        if run(ids, 24, 0) != expected or run(ids, 5, len(ids) - 1) != expected[:5]:
            raise RuntimeError("Replayed prompt or generation limit diverged")
        if run(ids + expected[:6], 9, len(ids) - 1) != expected[6:15]:
            raise RuntimeError("Extended prompt diverged")
        # A long prefill must not evict the last short snapshot. Test a
        # shorter common prefix too, since its packed KV stride differs.
        short = [ids[0], *(ids[1:] * 40)[:120], ids[-1]]
        long = [ids[0], *(ids[1:] * 150)[:300], ids[-1]]
        if len(short) != 122 or len(long) != 302:
            raise RuntimeError("Unexpected tokenization of smoke prompt")

        def reset():
            p.stdin.write(bytes(8))
            p.stdin.flush()
            if p.stdout.readline() != b"reset\n":
                raise RuntimeError("Cache reset failed")

        reset()
        baseline = run(short, 12, 0)
        run(long, 1, 0)
        if run(short, 12, 121) != baseline:
            raise RuntimeError("Snapshot replay diverged")
        other = (
            short[:81]
            + [expected[0] if expected[0] != short[81] else expected[0] + 1]
            + short[82:]
        )
        reference = run(other, 8, 81)
        run(long, 1, 0)
        if run(other, 8, 81) != reference:
            raise RuntimeError("Partial snapshot restore diverged")
        reset()
        if run(short, 12, 0) != baseline:
            raise RuntimeError("Snapshot survived reset or fresh prefill diverged")
        p.stdin.write(bytes(8))
        p.stdin.flush()
        if p.stdout.readline() != b"reset\n" or run(ids, 24, 0, [expected[0]]):
            raise RuntimeError("Cache reset or stop token failed")
        if os.getenv("BLOOD_LONG_PREFIX"):
            reset()
            prefix = [ids[0], *(ids[1:] * 1200)[:3100]]
            left = prefix + expected[:8]
            right = prefix + ids[1:]
            first = run(left, 12, 0)
            changed = run(right, 12, 3072)
            if run(left, 12, 3072) != first:
                raise RuntimeError("Long replay diverged")
            reset()
            if run(right, 12, 0) != changed:
                raise RuntimeError("Long divergent suffix differs from cold prefill")
        p.stdin.close()
        if p.wait(timeout=30):
            raise RuntimeError("Worker teardown failed")
    print(
        "PASS greedy, verification, replay, continuation, snapshot, reset, stop and shutdown"
    )


if __name__ == "__main__":
    main()
