"""Summarize BLOOD_PROFILE=1 timings from the resident worker's stderr."""

import argparse
import statistics
from collections import defaultdict


def samples(lines):
    # The next proposal call supplies the previous accepted row count.
    # Skip terminal blocks, prefill, and truncated or interleaved records.
    buckets = defaultdict(list)
    previous = None
    gpu = None
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "blood_gpu" and len(fields) == 5:
            gpu = tuple(map(float, fields[2:])) if gpu is None else ()
        elif fields[0] == "blood_draft" and len(fields) == 5:
            accepted, pos, count = map(int, fields[1:4])
            if count and previous and gpu:
                start, width, ms = previous
                if 0 < accepted <= width and start + accepted == pos:
                    label = (
                        "short"
                        if start < 256
                        else "medium"
                        if start <= 1024
                        else "long"
                    )
                    buckets[label, width].append((accepted, ms, *gpu))
            previous = (pos, count + 1, float(fields[4])) if count else None
            gpu = None
    return buckets


def summarize(lines):
    for (label, width), rows in samples(lines).items():
        accepted, draft, encode, gpu, wait = map(statistics.mean, zip(*rows))
        print(
            f"{label} width={width} rounds={len(rows)} tokens/round={accepted:.2f} draft={draft:.2f}ms encode={encode:.2f}ms GPU={gpu:.2f}ms queue+sync={wait - gpu:.2f}ms"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    summarize(parser.parse_args().log)
