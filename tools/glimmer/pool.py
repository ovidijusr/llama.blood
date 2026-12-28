"""One owner of the Metal graph, multiplexed JSONL at verification boundaries."""
from collections import deque
from dataclasses import dataclass, field
import json
import os
import selectors
import struct
import sys
import time

from tokenizers.decoders import DecodeStream


@dataclass
class Lane:
    index: int
    prompt: list = field(default_factory=list)
    touched: int = 0

    def match(self, ids):
        # The anchor is decoded again. Long rewinds require complete tiles.
        n = 0
        for a, b in zip(self.prompt, ids[:-1]):
            if a != b:
                break
            n += 1
        if (len(self.prompt) >= 256) != (len(ids) > 256):
            return 0
        return n - n % 512 if max(len(self.prompt), len(ids)) > 2048 else n


def choose(free, ids):
    matches = [(s.match(ids), s) for s in free]
    keep, lane = max(matches, key=lambda x: (x[0], -x[1].touched))
    # Prefer an unused lane over replacing a different conversation which
    # merely shares the same system instructions.
    if keep < len(lane.prompt) - 512:
        empty = next((s for s in free if not s.prompt), None)
        if empty is not None:
            return 0, empty
    return keep, lane


@dataclass
class Job:
    key: int
    lane: Lane
    limit: int
    stops: set
    reused: int
    anchor: int
    prefill_ms: float
    started: float = field(default_factory=time.monotonic)
    tokens: list = field(default_factory=list)
    decoder: DecodeStream = field(default_factory=lambda: DecodeStream(skip_special_tokens=False))
    paired: int = 0
    cursor: int = -1
    shared: int = 0
    yielded: bool = False

    def frame(self, size):
        sent = len(self.tokens)
        relax = sent >= 128 and self.limit - sent >= 144 and all(t >= 200000 for t in self.stops)
        return [size, self.lane.index, self.anchor, int(relax)]


def serve(p, slots, context, tok, prepare, emit):
    free = [Lane(i) for i in range(slots)]
    active = deque()
    sel = selectors.DefaultSelector()
    sel.register(sys.stdin, selectors.EVENT_READ)
    buf = bytearray()

    def exchange(words):
        p.stdin.write(struct.pack(f"<{len(words)}I", *words))
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("native pool exited")
        return line.strip()

    def finish(job, stopped, cancelled=False):
        ms = (time.monotonic() - job.started) * 1000
        n = len(job.lane.prompt) + 1
        if job.cursor >= 0:
            # Partial prefill on cancellation must never become a cache hit.
            job.lane.prompt = job.lane.prompt[:job.cursor]
        job.lane.touched = time.monotonic_ns()
        free.append(job.lane)
        print(f"[pool] lane={job.lane.index} reused={job.reused} prefill={n-job.reused} "
              f"shared={job.shared} paired={job.paired} decode_ms={ms:.1f}", file=sys.stderr, flush=True)
        emit(request_id=job.key, done=True, cancelled=cancelled,
             prompt_tokens=n, reused_prompt_tokens=job.reused,
             prefilled_prompt_tokens=n-job.reused, prefill_ms=job.prefill_ms,
             generated_token_ids=job.tokens, completion_tokens=len(job.tokens),
             decode_ms=ms, decode_tok_s=1000*len(job.tokens)/max(ms, 0.001),
             finish_reason="stop" if stopped else "length")

    emit(ready=True, multiplexed=True, max_inflight_requests=slots,
         max_named_sessions=0, supports_cancel=True, supports_image=False)
    while True:
        if sel.select(0 if active else None):
            data = os.read(sys.stdin.fileno(), 65536)
            if not data:
                return
            buf.extend(data)
            while b"\n" in buf:
                line, _, buf = buf.partition(b"\n")
                req = json.loads(line)
                key = req["request_id"]
                if req.get("op") == "cancel":
                    for job in active:
                        if job.key == req["target_request_id"]:
                            active.remove(job)
                            finish(job, True, True)
                            break
                    emit(request_id=key, cancelled=True)
                    continue
                try:
                    if req.get("op") != "generate" or not free:
                        raise ValueError("expected generation within slot capacity")
                    ids, limit, stops = prepare(tok, req, context)
                except (KeyError, TypeError, ValueError) as err:
                    emit(request_id=key, error=str(err))
                    continue
                started = time.monotonic()
                keep, lane = choose(free, ids)
                free.remove(lane)
                lane.prompt = ids[:-1]
                active.append(Job(key, lane, limit, stops, keep, ids[-1], 0,
                                  started=started, cursor=keep))
        # One tile per prefill turn bounds head-of-line blocking and lets a
        # cancellation settle without first processing the entire history.
        jobs = []
        advanced = set()
        # A follower often arrives while the first tile is on the GPU.
        # Let it catch up by one tile once if that will save a later tile.
        deferred = set()
        for job in active:
            if (not job.yielded and job.cursor >= 512 and job.cursor % 512 == 0
                    and job.cursor + 512 <= len(job.lane.prompt)
                    and any(other.cursor == job.cursor - 512 and
                            other.lane.prompt[:job.cursor+512] == job.lane.prompt[:job.cursor+512]
                            for other in active)):
                job.yielded = True
                deferred.add(job.key)
        for job in active:
            if job.cursor < 0 or job.key in advanced or job.key in deferred:
                continue
            lane = job.lane
            start = job.cursor
            end = min(start + 512, len(lane.prompt))
            peer = None
            if end - start == 512 and start % 512 == 0:
                peer = next((other for other in active
                             if other is not job and other.key not in advanced and other.key not in deferred
                             and other.cursor == start
                             and other.lane.prompt[:end] == lane.prompt[:end]), None)
            op = 0 if peer is None else 3 + peer.lane.index
            if exchange([op, lane.index, start, end-start, *lane.prompt[start:end]]) != b"ok":
                raise RuntimeError("native prefill failed")
            if peer is not None:
                peer.shared += 512
            for member in ([job, peer] if peer is not None else [job]):
                advanced.add(member.key)
                member.cursor = end
                if end == len(member.lane.prompt):
                    member.cursor = -1
                    now = time.monotonic()
                    member.prefill_ms = (now-member.started)*1000
                    member.started = now
        for _ in range(len(active)):
            job = active.popleft()
            if job.cursor < 0 and len(jobs) < 2:
                jobs.append(job)
            else:
                active.append(job)
        if not jobs:
            continue
        packed, *blocks = json.loads(exchange([x for j in jobs for x in j.frame(len(jobs))]))
        for job, block in zip(jobs, blocks, strict=True):
            job.paired += packed
            for token in block:
                stopped = token in (200001, 200008) or token in job.stops
                if not stopped:
                    job.anchor = token
                    job.tokens.append(token)
                    text = job.decoder.step(tok, token)
                    if text:
                        emit(request_id=job.key, token=text)
                if stopped or len(job.tokens) == job.limit:
                    finish(job, stopped)
                    break
            else:
                active.append(job)
