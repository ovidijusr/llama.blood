"""Integration check for four independent histories and mid-stream cancellation."""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

from muse_inference._vendor.llm_server.multiplexed_worker_client import (
    spawn_multiplexed_worker,
)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    client = await spawn_multiplexed_worker([
        str(Path(__file__).resolve().with_name("worker.py")),
        "--worker", "--model", str(args.model), "--tokenizer", str(args.tokenizer),
        "--slots", "4", "--context", "32768",
    ])

    def ask(index, limit=96):
        word = ("oak ", "ash ", "apple ", "pear ")[index]
        prompt = word * (2048 + 130 * index) + " Explain forests"
        return client.generate(prompt, SimpleNamespace(max_new_tokens=limit))

    async def read(stream):
        text = "".join([piece async for piece in stream])
        stats = await stream.wait()
        print(stream.request_id, stats.reused_prompt_tokens, stats.num_generated_tokens,
              stats.cancelled, flush=True)
        return text, stats

    try:
        # Keep all four prefixes alive as each conversation takes a turn.
        baseline = [await read(ask(i)) for i in range(4)]
        repeated = await asyncio.gather(*(read(ask(i)) for i in range(4)))
        for (text, original), (again, stats) in zip(baseline, repeated):
            assert stats.reused_prompt_tokens >= 2048
            assert text == again and original.generated_token_ids == stats.generated_token_ids
        first, second = ask(0, 512), ask(1)

        async def cancel_after_token():
            async for _ in first:
                first.cancel()
                break
            return await first.wait()

        cancelled, (text, stats) = await asyncio.gather(cancel_after_token(), read(second))
        assert cancelled.cancelled and not stats.cancelled
        assert text == baseline[1][0]
        print("PASS four histories, cached token parity and isolated cancellation")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
