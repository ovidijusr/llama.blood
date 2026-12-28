import unittest
from pool import Lane, Job, choose


class PoolTest(unittest.TestCase):
    def test_interleaved(self):
        a = Lane(0, [1]*3000, 1)
        b = Lane(1, [1]*1500+[2]*1500, 2)
        self.assertEqual(choose([a, b], a.prompt+[3]), (2560, a))
        self.assertEqual(choose([a, b], b.prompt+[3]), (2560, b))
        self.assertEqual(choose([a, b], [4]*3000), (0, a))
        self.assertEqual(choose([a, Lane(2)], b.prompt+[3])[0], 0)

    def test_anchor(self):
        self.assertEqual(Lane(0, [7]*100).match([7]*100), 99)
        self.assertEqual(Lane(0, [7]*100).match([7]*400), 0)

    def test_margin(self):
        job = Job(1, Lane(1), 272, set(), 0, 42, 0)
        self.assertEqual(job.frame(2), [2, 1, 42, 0])
        job.tokens = [3]*128
        self.assertEqual(job.frame(2)[-1], 1)
        job.stops = {8}
        self.assertEqual(job.frame(2)[-1], 0)
        job.stops.clear()
        job.tokens.append(3)
        self.assertEqual(job.frame(2)[-1], 0)


class SchedulerTest(unittest.TestCase):
    def tiles(self, first, second):
        import json
        import struct
        from unittest.mock import Mock, patch
        from pool import serve

        # Deliver two requests together. Simulate a stop on the first step.
        requests = b"".join(json.dumps(dict(op="generate", request_id=i)).encode() + b"\n"
                            for i in range(2))
        proc = Mock()
        tiles = []

        def response():
            frame = proc.stdin.write.call_args.args[0]
            op, slot, start, count = struct.unpack_from("<4I", frame)
            if op == 2:
                return b"[1,[200001],[200001]]"
            self.assertNotEqual(op, 1)
            tiles.append((op, slot, start, count))
            return b"ok"

        def prepare(tok, request, context):
            return [first, second][request["request_id"]] + [99], 1, set()

        proc.stdout.readline.side_effect = response
        emit = Mock()
        with patch("pool.selectors.DefaultSelector") as selector, patch(
            "pool.os.read", side_effect=[requests, b""]
        ):
            selector.return_value.select.side_effect = [True, False, True]
            serve(proc, 2, 2048, None, prepare, emit)
        self.assertEqual([call.kwargs["request_id"] for call in emit.call_args_list[1:]], [0, 1])
        return tiles

    def test_shared_then_divergent(self):
        self.assertEqual(self.tiles([1]*1024, [1]*512 + [2]*512),
                         [(4, 0, 0, 512), (0, 0, 512, 512), (0, 1, 512, 512)])

    def test_equal_suffix_after_different_history(self):
        self.assertEqual(self.tiles([1]*1024, [2]*512 + [1]*512),
                         [(0, 0, 0, 512), (0, 1, 0, 512),
                          (0, 0, 512, 512), (0, 1, 512, 512)])

    def test_partial_tail_is_independent(self):
        self.assertEqual(self.tiles([1]*513, [1]*513),
                         [(4, 0, 0, 512), (0, 0, 512, 1), (0, 1, 512, 1)])
