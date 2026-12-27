"""Frame preparation checks. Run with the tokenizer environment."""

import unittest

from worker import prepare


class SimpleTokenizer:
    def token_to_id(self, text):
        return {"end": 42}.get(text)


class TestRequest(unittest.TestCase):
    def setUp(self):
        self.req = {"max_new_tokens": 8, "prompt_segments": [{"ids": [9, 10]}]}

    def test_explicit_ids_and_stops(self):
        self.req["stop"] = "end"
        self.assertEqual(
            prepare(SimpleTokenizer(), self.req), ([200000, 9, 10], 8, {42})
        )

    def test_invalid_requests(self):
        for overrides in [
            {"stop": ["many tokens"]},
            {"temperature": 0.1},
            {"max_new_tokens": 0},
            {"max_new_tokens": 131070},
            {"prompt_segments": [{"ids": [202048]}]},
            {"prompt_segments": [{"image": "image.png"}]},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                prepare(SimpleTokenizer(), self.req | overrides)

    def test_smaller_context_rejects_overflow(self):
        self.req["max_new_tokens"] = 32765
        self.assertEqual(prepare(SimpleTokenizer(), self.req, 32768)[1], 32765)
        self.req["max_new_tokens"] += 1
        with self.assertRaises(ValueError):
            prepare(SimpleTokenizer(), self.req, 32768)

    def test_context_limit_includes_bos(self):
        self.req["max_new_tokens"] = 131069
        self.assertEqual(prepare(SimpleTokenizer(), self.req)[1], 131069)


if __name__ == "__main__":
    unittest.main()
