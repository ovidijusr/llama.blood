import unittest

from timings import samples


class TimingTests(unittest.TestCase):
    def test_width_change_and_new_prompt(self):
        rows = samples(
            """blood_gpu 900 1 200 201
blood_draft 55 55 0 2
blood_draft 0 55 7 9
blood_gpu 947 0.4 60 61
blood_draft 8 63 15 15
blood_gpu 947 0.4 83 84
blood_draft 11 74 7 9
blood_gpu 947 0.3 61 62
blood_draft 0 55 7 9""".splitlines()
        )
        self.assertEqual(
            rows,
            {
                ("short", 8): [(8, 9, 0.4, 60, 61)],
                ("short", 16): [(11, 15, 0.4, 83, 84)],
            },
        )

    def test_unrelated_and_truncated_blocks(self):
        self.assertFalse(
            samples(
                [
                    "other",
                    "blood_draft 0 41 7 9",
                    "blood_gpu 947 .5 61 62",
                    "blood_draft 7 300 7 9",
                ]
            )
        )


if __name__ == "__main__":
    unittest.main()
