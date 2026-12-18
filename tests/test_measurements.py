import unittest

from tools.paired import order, stats


class MeasurementTests(unittest.TestCase):
    def test_order(self):
        for i in range(0, 14, 2):
            self.assertEqual(order(i), ("fp16", "fp16_lowacc"))
            self.assertEqual(order(i+1), tuple(reversed(order(i))))

    def test_dispersion(self):
        self.assertEqual(stats([1, 2, 3, 10])["mad_ms"], 1)
        for times in ([], [0], [-1], [float("nan")]):
            with self.assertRaises(ValueError):
                stats(times)


if __name__ == "__main__":
    unittest.main()
