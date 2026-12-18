import unittest
from unittest.mock import patch
from tools import stock_run


TARGET = "NVIDIA GeForce RTX 4060, 0x288210DE, 0x51651462, 95.07.36.00.E3, 591.86"


class PreflightTests(unittest.TestCase):
    def check(self, board=TARGET, busy="", usage="0"):
        with patch.object(stock_run.platform, "system", return_value="Windows"), \
             patch.object(stock_run.platform, "version", return_value="10.0.26100"), \
             patch.object(stock_run, "query", side_effect=[board, usage, usage, usage]), \
             patch.object(stock_run.subprocess, "check_output", return_value=busy), \
             patch.object(stock_run.time, "sleep"):
            return stock_run.preflight()

    def test_idle(self):
        self.assertEqual(self.check(), TARGET)

    def test_reject(self):
        for kw in ({"board": TARGET.replace("51651462", "410B1458")},
                   {"board": TARGET + "\n" + TARGET}, {"busy": "1234"}, {"usage": "87"}):
            with self.subTest(kw=kw), self.assertRaises(RuntimeError):
                self.check(**kw)
