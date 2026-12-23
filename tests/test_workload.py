import unittest

import torch

from fusescope.workload import residual_block_eager, theoretical_traffic_bytes


class WorkloadTests(unittest.TestCase):
    def test_output_shape_and_finiteness(self):
        x = torch.randn(128)
        residual = torch.randn(128)
        bias = torch.randn(128)
        result = residual_block_eager(x, residual, bias)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all().item())

    def test_matches_reference_expression(self):
        x = torch.randn(64)
        residual = torch.randn(64)
        bias = torch.randn(64)
        expected = torch.nn.functional.gelu(x + residual + bias, approximate="tanh")
        actual = residual_block_eager(x, residual, bias)
        torch.testing.assert_close(actual, expected)

    def test_traffic_estimate_is_two_to_one(self):
        eager, fused = theoretical_traffic_bytes(100, 4)
        self.assertEqual(eager, 3200)
        self.assertEqual(fused, 1600)
        self.assertEqual(eager, 2 * fused)


if __name__ == "__main__":
    unittest.main()
