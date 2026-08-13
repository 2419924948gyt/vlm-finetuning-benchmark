import unittest

from scripts.check_wsl_gpu import _cuda_ready


class GpuPreflightTest(unittest.TestCase):
    def test_cuda_ready_requires_nvidia_smi_and_torch_cuda(self):
        self.assertTrue(
            _cuda_ready(
                {
                    "nvidia_smi": {"available": True},
                    "torch": {"installed": True, "cuda_available": True},
                }
            )
        )
        self.assertFalse(
            _cuda_ready(
                {
                    "nvidia_smi": {"available": False},
                    "torch": {"installed": True, "cuda_available": True},
                }
            )
        )
        self.assertFalse(
            _cuda_ready(
                {
                    "nvidia_smi": {"available": True},
                    "torch": {"installed": True, "cuda_available": False},
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
