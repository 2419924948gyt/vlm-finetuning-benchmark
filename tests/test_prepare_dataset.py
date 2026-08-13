import unittest

from prepare_dataset import split_samples
from src.vlm_benchmark.dataset import VLMSample


class PrepareDatasetTest(unittest.TestCase):
    def test_grouped_split_keeps_same_group_together(self):
        samples = [
            VLMSample("a.png", "q1", "a1", "cat", split_group="scene-a"),
            VLMSample("a.png", "q2", "a2", "cat", split_group="scene-a", negative_of="a.png#0"),
            VLMSample("b.png", "q3", "a3", "cat", split_group="scene-b"),
            VLMSample("b.png", "q4", "a4", "cat", split_group="scene-b", negative_of="b.png#0"),
        ]

        train, val = split_samples(samples, val_ratio=0.5, seed=1, grouped_split=True)

        train_groups = {sample.split_group for sample in train}
        val_groups = {sample.split_group for sample in val}
        self.assertTrue(train_groups.isdisjoint(val_groups))


if __name__ == "__main__":
    unittest.main()
