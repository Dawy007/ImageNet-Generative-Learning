"""Tests of step 5: generated images as training data."""
import numpy as np
import pytest

from src.models.vae import VAE
from src.training.run_usefulness_study import generate_labelled, images_per_class, take_first, verdict, write_table


def test_ratio_one_adds_one_generated_image_per_real_image():
    assert images_per_class(1, 117) == 117 and images_per_class(0, 117) == 0 and images_per_class(0.25, 117) == 29


def test_smaller_ratio_is_a_balanced_part_of_the_larger_one():
    labels = np.repeat(np.arange(3), 5)
    images, kept = take_first(np.arange(15), labels, 2, 3)
    assert images.tolist() == [0, 1, 5, 6, 10, 11] and np.bincount(kept).tolist() == [2, 2, 2]
    assert len(take_first(np.arange(15), labels, 0, 3)[0]) == 0


def test_generated_images_are_balanced_and_repeatable():
    rng = np.random.default_rng(0)
    images, labels = rng.integers(0, 255, (20, 64, 64, 3), dtype=np.uint8), np.repeat([0, 1], 10)
    vae = VAE(8).eval()
    a, ya = generate_labelled(vae, images, labels, 6, 2, "ledoit_wolf_scaled", 1, "cpu")
    b, _ = generate_labelled(vae, images, labels, 6, 2, "ledoit_wolf_scaled", 1, "cpu")
    assert a.shape == (12, 64, 64, 3) and np.bincount(ya).tolist() == [6, 6] and np.array_equal(a, b)


@pytest.mark.parametrize("after,expected", [([0.52, 0.50, 0.51], "no real difference"), ([0.60, 0.61, 0.62], "helps"),
                                            ([0.40, 0.41, 0.42], "hurts")])
def test_verdict_uses_the_larger_standard_deviation(after, expected):
    assert verdict([0.49, 0.51, 0.53], after) == expected


def test_table_has_mean_and_spread(tmp_path):
    def record(ratio, f1):
        return {"config": {"model": "resnet", "train_fraction": 10.0, "synthetic_ratio": ratio, "real_images": 10, "generated_images": 0},
                "metrics": {"val_accuracy": f1, "val_macro_f1": f1, "test_accuracy": f1, "test_macro_f1": f1, "training_time_s": 1.0}}
    rows = write_table([record(0.0, v) for v in (0.4, 0.5, 0.6)] + [record(1.0, v) for v in (0.8, 0.9, 1.0)], tmp_path / "t.csv")
    assert rows[0]["val_macro_f1_mean"] == pytest.approx(0.5) and rows[0]["val_macro_f1_std"] == pytest.approx(0.1)
    assert rows[1]["against_ratio_0"] == "helps"
