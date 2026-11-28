import numpy as np
import pytest

from src.data.build_subset import build, sha256_of_arrays
from src.data.preprocess import load_and_resize
from src.data.splits import check_splits, make_label_subset, make_train_val_split
from tests.conftest import PER_CLASS, WNIDS


def test_preprocess_shape_dtype_and_modes(fake_imagenet):
    train, _, _ = fake_imagenet
    files = sorted((train / WNIDS[1]).iterdir())[:8]
    seen = set()
    for f in files:
        arr, info = load_and_resize(f)
        assert arr.shape == (64, 64, 3) and arr.dtype == np.uint8
        seen.add(info.original_mode)
    assert {"RGB", "L", "CMYK"} <= seen  # grayscale and CMYK are handled


def test_preprocess_is_deterministic(fake_imagenet):
    train, _, _ = fake_imagenet
    f = sorted((train / WNIDS[0]).iterdir())[2]
    a, _ = load_and_resize(f)
    b, _ = load_and_resize(f)
    assert np.array_equal(a, b)


def test_preprocess_rejects_corrupt(fake_imagenet):
    train, _, _ = fake_imagenet
    with pytest.raises(Exception):
        load_and_resize(train / WNIDS[0] / f"{WNIDS[0]}_9999.JPEG")


def test_builder_counts_rejections_and_conversions(fake_imagenet):
    train, val, val_wnids = fake_imagenet
    x, y, xt, yt, report = build(WNIDS, train, val, val_wnids)
    assert len(report["rejected"]) == 1 and "9999" in report["rejected"][0]["file"]
    assert len(report["converted"]) > 0
    assert len(x) == 3 * PER_CLASS and set(y) == {0, 1, 2}
    assert len(xt) == 24 and np.bincount(yt).tolist() == [8, 8, 8]  # 'other' class excluded from TEST


def test_builder_reproduces_identical_hash(fake_imagenet):
    train, val, val_wnids = fake_imagenet
    h = []
    for _ in range(2):
        x, y, xt, yt, _ = build(WNIDS, train, val, val_wnids)
        h.append(sha256_of_arrays(x_trainval=x, y_trainval=y, x_test=xt, y_test=yt))
    assert h[0] == h[1]


def test_builder_label_count_mismatch_fails(fake_imagenet):
    train, val, val_wnids = fake_imagenet
    with pytest.raises(AssertionError):
        build(WNIDS, train, val, val_wnids[:-1])


def test_splits_disjoint_stratified_and_deterministic():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), [1300, 1300, 1300, 1250, 1300, 1100, 1300, 1300, 1300, 1300])
    rng.shuffle(y)
    tr, va = make_train_val_split(y, 0.10, seed=0)
    tr2, va2 = make_train_val_split(y, 0.10, seed=0)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(y)
    # each class appears in VAL in ~10 % proportion
    for c in range(10):
        n_c, v_c = (y == c).sum(), (y[va] == c).sum()
        assert abs(v_c - 0.10 * n_c) <= 1.0


def test_label_subset_is_stratified_subset_of_train_and_fixed():
    y = np.repeat(np.arange(10), 1000)
    tr, va = make_train_val_split(y, 0.10, seed=0)
    s1 = make_label_subset(y, tr, 0.10, seed=0)
    s2 = make_label_subset(y, tr, 0.10, seed=0)
    assert np.array_equal(s1, s2)
    assert set(s1) <= set(tr) and len(set(s1) & set(va)) == 0
    assert abs(len(s1) - 0.10 * len(tr)) <= 1
    counts = np.bincount(y[s1], minlength=10)
    assert counts.max() - counts.min() <= 1  # class-balanced like TRAIN


def test_check_splits_catches_leak_and_bad_test():
    y = np.repeat(np.arange(3), 20)
    tr, va = make_train_val_split(y, 0.10, seed=0)
    y_test = np.repeat(np.arange(3), 5)
    check_splits(y, tr, va, y_test, 3, test_per_class=5)
    with pytest.raises(AssertionError):
        check_splits(y, np.concatenate([tr, va[:1]]), va, y_test, 3, test_per_class=5)  # overlap
    with pytest.raises(AssertionError):
        check_splits(y, tr, va, y_test[:-1], 3, test_per_class=5)  # TEST not balanced
