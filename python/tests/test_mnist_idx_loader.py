from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from caliper.examples import mnist


def _write_idx_images(path: Path, images: torch.Tensor) -> None:
    assert images.dtype == torch.uint8 and images.ndim == 3
    count, rows, cols = images.shape
    header = struct.pack(">IIII", 2051, count, rows, cols)
    path.write_bytes(header + bytes(images.contiguous().view(-1).tolist()))


def _write_idx_labels(path: Path, labels: torch.Tensor) -> None:
    assert labels.dtype == torch.uint8 and labels.ndim == 1
    header = struct.pack(">II", 2049, labels.numel())
    path.write_bytes(header + bytes(labels.contiguous().tolist()))


def _write_synthetic_mnist(
    root: Path,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
) -> Path:
    raw_dir = root / "MNIST" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_idx_images(raw_dir / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(raw_dir / "train-labels-idx1-ubyte", train_labels)
    _write_idx_images(raw_dir / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(raw_dir / "t10k-labels-idx1-ubyte", test_labels)
    return raw_dir


def _real_mnist_data_dir() -> Path:
    env_dir = os.environ.get("CALIPER_MNIST_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "caliper" / "mnist"


def _has_real_mnist(data_dir: Path) -> bool:
    raw_dir = data_dir / "MNIST" / "raw"
    return all((raw_dir / name).is_file() for name in mnist._MNIST_RAW_FILES)


def _assert_f32_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)
    assert torch.equal(actual.contiguous().view(torch.uint32), expected.contiguous().view(torch.uint32))


def test_synthetic_idx_matches_torchvision_bit_for_bit_across_all_256_bytes(tmp_path: Path) -> None:
    pytest.importorskip("torchvision")
    from torchvision import datasets, transforms

    train_images = (torch.arange(10 * 28 * 28, dtype=torch.int64) % 256).to(torch.uint8).reshape(10, 28, 28)
    train_labels = torch.arange(10, dtype=torch.uint8)
    test_images = ((torch.arange(10 * 28 * 28, dtype=torch.int64) * 7 + 13) % 256).to(torch.uint8).reshape(10, 28, 28)
    test_labels = torch.arange(9, -1, -1, dtype=torch.uint8)
    _write_synthetic_mnist(tmp_path, train_images, train_labels, test_images, test_labels)

    train_loader, test_loader, test_set = mnist.load_mnist(tmp_path, batch_size=4, test_batch_size=5)
    train_set = train_loader.dataset
    assert test_loader.dataset is test_set

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mnist.MNIST_MEAN, mnist.MNIST_STD),
    ])
    tv_train = datasets.MNIST(root=str(tmp_path), train=True, download=False, transform=transform)
    tv_test = datasets.MNIST(root=str(tmp_path), train=False, download=False, transform=transform)

    # Confirm all 256 byte values 0..255 are exercised in both splits.
    assert set(train_set.data.flatten().tolist()) == set(range(256))
    assert set(test_set.data.flatten().tolist()) == set(range(256))

    for idx_ds, tv_ds, is_train in ((train_set, tv_train, True), (test_set, tv_test, False)):
        assert idx_ds.root == str(tmp_path)
        assert idx_ds.train is is_train
        assert len(idx_ds) == len(tv_ds) == 10
        assert idx_ds.data.dtype == torch.uint8
        assert idx_ds.targets.dtype == torch.int64
        assert torch.equal(idx_ds.data, tv_ds.data)
        assert torch.equal(idx_ds.targets, tv_ds.targets)

        for i in range(len(idx_ds)):
            img_idx, label_idx = idx_ds[i]
            img_tv, label_tv = tv_ds[i]
            assert img_idx.shape == (1, 28, 28)
            assert img_idx.is_contiguous()
            _assert_f32_bit_equal(img_idx, img_tv)
            assert type(label_idx) is int
            assert label_idx == label_tv


def test_real_mnist_70k_bit_identity_probe_order_and_rng_invariance() -> None:
    pytest.importorskip("torchvision")
    data_dir = _real_mnist_data_dir()
    if not _has_real_mnist(data_dir):
        pytest.skip("local MNIST IDX cache is not present")

    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mnist.MNIST_MEAN, mnist.MNIST_STD),
    ])

    torch.manual_seed(1)
    train_loader, test_loader, test_set = mnist.load_mnist(data_dir, batch_size=64, test_batch_size=1000)
    rng_after_idx = torch.get_rng_state()
    model_idx = mnist.Net()
    idx_train_batches = [batch for _, batch in zip(range(10), train_loader)]
    idx_test_batches = list(test_loader)

    torch.manual_seed(1)
    tv_train = datasets.MNIST(root=str(data_dir), train=True, download=False, transform=transform)
    tv_test = datasets.MNIST(root=str(data_dir), train=False, download=False, transform=transform)
    tv_train_loader = DataLoader(tv_train, batch_size=64, shuffle=True)
    tv_test_loader = DataLoader(tv_test, batch_size=1000, shuffle=False)
    rng_after_tv = torch.get_rng_state()
    model_tv = mnist.Net()
    tv_train_batches = [batch for _, batch in zip(range(10), tv_train_loader)]
    tv_test_batches = list(tv_test_loader)

    train_set = train_loader.dataset
    assert len(train_set) == 60000
    assert len(test_set) == 10000
    assert train_set.root == str(data_dir)
    assert test_set.root == str(data_dir)
    assert train_set.train is True
    assert test_set.train is False
    assert torch.equal(train_set.data, tv_train.data)
    assert torch.equal(train_set.targets, tv_train.targets)
    assert torch.equal(test_set.data, tv_test.data)
    assert torch.equal(test_set.targets, tv_test.targets)

    # Verify global RNG invariance, model parameter bit-identity, and exact DataLoader batch order.
    assert torch.equal(rng_after_idx, rng_after_tv)
    for (n1, p1), (n2, p2) in zip(model_idx.named_parameters(), model_tv.named_parameters()):
        assert n1 == n2
        _assert_f32_bit_equal(p1.detach(), p2.detach())

    assert len(idx_train_batches) == len(tv_train_batches) == 10
    for (x1, y1), (x2, y2) in zip(idx_train_batches, tv_train_batches):
        _assert_f32_bit_equal(x1, x2)
        assert torch.equal(y1, y2)

    assert len(idx_test_batches) == len(tv_test_batches) == 10
    seen_test = 0
    for (x1, y1), (x2, y2) in zip(idx_test_batches, tv_test_batches):
        _assert_f32_bit_equal(x1, x2)
        assert torch.equal(y1, y2)
        seen_test += y1.size(0)
    assert seen_test == 10000

    # Verify every single one of the 60,000 train items is bit-identical (all 10,000 test items already checked above).
    seq_idx_train = DataLoader(train_set, batch_size=1000, shuffle=False)
    seq_tv_train = DataLoader(tv_train, batch_size=1000, shuffle=False)
    seen_train = 0
    for (x1, y1), (x2, y2) in zip(seq_idx_train, seq_tv_train):
        _assert_f32_bit_equal(x1, x2)
        assert torch.equal(y1, y2)
        seen_train += y1.size(0)
    assert seen_train == 60000

    # Spot-check direct __getitem__ return types on both splits.
    for ds, tv_ds, indices in (
        (train_set, tv_train, (0, 1, 255, 511, 59999)),
        (test_set, tv_test, (0, 1, 255, 511, 9999)),
    ):
        for idx in indices:
            img_idx, label_idx = ds[idx]
            img_tv, label_tv = tv_ds[idx]
            _assert_f32_bit_equal(img_idx, img_tv)
            assert type(label_idx) is int
            assert label_idx == label_tv

    # Verify make_probe produces bit-identical tensors.
    probe_x, probe_y, proj = mnist.make_probe(test_set, 512, torch.device("cpu"))
    tv_probe_x, tv_probe_y, tv_proj = mnist.make_probe(tv_test, 512, torch.device("cpu"))
    _assert_f32_bit_equal(probe_x, tv_probe_x)
    assert torch.equal(probe_y, tv_probe_y)
    assert probe_y.dtype == torch.int64
    _assert_f32_bit_equal(proj, tv_proj)


def test_subprocess_does_not_import_torchvision_and_emits_no_user_warnings(tmp_path: Path) -> None:
    train_images = (torch.arange(4 * 28 * 28, dtype=torch.int64) % 256).to(torch.uint8).reshape(4, 28, 28)
    train_labels = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    test_images = (torch.arange(4 * 28 * 28, dtype=torch.int64) % 256).to(torch.uint8).reshape(4, 28, 28)
    test_labels = torch.tensor([4, 5, 6, 7], dtype=torch.uint8)
    _write_synthetic_mnist(tmp_path, train_images, train_labels, test_images, test_labels)

    code = """
import sys
from pathlib import Path

class _BlockTorchvision:
    def __init__(self, inner):
        self._inner = inner

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torchvision" or fullname.startswith("torchvision."):
            return None
        fn = getattr(self._inner, "find_spec", None)
        return None if fn is None else fn(fullname, path, target)

sys.meta_path = [_BlockTorchvision(f) for f in sys.meta_path]

import torch
import caliper.examples.mnist as m

assert "torchvision" not in sys.modules
train_loader, test_loader, test_set = m.load_mnist(Path(sys.argv[1]), 2, 2)
x_tr, y_tr = next(iter(train_loader))
x_te, y_te = next(iter(test_loader))
probe_x, probe_y, proj = m.make_probe(test_set, 4, torch.device("cpu"))
assert x_tr.shape == (2, 1, 28, 28) and y_tr.shape == (2,)
assert x_te.shape == (2, 1, 28, 28) and y_te.shape == (2,)
assert probe_x.shape == (4, 1, 28, 28) and probe_y.shape == (4,) and proj.shape == (128, 3)
assert "torchvision" not in sys.modules
"""
    python_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(python_root) if not existing else f"{python_root}{os.pathsep}{existing}"

    out = subprocess.run(
        [sys.executable, "-W", "error::UserWarning", "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stderr == ""


@pytest.mark.parametrize("scenario", ["empty", "missing_one_ubyte", "only_gz_archives"])
def test_download_fallback_uses_torchvision_when_raw_files_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    pytest.importorskip("torchvision")
    from PIL import Image
    from torchvision import datasets, transforms

    raw_dir = tmp_path / "MNIST" / "raw"
    if scenario == "missing_one_ubyte":
        raw_dir.mkdir(parents=True, exist_ok=True)
        for name in mnist._MNIST_RAW_FILES[:-1]:
            (raw_dir / name).write_bytes(b"placeholder")
    elif scenario == "only_gz_archives":
        raw_dir.mkdir(parents=True, exist_ok=True)
        for name in mnist._MNIST_RAW_FILES:
            (raw_dir / f"{name}.gz").write_bytes(b"placeholder")

    calls: list[dict[str, object]] = []

    class _DummyDataset(Dataset):
        def __init__(self, root: str, train: bool, download: bool, transform: object) -> None:
            calls.append({
                "root": root,
                "train": train,
                "download": download,
                "transform": transform,
            })
            self.train = train

        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            return torch.zeros((1, 28, 28), dtype=torch.float32), index

    monkeypatch.setattr(datasets, "MNIST", _DummyDataset)

    train_loader, test_loader, test_set = mnist.load_mnist(tmp_path, batch_size=32, test_batch_size=64)

    assert len(calls) == 2
    assert calls[0]["root"] == str(tmp_path)
    assert calls[0]["train"] is True
    assert calls[0]["download"] is True
    assert calls[1]["root"] == str(tmp_path)
    assert calls[1]["train"] is False
    assert calls[1]["download"] is True
    assert train_loader.batch_size == 32
    assert test_loader.batch_size == 64
    assert test_loader.dataset is test_set
    assert isinstance(test_set, _DummyDataset) and test_set.train is False

    # Verify the fallback transform matches ToTensor + Normalize(MNIST_MEAN, MNIST_STD) bit-for-bit.
    sample_u8 = (torch.arange(28 * 28, dtype=torch.int64) % 256).to(torch.uint8).reshape(28, 28)
    pil_img = Image.fromarray(sample_u8.numpy(), mode="L")
    expected_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mnist.MNIST_MEAN, mnist.MNIST_STD),
    ])
    _assert_f32_bit_equal(calls[0]["transform"](pil_img), expected_transform(pil_img))
    _assert_f32_bit_equal(calls[1]["transform"](pil_img), expected_transform(pil_img))


def test_idx_header_and_payload_validation(tmp_path: Path) -> None:
    # Truncated headers.
    short_img = tmp_path / "short-img"
    short_img.write_bytes(b"\x00" * 12)
    with pytest.raises(ValueError, match="header truncated"):
        mnist._read_idx_images(short_img)

    short_lbl = tmp_path / "short-lbl"
    short_lbl.write_bytes(b"\x00" * 4)
    with pytest.raises(ValueError, match="header truncated"):
        mnist._read_idx_labels(short_lbl)

    # Wrong magic numbers.
    bad_img_magic = tmp_path / "bad-img-magic"
    bad_img_magic.write_bytes(struct.pack(">IIII", 2049, 1, 28, 28) + b"\x00" * (28 * 28))
    with pytest.raises(ValueError, match="magic"):
        mnist._read_idx_images(bad_img_magic)

    bad_lbl_magic = tmp_path / "bad-lbl-magic"
    bad_lbl_magic.write_bytes(struct.pack(">II", 2051, 1) + b"\x00")
    with pytest.raises(ValueError, match="magic"):
        mnist._read_idx_labels(bad_lbl_magic)

    # Zero dimensions.
    zero_dim = tmp_path / "zero-dim"
    zero_dim.write_bytes(struct.pack(">IIII", 2051, 1, 0, 28))
    with pytest.raises(ValueError, match="dimensions"):
        mnist._read_idx_images(zero_dim)

    # Truncated and oversized payloads.
    trunc_img = tmp_path / "trunc-img"
    trunc_img.write_bytes(struct.pack(">IIII", 2051, 2, 28, 28) + b"\x00" * (28 * 28))
    with pytest.raises(ValueError, match="expected"):
        mnist._read_idx_images(trunc_img)

    extra_img = tmp_path / "extra-img"
    extra_img.write_bytes(struct.pack(">IIII", 2051, 1, 28, 28) + b"\x00" * (28 * 28 + 1))
    with pytest.raises(ValueError, match="expected"):
        mnist._read_idx_images(extra_img)

    trunc_lbl = tmp_path / "trunc-lbl"
    trunc_lbl.write_bytes(struct.pack(">II", 2049, 5) + b"\x00" * 3)
    with pytest.raises(ValueError, match="expected"):
        mnist._read_idx_labels(trunc_lbl)

    extra_lbl = tmp_path / "extra-lbl"
    extra_lbl.write_bytes(struct.pack(">II", 2049, 2) + b"\x00" * 3)
    with pytest.raises(ValueError, match="expected"):
        mnist._read_idx_labels(extra_lbl)

    # Mismatched image vs label counts via load_mnist (train split and test split).
    mismatch_train = tmp_path / "mismatch-train"
    _write_synthetic_mnist(
        mismatch_train,
        torch.zeros((3, 28, 28), dtype=torch.uint8),
        torch.zeros((2,), dtype=torch.uint8),
        torch.zeros((2, 28, 28), dtype=torch.uint8),
        torch.zeros((2,), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="does not match"):
        mnist.load_mnist(mismatch_train, batch_size=2, test_batch_size=2)

    mismatch_test = tmp_path / "mismatch-test"
    _write_synthetic_mnist(
        mismatch_test,
        torch.zeros((2, 28, 28), dtype=torch.uint8),
        torch.zeros((2,), dtype=torch.uint8),
        torch.zeros((2, 28, 28), dtype=torch.uint8),
        torch.zeros((3,), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="does not match"):
        mnist.load_mnist(mismatch_test, batch_size=2, test_batch_size=2)

    # Valid empty IDX files (count == 0).
    empty_img = tmp_path / "empty-img"
    empty_img.write_bytes(struct.pack(">IIII", 2051, 0, 28, 28))
    empty_lbl = tmp_path / "empty-lbl"
    empty_lbl.write_bytes(struct.pack(">II", 2049, 0))
    imgs0 = mnist._read_idx_images(empty_img)
    lbls0 = mnist._read_idx_labels(empty_lbl)
    assert imgs0.shape == (0, 28, 28) and imgs0.dtype == torch.uint8
    assert lbls0.shape == (0,) and lbls0.dtype == torch.int64
