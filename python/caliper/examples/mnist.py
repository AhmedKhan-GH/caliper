"""Train the standard PyTorch MNIST CNN and watch it live in Caliper.

    python -m caliper.examples.mnist [--mode window|app|attach|none]
                                     [--steps N] [--device auto|mps|cpu]

Model, optimizer, learning-rate schedule, and normalization follow the official
PyTorch MNIST example:
https://github.com/pytorch/examples/blob/main/mnist/main.py

Caliper views published during training:
  loss              training NLL loss curve (from caliper.watch)
  lr                learning rate curve and live slider (from caliper.watch)
  accuracy          training batch accuracy curve (caliper.series)
  conv1.filters     32 first-layer 3x3 filters as a mosaic (caliper.show)
  conv1.act         32 conv1 feature maps on one fixed test digit (caliper.show)
  embedding         128-d hidden layer projected to 3-D, colored by digit (caliper.points)
  fc1.weight.hist   distribution of fc1 weights (caliper.histogram)

Sections marked with `# --8<-- [start:<name>]` are included verbatim in the
documentation through pymdownx.snippets.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import struct
import sys
import time

if os.environ.get("CALIPER_RUN_DIR") or os.environ.get("CALIPER_LOAD_LOG"):
    try:
        import importlib.util as _ilu
        _cls = sys.modules.get("caliper._launch_stages")
        if _cls is None:
            _sp = _ilu.find_spec("caliper")
            if _sp and _sp.submodule_search_locations:
                _lp = os.path.join(_sp.submodule_search_locations[0], "_launch_stages.py")
                _ms = _ilu.spec_from_file_location("caliper._launch_stages", _lp)
                if _ms and _ms.loader:
                    _cls = _ilu.module_from_spec(_ms)
                    sys.modules["caliper._launch_stages"] = _cls
                    _ms.loader.exec_module(_cls)
        if _cls is not None:
            _cls.record_python_ready()
            _cls.install_torch_import_hook()
    except Exception:
        pass

# --8<-- [start:imports]
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset

import caliper
# --8<-- [end:imports]

from caliper import _env_gen, _launch_stages, _managed
from caliper._dataview import LIMIT_MAX_EXTENT
from caliper._intervention_protocol import internal_forward

# Standard PyTorch MNIST normalization constants (pytorch/examples/mnist/main.py).
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)
DEFAULT_DATA_DIR = Path(
    os.environ.get(_env_gen.CALIPER_MNIST_DATA_DIR, str(Path.home() / ".cache" / "caliper" / "mnist"))
).expanduser()


# The panel views carry displayed shapes. GPU programs import the original probe tensors.
_CLASS_PROBE_LABELS_VIEW = "probe.class_separation.labels"
_CLASS_PROBE_IMAGES_VIEW = "probe.class_separation.images"
_CLASS_PROBE_LOGITS_VIEW = "probe.class_separation.logits"
_CLASS_PROBE_LOGITS_HISTORY = "probe.class_separation.logits_history"


# --8<-- [start:model]
# Standard PyTorch MNIST CNN from pytorch/examples/mnist/main.py:
# https://github.com/pytorch/examples/blob/main/mnist/main.py
class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
# --8<-- [end:model]


# --8<-- [start:data]
_MNIST_RAW_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)


def _read_idx_images(path: Path) -> torch.Tensor:
    buf = bytearray(path.read_bytes())
    if len(buf) < 16:
        raise ValueError(f"{path}: IDX image header truncated ({len(buf)} bytes)")
    magic, count, rows, cols = struct.unpack_from(">IIII", buf, 0)
    if magic != 2051:
        raise ValueError(f"{path}: unexpected IDX image magic {magic:#010x} (expected 0x00000803)")
    if rows <= 0 or cols <= 0:
        raise ValueError(f"{path}: invalid IDX image dimensions ({rows}, {cols})")
    expected = 16 + count * rows * cols
    if len(buf) != expected:
        raise ValueError(f"{path}: expected {expected} bytes for ({count}, {rows}, {cols}) images, got {len(buf)}")
    if count == 0:
        return torch.empty((0, rows, cols), dtype=torch.uint8)
    return torch.frombuffer(memoryview(buf)[16:], dtype=torch.uint8).reshape(count, rows, cols)


def _read_idx_labels(path: Path) -> torch.Tensor:
    buf = bytearray(path.read_bytes())
    if len(buf) < 8:
        raise ValueError(f"{path}: IDX label header truncated ({len(buf)} bytes)")
    magic, count = struct.unpack_from(">II", buf, 0)
    if magic != 2049:
        raise ValueError(f"{path}: unexpected IDX label magic {magic:#010x} (expected 0x00000801)")
    expected = 8 + count
    if len(buf) != expected:
        raise ValueError(f"{path}: expected {expected} bytes for {count} labels, got {len(buf)}")
    if count == 0:
        return torch.empty((0,), dtype=torch.long)
    return torch.frombuffer(memoryview(buf)[8:], dtype=torch.uint8).to(dtype=torch.long)


class _IdxMnistDataset(Dataset):
    def __init__(self, root: Path, train: bool, images: torch.Tensor, labels: torch.Tensor) -> None:
        if images.size(0) != labels.size(0):
            raise ValueError(
                f"MNIST image count ({images.size(0)}) does not match label count ({labels.size(0)})"
            )
        self.root = str(root)
        self.train = train
        self.data = images
        self.targets = labels
        self._mean = torch.as_tensor(MNIST_MEAN, dtype=torch.float32).view(-1, 1, 1)
        self._std = torch.as_tensor(MNIST_STD, dtype=torch.float32).view(-1, 1, 1)

    def __len__(self) -> int:
        return int(self.data.size(0))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self.data[index].unsqueeze(0).to(dtype=torch.float32).div(255).sub_(self._mean).div_(self._std)
        return image, int(self.targets[index])


def load_mnist(
    data_dir: Path,
    batch_size: int,
    test_batch_size: int,
) -> tuple[DataLoader, DataLoader, Dataset]:
    """Load MNIST from local IDX files in ``data_dir``, or download via torchvision if absent."""
    data_dir = data_dir.expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = data_dir / "MNIST" / "raw"
    if all((raw_dir / name).is_file() for name in _MNIST_RAW_FILES):
        train_set: Dataset = _IdxMnistDataset(
            data_dir,
            True,
            _read_idx_images(raw_dir / _MNIST_RAW_FILES[0]),
            _read_idx_labels(raw_dir / _MNIST_RAW_FILES[1]),
        )
        test_set: Dataset = _IdxMnistDataset(
            data_dir,
            False,
            _read_idx_images(raw_dir / _MNIST_RAW_FILES[2]),
            _read_idx_labels(raw_dir / _MNIST_RAW_FILES[3]),
        )
    else:
        from torchvision import datasets, transforms

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ])
        train_set = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transform)
        test_set = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader, test_set
# --8<-- [end:data]


def make_probe(
    test_set: Dataset,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a fixed test batch (item 0 is the fixed digit) and an orthonormal (128, 3) projection."""
    n = min(count, len(test_set))
    images, labels = zip(*(test_set[i] for i in range(n)))
    probe_x = torch.stack(images).to(device)
    probe_y = torch.tensor(labels, dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(0)
    proj, _ = torch.linalg.qr(torch.randn(128, 3, generator=gen))
    return probe_x, probe_y, proj.to(device)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Compute average NLL loss and accuracy on the full MNIST test split."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.nll_loss(output, target, reduction="sum").item()
            correct += output.argmax(dim=1).eq(target).sum().item()
            total += target.size(0)
    if was_training:
        model.train()
    return total_loss / max(total, 1), correct / max(total, 1)


def wait_for_app(timeout: float) -> bool:
    """Wait until a viewer attaches to the active Caliper stream server."""
    server = caliper._server
    if server is None:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        attached = getattr(server.transport, "n_attached", 0) > 0 and any(
            getattr(link, "attached", False) for link in tuple(server.producer.links))
        if attached:
            return True
        time.sleep(0.05)
    return False


# Attack space of Engstrom, Tran, Tsipras, Schmidt and Madry, "Exploring the Landscape of Spatial Robustness"
# (ICML 2019), Section 5, for MNIST: rotations of at most 30 degrees and translations of 3 pixels in each
# direction, with zero (black) fill. Worst-of-k takes k = 10 uniform draws for each digit (spatial_attack.py of
# the authors) and keeps one of them by the rule of ``kept_transform``. The reference code draws unseeded; here the
# generator is seeded by the run seed and the step, so that a replay shows the same values.
ROBUST_ANGLE_MAX = 30.0
ROBUST_SHIFT_MAX = 3.0
ROBUST_DRAWS = 10


def kept_transform(loss: torch.Tensor, correct: torch.Tensor) -> torch.Tensor:
    """The transform that the attack keeps for each digit, by the update rule of ``perturb_grid`` in
    ``spatial_attack.py`` of the authors.

    Both tensors are ``[digits, k]`` in the order of the transforms. In that order, a transform replaces the kept
    one when it is wrong and every transform before it was right, or when its loss is above every loss so far and it
    is as right as all transforms so far. A wrong transform thus wins over a right one. The result is the index of
    the kept transform for each digit, or -1 when none replaced the start, which is the natural image (the reference
    starts from a zero transform and a zero loss).
    """
    digits, k = loss.shape
    kept = torch.full((digits,), -1, dtype=torch.long)
    max_loss = torch.zeros(digits, dtype=loss.dtype)
    all_correct = torch.ones(digits, dtype=torch.bool)
    for i in range(k):
        cur_loss, cur_correct = loss[:, i], correct[:, i]
        take = ((cur_loss > max_loss) & (cur_correct == all_correct)) | (~cur_correct & all_correct)
        kept = torch.where(take, torch.full_like(kept, i), kept)
        max_loss = torch.maximum(cur_loss, max_loss)
        all_correct = cur_correct & all_correct
    return kept


def robustness(
    model: nn.Module,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    seed: int,
    step: int,
    *,
    logits: torch.Tensor | None = None,
) -> tuple[float, float, float, torch.Tensor]:
    """Natural, random and worst-of-10 accuracy over the probe digits, and the draws for each digit.

    The transform is the code of the scores reply (``caliper._eval_expand.affine_rows``), not a second
    implementation. The draws are ``[digits, 5 * ROBUST_DRAWS]``: for draw k, the columns 5k to 5k + 4 hold the
    shift dx, the shift dy, the angle in degrees, the cross-entropy loss and 1 when the prediction is wrong (0
    when it is right). Draw 0 is the random transform. Worst-of-10 accuracy counts a digit as right when the
    transform that ``kept_transform`` keeps is right, as the reference evaluates the kept image.
    """
    from caliper._eval_expand import affine_rows
    digits = probe_x.size(0)
    generator = torch.Generator().manual_seed(seed * 1_000_003 + step)
    unit = torch.rand(digits, ROBUST_DRAWS, 3, generator=generator)
    draws = torch.stack((
        (unit[..., 0] * 2 - 1) * ROBUST_SHIFT_MAX,
        (unit[..., 1] * 2 - 1) * ROBUST_SHIFT_MAX,
        (unit[..., 2] * 2 - 1) * ROBUST_ANGLE_MAX,
    ), dim=-1)
    fill = (0.0 - MNIST_MEAN[0]) / MNIST_STD[0]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            natural = (model(probe_x) if logits is None else logits).argmax(dim=1) == probe_y
            images = probe_x.repeat_interleave(ROBUST_DRAWS, dim=0)
            triples = [(float(a), float(b), float(c)) for a, b, c in draws.reshape(-1, 3).tolist()]
            moved = affine_rows(images, triples, fill)
            output = model(moved)
            labels = probe_y.repeat_interleave(ROBUST_DRAWS)
            loss = F.nll_loss(output, labels, reduction="none").reshape(digits, ROBUST_DRAWS)
            correct = (output.argmax(dim=1) == labels).reshape(digits, ROBUST_DRAWS)
    finally:
        if was_training:
            model.train()
    loss, correct, natural = loss.cpu(), correct.cpu(), natural.cpu()
    kept = kept_transform(loss, correct)
    rows = torch.arange(digits)
    worst_correct = torch.where(kept >= 0, correct[rows, kept.clamp(min=0)], natural)
    random_accuracy = correct[:, 0].float().mean().item()
    worst_accuracy = worst_correct.float().mean().item()
    wrong = (~correct).float().unsqueeze(-1)
    table = torch.cat((draws, loss.unsqueeze(-1), wrong), dim=-1).reshape(digits, 5 * ROBUST_DRAWS)
    return natural.float().mean().item(), random_accuracy, worst_accuracy, table.contiguous()



def stamp_robust_draws(draws: torch.Tensor, step: int) -> torch.Tensor:
    """Attach the model step to each digit's ten draws."""
    steps = torch.full((draws.size(0), 1), float(step), dtype=draws.dtype, device=draws.device)
    return torch.cat((draws, steps), dim=1)


def _cuda_probe_copies(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
    """Give the desktop programs persistent, importable storage for their inputs."""
    from caliper import _programs

    buffers = {}
    try:
        if not hasattr(_programs._producer_module(), "cuda_empty"):
            print("Caliper's producer does not support CUDA probe storage.", file=sys.stderr, flush=True)
            return None
        for name, value in tensors.items():
            buffers[name] = _programs._cuda_empty(value.shape, dtype=value.dtype, device=value.device)
            buffers[name].copy_(value)
    except BaseException as exc:
        buffers.clear()
        _programs._collect_cuda()
        if not isinstance(exc, _programs._Refused):
            raise
        if exc.error["code"] != _programs.PROGRAM_UNAVAILABLE:
            raise RuntimeError(f"Caliper could not allocate CUDA probe storage. {exc}") from exc
        print(f"Caliper CUDA probe storage is unavailable. {exc}", file=sys.stderr, flush=True)
        return None
    return buffers


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: StepLR,
    train_loader: DataLoader,
    test_loader: DataLoader,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    proj: torch.Tensor,
    device: torch.device,
    *,
    epochs: int,
    max_steps: int | None,
    probe_every: int,
    probe_logits: torch.Tensor,
    log_every: int = 0,
    print_lr: bool = False,
    probe_series: bool = False,
    lr_factor=None,
    seed: int = 1,
    _probe_buffers: dict[str, torch.Tensor] | None = None,
) -> dict[str, float | int]:
    """Run the MNIST training loop and publish live Caliper views."""
    from caliper._publish import publish as publish_tensor

    probe_acts: dict[str, torch.Tensor] = {}
    capturing = False
    initial_step = caliper._CTL.n
    ring = getattr(caliper._server, "ring", None)
    probe_views = (_CLASS_PROBE_LABELS_VIEW, _CLASS_PROBE_IMAGES_VIEW, _CLASS_PROBE_LOGITS_VIEW)
    pending = set(probe_views) if ring is not None else set()

    def archive_probe(logits: torch.Tensor) -> None:
        if ring is None:
            return
        # The ring can hold tensor references until a later flush.
        values = logits[:LIMIT_MAX_EXTENT].detach().T.to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
        count = values.shape[1]
        for c in range(values.shape[0]):
            ring.tap(f"{_CLASS_PROBE_LOGITS_HISTORY}.{count}.{c}", values[c])

    def publish_initial(names):
        with ring.immediate_publish(step=initial_step) if ring is not None else nullcontext():
            for name in names:
                if caliper.update(name):
                    pending.discard(name)

    publish_initial(probe_views)
    if ring is not None:
        with ring.immediate_publish(step=initial_step):
            archive_probe(probe_logits)

    def save_conv1(_mod, _inp, out):
        if capturing:
            probe_acts["conv1"] = F.relu(out[0].detach())

    def save_hidden(_mod, _inp, out):
        if capturing:
            probe_acts["hidden"] = F.relu(out.detach())

    h_conv1 = model.conv1.register_forward_hook(save_conv1)
    h_fc1 = model.fc1.register_forward_hook(save_hidden)

    def publish_probe_tensor(name: str, value: torch.Tensor) -> None:
        if _probe_buffers is None:
            value = value.to(probe_x.device).contiguous()
        else:
            value = _probe_buffers[name].copy_(value)
        publish_tensor(name, value)

    def publish_robustness(logits: torch.Tensor) -> None:
        model_step = initial_step + step
        natural, random_accuracy, worst_accuracy, draws = robustness(
            model, probe_x, probe_y, seed, model_step, logits=logits
        )
        caliper.series(natural, "robust.natural")
        caliper.series(random_accuracy, "robust.random")
        caliper.series(worst_accuracy, "robust.worst10")
        publish_probe_tensor("robust.draws", stamp_robust_draws(draws, model_step))

    def publish_probe() -> None:
        nonlocal capturing
        was_training = model.training
        model.eval()
        capturing = True
        try:
            with torch.no_grad():
                probe_out = model(probe_x)
        finally:
            capturing = False
            if was_training:
                model.train()
        caliper.show(probe_acts["conv1"], "conv1.act")
        caliper.points(probe_acts["hidden"] @ proj, probe_y, "embedding", classes=10)
        publish_probe_tensor("probe.logits", probe_out)
        archive_probe(probe_out)
        # Keep the initial buffer intact until its first subscriber can receive it.
        # The live history interprets a lower stamp after a newer one as a new run.
        if _CLASS_PROBE_LOGITS_VIEW not in pending:
            probe_logits.copy_(probe_out)
            caliper.update(_CLASS_PROBE_LOGITS_VIEW)
        publish_robustness(probe_out)
        if probe_series:
            preds = probe_out.argmax(dim=1)
            for d in range(4):
                mask = probe_y == d
                if mask.any():
                    caliper.series((preds[mask] == d).float().mean(), f"probe.digit_{d}")

    step = 0
    # The untrained model at step 0, before the first checkpoint: the three accuracy series and the draws exist from
    # the start of the run, while the app still waits for the run's first views.
    publish_robustness(probe_logits)
    last_loss = float("nan")
    last_lr: float | None = None
    t0 = time.perf_counter()
    model.train()
    try:
        for epoch in range(1, epochs + 1):
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                # --8<-- [start:train-step]
                output = model(data)
                loss = F.nll_loss(output, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                accuracy = (output.argmax(dim=1) == target).float().mean()
                caliper.series(accuracy, "accuracy")
                optimizer.step()

                step += 1
                if pending:
                    joined = [name for name in probe_views if name in pending and ring.selects(name, name)]
                    if joined:
                        publish_initial(joined)
                # --8<-- [start:views]
                caliper.show(
                    model.conv1.weight.squeeze(1),
                    "conv1.filters",
                    cmap="rdbu",
                    dims=("filter", "height", "width"),
                    data_view={"tile": "filter"},
                )
                caliper.histogram(model.fc1.weight, "fc1.weight.hist")
                if step == 1 or step % probe_every == 0 or (max_steps is not None and step == max_steps):
                    publish_probe()
                # --8<-- [end:views]
                # --8<-- [end:train-step]

                if log_every > 0 and step % log_every == 0:
                    print(f"step {step} loss {loss.item():.6f}", flush=True)
                if print_lr:
                    factor = float(lr_factor()) if lr_factor is not None else 1.0
                    cur_lr = float(optimizer.param_groups[0]["lr"]) * factor
                    if last_lr is None or abs(cur_lr - last_lr) > 1e-12 * max(1.0, abs(cur_lr)):
                        print(f"lr {cur_lr:.6g} step {step}", flush=True)
                        last_lr = cur_lr

                if max_steps is not None and step >= max_steps:
                    break

            last_loss = loss.item()
            if max_steps is not None and step >= max_steps:
                break
            scheduler.step()
            test_loss, test_acc = evaluate(model, test_loader, device)
            print(
                f"epoch {epoch}/{epochs}  step {step}  train_loss {last_loss:.4f}  "
                f"test_loss {test_loss:.4f}  test_acc {100.0 * test_acc:.2f}%",
                flush=True,
            )
    finally:
        h_conv1.remove()
        h_fc1.remove()

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    test_loss, test_acc = evaluate(model, test_loader, device)
    return {
        "steps": step,
        "elapsed_s": elapsed,
        "train_loss": last_loss,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }


def build_parser() -> argparse.ArgumentParser:
    default_mode = "none" if os.environ.get(_env_gen.CALIPER_RUN_DIR) else "window"
    ap = argparse.ArgumentParser(
        prog="python -m caliper.examples.mnist",
        description="Train the PyTorch MNIST CNN with live Caliper views.",
    )
    ap.add_argument("--mode", choices=("none", "app", "attach", "window"), default=default_mode)
    ap.add_argument("--steps", type=int, default=None,
                    help="stop after this many optimizer steps (default: full epochs)")
    ap.add_argument("--device", default="auto", help="compute device: auto, mps, cuda, or cpu")
    ap.add_argument("--epochs", type=int, default=14,
                    help="number of epochs when --steps is not set (PyTorch default: 14)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--test-batch-size", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1.0, help="Adadelta learning rate (PyTorch default: 1.0)")
    ap.add_argument("--gamma", type=float, default=0.7, help="StepLR decay per epoch (PyTorch default: 0.7)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                    help="cache folder for the MNIST dataset")
    ap.add_argument("--probe-every", type=int, default=10,
                    help="steps between fixed-digit activation and embedding updates")
    ap.add_argument("--probe-size", type=int, default=512,
                    help="number of fixed test digits in the hidden-layer point cloud")
    ap.add_argument("--linger", type=float, default=3.0,
                    help="window mode: seconds to keep the window open after training")
    ap.add_argument("--wait", type=float, default=120.0,
                    help="app mode: seconds to wait for the Caliper app to attach")
    ap.add_argument("--pace", type=float, default=0.0,
                    help="optional hold in seconds at each step, which serves viewer requests "
                         "(caliper.watch(pace=))")
    ap.add_argument("--watch-activations", action="store_true",
                    help="publish per-module activation views through caliper.watch")
    ap.add_argument("--log-every", type=int, default=0,
                    help="print 'step <n> loss <v>' every N optimizer steps (0 disables)")
    ap.add_argument("--print-lr", action="store_true",
                    help="print 'lr <v> step <n>' whenever the effective learning rate changes")
    ap.add_argument("--probe-series", action="store_true",
                    help="publish per-digit probe accuracy series (probe.digit_0..3) at each probe step")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps is not None and args.steps < 1:
        print("--steps must be >= 1", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"device {device}, torch {torch.__version__}, mode {args.mode}", flush=True)

    train_loader, test_loader, test_set = load_mnist(
        args.data_dir, args.batch_size, args.test_batch_size
    )
    _warmup = _launch_stages.begin_device_warmup(device.type)
    probe_x, probe_y, proj = make_probe(test_set, args.probe_size, device)
    from caliper._publish import _publish_many, _remove_versions

    # --8<-- [start:setup]
    model = Net().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    managed = _managed.current()
    if managed is not None:
        managed.restore_checkpoint(caliper, model, optimizer)

    # The app can install programs as soon as the stream opens in watch().
    model.eval()
    with torch.no_grad(), internal_forward():
        probe_logits = model(probe_x).contiguous()
    model.train()

    probe_images = (probe_x.squeeze(1) * MNIST_STD[0] + MNIST_MEAN[0]).clamp(0.0, 1.0).contiguous()
    probe_labels = probe_y.to(torch.int32).contiguous()
    # Programs can import the draws before the first step. NaN marks that no draw exists yet.
    publications = {
        "robust.draws": torch.full((probe_x.size(0), 5 * ROBUST_DRAWS + 1), float("nan"),
                                   dtype=torch.float32, device=device),
        "probe.images": probe_images,
        "probe.labels": probe_labels,
        "probe.logits": probe_logits,
    }
    probe_buffers = None
    startup_versions = {}
    previous_server = caliper._server
    try:
        # The model runner starts a managed run in the default mode none, and the demo uses the mode app. Both
        # modes train on this thread, which owns the CUDA storage that the app's programs import.
        if sys.platform == "linux" and device.type == "cuda" and args.mode in ("none", "app") and managed is not None:
            # The offered Class Separation logits keep their initial values until the first subscriber.
            probe_buffers = _cuda_probe_copies(publications)
        _publish_many(probe_buffers if probe_buffers is not None else publications, versions=startup_versions)
        # Limit the number of offered digits without pooling across their identities.
        pixels = probe_images[:LIMIT_MAX_EXTENT].flatten(1)
        caliper.offer(_CLASS_PROBE_IMAGES_VIEW, pixels, dims=("digit", "pixel"),
                      data_view={"budget": {"max_extent": max(pixels.shape)}})
        labels = probe_labels[:LIMIT_MAX_EXTENT].unsqueeze(0)
        caliper.offer(_CLASS_PROBE_LABELS_VIEW, labels, dims=("row", "digit"),
                      data_view={"budget": {"max_extent": max(labels.shape)}})
        logits = probe_logits[:LIMIT_MAX_EXTENT]
        caliper.offer(_CLASS_PROBE_LOGITS_VIEW, logits, dims=("digit", "class"),
                      data_view={"budget": {"max_extent": max(logits.shape)}})

        # --8<-- [start:watch]
        watch = caliper.watch(model, optimizer, activations=args.watch_activations, groups=False,
                              pace=args.pace)
        # --8<-- [end:watch]
    except BaseException:
        # A managed watch can start the stream before it finishes installing its hooks.
        server = caliper._server
        if managed is not None and server is not None and server is not previous_server:
            server.close()
        _remove_versions(startup_versions)
        if probe_buffers is not None:
            from caliper import _programs

            probe_buffers.clear()
            _programs._collect_cuda()
        raise
    # --8<-- [end:setup]
    _launch_stages.end_device_warmup(_warmup)

    run_kwargs = dict(
        epochs=args.epochs,
        max_steps=args.steps,
        probe_every=max(1, args.probe_every),
        probe_logits=probe_logits,
        log_every=max(0, args.log_every),
        print_lr=args.print_lr,
        probe_series=args.probe_series,
        lr_factor=lambda: watch._run.factor if watch._run is not None else 1.0,
        seed=args.seed,
        _probe_buffers=probe_buffers,
    )

    try:
        # --8<-- [start:modes]
        if args.mode == "attach":
            try:
                from caliper.live import SessionTransport  # noqa: F401
            except ImportError as exc:
                print(f"attach mode needs caliper.live.SessionTransport: {exc}", file=sys.stderr)
                return 2
            sess = caliper.session(auto_launch=True)
            print(f"session {sess.session}: waiting for caliper-viewer to attach", flush=True)
            if not sess.wait_attached(15.0):
                print("caliper-viewer did not attach within 15 s", file=sys.stderr)
                return 3
            result = train(model, optimizer, scheduler, train_loader, test_loader,
                           probe_x, probe_y, proj, device, **run_kwargs)
        elif args.mode == "app":
            server = caliper._server
            print(
                f"stream {server.session} (pid {os.getpid()}): in Caliper, press F4 "
                f"(Attach to process) and open this script's row, or open {server.url}",
                flush=True,
            )
            if not wait_for_app(args.wait):
                print(f"Caliper did not attach within {args.wait:.0f} s", file=sys.stderr)
                return 3
            result = train(model, optimizer, scheduler, train_loader, test_loader,
                           probe_x, probe_y, proj, device, **run_kwargs)
        elif args.mode == "window":
            caliper.window(1280, 800, title="caliper: mnist")
            result = caliper.run(
                train, model, optimizer, scheduler, train_loader, test_loader,
                probe_x, probe_y, proj, device, **run_kwargs,
            )
            if args.linger > 0:
                print(f"window open for {args.linger:.0f} s (close it to exit early)", flush=True)
                caliper.spin(args.linger)
        else:
            result = train(model, optimizer, scheduler, train_loader, test_loader,
                           probe_x, probe_y, proj, device, **run_kwargs)
        # --8<-- [end:modes]
        rate = result["steps"] / max(result["elapsed_s"], 1e-9)
        print(
            f"done  steps={result['steps']}  elapsed={result['elapsed_s']:.2f}s  "
            f"rate={rate:.1f} steps/s  train_loss={result['train_loss']:.4f}  "
            f"test_loss={result['test_loss']:.4f}  test_acc={100.0 * result['test_acc']:.2f}%",
            flush=True,
        )
        caliper.finish()
    finally:
        if probe_buffers is not None:
            probe_buffers.clear()
        watch.remove()
        caliper.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
