import pytest
import subprocess
import sys


_BLOCK_TRANSFORMER_LENS = """
import sys

class _BlockTransformerLens:
    def __init__(self, inner):
        self._inner = inner

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformer_lens" or fullname.startswith("transformer_lens."):
            return None
        fn = getattr(self._inner, "find_spec", None)
        return None if fn is None else fn(fullname, path, target)

sys.meta_path = [_BlockTransformerLens(f) for f in sys.meta_path]
"""


def test_examples_mnist_help():
    out = subprocess.run(
        [sys.executable, "-m", "caliper.examples.mnist", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage:" in out.stdout.lower()
    assert "python -m caliper.examples.mnist" in out.stdout


def test_examples_mnist_help_without_interp_extra():
    code = _BLOCK_TRANSFORMER_LENS + """
import runpy

sys.argv = ["caliper.examples.mnist", "--help"]
try:
    runpy.run_module("caliper.examples.mnist", run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0, exc.code
else:
    raise AssertionError("expected SystemExit(0) from --help")
assert "caliper.interp" not in sys.modules
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "usage:" in out.stdout.lower()


def test_import_caliper_does_not_import_examples():
    code = """
import sys
import caliper

assert "caliper.examples" not in sys.modules
assert "caliper.examples.mnist" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_robustness_is_repeatable_for_a_seed_and_a_step_and_names_its_draws():
    import torch
    from caliper.examples import mnist

    torch.manual_seed(0)
    model = mnist.Net()
    x = torch.randn(8, 1, 28, 28)
    y = torch.randint(0, 10, (8,))
    first = mnist.robustness(model, x, y, seed=1, step=5)
    again = mnist.robustness(model, x, y, seed=1, step=5)
    other = mnist.robustness(model, x, y, seed=1, step=6)
    natural, random_accuracy, worst_accuracy, draws = first
    assert draws.shape == (8, 5 * mnist.ROBUST_DRAWS)
    assert torch.equal(draws, again[3]) and not torch.equal(draws, other[3])
    # The draws stay inside the attack space of the paper.
    assert draws[:, 0::5].abs().max() <= mnist.ROBUST_SHIFT_MAX
    assert draws[:, 2::5].abs().max() <= mnist.ROBUST_ANGLE_MAX
    assert 0.0 <= natural <= 1.0 and 0.0 <= random_accuracy <= 1.0 and 0.0 <= worst_accuracy <= 1.0


def test_worst_of_ten_accuracy_equals_the_share_of_digits_whose_ten_draws_are_all_right():
    import torch
    from caliper.examples import mnist

    torch.manual_seed(2)
    model = mnist.Net()
    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    natural, random_accuracy, worst_accuracy, draws = mnist.robustness(model, x, y, seed=3, step=1)
    wrong = draws[:, 4::5]
    # The reference keeps a wrong transform whenever one exists, thus a digit is right only when all ten are right.
    assert worst_accuracy == pytest.approx((wrong.sum(dim=1) == 0).float().mean().item())
    assert random_accuracy == pytest.approx((1.0 - wrong[:, 0]).mean().item())


def test_the_kept_transform_follows_the_update_rule_of_the_reference_attack():
    import torch
    from caliper.examples import mnist

    loss = torch.tensor([
        [1.0, 3.0, 2.0],  # all right: the highest loss is kept
        [2.0, 1.5, 1.8],  # the first wrong transform is kept, and a later wrong one with a lower loss than the
                          # right one before it does not replace it (spatial_attack.py, perturb_grid)
        [0.5, 0.7, 2.5],  # wrong, then a wrong one with a loss above every loss so far replaces it
    ])
    correct = torch.tensor([
        [True, True, True],
        [True, False, False],
        [False, True, False],
    ])
    assert mnist.kept_transform(loss, correct).tolist() == [1, 1, 2]


def test_grid_accuracy_counts_a_digit_only_when_every_grid_point_is_right():
    import torch
    from caliper.examples import mnist

    class Constant(torch.nn.Module):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def forward(self, x):
            out = torch.full((x.size(0), 10), -10.0)
            out[:, self.label] = 0.0
            return out

    x = torch.randn(4, 1, 28, 28)
    y = torch.tensor([3, 3, 3, 5])
    # A model that always says 3 is right at every grid point of the three digits labeled 3, and wrong on the fourth.
    assert mnist.grid_accuracy(Constant(3), x, y) == 0.75
