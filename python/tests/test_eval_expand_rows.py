"""The row-by-row transform of the training script equals the product form of the affine expansion."""
import pytest

torch = pytest.importorskip("torch")

from caliper import _eval_expand


def test_affine_rows_equal_the_product_form_on_a_small_grid():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 28, 28)
    dx, dy, angles = [-3.0, 1.5], [0.0, 3.0], [-30.0, 12.0]
    fill = -0.4242
    product = _eval_expand._affine(x, dx, dy, angles, fill)[1:]
    triples = [(a, b, c) for a in dx for b in dy for c in angles]
    rows = _eval_expand.affine_rows(x.repeat(len(triples), 1, 1, 1), triples, fill)
    assert torch.equal(rows, product)


def test_affine_rows_transform_each_row_by_its_own_triple():
    image = torch.zeros(2, 1, 28, 28)
    image[0, 0, 14, 10] = 1.0
    image[1, 0, 14, 10] = 1.0
    moved = _eval_expand.affine_rows(image, [(3.0, 0.0, 0.0), (0.0, 0.0, 0.0)], 0.0)
    assert moved[0, 0, 14, 13] == pytest.approx(1.0, abs=1e-4)
    assert moved[1, 0, 14, 10] == pytest.approx(1.0, abs=1e-4)
