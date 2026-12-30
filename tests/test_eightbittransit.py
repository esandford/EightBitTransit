"""Regression tests for EightBitTransit. Run with: pytest"""
import numpy as np
import pytest

from EightBitTransit.cGridFunctions import pixeloverlaparea, lowres_grid
from EightBitTransit.cTransitingImage import TransitingImage
from EightBitTransit import inversion, misc


def light_curve(grid, t, v=1., **kwargs):
    return TransitingImage(opacitymat=grid, v=v, t_ref=0., t_arr=t, **kwargs).gen_LC(t)


def brute_force_overlap(x0, y0, w, n=1000):
    g = ((np.arange(n) + 0.5)/n - 0.5)*w
    return ((x0 + g[:, None])**2 + (y0 + g[None, :])**2 < 1.).mean()*w**2/np.pi


# the limb passes through a pixel corner, or clips only a corner of the pixel
@pytest.mark.parametrize("x0,y0,w", [
    (0.6, 0.8, 0.4),
    (1., 0.4, 0.4),
    (0.55, 0.85, 0.1),
    (0.275, 0.925, 0.1),
    (0., 0.5, 1.),
    (0., 0., 2.),
    (0.9, 0.9, 0.5),
    (1./np.sqrt(2.) + 0.25 - 0.06, 1./np.sqrt(2.) + 0.25, 0.5),
    (0.97, 0.03, 0.1),
    (1.2, 0., 0.4),
    (1.05, 0.05, 0.1),
])
def test_overlap_area(x0, y0, w):
    for sx in (-1, 1):
        for sy in (-1, 1):
            assert abs(pixeloverlaparea(sx*x0, sy*y0, w) - brute_force_overlap(x0, y0, w)) < 5e-4*w**2


@pytest.mark.parametrize("N,M", [(5, 5), (5, 6), (10, 10), (20, 20)])
def test_opaque_grid_flux(N, M):
    F, t = light_curve(np.ones((N, M)), np.linspace(-10., 10., 201), v=0.4)
    assert F.min() > -1e-12 and F.max() <= 1. + 1e-12
    assert np.all(np.diff(F[t <= -0.6]) <= 1e-12)


def test_gen_LC_new_times():
    grid = np.random.RandomState(0).rand(6, 6)
    t1 = np.linspace(-1., 1., 21)
    for t2 in (t1 + 0.5, t1[3:9], np.linspace(-1., 1., 41)):
        ti = TransitingImage(opacitymat=grid, v=1., t_ref=0., t_arr=t1)
        ti.gen_LC(t1)
        np.testing.assert_allclose(ti.gen_LC(t2)[0], light_curve(grid, t2)[0])


def test_modern_stack_compat(tmp_path):
    t = np.linspace(-1., 1., 11)
    ti = TransitingImage(opacitymat=np.ones((4, 4)), v=1., t_ref=0., t_arr=t)
    out = tmp_path / "grid.png"
    ti.plot_grid(save=True, filename=str(out))
    assert out.exists()
    assert lowres_grid(np.ones((4, 4)), ti.positions, 2, method="mode").shape == (2, 2)
    assert misc.lowres_grid_ti(ti, 2, method="mode").shape == (2, 2)
    D = np.ones((5, 3, 7))
    assert inversion.symmetrize_design_matrix(D).shape == (3, 3, 7)
    grid = np.zeros((4, 9))
    grid[1:-1, 4] = 0.1
    grid[0, 4] = grid[-1, 4] = -0.3
    assert inversion.wedgeNegativeEdge(grid).shape == (4, 9)
