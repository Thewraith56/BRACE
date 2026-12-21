"""Tests for 3D labelling and the belief map."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brace.env.lidar import ray_directions, scan  # noqa: E402
from brace.labelling3d import LabelParams, label_scan  # noqa: E402
from brace.map3d import BeliefMap, Lattice, MapParams, scan_increment  # noqa: E402

DIRS = ray_directions(32)
CEN = np.array([[1.3, 1.0, 1.0]])
RAD = np.array([0.12])


def _labels(p):
    d, hit = scan(p, CEN, RAD, DIRS, 0.5)
    return label_scan(p, DIRS, d, hit, LabelParams())


def test_labels_geometry():
    rng = np.random.default_rng(0)
    n_checked = 0
    for _ in range(200):
        p = CEN[0] + rng.normal(size=3) * 0.3
        if np.linalg.norm(p - CEN[0]) < RAD[0] + 0.1:
            continue
        pts, y = _labels(p)
        surf = np.linalg.norm(pts - CEN, axis=1) - RAD      # signed distance to the surface
        # obstacle points within r of the surface (bin centroids can sit slightly inside)
        assert np.all(surf[y > 0] <= 0.05 + 1e-6)
        assert np.all(surf[y > 0] >= -0.05 - 0.03)
        # no free label inside the C-space obstacle
        assert np.all(surf[y < 0] > 0.05)
        n_checked += int((y > 0).any())
    assert n_checked > 20


@pytest.mark.parametrize("kernel", ["gauss", "wendland"])
def test_map_boundary_and_gradient(kernel):
    mp = MapParams(kernel=kernel)
    lat = Lattice(mp)
    bm = BeliefMap(lat)
    for p in ([1.0, 1.0, 1.0], [1.0, 1.05, 0.95], [0.98, 0.95, 1.03]):
        pts, y = _labels(np.array(p))
        bm.add([scan_increment(lat, pts, y)])
    p = np.array([1.0, 1.0, 1.0])
    bm.solve(p, margin_mult=2.0, q_reach=0.3)
    # along +x towards the sphere: surface at 1.18, contact (C-space) at 1.13
    xs = np.linspace(1.0, 1.25, 26)
    Z = np.stack([xs, np.full_like(xs, 1.0), np.full_like(xs, 1.0)], 1)
    out = bm.query(Z)
    mu, h = out["mu"], out["h"]
    assert mu[0] < -0.3 and h[0] > 0                         # well-seen free space is safe
    x_mu0 = xs[np.argmax(mu > 0)]
    assert 1.03 <= x_mu0 <= 1.16                             # mean boundary near d - r - m = 1.08
    x_h0 = xs[np.argmax(h <= 0)]
    assert x_h0 <= x_mu0 and x_h0 <= 1.13                    # h = 0 before contact
    # unseen space far away keeps its prior sigma
    far = np.array([[1.0, 1.0, 2.0]])
    bm.solve(far[0], margin_mult=1.0, q_reach=0.1)
    out_far = bm.query(far)
    np.testing.assert_allclose(out_far["sigma"], bm.prior_sigma(far), rtol=0.05)
    # finite-difference gradient check
    bm.solve(p, margin_mult=2.0, q_reach=0.3)
    z0 = np.array([[1.04, 1.01, 0.99]])
    g = bm.query(z0)["grad_h"][0]
    eps = 1e-5
    fd = np.array([(bm.query(z0 + eps * e)["h"][0] - bm.query(z0 - eps * e)["h"][0]) / (2 * eps)
                   for e in np.eye(3)])
    np.testing.assert_allclose(g, fd, rtol=1e-3, atol=1e-4)


def test_forgetting_and_rescale():
    lat = Lattice(MapParams(kernel="wendland"))
    bm = BeliefMap(lat)
    pts, y = _labels(np.array([1.0, 1.0, 1.0]))
    inc = scan_increment(lat, pts, y)
    bm.add([inc])
    for _ in range(700):                                      # c drops below 1e-8 -> rescale path
        bm.forget()
    bm.add([inc])
    ref = BeliefMap(lat)
    ref.add([inc])
    # after 700 forgetting steps the first scan is negligible: map ~ one scan
    p = np.array([1.0, 1.0, 1.0])
    bm.solve(p)
    ref.solve(p)
    Z = p[None] + np.array([[0.05, 0, 0], [0.1, 0, 0]])
    np.testing.assert_allclose(bm.query(Z)["h"], ref.query(Z)["h"], rtol=1e-4, atol=1e-6)


def test_relaxed_boundary_matches_wide_window():
    """With a converged global mean, a margin-1 window gives nearly the wide-window h."""
    lat = Lattice(MapParams(kernel="wendland"))
    bm = BeliefMap(lat)
    rng = np.random.default_rng(3)
    for _ in range(6):
        p = np.array([1.0, 1.0, 1.0]) + rng.normal(scale=0.08, size=3)
        pts, y = _labels(p)
        bm.add([scan_increment(lat, pts, y)])
    bm.relax(200)
    p = np.array([1.0, 1.0, 1.0])
    Z = p[None] + np.linspace(0, 0.1, 6)[:, None] * np.array([[1.0, 0.0, 0.0]])
    bm.solve(p, margin_mult=3.0, boundary="glob")
    ref = bm.query(Z)
    bm.solve(p, margin_mult=1.0, boundary="glob")
    out = bm.query(Z)
    assert np.abs(out["h"] - ref["h"]).max() < 0.05
    assert np.all(out["sigma"] <= ref["sigma"] * 1.001)   # conditioning only lowers sigma
