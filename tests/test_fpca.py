"""Tests for :mod:`fdasrsf.fPCA` (vertical / horizontal / joint fPCA).

All fPCA classes take an already-aligned ``fdawarp``; the session-scoped
``aligned_fdawarp`` fixture supplies one (skipping if the extension or data is
unavailable).
"""

import copy

import numpy as np
import pytest

import fdasrsf as fs


@pytest.mark.parametrize("cls_name", ["fdavpca", "fdahpca", "fdajpca"])
def test_calc_fpca_populates_components(aligned_fdawarp, cls_name):
    cls = getattr(fs, cls_name)
    obj = cls(aligned_fdawarp)
    obj.calc_fpca(no=3)
    assert obj.latent.shape[0] == 3
    assert obj.U.shape[1] == 3
    # eigenvalues are non-increasing and non-negative
    assert np.all(obj.latent >= -1e-9)
    assert np.all(np.diff(obj.latent) <= 1e-9)


def test_vpca_coef_rows_match_samples(aligned_fdawarp):
    obj = fs.fdavpca(aligned_fdawarp)
    obj.calc_fpca(no=2)
    # one coefficient row per input function
    assert obj.coef.shape[0] == aligned_fdawarp.f.shape[1]
    assert obj.coef.shape[1] == 2


@pytest.mark.parametrize("log_der", [False, True])
def test_hpca_log_der(aligned_fdawarp, log_der):
    obj = fs.fdahpca(aligned_fdawarp, log_der=log_der)
    obj.calc_fpca(no=2)
    N = aligned_fdawarp.f.shape[1]
    assert obj.log_der is log_der
    assert obj.coef.shape == (N, 2)
    # principal directions are valid warping functions on [0, 1]
    assert np.allclose(obj.gam_pca[:, 0, :], 0)
    assert np.allclose(obj.gam_pca[:, -1, :], 1)
    obj.project(aligned_fdawarp.f[:, 0:2])
    assert obj.new_coef.shape == (2, 2)


def _trunc_error(warp, vec, mu_psi, C, k):
    """Error of the functions rebuilt from the first k joint components."""
    M, N = warp.fn.shape
    t = np.linspace(0, 1, M)
    g = np.vstack((warp.fn, C * vec))
    mu = g.mean(axis=1, keepdims=True)
    U, s, Vt = np.linalg.svd(g - mu, full_matrices=False)
    g = (U[:, :k] * s[:k]) @ Vt[:k] + mu
    err = 0.0
    for i in range(N):
        v = g[M:, i] / C
        if mu_psi is None:
            gam = fs.geometry.h_to_gam(v)
        else:
            gam = fs.geometry.psi_to_gam(fs.geometry.exp_map(mu_psi, v))
        gamI = fs.utility_functions.invertGamma(gam)
        fhat = fs.warp_f_gamma(t, g[:M, i], gamI)
        err += np.mean((fhat - warp.f[:, i]) ** 2)
    return err


def test_jpca_weight_near_optimal(aligned_fdawarp):
    obj = fs.fdajpca(aligned_fdawarp)
    obj.calc_fpca(no=3, srsf=False)
    M = aligned_fdawarp.fn.shape[0]
    vec = obj.g[M:] / obj.C
    best = _trunc_error(aligned_fdawarp, vec, obj.mu_psi, obj.C, 3)
    for C in (0.01, 0.1, 1, 10, 100, 1000):
        assert best <= 1.05 * _trunc_error(aligned_fdawarp, vec, obj.mu_psi, C, 3)


def test_jpcah_weight_near_optimal(aligned_fdawarp):
    obj = fs.fdajpcah(aligned_fdawarp)
    obj.calc_fpca(srsf=False)
    fn, h = aligned_fdawarp.fn, obj.h
    C0 = np.sqrt(fn.var(axis=1).sum() / h.var(axis=1).sum())
    s = np.linalg.svd(np.cov(np.vstack((fn, C0 * h))), compute_uv=False)
    k = int(np.argmax(np.cumsum(s) >= 0.99 * s.sum())) + 1
    best = _trunc_error(aligned_fdawarp, h, None, obj.C, k)
    for C in (0.01, 0.1, 1, 10, 100, 1000):
        assert best <= 1.05 * _trunc_error(aligned_fdawarp, h, None, C, k)


@pytest.mark.parametrize("cls_name", ["fdajpca", "fdajpcah"])
@pytest.mark.parametrize("shift", [-100, 100])
def test_joint_weight_ignores_vertical_shift(aligned_fdawarp, cls_name, shift):
    cls = getattr(fs, cls_name)
    obj = cls(aligned_fdawarp)
    obj.calc_fpca(srsf=False)
    shifted = copy.copy(aligned_fdawarp)
    shifted.f = aligned_fdawarp.f + shift
    shifted.fn = aligned_fdawarp.fn + shift
    obj1 = cls(shifted)
    obj1.calc_fpca(srsf=False)
    assert obj1.C == pytest.approx(obj.C, rel=1e-3)


@pytest.mark.parametrize("cls_name", ["fdajpca", "fdajpcah"])
def test_joint_fpca_srsf_and_var_exp(aligned_fdawarp, cls_name):
    obj = getattr(fs, cls_name)(aligned_fdawarp)
    obj.calc_fpca(var_exp=0.95)
    assert np.isfinite(obj.C) and obj.C > 0
    assert np.all(np.isfinite(obj.coef))


@pytest.mark.parametrize("srsf", [False, True])
@pytest.mark.parametrize("cls_name", ["fdajpca", "fdajpcah"])
def test_joint_directions_move_features_like_the_data(cls_name, srsf):
    t = np.linspace(0, 1, 101)
    center = np.arange(1, 16) ** 1.5
    center = 0.4 + 0.05 * (center - center.mean()) / center.std(ddof=1)
    f = np.exp(-((t[:, None] - center) ** 2) / (2 * 0.08**2))
    warp = fs.fdawarp(f, t)
    warp.srsf_align(parallel=False, verbose=False)

    pca = getattr(fs, cls_name)(warp)
    pca.calc_fpca(srsf=srsf, stds=np.arange(-1, 2))
    slope, mid = np.polyfit(pca.coef[:, 0], center, 1)
    expected = mid + slope * np.array([-1, 0, 1]) * np.sqrt(pca.latent[0])
    peaks = t[pca.f_pca[:, :, 0].argmax(axis=0)]
    np.testing.assert_allclose(peaks, expected, atol=0.02)


def test_joint_gauss_model_keeps_height_location_link():
    t = np.linspace(0, 1, 101)
    center = np.arange(1, 16) ** 1.5
    center = 0.4 + 0.05 * (center - center.mean()) / center.std(ddof=1)
    # taller bumps sit further to the right
    f = (1 + 4 * (center - 0.4)) * np.exp(-((t[:, None] - center) ** 2) / (2 * 0.08**2))
    warp = fs.fdawarp(f, t)
    warp.srsf_align(parallel=False, verbose=False)
    np.random.seed(1)
    warp.joint_gauss_model(n=200)

    peaks = t[warp.ft.argmax(axis=0)]
    assert np.corrcoef(peaks, warp.ft.max(axis=0))[0, 1] > 0.9
    # gams are warps from the original to the aligned samples: fs = ft(gams)
    for i in range(200):
        aligned = np.interp(warp.gams[:, i], t, warp.ft[:, i])
        np.testing.assert_allclose(aligned, warp.fs[:, i], atol=0.05)


@pytest.mark.parametrize("cls_name", ["fdajpca", "fdajpcah"])
def test_joint_weight_is_one_without_phase_variability(aligned_fdawarp, cls_name):
    warp = copy.copy(aligned_fdawarp)
    M, N = warp.fn.shape
    warp.gam = np.tile(np.linspace(0, 1, M)[:, None], (1, N))
    obj = getattr(fs, cls_name)(warp)
    obj.calc_fpca()
    assert obj.C == 1
    assert np.all(np.isfinite(obj.f_pca))


def test_joint_weight_is_identified_without_truncation(aligned_fdawarp):
    # keeping every component gives no information on C, so the number that
    # explains 99% of the variance is used to choose it
    full = fs.fdajpca(aligned_fdawarp)
    full.calc_fpca(no=aligned_fdawarp.fn.shape[1])
    ref = fs.fdajpca(aligned_fdawarp)
    ref.calc_fpca(var_exp=0.99)
    assert full.C == pytest.approx(ref.C)
