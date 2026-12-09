"""Tests for :mod:`fdasrsf.utility_functions` (and the top-level re-exports).

Covers the deterministic leaf functions and the ``optimum_reparam`` dispatcher.
Every test that reaches a compiled warping solver imports the relevant
extension first via ``pytest.importorskip`` so a source checkout without
built extensions skips rather than errors.
"""

import numpy as np
import pytest
from scipy.interpolate import interp1d

import fdasrsf as fs
import fdasrsf.geometry


# ---------------------------------------------------------------------------
# optimum_reparam dispatcher
# ---------------------------------------------------------------------------

# the DP solvers accumulate the penalty edge by edge, so they can only carry
# penalties that are an integral of a pointwise function of gammadot
DP_PENALTIES = ("none", "l2gam", "l2psi")
NON_DP_PENALTIES = ("roughness", "geodesic")

_METHOD_EXT = {
    "DP": "optimum_reparamN2",
    "DP2": "optimum_reparamN2",
    "RBFGS": None,  # pure python
    "cRBFGS": "crbfgs",
}


def _skip_if_no_ext(method):
    ext = _METHOD_EXT[method]
    if ext is not None:
        pytest.importorskip(ext)


@pytest.mark.parametrize("method", ["DP", "DP2", "RBFGS", "cRBFGS"])
def test_reparam_self_is_identity(method, sine_signal, timet):
    _skip_if_no_ext(method)
    gam = fs.optimum_reparam(sine_signal, timet, sine_signal, method=method)
    assert sum(gam - timet) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("method", ["DP", "DP2", "RBFGS", "cRBFGS"])
def test_reparam_penalties(method, sine_signal, timet):
    _skip_if_no_ext(method)
    penalties = DP_PENALTIES
    if method not in ("DP", "DP2"):
        penalties = penalties + NON_DP_PENALTIES
    for penalty in penalties:
        gam = fs.optimum_reparam(
            sine_signal, timet, sine_signal, method=method, lam=0.1, penalty=penalty
        )
        assert sum(gam - timet) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("method", ["DP", "DP2"])
@pytest.mark.parametrize("penalty", NON_DP_PENALTIES)
def test_reparam_penalty_without_dp_counterpart(method, penalty, sine_signal, timet):
    pytest.importorskip("optimum_reparamN2")
    # a nonzero weight is a request the DP solver cannot honour
    with pytest.raises(ValueError):
        fs.optimum_reparam(
            sine_signal, timet, sine_signal, method=method, lam=0.1, penalty=penalty
        )
    # ... but with lam == 0 the penalty drops out, so every method succeeds
    gam = fs.optimum_reparam(
        sine_signal, timet, sine_signal, method=method, lam=0.0, penalty=penalty
    )
    assert sum(gam - timet) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("method", ["DP", "DP2"])
def test_reparam_batched_matches_single(method, timet):
    pytest.importorskip("optimum_reparamN2")
    q1 = fs.f_to_srsf(np.sin(2 * np.pi * timet), timet)
    q2 = fs.f_to_srsf(np.sin(2 * np.pi * timet**2), timet)
    Q1 = np.column_stack((q1, q1))
    Q2 = np.column_stack((q2, q2))
    gam = fs.optimum_reparam(q1, timet, q2, method=method, lam=1.0, penalty="l2gam")
    gamN = fs.optimum_reparam(q1, timet, Q2, method=method, lam=1.0, penalty="l2gam")
    gamN2 = fs.optimum_reparam(Q1, timet, Q2, method=method, lam=1.0, penalty="l2gam")
    np.testing.assert_allclose(gamN[:, 0], gam)
    np.testing.assert_allclose(gamN2[:, 1], gam)


def test_reparam_bad_penalty(sine_signal, timet):
    with pytest.raises(ValueError):
        fs.optimum_reparam(sine_signal, timet, sine_signal, penalty="bogus")


@pytest.mark.parametrize("method", ["DP", "DP2", "RBFGS", "cRBFGS"])
def test_reparam_bad_shapes(method, sine_signal, timet):
    _skip_if_no_ext(method)
    Q = np.column_stack((sine_signal, sine_signal))
    # a 2-D q1 with a 1-D q2 has no solver branch in any method
    with pytest.raises(ValueError):
        fs.optimum_reparam(Q, timet, sine_signal, method=method)


# Warps of the "DP" solver for two Gaussian bumps on 101 points, as
# (grid index, 100*gamma) knots of the piecewise-linear gamma, keyed by lam
# with the default l2psi penalty.  The cost resamples the SRSFs three times
# finer (scl = 3 in src/DP.c) and interpolates q2 linearly between those
# points, as MATLAB fdasrvf optimum_reparam(..., 'DP1') does since 3.7.X.  R
# optimum.reparam (method = "DPo") gives the same warps to machine precision.
_DP_REFERENCE_KNOTS = {
    0.0: [(0, 0), (2, 20), (6, 26), (13, 36), (18, 43), (25, 53), (35, 67),
          (42, 77), (47, 84), (54, 94), (56, 95), (60, 96), (100, 100)],
    0.05: [(0, 0), (16, 36), (21, 45), (25, 52), (30, 60), (37, 68), (39, 70),
           (46, 75), (55, 80), (100, 100)],
    0.5: [(0, 0), (10, 10), (50, 46), (86, 86), (100, 100)],
    5.0: [(0, 0), (19, 19), (29, 28), (31, 30), (41, 39), (49, 47), (58, 57),
          (64, 63), (73, 73), (100, 100)],
}


def _gaussian_bump_srsfs():
    t = np.linspace(0, 1, 101)
    f1 = np.exp(-((t - 0.3) ** 2) / 0.005)
    f2 = 0.8 * np.exp(-((t - 0.6) ** 2) / 0.01)
    return t, fs.f_to_srsf(f1, t), fs.f_to_srsf(f2, t)


@pytest.mark.parametrize("lam", sorted(_DP_REFERENCE_KNOTS))
def test_reparam_dp_matches_reference(lam):
    pytest.importorskip("optimum_reparam_N")
    t, q1, q2 = _gaussian_bump_srsfs()
    idx, val = zip(*_DP_REFERENCE_KNOTS[lam])
    expected = np.interp(np.arange(t.size), idx, val) / 100
    gam = fs.optimum_reparam(q1, t, q2, method="DP", lam=lam)
    np.testing.assert_allclose(gam, expected, rtol=0, atol=1e-12)


@pytest.fixture
def known_warp():
    """f2 = f1 o gam_true on 101 points, so aligning q2 to q1 should recover
    the inverse of gam_true (as in MATLAB tests/DynamicProgrammingTest.m)."""
    t = np.linspace(0, 1, 101)

    def f(s):
        return np.sin(3 * np.pi * s) + 0.5 * np.cos(7 * np.pi * s) + 2 * s

    gam_true = t + 0.5 * np.sin(np.pi * t) / np.pi
    q1 = fs.f_to_srsf(f(t), t)
    q2 = fs.f_to_srsf(f(gam_true), t)
    gam_inv = np.interp(t, gam_true, t)
    return t, q1, q2, gam_inv


def _align_error(t, q1, q2, gam):
    qw = fs.warp_q_gamma(t, q2, gam)
    return np.sqrt(np.trapezoid((q1 - qw) ** 2, t))


def test_reparam_dp_recovers_known_warp(known_warp):
    # rounding q2 to the nearest grid point at scl = 1 left the warp up to
    # 0.63 grid cells off
    pytest.importorskip("optimum_reparam_N")
    t, q1, q2, gam_inv = known_warp
    gam = fs.optimum_reparam(q1, t, q2, method="DP")
    assert np.max(np.abs(gam - gam_inv)) * (t.size - 1) < 0.5


@pytest.mark.parametrize("method", ["DP", "DP2"])
def test_reparam_dp_fits_as_well_as_true_warp(known_warp, method):
    # the old DP cost fit 1.35x and the old DP2 cost (piecewise-constant
    # SRSFs, grid_dim = 7) 1.52x worse than the true warp
    pytest.importorskip("optimum_reparam_N")
    pytest.importorskip("optimum_reparamN2")
    t, q1, q2, gam_inv = known_warp
    gam = fs.optimum_reparam(q1, t, q2, method=method)
    assert _align_error(t, q1, q2, gam) < 1.1 * _align_error(t, q1, q2, gam_inv)


def test_reparam_dp_scl(known_warp):
    pytest.importorskip("optimum_reparam_N")
    t, q1, q2, _ = known_warp
    gam = fs.optimum_reparam(q1, t, q2, method="DP")
    assert np.array_equal(gam, fs.optimum_reparam(q1, t, q2, method="DP", scl=3))
    gam1 = fs.optimum_reparam(q1, t, q2, method="DP", scl=1)
    assert gam1.shape == gam.shape
    assert np.all(np.diff(gam1) >= 0)
    with pytest.raises(ValueError):
        fs.optimum_reparam(q1, t, q2, method="DP", scl=0)


@pytest.mark.parametrize("method", ["DP", "DP2"])
def test_reparam_dp_accepts_noncontiguous_time(method):
    pytest.importorskip("optimum_reparam_N")
    pytest.importorskip("optimum_reparamN2")
    t, q1, q2 = _gaussian_bump_srsfs()
    # a column slice is a strided view, not C-contiguous
    time = np.column_stack((t, t))[:, 0]
    assert not time.flags.c_contiguous
    gam = fs.optimum_reparam(q1, time, q2, method=method)
    np.testing.assert_array_equal(
        gam, fs.optimum_reparam(q1, t, q2, method=method)
    )


# ---------------------------------------------------------------------------
# optimum_reparam_pair
# ---------------------------------------------------------------------------


def test_optimum_reparam_pair(timet):
    pytest.importorskip("optimum_reparamN2")
    M = timet.size
    qa = fs.f_to_srsf(np.sin(2 * np.pi * timet), timet)
    qb = fs.f_to_srsf(np.cos(2 * np.pi * timet), timet)
    q = np.column_stack((qa, qb))
    q1 = fs.f_to_srsf(np.sin(2 * np.pi * timet**1.3), timet)
    q2 = fs.f_to_srsf(np.cos(2 * np.pi * timet**1.3), timet)

    # aligning a pair to itself gives the identity
    gamid = fs.optimum_reparam_pair(q, timet, qa, qb)
    np.testing.assert_allclose(gamid, timet, atol=1e-10)

    gam = fs.optimum_reparam_pair(q, timet, q1, q2)
    assert gam.shape == (M,)
    assert np.all(np.diff(gam) >= -1e-12)  # monotone

    # the batched branch must agree column by column with the single one
    Q1 = np.column_stack((q1, q1))
    Q2 = np.column_stack((q2, q2))
    gamN = fs.optimum_reparam_pair(q, timet, Q1, Q2)
    assert gamN.shape == (M, 2)
    np.testing.assert_allclose(gamN[:, 0], gam)
    np.testing.assert_allclose(gamN[:, 1], gam)

    with pytest.raises(ValueError):
        fs.optimum_reparam_pair(qa, timet, q1, q2)
    with pytest.raises(ValueError):
        fs.optimum_reparam_pair(q, timet, q1, Q2)


# ---------------------------------------------------------------------------
# SRSF transform round-trip
# ---------------------------------------------------------------------------


def test_f_to_srsf_round_trip(sine_signal, timet):
    q1 = fs.f_to_srsf(sine_signal, timet)
    f1a = fs.srsf_to_f(q1, timet, sine_signal[0])
    np.testing.assert_allclose(f1a, sine_signal, atol=1e-6)


def test_f_to_srsf_round_trip_oscillatory():
    t = np.linspace(0, 1, 401)
    for f in (
        np.sin(2 * np.pi * 10 * t),
        np.exp(-200 * (t - 0.5) ** 2),
        t**3 * np.sin(40 * t),
    ):
        q = fs.f_to_srsf(f, t)
        frec = fs.srsf_to_f(q, t, f[0])
        assert np.abs(frec - f).max() / np.ptp(f) < 1e-4


def test_f_to_srsf_round_trip_converges():
    err = []
    for n in (101, 201):
        t = np.linspace(0, 1, n)
        f = np.sin(2 * np.pi * 5 * t)
        err.append(np.abs(fs.srsf_to_f(fs.f_to_srsf(f, t), t, f[0]) - f).max())
    assert err[0] / err[1] > 8


def test_gradient_spline_matches_univariate_spline():
    from scipy.interpolate import UnivariateSpline

    t = np.linspace(0, 1, 101)
    f = np.column_stack([np.sin(2 * np.pi * t), t**2 + np.cos(5 * t)])
    f0, g, g2 = fs.utility_functions.gradient_spline(t, f)
    for k in range(f.shape[1]):
        sp = UnivariateSpline(t, f[:, k], s=0)
        np.testing.assert_allclose(f0[:, k], sp(t), atol=1e-8)
        np.testing.assert_allclose(g[:, k], sp(t, 1), atol=1e-6)
        np.testing.assert_allclose(g2[:, k], sp(t, 2), atol=1e-4)
    # 1-D input gives 1-D output
    f0_1, g_1, g2_1 = fs.utility_functions.gradient_spline(t, f[:, 0])
    assert g_1.shape == t.shape
    np.testing.assert_allclose(g_1, g[:, 0], atol=1e-10)


def test_gradient_spline_smooth_removes_noise():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 201)
    clean = np.sin(2 * np.pi * t)
    f = np.column_stack([clean, clean]) + 0.02 * rng.standard_normal((201, 2))
    f0, g, g2 = fs.utility_functions.gradient_spline(t, f, smooth=True)
    assert f0.shape == g.shape == g2.shape == f.shape
    # smoothing spline gives a far less rough derivative than interpolation
    _, g_interp, _ = fs.utility_functions.gradient_spline(t, f)
    assert np.abs(np.diff(g[:, 0])).sum() < 0.1 * np.abs(np.diff(g_interp[:, 0])).sum()
    # 1-D input matches the corresponding column
    f0_1, g_1, g2_1 = fs.utility_functions.gradient_spline(t, f[:, 0], smooth=True)
    assert g_1.shape == t.shape
    np.testing.assert_allclose(g_1, g[:, 0], atol=1e-10)


def test_srsf_to_f_starts_at_f0():
    t = np.linspace(0, 1, 101)
    f = fs.srsf_to_f(np.ones(101), t, 2.0)
    assert f[0] == pytest.approx(2.0)
    assert f[-1] == pytest.approx(3.0, abs=1e-10)


def test_warp_f_gamma_identity(sine_signal, timet):
    pytest.importorskip("optimum_reparamN2")
    gam = fs.optimum_reparam(sine_signal, timet, sine_signal)
    warped = fs.warp_f_gamma(timet, sine_signal, gam)
    assert sum(sine_signal - warped) == pytest.approx(0, abs=1e-6)


def test_warp_q_gamma_identity(sine_signal, timet, identity_gamma):
    warped = fs.warp_q_gamma(timet, sine_signal, identity_gamma)
    np.testing.assert_allclose(warped, sine_signal, atol=1e-6)


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------


def test_elastic_distance_self_is_zero(sine_signal, timet):
    pytest.importorskip("optimum_reparamN2")
    da, dp = fs.elastic_distance(sine_signal, sine_signal, timet)
    assert da <= 1e-10
    assert dp <= 1e-10


def test_innerprod_q_of_self_is_positive(sine_signal, timet):
    val = fs.innerprod_q(timet, sine_signal, sine_signal)
    assert val > 0
    # inner product with a scaled copy scales linearly
    assert fs.innerprod_q(timet, sine_signal, 2 * sine_signal) == pytest.approx(
        2 * val
    )


# ---------------------------------------------------------------------------
# Warping-function utilities
# ---------------------------------------------------------------------------


def test_invert_gamma_of_identity_is_identity(identity_gamma):
    gami = fs.invertGamma(identity_gamma)
    np.testing.assert_allclose(gami, identity_gamma, atol=1e-10)


def test_invert_gamma_is_involutive():
    # a genuinely nonlinear, monotone gamma on [0, 1]
    t = np.linspace(0, 1, 101)
    gam = t**2
    gam = (gam - gam[0]) / (gam[-1] - gam[0])
    gam_ii = fs.invertGamma(fs.invertGamma(gam))
    np.testing.assert_allclose(gam_ii, gam, atol=2e-2)


def test_invert_gamma_pchip_is_accurate_on_a_smooth_warp():
    # invertGamma interpolates with a shape-preserving cubic (pchip), as
    # MATLAB's invertGamma, so a smooth warp is inverted far more accurately
    # than the linear interpolation it replaced
    t = np.linspace(0, 1, 101)
    gam = t**2  # exact inverse is sqrt(t)
    gami = fs.invertGamma(gam)
    linear = interp1d(gam, t)(t)
    linear = (linear - linear[0]) / (linear[-1] - linear[0])
    err_pchip = np.abs(gami - np.sqrt(t)).max()
    err_linear = np.abs(linear - np.sqrt(t)).max()
    assert err_pchip < 1e-5
    assert err_pchip < err_linear / 50


def test_invert_gamma_merges_repeated_values():
    # a warp with a flat piece repeats values of gam; they are merged, taking
    # the mean of their x values, so the interpolation has distinct abscissae
    t = np.linspace(0, 1, 101)
    gam = np.clip((t - 0.2) / 0.6, 0, 1)
    gami = fs.invertGamma(gam)
    assert np.all(np.isfinite(gami))
    assert gami[0] == pytest.approx(0.0, abs=1e-12)
    assert gami[-1] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(gami) >= -1e-12)


def test_sqrt_mean_of_identities_is_identity():
    M, N = 101, 5
    gam = np.tile(np.linspace(0, 1, M), (N, 1)).T  # (M, N) identities
    # SqrtMean returns (mu, gam_mu, psi, vec); gam_mu is the mean warping fn
    mu, gam_mu, psi, vec = fs.SqrtMean(gam)
    np.testing.assert_allclose(gam_mu, np.linspace(0, 1, M), atol=1e-6)


def test_sqrt_mean_inverse_of_identities_is_identity():
    M, N = 101, 5
    gam = np.tile(np.linspace(0, 1, M), (N, 1)).T
    gamI = fs.SqrtMeanInverse(gam)
    np.testing.assert_allclose(gamI, np.linspace(0, 1, M), atol=1e-6)


def test_rgam_shape_and_endpoints():
    N, num = 101, 4
    gam = fs.rgam(N, sigma=0.1, num=num)
    assert gam.shape == (N, num)
    # each random warping function is a diffeomorphism of [0, 1]
    np.testing.assert_allclose(gam[0, :], 0, atol=1e-8)
    np.testing.assert_allclose(gam[-1, :], 1, atol=1e-8)
    assert np.all(np.diff(gam, axis=0) >= -1e-8)


def test_rgam_draws_a_tangent_vector_at_the_identity():
    # rgam builds v from two Fourier terms with no constant term, so v is a
    # tangent vector at psi = 1: exp_map then gives a unit-norm psi and
    # cumtrapz(psi^2) already reaches 1, making the rescaling a no-op
    N, num = 101, 50
    time = np.linspace(0, 1, N)
    np.random.seed(0)
    gam = fs.rgam(N, sigma=0.3, num=num)
    for k in range(num):
        psi = np.sqrt(np.gradient(gam[:, k], time[1] - time[0]))
        # unit L2 norm to the accuracy of the trapezoid rule on the grid
        assert fs.geometry.inner_product(psi, psi) == pytest.approx(1.0, abs=1e-3)


def test_rgam_mu_gam_projects_onto_the_tangent_space_at_the_mean():
    # with mu_gam the warps are centred on it: the Karcher mean of a large
    # sample returns mu_gam, and the deviation shrinks with the sample size
    N = 101
    np.random.seed(1)
    mu_gam = fs.rgam(N, sigma=0.2, num=1)[:, 0]
    gam = fs.rgam(N, sigma=0.1, num=400, mu_gam=mu_gam)
    assert gam.shape == (N, 400)
    np.testing.assert_allclose(gam[0, :], 0, atol=1e-8)
    np.testing.assert_allclose(gam[-1, :], 1, atol=1e-8)
    assert np.all(np.diff(gam, axis=0) >= -1e-8)
    gam_mu = fs.SqrtMean(gam)[1]
    np.testing.assert_allclose(gam_mu, mu_gam, atol=2e-2)


def test_cumtrapzmid_matches_plain_from_start():
    x = np.linspace(0, 1, 101)
    y = np.ones_like(x)
    fa = fs.cumtrapzmid(x, y, c=0.0, mid=50)
    # integrating a constant 1 gives a line through the midpoint value
    assert fa[50] == pytest.approx(fa[49], abs=1e-2)
    assert np.all(np.diff(fa[50:]) >= -1e-9)


def test_smooth_data_is_deterministic():
    M = 101
    q = np.zeros((M, 1))
    q[:, 0] = np.sin(np.linspace(0, 2 * np.pi, M))
    a = fs.smooth_data(q, 1)
    b = fs.smooth_data(q, 1)
    np.testing.assert_array_equal(a, b)
