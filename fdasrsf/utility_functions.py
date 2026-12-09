"""
Utility functions for SRSF Manipulations

moduleauthor:: J. Derek Tucker <jdtuck@sandia.gov>

"""

from scipy.interpolate import UnivariateSpline, CubicSpline, interp1d
from scipy.interpolate import PchipInterpolator
from scipy.integrate import trapezoid, cumulative_trapezoid
from scipy.linalg import norm, svd, cholesky, inv, pinv
from scipy.stats.mstats import mquantiles
from scipy import special as sp
from numpy import zeros, interp, finfo, double, sqrt, diff, linspace
from numpy import arccos, arctan2, sin, cos, arange, ascontiguousarray, round
from numpy import ones, real, pi, cumsum, fabs, cov, diagflat, inner
from numpy import gradient, column_stack, append, mean, hstack, median
from numpy import insert, vectorize, ceil, mod, array, percentile, dot
from numpy import exp, argmax, abs, sign, take, reshape, newaxis, asarray
from numpy import unique, bincount, argsort
from joblib import Parallel, delayed
import numpy.random as rn
import optimum_reparamN2 as orN2
import optimum_reparam_N as orN
import cbayesian as bay
import fdasrsf.geometry as geo
from fdasrsf.rbfgs import rlbfgs
import sys


def smooth_data(f, sparam=25):
    """
    This function smooths a collection of functions using a box filter

    :param f: numpy ndarray of shape (M,N) of M functions with N samples
    :param sparam: Number of times to run box filter (default = 25)

    :rtype: numpy ndarray
    :return f: smoothed functions functions

    """
    M = f.shape[0]
    N = f.shape[1]

    fo = f.copy()
    for k in range(0, sparam):
        for r in range(0, N):
            fo[1: (M - 2), r] = (
                fo[0: (M - 3), r] + 2 * fo[1: (M - 2), r] + fo[2: (M - 1), r]
            ) / 4
    return fo


def gradient_spline(time, f, smooth=False):
    """
    This function takes the gradient of f using an interpolating cubic spline
    (default) or a smoothing spline

    :param time: vector of size N describing the sample points
    :param f: numpy ndarray of shape (M,N) of M functions with N samples
    :param smooth: use a smoothing spline instead of interpolating (default = F)

    :rtype: tuple of numpy ndarray
    :return f0: smoothed functions functions
    :return g: first derivative of each function
    :return g2: second derivative of each function

    """
    if not smooth:
        # interpolating cubic spline (not-a-knot ends), all columns in one call
        cs = CubicSpline(time, f, axis=0)
        return cs(time), cs(time, 1), cs(time, 2)

    M = f.shape[0]

    if f.ndim > 1:
        N = f.shape[1]
        f0 = zeros((M, N))
        g = zeros((M, N))
        g2 = zeros((M, N))
        for k in range(0, N):
            spar = time.shape[0] * (0.025 * fabs(f[:, k]).max()) ** 2
            tmp_spline = UnivariateSpline(time, f[:, k], s=spar)
            f0[:, k] = tmp_spline(time)
            g[:, k] = tmp_spline(time, 1)
            g2[:, k] = tmp_spline(time, 2)
    else:
        spar = time.shape[0] * (0.025 * fabs(f).max()) ** 2
        tmp_spline = UnivariateSpline(time, f, s=spar)
        f0 = tmp_spline(time)
        g = tmp_spline(time, 1)
        g2 = tmp_spline(time, 2)

    return f0, g, g2


def f_to_srsf(f, time, smooth=False):
    """
    converts f to a square-root slope function (SRSF)

    :param f: vector of size N samples
    :param time: vector of size N describing the sample points

    :rtype: vector
    :return q: srsf of f

    """
    eps = finfo(double).eps
    f0, g, g2 = gradient_spline(time, f, smooth)
    q = g / sqrt(fabs(g) + eps)
    return q


def srsf_to_f(q, time, f0=0.0):
    """
    converts q (srsf) to a function

    The integral is taken of the interpolating cubic spline of q|q|, which is
    the exact inverse of the spline derivative used in f_to_srsf (with
    smooth=False), so f -> q -> f is accurate to O(h^4) for smooth f.

    :param q: vector of size N samples of srsf
    :param time: vector of size N describing time sample points
    :param f0: initial value

    :rtype: vector
    :return f: function

    """
    integrand = q * fabs(q)
    F = CubicSpline(time, integrand, axis=0).antiderivative()(time)
    f = f0 + F - F[0]
    return f


def optimum_reparam(
    q1, time, q2, method="DP2", lam=0.0, penalty="l2psi", grid_dim=10, scl=3
):
    """
    calculates the warping to align srsf q2 to q1

    :param q1: vector of size N or array of NxM samples of first SRSF
    :param time: vector of size N describing the sample points
    :param q2: vector of size N or array of NxM samples samples of second SRSF
    :param method: method to apply optimization (default="DP2") options are
                   "DP","DP2","RBFGS","cRBFGS"
    :param lam: controls the amount of elasticity (default = 0.0)
    :param penalty: penalty type (default="l2psi") options are "roughness",
                    "l2gam", "l2psi", "geodesic" and "none". The penalty is
                    weighted by lam, so it has no effect when lam is 0.
                    "roughness" and "geodesic" are only available for the
                    "RBFGS" and "cRBFGS" methods, see below
    :param grid_dim: size of the grid, for the DP2 method and the DP2 start
                     of the RBFGS methods (default = 10, the 63 slopes the DP
                     method searches)
    :param scl: for the DP and RBFGS methods, the SRSFs are resampled scl
                times finer to evaluate the alignment cost; the warp stays on
                the grid time (default = 3, 1 turns the resampling off).  DP2
                integrates the linearly interpolated SRSFs exactly, so it does
                not use scl.  RBFGS and cRBFGS start from a DP2 warp on a
                coarse grid of at most 51 points (using grid_dim) and refine it
                on the SRSFs resampled linearly scl times finer

    :rtype: vector
    :return gam: describing the warping function used to align q2 with q1

    The dynamic programming solvers accumulate the penalty edge by edge along a
    piecewise-linear path, so they can only express a penalty that is the
    integral of a pointwise function of gammadot.  "l2gam" and "l2psi" are of
    that form and "none" is trivially so, but the other two are not:
    "roughness" is the integral of the squared second derivative of gamma,
    which is zero inside every edge and concentrates on the knots, and
    "geodesic" is a nonlinear function (an arccosine, squared) of a global
    integral.  Asking "DP" or "DP2" for either of them with a nonzero lam
    therefore raises a ValueError; use "RBFGS" or "cRBFGS", which implement all
    four.  With lam == 0 the penalty drops out of the cost altogether, so every
    penalty is accepted by every method.

    "l2psi" is the default because it is the penalty the DP solvers have always
    applied, under the name "roughness" up to and including 2.7.0.

    """

    # the solvers below handle exactly these combinations; any other would
    # fall through every branch and leave gam unset
    if (q1.ndim, q2.ndim) not in ((1, 1), (1, 2), (2, 2)):
        raise ValueError(
            "q1 and q2 must be 1-D and 1-D, 1-D and 2-D, or 2-D and 2-D, "
            "not %d-D and %d-D" % (q1.ndim, q2.ndim)
        )

    penalties = ("none", "roughness", "l2gam", "l2psi", "geodesic")
    if penalty not in penalties:
        raise ValueError("penalty must be one of " + ", ".join(penalties))

    # the RBFGS solvers have no "none" penalty, but a zero weight is the same
    # thing
    penalty_rbfgs = "roughness" if penalty == "none" else penalty
    lam_rbfgs = 0.0 if penalty == "none" else lam
    # the RBFGS solvers number their four penalties from 0, in the order they
    # appear in "penalties" above
    pen_rbfgs = penalties.index(penalty_rbfgs) - 1

    # the DP solvers number the penalties they can express 0 = none,
    # 1 = l2gam, 2 = l2psi (the DP_PEN_* constants in src/dp_penalty.h)
    dp_penalties = {"none": 0, "l2gam": 1, "l2psi": 2}
    if method in ("DP", "DP2"):
        if lam == 0:
            # the penalty is weighted by lam, so it makes no contribution and
            # any of them can be honoured by simply not applying one
            pen_dp = dp_penalties["none"]
        elif penalty in dp_penalties:
            pen_dp = dp_penalties[penalty]
        else:
            raise ValueError(
                'the "%s" penalty is not additive along a piecewise-linear '
                "warping and so has no counterpart in the %s solver; use "
                'method="RBFGS" or method="cRBFGS" for it, or one of the '
                "penalties %s" % (penalty, method, ", ".join(dp_penalties))
            )
        # the cython wrappers take time as a C-contiguous double vector, which
        # a column slice such as d[:, 0] is not
        time = ascontiguousarray(time, dtype=double)
    else:
        pen_dp = None

    if method == "DP":
        if q1.ndim == 1 and q2.ndim == 1:
            gam = orN.coptimum_reparam(
                ascontiguousarray(q1), time, ascontiguousarray(q2), lam, pen_dp,
                scl,
            )

        if q1.ndim == 1 and q2.ndim == 2:
            gam = orN.coptimum_reparam_N(
                ascontiguousarray(q1), time, ascontiguousarray(q2), lam, pen_dp,
                scl,
            )

        if q1.ndim == 2 and q2.ndim == 2:
            gam = orN.coptimum_reparam_N2(
                ascontiguousarray(q1), time, ascontiguousarray(q2), lam, pen_dp,
                scl,
            )
    elif method == "DP2":
        if q1.ndim == 1 and q2.ndim == 1:
            gam = orN2.coptimum_reparam(
                ascontiguousarray(q1),
                time,
                ascontiguousarray(q2),
                lam,
                grid_dim,
                pen_dp,
            )

        if q1.ndim == 1 and q2.ndim == 2:
            gam = orN2.coptimum_reparamN(
                ascontiguousarray(q1),
                time,
                ascontiguousarray(q2),
                lam,
                grid_dim,
                pen_dp,
            )

        if q1.ndim == 2 and q2.ndim == 2:
            gam = orN2.coptimum_reparamN2(
                ascontiguousarray(q1),
                time,
                ascontiguousarray(q2),
                lam,
                grid_dim,
                pen_dp,
            )
    elif method in ("RBFGS", "cRBFGS"):
        # the DP warp the RBFGS solvers start from can only honour the
        # penalties the DP solvers express; "l2psi" stands in for the others
        if lam == 0:
            pen_start = dp_penalties["none"]
        else:
            pen_start = dp_penalties.get(penalty, dp_penalties["l2psi"])

        def align(q1i, q2i):
            return _rbfgs_reparam(
                q1i, q2i, method, lam, lam_rbfgs, penalty_rbfgs, pen_rbfgs,
                pen_start, grid_dim, scl,
            )

        if q1.ndim == 1 and q2.ndim == 1:
            gam = align(q1, q2)

        if q1.ndim == 1 and q2.ndim == 2:
            gam = zeros(q2.shape)
            for i in range(0, q2.shape[1]):
                gam[:, i] = align(q1, q2[:, i])

        if q1.ndim == 2 and q2.ndim == 2:
            gam = zeros(q2.shape)
            for i in range(0, q2.shape[1]):
                gam[:, i] = align(q1[:, i], q2[:, i])
    else:
        raise Exception("Invalid Optimization Method")

    gam = (gam - gam.min()) / (gam.max() - gam.min())
    return gam


def _rbfgs_reparam(
    q1, q2, method, lam, lam_rbfgs, penalty_rbfgs, pen_rbfgs, pen_start,
    grid_dim, scl,
):
    """
    Align the SRSF q2 to q1 with the RBFGS solver ("RBFGS" for the python
    solver, "cRBFGS" for the compiled one), on a uniform grid of len(q1)
    points.

    As in Huang et al., "Riemannian optimization for registration of curves
    in elastic shape analysis": RBFGS descends from where it starts, so it
    starts from a DP2 warp on a coarse grid of at most 51 points, which is
    cheap, and refines that warp on q1 and q2 resampled linearly scl times
    finer, for at most 30 iterations.  On the original grid the trapezoid rule
    samples q2 only at the warped grid points, so where the warp is steep the
    solver could skip features of q2 and lower its cost without aligning them.
    The DP warp is piecewise linear, which a penalty can make costly to start
    from, so with lam > 0 it also starts from the identity and keeps the warp
    of lower cost.
    """
    M = q1.shape[0]
    t1 = linspace(0, 1, M)
    nc = min(M, 51)
    tc = linspace(0, 1, nc)
    q1c = ascontiguousarray(CubicSpline(t1, q1)(tc))
    q2c = ascontiguousarray(CubicSpline(t1, q2)(tc))
    gamc = orN2.coptimum_reparam(q1c, tc, q2c, lam, grid_dim, pen_start)

    tf = linspace(0, 1, (M - 1) * scl + 1)
    if abs(gamc - tc).max() < 1e-12:
        # start from the exact identity rather than its interpolation
        gam0 = None
    else:
        gam0 = interp(tf, tc, gamc)

    q1f = ascontiguousarray(interp(tf, t1, q1))
    q2f = ascontiguousarray(interp(tf, t1, q2))
    # lam is divided by scl to weigh the penalty as it would on t1
    lamf = lam_rbfgs / scl
    maxit = 30

    if method == "cRBFGS":
        import crbfgs as cr

        def solve(start):
            return cr.rlbfgs(
                q1f, q2f, tf, maxit, lamf, pen_rbfgs, gam0=start,
                return_info=True,
            )
    else:

        def solve(start):
            obj = rlbfgs(q1f, q2f, tf)
            obj.solve(maxit, lam=lamf, penalty=penalty_rbfgs, gam0=start)
            return obj.gammaOpt, [obj.iterations, obj.stopReason, obj.cost]

    gamf, info = solve(gam0)
    if lamf > 0:
        gami, infoi = solve(None)
        if infoi[2] < info[2]:
            gamf = gami

    # every scl-th point of tf is a point of t1
    return gamf[::scl]


def optimum_reparam_pair(q, time, q1, q2, lam=0.0):
    """
    calculates the warping to align srsf pair q1 and q2 to q

    The two SRSFs are aligned jointly, as one bivariate SRVF, so a single
    warping is returned for the pair rather than one per function.

    :param q: numpy ndarray of shape (N,2) holding the pair of SRSFs to align
              to, as columns
    :param time: vector of size N describing the sample points
    :param q1: vector of size N, or array of shape (N,M) of M such vectors,
               giving the first SRSF of the pair to align
    :param q2: vector of size N, or array of shape (N,M) of M such vectors,
               giving the second SRSF of the pair to align
    :param lam: controls the amount of elasticity (default = 0.0)

    :rtype: vector
    :return gam: describing the warping function that aligns the pair to q

    """
    q = ascontiguousarray(q)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError("q must be an (N,2) array holding the pair to align to")

    if q1.ndim == 1 and q2.ndim == 1:
        q_c = column_stack((q1, q2))
        gam = orN.coptimum_reparam_pair_q(q, time, ascontiguousarray(q_c), lam)
    elif q1.ndim == 2 and q2.ndim == 2:
        gam = orN.coptimum_reparam_N2_pair(
            q,
            time,
            ascontiguousarray(q1),
            ascontiguousarray(q2),
            lam,
        )
    else:
        raise ValueError("q1 and q2 must both be 1-D or both be 2-D")

    return gam


def distmat(f, f1, time, idx, method):
    N = f.shape[1]
    dp = zeros(N)
    da = zeros(N)
    for jj in range(N):
        Dy, Dx = elastic_distance(f[:, jj], f1, time, method)

        da[jj] = Dy
        dp[jj] = Dx

    return (da, dp)


def elastic_depth(f, time, method="DP2", lam=0.0, parallel=True):
    """
    calculates the elastic depth between functions in matrix f

    :param f: matrix of size MxN (M time points for N functions)
    :param time: vector of size M describing the sample points
    :param method: method to apply optimization (default="DP2")
                   options are "DP","DP2","RBFGS","cRBFGS"
    :param lam: controls the elasticity (default = 0.0)

    :rtype: scalar
    :return amp: amplitude depth
    :return phase: phase depth

    """

    obs, fns = f.shape

    amp_dist = zeros((fns, fns))
    phs_dist = zeros((fns, fns))

    if parallel:
        out = Parallel(n_jobs=-1)(
            delayed(distmat)(f, f[:, n], time, n, method) for n in range(fns)
        )
        for i in range(0, fns):
            amp_dist[i, :] = out[i][0]
            phs_dist[i, :] = out[i][1]
    else:
        for i in range(0, fns):
            amp_dist[i, :], phs_dist[i, :] = distmat(f, f[:, i], time, i,
                                                     method)

    amp_dist = amp_dist + amp_dist.T
    phs_dist = phs_dist + phs_dist.T

    amp = 1 / (1 + median(amp_dist, axis=0))
    phase = 1 / (1 + median(phs_dist, axis=0))
    phase = ((2 + pi) / pi) * (phase - 2 / (2 + pi))

    return amp, phase


def elastic_distance(
    f1, f2, time, method="DP2", lam=0.0, alpha=None, return_dt_only=True
):
    """ "
    calculates the distances between function, where f1 is aligned to
    f2. In other words calculates the elastic distances

    :param f1: vector of size N
    :param f2: vector of size N
    :param time: vector of size N describing the sample points
    :param method: method to apply optimization (default="DP2")
                   options are "DP","DP2","RBFGS","cRBFGS"
    :param lam: controls the elasticity (default = 0.0)
    :param alpha: makes alpha * dx + (1-alpha) * dy
    :param return_dt_only: returns only dt if alpha is set

    :rtype: scalar
    :return Dy: amplitude distance
    :return Dx: phase distance
    :return Dt: combined distance

    """
    q1 = f_to_srsf(f1, time)
    q2 = f_to_srsf(f2, time)

    gam = optimum_reparam(q1, time, q2, method, lam)
    qw = warp_q_gamma(time, q2, gam)

    Dy = sqrt(trapezoid((qw - q1) ** 2, time))
    M = time.shape[0]

    time1 = linspace(0, 1, M)
    psi = geo.gam_to_psi(gam, smooth=False)
    # arctan2 form of arccos(<psi,1>), accurate for small distances
    ip = trapezoid(psi, time1)
    Dx = arctan2(sqrt(trapezoid((psi - ip) ** 2, time1)), ip)

    if alpha is not None:
        Dt = alpha * Dx + (1 - alpha) * Dy
        if return_dt_only:
            return Dt
        else:
            return Dy, Dx, Dt
    else:
        return Dy, Dx


def invertGamma(gam):
    """
    finds the inverse of the diffeomorphism gamma

    :param gam: vector describing the warping function

    :rtype: vector
    :return gamI: inverse of gam

    """
    N = gam.size
    x = linspace(0, 1, N)
    # shape-preserving cubic (pchip), as MATLAB's invertGamma; repeated values
    # of gam (flat pieces) are merged, taking the mean of their x values
    gu, inv = unique(gam, return_inverse=True)
    if gu.size < N:
        xu = bincount(inv.ravel(), weights=x) / bincount(inv.ravel())
    else:
        xu = x[argsort(gam)]
    gamI = PchipInterpolator(gu, xu, extrapolate=True)(x)
    gamI = (gamI - gamI[0]) / (gamI[-1] - gamI[0])
    return gamI


def SqrtMeanInverse(gam):
    """
    finds the inverse of the mean of the set of the diffeomorphisms gamma

    :param gam: numpy ndarray of shape (M,N) of N warping functions
                with M samples

    :rtype: vector
    :return gamI: inverse of gam


    """
    (T, n) = gam.shape
    time = linspace(0, 1, T)
    binsize = mean(diff(time))
    psi = zeros((T, n))
    for k in range(0, n):
        psi[:, k] = sqrt(gradient(gam[:, k], binsize))

    # Find Direction
    mnpsi = psi.mean(axis=1)
    a = mnpsi.repeat(n)
    d1 = a.reshape(T, n)
    d = (psi - d1) ** 2
    dqq = sqrt(d.sum(axis=0))
    min_ind = dqq.argmin()
    mu = psi[:, min_ind]
    maxiter = 501
    lvm = zeros(maxiter)
    vec = zeros((T, n))
    stp = 0.3
    itr = 0

    for i in range(0, n):
        out, theta = geo.inv_exp_map(mu, psi[:, i])
        vec[:, i] = out

    vbar = vec.mean(axis=1)
    lvm[itr] = geo.L2norm(vbar)

    while (lvm[itr] > 0.00000001) and (itr < maxiter):
        mu = geo.exp_map(mu, stp * vbar)
        itr += 1
        for i in range(0, n):
            out, theta = geo.inv_exp_map(mu, psi[:, i])
            vec[:, i] = out

        vbar = vec.mean(axis=1)
        lvm[itr] = geo.L2norm(vbar)

    gam_mu = cumulative_trapezoid(mu * mu, time, initial=0)
    gam_mu = (gam_mu - gam_mu.min()) / (gam_mu.max() - gam_mu.min())
    gamI = invertGamma(gam_mu)
    return gamI


def SqrtMean(gam, parallel=False, cores=-1, smooth=False):
    """
    calculates the srsf of warping functions with corresponding shooting
    vectors

    :param gam: numpy ndarray of shape (M,N) of M warping functions
                with N samples
    :param parallel: run in parallel (default = F)
    :param cores: number of cores for parallel (default = -1 (all))
    :param smooth: take the derivative of a smoothing spline of each warping
                   function instead of the finite-difference gradient
                   (default = F, as in MATLAB)

    :rtype: 2 numpy ndarray and vector
    :return mu: Karcher mean psi function
    :return gam_mu: vector of dim N which is the Karcher mean warping
                    function
    :return psi: numpy ndarray of shape (M,N) of M SRSF of the warping
                 functions
    :return vec: numpy ndarray of shape (M,N) of M shooting vectors

    """

    (T, n) = gam.shape
    time = linspace(0, 1, T)
    binsize = mean(diff(time))
    psi = zeros((T, n))
    for k in range(0, n):
        if smooth:
            tmp_spline = UnivariateSpline(time, gam[:, k], s=1e-4)
            g = tmp_spline(time, 1)
        else:
            g = gradient(gam[:, k], binsize)
        # clip negative slopes (numerical noise) as in MATLAB
        g[g < 0] = 0
        psi[:, k] = sqrt(g)

    # Find Direction
    mnpsi = psi.mean(axis=1)
    a = mnpsi.repeat(n)
    d1 = a.reshape(T, n)
    d = (psi - d1) ** 2
    dqq = sqrt(d.sum(axis=0))
    min_ind = dqq.argmin()
    mu = psi[:, min_ind]
    maxiter = 501
    lvm = zeros(maxiter)
    vec = zeros((T, n))
    stp = 0.3
    itr = 0

    if parallel:
        out = Parallel(n_jobs=cores)(
            delayed(inv_exp_map_sub)(mu, psi[:, i]) for i in range(n)
        )
        vec = array(out)
        vec = vec.transpose()
    else:
        for i in range(0, n):
            out, theta = geo.inv_exp_map(mu, psi[:, i])
            vec[:, i] = out

    vbar = vec.mean(axis=1)
    lvm[itr] = geo.L2norm(vbar)

    while (lvm[itr] > 0.00000001) and (itr < maxiter):
        mu = geo.exp_map(mu, stp * vbar)
        itr += 1
        if parallel:
            out = Parallel(n_jobs=cores)(
                delayed(inv_exp_map_sub)(mu, psi[:, i]) for i in range(n)
            )
            vec = array(out)
            vec = vec.transpose()
        else:
            for i in range(0, n):
                out, theta = geo.inv_exp_map(mu, psi[:, i])
                vec[:, i] = out

        vbar = vec.mean(axis=1)
        lvm[itr] = geo.L2norm(vbar)

    gam_mu = cumulative_trapezoid(mu * mu, time, initial=0)
    gam_mu = (gam_mu - gam_mu.min()) / (gam_mu.max() - gam_mu.min())

    return mu, gam_mu, psi, vec


def PsiMean(psi, parallel=False, cores=-1):
    """
   

    :param psi: numpy ndarray of shape (M,N) of M psi functions
                with N samples
    :param parallel: run in parallel (default = F)
    :param cores: number of cores for parallel (default = -1 (all))

    :rtype: 2 numpy ndarray and vector
    :return mu: Karcher mean psi function
    :return gam_mu: vector of dim N which is the Karcher mean warping
                    function
    :return psi: numpy ndarray of shape (M,N) of M SRSF of the warping
                 functions
    :return vec: numpy ndarray of shape (M,N) of M shooting vectors

    """

    (T, n) = psi.shape

    # Find Direction
    mnpsi = psi.mean(axis=1)
    a = mnpsi.repeat(n)
    d1 = a.reshape(T, n)
    d = (psi - d1) ** 2
    dqq = sqrt(d.sum(axis=0))
    min_ind = dqq.argmin()
    mu = psi[:, min_ind]
    maxiter = 501
    lvm = zeros(maxiter)
    vec = zeros((T, n))
    stp = 0.3
    itr = 0

    if parallel:
        out = Parallel(n_jobs=cores)(
            delayed(inv_exp_map_sub)(mu, psi[:, i]) for i in range(n)
        )
        vec = array(out)
        vec = vec.transpose()
    else:
        for i in range(0, n):
            out, theta = geo.inv_exp_map(mu, psi[:, i])
            vec[:, i] = out

    vbar = vec.mean(axis=1)
    lvm[itr] = geo.L2norm(vbar)

    while (lvm[itr] > 0.00000001) and (itr < maxiter):
        mu = geo.exp_map(mu, stp * vbar)
        itr += 1
        if parallel:
            out = Parallel(n_jobs=cores)(
                delayed(inv_exp_map_sub)(mu, psi[:, i]) for i in range(n)
            )
            vec = array(out)
            vec = vec.transpose()
        else:
            for i in range(0, n):
                out, theta = geo.inv_exp_map(mu, psi[:, i])
                vec[:, i] = out

        vbar = vec.mean(axis=1)
        lvm[itr] = geo.L2norm(vbar)

    return mu


def inv_exp_map_sub(mu, psi):
    out, theta = geo.inv_exp_map(mu, psi)
    return out


def SqrtMedian(gam):
    """
    calculates the median srsf of warping functions with corresponding
    shooting vectors

    :param gam: numpy ndarray of shape (M,N) of M warping functions
                with N samples

    :rtype: 2 numpy ndarray and vector
    :return gam_median: Karcher median warping function
    :return psi_meidan: vector of dim N which is the Karcher median srsf
                        function
    :return psi: numpy ndarray of shape (M,N) of M SRSF of the warping
                 functions
    :return vec: numpy ndarray of shape (M,N) of M shooting vectors

    """

    (T, n) = gam.shape
    time = linspace(0, 1, T)

    # Initialization
    psi_median = ones(T)
    r = 1
    stp = 0.3
    maxiter = 501
    vbar_norm = zeros(maxiter + 1)

    # compute psi function
    binsize = mean(diff(time))
    psi = zeros((T, n))
    v = zeros((T, n))
    vtil = zeros((T, n))
    d = zeros(n)
    dtil = zeros(n)
    for k in range(0, n):
        psi[:, k] = sqrt(gradient(gam[:, k], binsize))
        v[:, k], d[k] = geo.inv_exp_map(psi_median, psi[:, k])
        vtil[:, k] = v[:, k] / d[k]
        dtil[k] = 1 / d[k]

    vbar = vtil.sum(axis=1) * dtil.sum() ** (-1)
    vbar_norm[r] = geo.L2norm(vbar)

    # compute phase median by iterative algorithm
    while (vbar_norm[r] > 0.00000001) and (r < maxiter):
        psi_median = geo.exp_map(psi_median, stp * vbar)
        r += 1
        for k in range(0, n):
            v[:, k], tmp = geo.inv_exp_map(psi_median, psi[:, k])
            d[k] = arccos(geo.inner_product(psi_median, psi[:, k]))
            vtil[:, k] = v[:, k] / d[k]
            dtil[k] = 1 / d[k]

        vbar = vtil.sum(axis=1) * dtil.sum() ** (-1)
        vbar_norm[r] = geo.L2norm(vbar)

    vec = v
    gam_median = cumulative_trapezoid(psi_median**2, time, initial=0.0)
    gam_median = (gam_median - gam_median.min()) / (gam_median.max() - gam_median.min())

    return gam_median, psi_median, psi, vec


def cumtrapzmid(x, y, c, mid):
    """
    cumulative trapezoidal numerical integration taken from midpoint

    :param x: vector of size N describing the time samples
    :param y: vector of size N describing the function
    :param c: midpointtic
    :param mid: midpiont location

    :rtype: vector
    :return fa: cumulative integration

    """
    a = x.shape[0]

    # case < mid
    fa = zeros(a)
    tmpx = x[0:mid]
    tmpy = y[0:mid]
    tmp = c + cumulative_trapezoid(tmpy[::-1], tmpx[::-1], initial=0)
    fa[0:mid] = tmp[::-1]

    # case >= mid
    fa[mid:a] = c + cumulative_trapezoid(
        y[mid - 1: a - 1], x[mid - 1: a - 1], initial=0
    )

    return fa


def rgam(N, sigma, num, mu_gam=None):
    """
    Generates random warping functions

    :param N: length of warping function
    :param sigma: standard deviation of the Fourier coefficients
    :param num: number of warping functions
    :param mu_gam: mean warping function (default identity)
    :return: gam: numpy ndarray of warping functions

    """
    gam = zeros((N, num))

    time = linspace(0, 1, N)
    binsize = diff(time)
    binsize = binsize.mean()
    if mu_gam is None:
        mu = sqrt(gradient(time, binsize))
    else:
        mu = sqrt(gradient(mu_gam, binsize))

    omega = 2 * pi
    for k in range(0, num):
        # tangent vector at the identity: two Fourier terms and no constant
        # term, as MATLAB's rgam (a constant is not a tangent vector at psi=1)
        v = zeros(N)
        cnt = 1
        for l in range(2, 4):
            alpha_i = rn.normal(scale=sigma)

            # odd
            if l % 2 != 0:
                v = v + alpha_i * sqrt(2) * cos(cnt * omega * time)
                cnt += 1

            # even
            if l % 2 == 0:
                v = v + alpha_i * sqrt(2) * sin(cnt * omega * time)

        if mu_gam is not None:
            # project onto the tangent space at mu
            v = v - geo.inner_product(v, mu) / geo.inner_product(mu, mu) * mu
        psi = geo.exp_map(mu.ravel(), v.ravel())
        gam0 = cumulative_trapezoid(psi * psi, time, initial=0)
        gam[:, k] = (gam0 - gam0.min()) / (gam0.max() - gam0.min())

    return gam


def outlier_detection(q, time, mq, k=1.5):
    """
    calculates outlier's using geodesic distances of the SRSFs from the median

    :param q: numpy ndarray of N x M of M SRS functions with N samples
    :param time: vector of size N describing the sample points
    :param mq: median calculated using :func:`time_warping.srsf_align`
    :param k: cutoff threshold (default = 1.5)

    :return: q_outlier: outlier functions

    """
    N = q.shape[1]
    ds = zeros(N)
    for kk in range(0, N):
        ds[kk] = sqrt(trapezoid((mq - q[:, kk]) ** 2, time))

    quartile_range = mquantiles(ds)
    IQR = quartile_range[2] - quartile_range[0]

    thresh = quartile_range[2] + k * IQR

    ind = (ds > thresh).nonzero()

    q_outlier = q[:, ind]

    return q_outlier


def randomGamma(gam, num):
    """
    generates random warping functions

    :param gam: numpy ndarray of N x M of M of warping functions
    :param num: number of random functions

    :return: rgam: random warping functions

    """
    mu, gam_mu, psi, vec = SqrtMean(gam)
    K = cov(vec)

    U, s, V = svd(K)
    n = 5
    # rgam lives on the same T-point grid as gam
    TT = vec.shape[0]
    time = linspace(0, 1, TT)
    vm = vec.mean(axis=1)

    rgam = zeros((TT, num))
    for k in range(0, num):
        a = rn.standard_normal(n)
        v = zeros(vm.size)
        for i in range(0, n):
            v = v + a[i] * sqrt(s[i]) * U[:, i]

        vn = norm(v) / sqrt(TT)
        psi = cos(vn) * mu + sin(vn) * v / vn
        tmp = cumulative_trapezoid(psi * psi, time, initial=0)
        rgam[:, k] = (tmp - tmp[0]) / (tmp[-1] - tmp[0])

    return rgam


def update_progress(progress):
    """
    This function creates a progress bar

    :param progress: fraction of progress

    """
    barLength = 20  # Modify this to change the length of the progress bar
    status = ""
    if isinstance(progress, int):
        progress = float(progress)
    if not isinstance(progress, float):
        progress = 0
        status = "error: progress var must be float\r\n"
    if progress < 0:
        progress = 0
        status = "Halt...\r\n"
    if progress >= 1:
        progress = 1
        status = "Done...\r\n"
    block = int(round(barLength * progress))
    text = "\rPercent: [{0}] {1}% {2}".format(
        "#" * block + "-" * (barLength - block), progress * 100, status
    )
    sys.stdout.write(text)
    sys.stdout.flush()


def diffop(n, binsize=1):
    """
    Creates a second order differential operator

    :param n: dimension
    :param binsize: dx (default = 1)

    :rtype: numpy ndarray
    :return m: matrix describing differential operator

    """
    m = diagflat(ones(n - 1), k=1) + diagflat(ones(n - 1), k=-1) + diagflat(2 * ones(n))
    m = inner(m.transpose(), m)
    m[0, 0] = 6
    m[-1, -1] = 6
    m /= binsize**4.0

    return m


def geigen(Amat, Bmat, Cmat):
    """
    generalized eigenvalue problem of the form

    max tr L'AM / sqrt(tr L'BL tr M'CM) w.r.t. L and M

    :param Amat numpy ndarray of shape (M,N)
    :param Bmat numpy ndarray of shape (M,N)
    :param Bmat numpy ndarray of shape (M,N)

    :rtype: numpy ndarray
    :return values: eigenvalues
    :return Lmat: left eigenvectors
    :return Mmat: right eigenvectors

    """
    if Bmat.shape[0] != Bmat.shape[1]:
        print("BMAT is not square.\n")
        sys.exit(1)

    if Cmat.shape[0] != Cmat.shape[1]:
        print("CMAT is not square.\n")
        sys.exit(1)

    p = Bmat.shape[0]
    q = Cmat.shape[0]

    tmp = fabs(Bmat - Bmat.transpose())
    tmp1 = fabs(Bmat)
    if tmp.max() / tmp1.max() > 1e-10:
        print("BMAT not symmetric..\n")
        sys.exit(1)

    tmp = fabs(Cmat - Cmat.transpose())
    tmp1 = fabs(Cmat)
    if tmp.max() / tmp1.max() > 1e-10:
        print("CMAT not symmetric..\n")
        sys.exit(1)

    Bmat = (Bmat + Bmat.transpose()) / 2.0
    Cmat = (Cmat + Cmat.transpose()) / 2.0
    Bfac = cholesky(Bmat)
    Cfac = cholesky(Cmat)
    Bfacinv = inv(Bfac)
    Bfacinvt = Bfacinv.transpose()
    Cfacinv = inv(Cfac)
    Dmat = Bfacinvt.dot(Amat).dot(Cfacinv)
    if p >= q:
        u, d, vh = svd(Dmat)
        values = d
        Lmat = Bfacinv.dot(u)
        Mmat = Cfacinv.dot(vh)
    else:
        u, d, vh = svd(Dmat.transpose())
        values = d
        Lmat = Bfacinv.dot(u)
        Mmat = Cfacinv.dot(vh)

    return values, Lmat, Mmat


def innerprod_q(time, q1, q2):
    """
    calculates the innerproduct between two srsfs

    :param time vector descrbing time samples
    :param q1 vector of srsf 1
    :param q2 vector of srsf 2

    :rtype: scalar
    :return val: inner product value

    """
    val = trapezoid(q1 * q2, time)
    return val


def warp_q_gamma(time, q, gam):
    """
    warps a srsf q by gam

    :param time vector describing time samples
    :param q vector describing srsf
    :param gam vector describing warping function

    :rtype: numpy ndarray
    :return q_temp: warped srsf

    """
    M = gam.size
    gam_dev = gradient(gam, 1 / double(M - 1))
    tmp = interp((time[-1] - time[0]) * gam + time[0], time, q)

    q_temp = tmp * sqrt(gam_dev)

    return q_temp


def warp_f_gamma(time, f, gam):
    """
    warps a function f by gam

    :param time vector describing time samples
    :param q vector describing srsf
    :param gam vector describing warping function

    :rtype: numpy ndarray
    :return f_temp: warped srsf

    """
    f_temp = interp((time[-1] - time[0]) * gam + time[0], time, f)

    return f_temp


def f_K_fold(Nobs, K=5):
    """
    generates sample indices for K-fold cross validation

    :param Nobs number of observations
    :param K number of folds

    :rtype: numpy ndarray
    :return train: train indexes (Nobs*(K-1)/K X K)
    :return test: test indexes (Nobs*(1/K) X K)

    """
    rs = rn.uniform(size=Nobs)
    ids = rs.ravel().argsort()
    k = Nobs * arange(1, K) / K
    tmp = append(k.repeat(2), Nobs)
    tmp = insert(tmp, 0, 0)
    k = tmp.reshape((K, 2))
    k[:, 0] = k[:, 0] + 1
    k = k - 1
    train = zeros((Nobs * (K - 1) / K, K))
    test = zeros((Nobs * 1 / K, K))
    for ii in range(0, K):
        tf = vectorize(lambda x: x in arange(k[ii, 0], k[ii, 1] + 1))(arange(0, Nobs))
        train[:, ii] = ids[not tf]
        test[:, ii] = ids[tf]

    return train, test


def zero_crossing(Y, q, bt, time, y_max, y_min, gmax, gmin):
    """
    finds zero-crossing of optimal gamma, gam = s*gmax + (1-s)*gmin
    from elastic regression model

    :param Y: response
    :param q: predicitve function
    :param bt: basis function
    :param time: time samples
    :param y_max: maximum repsonse for warping function gmax
    :param y_min: minimum response for warping function gmin
    :param gmax: max warping function
    :param gmin: min warping fucntion

    :rtype: numpy array
    :return gamma: optimal warping function

    """
    # simple iterative method based on intermediate theorem
    max_itr = 100
    a = zeros(max_itr)
    a[0] = 1
    f = zeros(max_itr)
    f[0] = y_max - Y
    f[1] = y_min - Y
    mrp = f[0]
    mrn = f[1]
    mrp_ind = 0  # most recent positive index
    mrn_ind = 1  # most recent negative index

    for ii in range(2, max_itr):
        x1 = a[mrp_ind]
        x2 = a[mrn_ind]
        y1 = mrp
        y2 = mrn
        a[ii] = (x1 * y2 - x2 * y1) / float(y2 - y1)

        gam_m = a[ii] * gmax + (1 - a[ii]) * gmin
        qtmp = warp_q_gamma(time, q, gam_m)
        f[ii] = trapezoid(qtmp * bt, time) - Y

        if fabs(f[ii]) < 1e-5:
            break
        elif f[ii] > 0:
            mrp = f[ii]
            mrp_ind = ii
        else:
            mrn = f[ii]
            mrn_ind = ii

    gamma = a[ii] * gmax + (1 - a[ii]) * gmin

    return gamma


def resamplefunction(x, n):
    """
    resample function using n points

    :param x: functions
    :param n: number of points

    :rtype: numpy array
    :return xn: resampled function

    """
    T = x.shape[0]
    xn = interp(arange(0, n) / double(n - 1), arange(0, T) / double(T - 1), x)
    return xn


def basis_fourierd(f_domain, numBasis):
    result = zeros((f_domain.shape[0], 2 * numBasis))
    for i in range(0, 2 * numBasis):
        j = ceil(i / 2)
        if mod(i, 2) == 1:
            result[:, i] = 1 / sqrt(pi) * sin(2 * j * pi * f_domain)

        if mod(i, 2) == 0:
            result[:, i] = 1 / sqrt(pi) * cos(2 * j * pi * f_domain)

    out = {"x": f_domain, "matrix": result}

    return out


def basis_fourier(f_domain, numBasis, fourier_p):
    result = zeros((f_domain.shape[0], 2 * numBasis))
    for i in range(0, 2 * numBasis):
        j = ceil(i / 2)
        if mod(i, 2) == 1:
            result[:, i] = sqrt(2) * sin(2 * j * pi * f_domain / fourier_p)

        if mod(i, 2) == 0:
            result[:, i] = sqrt(2) * cos(2 * j * pi * f_domain / fourier_p)

    out = {"x": f_domain, "matrix": result}

    return out


def legendre(N, X):
    matrixReturn = zeros((N + 1, X.shape[0]))
    for i in enumerate(X):
        currValues = sp.lpmn(N, N, i[1])
        matrixReturn[:, i[0]] = array([j[N] for j in currValues[0]])
    return matrixReturn


def basis_legendre(f_domain, numBasis, fourier_p):
    result = zeros((f_domain.shape[0], 2 * numBasis))
    for i in range(0, 2 * numBasis):
        f_domain_scaled = 2 * (f_domain / fourier_p) - 1
        tmp = legendre(i + 1, f_domain_scaled)
        result[:, i] = tmp[0, :]

    out = {"x": f_domain, "matrix": result}

    return out


def exp2corr(sigma2, phi, ds):
    out = sigma2 * exp(-(ds**2) / (2 * phi**2))
    return out


def exp2corr2(phi, ds):
    out = exp(-(ds**2) / (2 * phi**2))
    return out


def statsFun(vec):
    a = percentile(vec, 100 * 0.025, axis=1)
    b = percentile(vec, 100 * 0.975, axis=1)
    out = column_stack((a, b))
    return out


def f_exp1(g):
    g = ascontiguousarray(g, dtype=double)
    out = bay.bcalcY(f_L2norm(g), g)
    return out


def f_L2norm(f):
    f = ascontiguousarray(f, dtype=double)
    x = linspace(0, 1, f.shape[0])
    out = bay.border_l2norm(x, f)
    return out


def f_basistofunction(f_domain, coefconst, coef, basis):
    if basis["matrix"].shape[1] < coef.shape[0]:
        raise Exception("In f_basistofunction, #coefficients exceeds # basis functions")

    result = dot(basis["matrix"], coef) + coefconst
    result = f_predictfunction(result, f_domain, 0)
    return result


def f_predictfunction(f, at, deriv):
    x = linspace(0, 1, f.shape[0])
    if deriv == 0:
        interp = interp1d(x, f, bounds_error=False, fill_value="extrapolate")
        result = interp(at)

    if deriv == 1:
        iterp = interp1d(x, f, bounds_error=False, fill_value="extrapolate")
        fmod = iterp(at)
        diffy1 = hstack((0, diff(fmod)))
        diffy2 = hstack((diff(fmod), 0))
        diffx1 = hstack((0, diff(at)))
        diffx2 = hstack((diff(at), 0))

        result = (diffy2 + diffy1) / (diffx2 + diffx1)

    return result


def f_psimean(x, y):
    rmy = y.mean(axis=1)
    result = rmy / f_L2norm(rmy)
    return result


def f_phiinv(psi):
    psi = ascontiguousarray(psi, dtype=double)
    f_domain = linspace(0, 1, psi.shape[0])
    result = insert(bay.bcuL2norm2(f_domain, psi), 0, 0)
    return result


def norm_gam(gam):
    gam = (gam - gam[0]) / (gam[-1] - gam[0])
    return gam


def mrdivide(a, b):
    c = dot(a, pinv(b))
    return c


def rlbfgs_dist(q1, q2):
    import crbfgs as cr

    q1 = q1.copy(order="C")
    q2 = q2.copy(order="C")
    d = cr.rlbfgs_dist(q1, q2)
    return d


def svd_flip(u, v, u_based_decision=True):
    """Sign correction to ensure deterministic output from SVD.

    Adjusts the columns of u and the rows of v such that the loadings in the
    columns in u that are largest in absolute value are always positive.

    If u_based_decision is False, then the same sign correction is applied to
    so that the rows in v that are largest in absolute value are always
    positive.

    Parameters
    ----------
    u : ndarray
        Parameters u and v are the output of `linalg.svd` or
        :func:`~sklearn.utils.extmath.randomized_svd`, with matching inner
        dimensions so one can compute `np.dot(u * s, v)`.

    v : ndarray
        Parameters u and v are the output of `linalg.svd` or
        :func:`~sklearn.utils.extmath.randomized_svd`, with matching inner
        dimensions so one can compute `np.dot(u * s, v)`. The input v should
        really be called vt to be consistent with scipy's output.

    u_based_decision : bool, default=True
        If True, use the columns of u as the basis for sign flipping.
        Otherwise, use the rows of v. The choice of which variable to base the
        decision on is generally algorithm dependent.

    Returns
    -------
    u_adjusted : ndarray
        Array u with adjusted columns and the same dimensions as u.

    v_adjusted : ndarray
        Array v with adjusted rows and the same dimensions as v.
    """

    if u_based_decision:
        # columns of u, rows of v, or equivalently rows of u.T and v
        max_abs_u_cols = argmax(abs(u.T), axis=1)
        shift = arange(u.T.shape[0])
        indices = max_abs_u_cols + shift * u.T.shape[1]
        signs = sign(take(reshape(u.T, (-1,)), indices, axis=0))
        u *= signs[newaxis, :]
        v *= signs[:, newaxis]
    else:
        # rows of v, columns of u
        max_abs_v_rows = argmax(abs(v), axis=1)
        shift = arange(v.shape[0])
        indices = max_abs_v_rows + shift * v.shape[1]
        signs = sign(take(reshape(v, (-1,)), indices))
        u *= signs[newaxis, :]
        v *= signs[:, newaxis]
    return u, v


def create_basismatrix(x, nbasis, norder=4):
    """
    Create Basis Matrix for a BSPLINE basis

    Evaluates a B-spline basis of nbasis functions of order norder on
    len(x) equally spaced points spanning the range of x.  The knot sequence
    is nbasis-norder+2 equally spaced breakpoints with norder-fold
    multiplicity at each end of the range.

    :param x: vector of argument values; only its range and length are used
    :param nbasis: number of basis functions
    :param norder: order of the B-splines, i.e. degree + 1
                   (default = 4, cubic)

    :rtype: numpy ndarray
    :return basismat: (len(x), nbasis) matrix of basis function values
    """
    from scipy.interpolate import BSpline

    x = asarray(x, dtype=double).ravel()
    nbasis = int(nbasis)
    norder = int(norder)
    nbreaks = nbasis - norder + 2
    if nbreaks < 2:
        raise Exception(
            "nbasis (%d) must be at least norder (%d)." % (nbasis, norder)
        )

    a = x.min()
    b = x.max()
    breaks = linspace(a, b, nbreaks)
    knots = hstack((append(ones(norder - 1) * a, breaks), ones(norder - 1) * b))
    xi = linspace(a, b, x.shape[0])
    basismat = BSpline.design_matrix(xi, knots, norder - 1, extrapolate=True)

    return asarray(basismat.todense())


def basis_bspline(f_domain, numBasis, df):
    """
    B-spline basis on f_domain

    :param f_domain: grid on which the basis is returned
    :param numBasis: number of basis functions
    :param df: order of the B-splines (degree + 1)

    :rtype: dict
    :return out: dict with the grid ("x") and the basis ("matrix")
    """
    out = {"x": f_domain, "matrix": create_basismatrix(f_domain, numBasis, df)}
    return out


def f_phi(gamma):
    """
    psi = sqrt(gamma') of a warping function, normalized to unit L2 norm

    :param gamma: vector describing the warping function on [0,1]

    :rtype: numpy ndarray
    :return psi: srsf of gamma
    """
    f_domain = linspace(0, 1, gamma.shape[0])
    k = f_predictfunction(gamma, f_domain, 1)
    k[k < 0] = 0
    result = sqrt(k)
    nrm = f_L2norm(result)
    if nrm >= 1.01 or nrm <= 0.99:
        result = result / nrm

    return result


def f_exp1inv(psi):
    """
    inverse exponential map at the identity of the Hilbert sphere of srsfs of
    warping functions, i.e. the shooting vector from psi = 1 to psi

    :param psi: vector describing the srsf of a warping function

    :rtype: numpy ndarray
    :return yy: shooting vector
    """
    x = linspace(0, 1, psi.shape[0])
    inner = round(trapezoid(psi, x), 10)

    if inner < 1.001 and inner >= 1:
        inner = 1.0
    if inner <= -1 and inner > -1.001:
        inner = -1.0
    if inner < -1 or inner > 1:
        print("exp1inv: can't calculate the acos of: %f" % inner)

    theta = arccos(inner)
    if theta == 0:
        return zeros(psi.shape[0])

    yy = theta / sin(theta) * (psi - inner)

    return yy
