#!/usr/bin/env python3
"""Apache Commons Math's Levenberg-Marquardt, translated line by line.

SNT fits its Sholl polynomial through `PolynomialCurveFitter`, which runs
`LevenbergMarquardtOptimizer` with its default settings from a start of
all zeros. That optimizer is Apache's translation of MINPACK's lmder, and
this is a translation of theirs.

Why not scipy's `method='lm'`, which also wraps MINPACK: it agrees on the
degree chosen but not on the coefficients, and at the degrees this search
reaches -- twenty and above, over a few microns of radius -- the
Vandermonde is ill-conditioned enough that a small difference in where
the iteration stops moves the figures drawn from the fit by several per
cent. The two differ in their column scaling and in the detail of the
convergence tests, and neither difference is reachable through scipy's
interface.

Translated rather than approximated, from:
  commons-math/.../fitting/leastsquares/LevenbergMarquardtOptimizer.java

Variable names follow the Java so the two can be read side by side.
"""

import math

import numpy as np

EPSILON = 2.220446049250313e-16
TWO_EPS = 2 * EPSILON
SAFE_MIN = 2.2250738585072014e-308


class _Internal(object):
    __slots__ = ('wj', 'permutation', 'rank', 'diagR', 'jacNorm', 'beta')

    def __init__(self, wj, permutation, rank, diagR, jacNorm, beta):
        self.wj = wj
        self.permutation = permutation
        self.rank = rank
        self.diagR = diagR
        self.jacNorm = jacNorm
        self.beta = beta


class ConvergenceFailure(Exception):
    """What Apache throws, and SNT catches to discard a degree."""


def _qr_decomposition(jacobian, solved_cols, qr_ranking_threshold):
    """Householder QR with column pivoting, on the NEGATED jacobian.

    The negation is Apache's own: its code assumes the weighted jacobian
    is -(W^(1/2) J).
    """
    wj = (-1.0 * np.asarray(jacobian, dtype=np.float64)).tolist()
    nR = len(wj)
    nC = len(wj[0])

    permutation = list(range(nC))
    diagR = [0.0] * nC
    jacNorm = [0.0] * nC
    beta = [0.0] * nC

    for k in range(nC):
        norm2 = 0.0
        for i in range(nR):
            akk = wj[i][k]
            norm2 += akk * akk
        jacNorm[k] = math.sqrt(norm2)

    for k in range(nC):
        next_column = -1
        ak2 = float('-inf')
        for i in range(k, nC):
            norm2 = 0.0
            for j in range(k, nR):
                aki = wj[j][permutation[i]]
                norm2 += aki * aki
            if math.isinf(norm2) or math.isnan(norm2):
                raise ConvergenceFailure("QR decomposition failed")
            if norm2 > ak2:
                next_column = i
                ak2 = norm2
        if ak2 <= qr_ranking_threshold:
            return _Internal(wj, permutation, k, diagR, jacNorm, beta)
        pk = permutation[next_column]
        permutation[next_column] = permutation[k]
        permutation[k] = pk

        akk = wj[k][pk]
        alpha = -math.sqrt(ak2) if akk > 0 else math.sqrt(ak2)
        betak = 1.0 / (ak2 - akk * alpha)
        beta[pk] = betak

        diagR[pk] = alpha
        wj[k][pk] -= alpha

        for dk in range(nC - 1 - k, 0, -1):
            gamma = 0.0
            for j in range(k, nR):
                gamma += wj[j][pk] * wj[j][permutation[k + dk]]
            gamma *= betak
            for j in range(k, nR):
                wj[j][permutation[k + dk]] -= gamma * wj[j][pk]

    return _Internal(wj, permutation, solved_cols, diagR, jacNorm, beta)


def _q_ty(y, data):
    wj, permutation, beta = data.wj, data.permutation, data.beta
    nR = len(wj)
    nC = len(wj[0])
    for k in range(nC):
        pk = permutation[k]
        gamma = 0.0
        for i in range(k, nR):
            gamma += wj[i][pk] * y[i]
        gamma *= beta[pk]
        for i in range(k, nR):
            y[i] -= gamma * wj[i][pk]


def _determine_lm_direction(qy, diag, lm_diag, data, solved_cols, work, lm_dir):
    """MINPACK's qrsolv: solve a*x = b and d*x = 0 in least squares."""
    permutation, wj, diagR = data.permutation, data.wj, data.diagR

    for j in range(solved_cols):
        pj = permutation[j]
        for i in range(j + 1, solved_cols):
            wj[i][pj] = wj[j][permutation[i]]
        lm_dir[j] = diagR[pj]
        work[j] = qy[j]

    for j in range(solved_cols):
        pj = permutation[j]
        dpj = diag[pj]
        if dpj != 0:
            for i in range(j + 1, len(lm_diag)):
                lm_diag[i] = 0.0
        lm_diag[j] = dpj

        qtbpj = 0.0
        for k in range(j, solved_cols):
            pk = permutation[k]
            if lm_diag[k] != 0:
                rkk = wj[k][pk]
                if abs(rkk) < abs(lm_diag[k]):
                    cotan = rkk / lm_diag[k]
                    sin = 1.0 / math.sqrt(1.0 + cotan * cotan)
                    cos = sin * cotan
                else:
                    tan = lm_diag[k] / rkk
                    cos = 1.0 / math.sqrt(1.0 + tan * tan)
                    sin = cos * tan
                wj[k][pk] = cos * rkk + sin * lm_diag[k]
                temp = cos * work[k] + sin * qtbpj
                qtbpj = -sin * work[k] + cos * qtbpj
                work[k] = temp
                for i in range(k + 1, solved_cols):
                    rik = wj[i][pk]
                    temp2 = cos * rik + sin * lm_diag[i]
                    lm_diag[i] = -sin * rik + cos * lm_diag[i]
                    wj[i][pk] = temp2

        lm_diag[j] = wj[j][permutation[j]]
        wj[j][permutation[j]] = lm_dir[j]

    n_sing = solved_cols
    for j in range(solved_cols):
        if lm_diag[j] == 0 and n_sing == solved_cols:
            n_sing = j
        if n_sing < solved_cols:
            work[j] = 0.0
    if n_sing > 0:
        for j in range(n_sing - 1, -1, -1):
            pj = permutation[j]
            s = 0.0
            for i in range(j + 1, n_sing):
                s += wj[i][pj] * work[i]
            work[j] = (work[j] - s) / lm_diag[j]

    for j in range(len(lm_dir)):
        lm_dir[permutation[j]] = work[j]


def _determine_lm_parameter(qy, delta, diag, data, solved_cols,
                            work1, work2, work3, lm_dir, lm_par):
    wj, permutation, rank, diagR = data.wj, data.permutation, data.rank, data.diagR
    nC = len(wj[0])

    for j in range(rank):
        lm_dir[permutation[j]] = qy[j]
    for j in range(rank, nC):
        lm_dir[permutation[j]] = 0.0
    for k in range(rank - 1, -1, -1):
        pk = permutation[k]
        ypk = lm_dir[pk] / diagR[pk]
        for i in range(k):
            lm_dir[permutation[i]] -= ypk * wj[i][pk]
        lm_dir[pk] = ypk

    dx_norm = 0.0
    for j in range(solved_cols):
        pj = permutation[j]
        s = diag[pj] * lm_dir[pj]
        work1[pj] = s
        dx_norm += s * s
    dx_norm = math.sqrt(dx_norm)
    fp = dx_norm - delta
    if fp <= 0.1 * delta:
        return 0.0

    parl = 0.0
    if rank == solved_cols:
        for j in range(solved_cols):
            pj = permutation[j]
            work1[pj] *= diag[pj] / dx_norm
        sum2 = 0.0
        for j in range(solved_cols):
            pj = permutation[j]
            s = 0.0
            for i in range(j):
                s += wj[i][pj] * work1[permutation[i]]
            s = (work1[pj] - s) / diagR[pj]
            work1[pj] = s
            sum2 += s * s
        parl = fp / (delta * sum2)

    sum2 = 0.0
    for j in range(solved_cols):
        pj = permutation[j]
        s = 0.0
        for i in range(j + 1):
            s += wj[i][pj] * qy[i]
        s /= diag[pj]
        sum2 += s * s
    g_norm = math.sqrt(sum2)
    paru = g_norm / delta
    if paru == 0:
        paru = SAFE_MIN / min(delta, 0.1)

    lm_par = min(paru, max(lm_par, parl))
    if lm_par == 0:
        lm_par = g_norm / dx_norm

    for _countdown in range(10, -1, -1):
        if lm_par == 0:
            lm_par = max(SAFE_MIN, 0.001 * paru)
        s_par = math.sqrt(lm_par)
        for j in range(solved_cols):
            pj = permutation[j]
            work1[pj] = s_par * diag[pj]
        _determine_lm_direction(qy, work1, work2, data, solved_cols,
                                work3, lm_dir)

        dx_norm = 0.0
        for j in range(solved_cols):
            pj = permutation[j]
            s = diag[pj] * lm_dir[pj]
            work3[pj] = s
            dx_norm += s * s
        dx_norm = math.sqrt(dx_norm)
        previous_fp = fp
        fp = dx_norm - delta

        if (abs(fp) <= 0.1 * delta
                or (parl == 0 and fp <= previous_fp and previous_fp < 0)):
            return lm_par

        for j in range(solved_cols):
            pj = permutation[j]
            work1[pj] = work3[pj] * diag[pj] / dx_norm
        for j in range(solved_cols):
            pj = permutation[j]
            work1[pj] /= work2[j]
            tmp = work1[pj]
            for i in range(j + 1, solved_cols):
                work1[permutation[i]] -= wj[i][pj] * tmp
        sum2 = 0.0
        for j in range(solved_cols):
            s = work1[permutation[j]]
            sum2 += s * s
        correction = fp / (delta * sum2)

        if fp > 0:
            parl = max(parl, lm_par)
        elif fp < 0:
            paru = min(paru, lm_par)

        lm_par = max(parl, lm_par + correction)

    return lm_par


def optimize(residual_fn, jacobian_fn, start,
             initial_step_bound_factor=100.0,
             cost_relative_tolerance=1e-10,
             par_relative_tolerance=1e-10,
             ortho_tolerance=1e-10,
             qr_ranking_threshold=SAFE_MIN,
             max_evaluations=1000000):
    """Run the optimizer. Returns the parameter vector it settles on.

    `residual_fn(p)` gives the residuals and `jacobian_fn(p)` the jacobian
    of the MODEL, both as Apache's LeastSquaresProblem supplies them. The
    defaults are the ones PolynomialCurveFitter uses.
    """
    current_point = list(np.asarray(start, dtype=np.float64))
    nC = len(current_point)
    current_residuals = list(np.asarray(residual_fn(np.array(current_point)),
                                        dtype=np.float64))
    nR = len(current_residuals)
    solved_cols = min(nR, nC)
    current_cost = math.sqrt(sum(r * r for r in current_residuals))

    lm_dir = [0.0] * nC
    lm_par = 0.0
    delta = 0.0
    x_norm = 0.0
    diag = [0.0] * nC
    old_x = [0.0] * nC
    work1 = [0.0] * nC
    work2 = [0.0] * nC
    work3 = [0.0] * nC

    first_iteration = True
    evaluations = 1

    while True:
        previous_point = list(current_point)
        previous_residuals = list(current_residuals)
        previous_cost_outer = current_cost

        data = _qr_decomposition(jacobian_fn(np.array(current_point)),
                                 solved_cols, qr_ranking_threshold)
        wj = data.wj
        permutation = data.permutation
        diagR = data.diagR
        jac_norm = data.jacNorm

        qtf = list(current_residuals)
        _q_ty(qtf, data)

        for k in range(solved_cols):
            pk = permutation[k]
            wj[k][pk] = diagR[pk]

        if first_iteration:
            x_norm = 0.0
            for k in range(nC):
                dk = jac_norm[k]
                if dk == 0:
                    dk = 1.0
                xk = dk * current_point[k]
                x_norm += xk * xk
                diag[k] = dk
            x_norm = math.sqrt(x_norm)
            delta = (initial_step_bound_factor if x_norm == 0
                     else initial_step_bound_factor * x_norm)

        max_cosine = 0.0
        if current_cost != 0:
            for j in range(solved_cols):
                pj = permutation[j]
                s = jac_norm[pj]
                if s != 0:
                    ssum = 0.0
                    for i in range(j + 1):
                        ssum += wj[i][pj] * qtf[i]
                    max_cosine = max(max_cosine,
                                     abs(ssum) / (s * current_cost))
        if max_cosine <= ortho_tolerance:
            return np.array(current_point)

        for j in range(nC):
            diag[j] = max(diag[j], jac_norm[j])

        ratio = 0.0
        while ratio < 1.0e-4:
            for j in range(solved_cols):
                pj = permutation[j]
                old_x[pj] = current_point[pj]
            previous_cost = current_cost
            old_res = list(current_residuals)

            lm_par = _determine_lm_parameter(qtf, delta, diag, data,
                                             solved_cols, work1, work2,
                                             work3, lm_dir, lm_par)

            lm_norm = 0.0
            for j in range(solved_cols):
                pj = permutation[j]
                lm_dir[pj] = -lm_dir[pj]
                current_point[pj] = old_x[pj] + lm_dir[pj]
                s = diag[pj] * lm_dir[pj]
                lm_norm += s * s
            lm_norm = math.sqrt(lm_norm)
            if first_iteration:
                delta = min(delta, lm_norm)

            evaluations += 1
            if evaluations > max_evaluations:
                raise ConvergenceFailure("too many evaluations")
            current_residuals = list(np.asarray(
                residual_fn(np.array(current_point)), dtype=np.float64))
            current_cost = math.sqrt(sum(r * r for r in current_residuals))

            act_red = -1.0
            if 0.1 * current_cost < previous_cost:
                r = current_cost / previous_cost
                act_red = 1.0 - r * r

            for j in range(solved_cols):
                pj = permutation[j]
                dir_j = lm_dir[pj]
                work1[j] = 0.0
                for i in range(j + 1):
                    work1[i] += wj[i][pj] * dir_j
            coeff1 = 0.0
            for j in range(solved_cols):
                coeff1 += work1[j] * work1[j]
            pc2 = previous_cost * previous_cost
            coeff1 /= pc2
            coeff2 = lm_par * lm_norm * lm_norm / pc2
            pre_red = coeff1 + 2 * coeff2
            dir_der = -(coeff1 + coeff2)

            ratio = 0.0 if pre_red == 0 else act_red / pre_red

            if ratio <= 0.25:
                tmp = (0.5 * dir_der / (dir_der + 0.5 * act_red)
                       if act_red < 0 else 0.5)
                if 0.1 * current_cost >= previous_cost or tmp < 0.1:
                    tmp = 0.1
                delta = tmp * min(delta, 10.0 * lm_norm)
                lm_par /= tmp
            elif lm_par == 0 or ratio >= 0.75:
                delta = 2 * lm_norm
                lm_par *= 0.5

            if ratio >= 1.0e-4:
                first_iteration = False
                x_norm = 0.0
                for k in range(nC):
                    xk = diag[k] * current_point[k]
                    x_norm += xk * xk
                x_norm = math.sqrt(x_norm)
            else:
                current_cost = previous_cost
                for j in range(solved_cols):
                    pj = permutation[j]
                    current_point[pj] = old_x[pj]
                current_residuals = old_res

            if ((abs(act_red) <= cost_relative_tolerance
                 and pre_red <= cost_relative_tolerance and ratio <= 2.0)
                    or delta <= par_relative_tolerance * x_norm):
                return np.array(current_point)

            if (abs(act_red) <= TWO_EPS and pre_red <= TWO_EPS
                    and ratio <= 2.0):
                raise ConvergenceFailure("cost tolerance too small")
            if delta <= TWO_EPS * x_norm:
                raise ConvergenceFailure("parameter tolerance too small")
            if max_cosine <= TWO_EPS:
                raise ConvergenceFailure("orthogonality tolerance too small")
