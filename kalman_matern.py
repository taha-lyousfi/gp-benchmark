"""GP exact en 1D par filtre de Kalman (représentation d'état des noyaux de Matérn).

Un GP de noyau Matérn nu = 1/2, 3/2 ou 5/2 en dimension 1 est exactement un processus
de Markov à 1, 2 ou 3 états (Hartikainen et Särkkä, 2010). Le filtre de Kalman puis le
lissage de Rauch-Tung-Striebel (RTS) donnent alors, en O(n) :
  - la log-vraisemblance marginale EXACTE (pas d'estimation stochastique) ;
  - les moyennes et variances prédictives EXACTES en tout point.
On s'en sert comme référence exacte à pleine taille (59 309 points) pour juger HiGP.

Même modèle que HiGP : y = f(x) + bruit, cov(f) = f2 * kappa_l, bruit de variance s.
"""
import numpy as np
from scipy.linalg import expm
from numba import njit


def matrices_etat(nu, l, f2):
    """Matrices (F, L, Pinf, H) du modèle d'état continu équivalent au noyau Matérn."""
    if nu == 0.5:
        lam = 1.0 / l
        F = np.array([[-lam]])
        Pinf = np.array([[f2]])
    elif nu == 1.5:
        lam = np.sqrt(3.0) / l
        F = np.array([[0.0, 1.0], [-lam**2, -2 * lam]])
        Pinf = np.diag([f2, lam**2 * f2])
    elif nu == 2.5:
        lam = np.sqrt(5.0) / l
        F = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-lam**3, -3 * lam**2, -3 * lam]])
        k = lam**2 * f2 / 3.0
        Pinf = np.array([[f2, 0.0, -k], [0.0, k, 0.0], [-k, 0.0, lam**4 * f2]])
    else:
        raise ValueError("nu doit valoir 0.5, 1.5 ou 2.5")
    H = np.zeros(F.shape[0]); H[0] = 1.0
    return F, Pinf, H


def discretiser(F, Pinf, dts):
    """A(dt) = exp(F dt) et Q(dt) = Pinf - A Pinf A^T, pour chaque écart dt distinct."""
    uniq, inv = np.unique(np.round(dts, 12), return_inverse=True)
    D = F.shape[0]
    A = np.empty((len(uniq), D, D)); Q = np.empty((len(uniq), D, D))
    for i, dt in enumerate(uniq):
        A[i] = expm(F * dt)
        Q[i] = Pinf - A[i] @ Pinf @ A[i].T
    return A, Q, inv


@njit(cache=True)
def _kalman_rts(y, obs, A, Q, idx, Pinf, H, s):
    n = y.shape[0]; D = Pinf.shape[0]
    mp = np.zeros((n, D)); Pp = np.zeros((n, D, D))
    mf = np.zeros((n, D)); Pf = np.zeros((n, D, D))
    m = np.zeros(D); P = Pinf.copy()
    nll = 0.0
    for k in range(n):
        if k > 0:
            Ak = A[idx[k]]
            m = Ak @ m
            P = Ak @ P @ Ak.T + Q[idx[k]]
        mp[k] = m; Pp[k] = P
        if obs[k]:
            v = y[k] - H @ m
            Sk = H @ P @ H + s
            K = (P @ H) / Sk
            m = m + K * v
            P = P - np.outer(K, K) * Sk
            nll += 0.5 * (np.log(2 * np.pi * Sk) + v * v / Sk)
        mf[k] = m; Pf[k] = P
    ms = mf.copy(); Ps = Pf.copy()
    for k in range(n - 2, -1, -1):
        Ak = A[idx[k + 1]]
        G = Pf[k] @ Ak.T @ np.linalg.inv(Pp[k + 1])
        ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    mu = np.zeros(n); var = np.zeros(n)
    for k in range(n):
        mu[k] = H @ ms[k]; var[k] = H @ Ps[k] @ H
    return nll, mu, var


@njit(cache=True)
def _kalman_nll(y, A, Q, idx, Pinf, H, s):
    n = y.shape[0]; D = Pinf.shape[0]
    m = np.zeros(D); P = Pinf.copy(); nll = 0.0
    for k in range(n):
        if k > 0:
            Ak = A[idx[k]]
            m = Ak @ m
            P = Ak @ P @ Ak.T + Q[idx[k]]
        v = y[k] - H @ m
        Sk = H @ P @ H + s
        K = (P @ H) / Sk
        m = m + K * v
        P = P - np.outer(K, K) * Sk
        nll += 0.5 * (np.log(2 * np.pi * Sk) + v * v / Sk)
    return nll


def nll_exacte(x, y, nu, l, f2, s):
    """-log p(y) exacte (somme sur les n points), x trié strictement croissant."""
    F, Pinf, H = matrices_etat(nu, l, f2)
    A, Q, inv = discretiser(F, Pinf, np.diff(x, prepend=x[0]))
    return _kalman_nll(np.asarray(y, float), A, Q, inv, Pinf, H, float(s))


def predire_exact(x_train, y_train, x_test, nu, l, f2, s):
    """Moyenne et écart-type prédictifs exacts aux points x_test (bruit inclus, comme HiGP)."""
    x_all = np.concatenate([x_train, x_test])
    obs = np.concatenate([np.ones(len(x_train), bool), np.zeros(len(x_test), bool)])
    y_all = np.concatenate([y_train, np.zeros(len(x_test))])
    o = np.argsort(x_all, kind="stable")
    xs, ys, obs_s = x_all[o], y_all[o], obs[o]
    F, Pinf, H = matrices_etat(nu, l, f2)
    A, Q, inv = discretiser(F, Pinf, np.diff(xs, prepend=xs[0]))
    nll, mu, var = _kalman_rts(ys, obs_s, A, Q, inv, Pinf, H, float(s))
    back = np.empty_like(o); back[o] = np.arange(len(o))
    pos = back[len(x_train):]
    return mu[pos], np.sqrt(var[pos] + s), nll
