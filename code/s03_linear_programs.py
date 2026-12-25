"""Linear programs of the paper. Rows of R are days, columns are assets (simple returns).

min_mad(R, rho):      most cylindrical vessel with capacity at least 1 + rho (Konno-Yamazaki)
fit_target(R, QT):    widest vessel of the target's shape that the portfolio dominates
krater(b, theta):     re-stacked slices of a benchmark with its foot widened
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, identity, eye, kron


def mad(x):
    return np.abs(x - x.mean()).mean()


def min_mad(R, rho, wmax=1.0):
    T, n = R.shape
    D = R - R.mean(0)
    # variables: w (n), u (T);  minimize mean(u),  u >= |D w|
    c = np.r_[np.zeros(n), np.ones(T) / T]
    A = np.block([[D, -np.eye(T)], [-D, -np.eye(T)], [-R.mean(0)[None], np.zeros((1, T))]])
    b = np.r_[np.zeros(2 * T), -rho]
    s = linprog(c, A, b, np.r_[np.ones(n), np.zeros(T)][None], [1],
                bounds=[(0, wmax)] * n + [(0, None)] * T, method="highs")
    if s.status:
        raise ValueError(s.message)
    return s.x[:n]


def krater(b, theta):
    q = np.sort(1 + np.asarray(b, float))
    m = np.median(q)
    return np.where(q < m, m + theta * (q - m), q)


def fit_target(R, QT, levels=None, wmax=1.0):
    """Minimize c subject to F_w(k/T) >= F_T(k/T) - c k/T at every level k."""
    T, n = R.shape
    A1, FT = 1 + R, np.cumsum(np.sort(QT)) / T
    ks = np.arange(1, T + 1) if levels is None else np.asarray(levels)
    K = len(ks)
    # variables: w (n), c, eta (K), s (K*T);  s >= eta_k - A w,  s >= 0
    top = hstack([-kron(np.ones((K, 1)), csr_matrix(A1)), csr_matrix((K * T, 1)),
                  kron(identity(K), np.ones((T, 1))), -eye(K * T)])
    # F_T - c k/T - (k/T) eta + mean(s) <= 0
    bot = hstack([csr_matrix((K, n)), csr_matrix(-(ks / T)[:, None]),
                  -csr_matrix(np.diag(ks / T)), kron(identity(K), np.ones((1, T)) / T)])
    cost = np.zeros(n + 1 + K + K * T); cost[n] = 1
    eq = np.zeros((1, len(cost))); eq[0, :n] = 1
    s = linprog(cost, vstack([top, bot]).tocsr(), np.r_[np.zeros(K * T), -FT[ks - 1]],
                csr_matrix(eq), [1],
                bounds=[(0, wmax)] * n + [(None, None)] * (1 + K) + [(0, None)] * (K * T), method="highs")
    if s.status:
        raise ValueError(s.message)
    return s.x[:n], s.x[n]


if __name__ == "__main__":  # checks on simulated data against a grid search
    rng = np.random.default_rng(7)
    f = rng.standard_t(4, 60)
    R = 0.01 * np.c_[f + 0.6 * rng.normal(size=60), 0.3 * f + rng.normal(size=60)] + 0.0005
    g = np.linspace(0, 1, 20001)
    P = R @ np.c_[g, 1 - g].T
    w = min_mad(R, -1)
    print("min MAD: LP", mad(R @ w), "grid", np.abs(P - P.mean(0)).mean(0).min())
    k = np.arange(1, 61)[:, None]
    for name, QT in [("krater", krater(R.mean(1), 0.5)), ("cylinder", np.ones(60))]:
        w, c = fit_target(R, QT)
        gap = ((np.cumsum(np.sort(QT))[:, None] - np.cumsum(np.sort(1 + P, 0), 0)) / k).max(0)
        print(name, "c: LP", c, "grid", gap.min(), "weights", w, g[gap.argmin()])
    print("maximin worst day", (1 + P).min(0).max(), "= 1 - c for the cylinder")
    # Propositions: Pietra, Gini, contributions, day order
    w = np.array([.4, .6]); A = 1 + R; p = A @ w; d = A - A.mean(0)
    pie = lambda x: mad(x) / 2 / x.mean()
    gini = lambda x: np.abs(x[:, None] - x).mean() / 2 / x.mean()
    s = w * A.mean(0) / p.mean()
    print("Pietra", pie(p), "<=", s @ [pie(a) for a in A.T], " Gini", gini(p), "<=", s @ [gini(a) for a in A.T])
    print("MAD contributions", (w * d * np.sign(p - p.mean())[:, None]).mean(0).sum(), mad(p))
    print("order", mad(p), "<=", mad(np.sort(A, 0) @ w), "<=", w @ [mad(a) for a in A.T])
