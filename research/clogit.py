"""Logit condicional (modelo de escolha de Bolton & Chapman / McFadden) para corridas.

Em cada corrida exatamente um corredor vence. A probabilidade do corredor i é
    p_i = exp(x_i·beta) / soma_j exp(x_j·beta),   j nos corredores da mesma corrida.
O ajuste é por máxima verossimilhança (BFGS com gradiente analítico), com regularização L2 opcional.
"""
import numpy as np
from scipy.optimize import minimize


def _softmax_by_race(u, r, n_races):
    m = np.zeros(n_races)
    np.maximum.at(m, r, u)
    e = np.exp(u - m[r])
    s = np.bincount(r, weights=e, minlength=n_races)
    return m, e, s


def fit_clogit(X, rid, win, l2=0.0):
    """Ajusta o modelo.

    X: matriz (corredores x variáveis); rid: id da corrida de cada linha; win: 1 se venceu.
    Retorna (beta, erro-padrão, log-verossimilhança).
    """
    _, r = np.unique(rid, return_inverse=True)
    n_races = r.max() + 1
    k = X.shape[1]

    def nll(beta):
        u = X @ beta
        m, e, s = _softmax_by_race(u, r, n_races)
        ll = (win * (u - m[r])).sum() - np.log(s).sum()
        p = e / s[r]
        g = X.T @ (win - p)
        return -ll + l2 * (beta @ beta), -g + 2 * l2 * beta

    res = minimize(nll, np.zeros(k), jac=True, method="BFGS", options={"maxiter": 500})
    beta = res.x
    # Informação de Fisher: soma por corrida de X'(diag p - p p')X
    _, e, s = _softmax_by_race(X @ beta, r, n_races)
    p = e / s[r]
    H = (X * p[:, None]).T @ X
    Xbar = np.zeros((n_races, k))
    for j in range(k):
        Xbar[:, j] = np.bincount(r, weights=p * X[:, j], minlength=n_races)
    H -= Xbar.T @ Xbar
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return beta, se, -res.fun


def predict_clogit(X, rid, beta):
    """Probabilidade de vitória de cada corredor, normalizada dentro da corrida."""
    _, r = np.unique(rid, return_inverse=True)
    _, e, s = _softmax_by_race(X @ beta, r, r.max() + 1)
    return e / s[r]
