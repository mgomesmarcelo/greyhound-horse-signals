"""Mineração de recortes de BACK: a grade de filtros e a avaliação H1 -> H2 (usado pelos scripts 09 e 10).

Cada recorte é uma combinação de faixa de BSP x rank do forecast x faixa de value_ratio x nº de
corredores, opcionalmente dentro de uma pista e/ou categoria. O recorte é escolhido olhando só a
H1 (set–jan) e avaliado na H2 (fev–jun).
"""
import itertools

import numpy as np
import pandas as pd

from common import half, load_runners, pnl_back

BANDS = [(1, 2), (1.5, 3), (2, 4), (3, 6), (4, 8), (6, 12), (8, 20), (1, 5), (1, 10), (1, 1000)]
RANKS = [(1,), (2,), (1, 2), (3, 4), (5, 6), (1, 2, 3, 4, 5, 6)]
VRS = [(0, 0.6), (0, 0.8), (0, 1), (0.8, 1.25), (1, 1000), (0, 1000)]
NRS = [(5,), (6,), (4, 5, 6)]
COMBOS = list(itertools.product(range(len(BANDS)), range(len(RANKS)), range(len(VRS)), range(len(NRS))))
GROUPINGS = [([], "GLOBAL"), (["category"], "CATEGORIA"), (["track_name"], "PISTA"),
             (["track_name", "category"], "PISTA x CATEGORIA")]


def back_dataset() -> pd.DataFrame:
    """Corridas limpas com o rótulo de metade (H1/H2)."""
    b = load_runners()
    d = b[b.clean].copy()
    d["half"] = half(d.dt)
    return d


def _masks(g):
    O, rk, v, nr = g.bsp.values, g.forecast_rank.values, g.vr.values, g.num_runners.values
    B = [(O >= lo) & (O <= hi) for lo, hi in BANDS]
    R = [np.isin(rk, r) for r in RANKS]
    V = [(v >= a) & (v < b_) for a, b_ in VRS]
    N = [np.isin(nr, x) for x in NRS]
    return B, R, V, N


def run(d: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Avalia todos os recortes com pelo menos 50 apostas na H1, e o mesmo recorte na H2."""
    H1, H2 = d[d.half == "H1"], d[d.half == "H2"]
    g1s = dict(tuple(H1.groupby(keys))) if keys else {"ALL": H1}
    g2s = dict(tuple(H2.groupby(keys))) if keys else {"ALL": H2}
    res = []
    for k, g1 in g1s.items():
        g2 = g2s.get(k)
        if g2 is None:
            continue
        M1, M2 = _masks(g1), _masks(g2)
        O1, w1 = g1.bsp.values, g1.win_lose.values
        O2, w2 = g2.bsp.values, g2.win_lose.values
        P1, P2, P2b = pnl_back(O1, w1, .02), pnl_back(O2, w2, .02), pnl_back(O2, w2, .05)
        for i, j, l, m in COMBOS:
            s1 = M1[0][i] & M1[1][j] & M1[2][l] & M1[3][m]
            n1 = s1.sum()
            if n1 < 50:
                continue
            s2 = M2[0][i] & M2[1][j] & M2[2][l] & M2[3][m]
            p1 = P1[s1]
            t1 = p1.mean() / (p1.std() / np.sqrt(n1) + 1e-12)
            res.append((k, i, j, l, m, n1, p1.mean(), t1, w1[s1].sum() / (1 / O1[s1]).sum(),
                        s2.sum(), P2[s2].sum(), P2b[s2].sum(), w2[s2].sum(), (1 / O2[s2]).sum()))
    return pd.DataFrame(res, columns=["key", "b", "r", "v", "n", "n1", "roi1", "t1", "ae1",
                                      "n2", "pl2", "pl2c5", "w2", "e2"])


def select(H2: pd.DataFrame, S: pd.DataFrame, keys: list, price=None, vr=None) -> np.ndarray:
    """Máscara das apostas da H2 que caem em pelo menos um dos recortes de S.

    price e vr permitem trocar o BSP por um preço com ruído (decisão antes da largada).
    """
    price = H2.bsp.values if price is None else price
    vr = H2.vr.values if vr is None else vr
    sel = np.zeros(len(H2), bool)
    for _, r in S.iterrows():
        m = np.ones(len(H2), bool)
        if keys:
            kv = r.key if isinstance(r.key, tuple) else (r.key,)
            for c_, v_ in zip(keys, kv):
                m &= (H2[c_].values == v_)
        lo, hi = BANDS[r.b]
        a, b_ = VRS[r.v]
        m &= ((price >= lo) & (price <= hi) & np.isin(H2.forecast_rank.values, RANKS[r.r])
              & (vr >= a) & (vr < b_) & np.isin(H2.num_runners.values, NRS[r.n]))
        sel |= m
    return sel
