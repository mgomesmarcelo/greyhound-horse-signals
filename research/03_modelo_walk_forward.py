"""Pergunta 3: um modelo BSP + forecast dá lucro fora da amostra?

Walk-forward mensal: para cada mês de teste, o logit condicional é treinado só com os meses
anteriores (mínimo de 3). Três modelos:
  M0  só o BSP (cúbico)            -> referência: não deveria ter edge
  M1  BSP + forecast
  M2  BSP + forecast + rank do forecast
Apostas quando o valor esperado (EV) estimado passa de um limiar. Depois:
  - detalhe do M1 por mês, faixa de BSP e value_ratio;
  - ruído de execução: o modelo só conhece um preço antes da largada, não o BSP final.
    Simulamos esse preço como BSP * exp(sigma * z) e medimos quanto do "edge" sobrevive.
"""
import numpy as np
import pandas as pd

from clogit import fit_clogit, predict_clogit
from common import load_runners, out_path, pnl_back, pnl_lay_liab

b = load_runners()
c = b[b.clean].copy().sort_values(["dt", "race"]).reset_index(drop=True)
c["lb"] = np.log(c.p_bsp)
c["lf"] = np.log(c.p_fc)
months = sorted(c.month.unique())


def feats(d, kind):
    lb, lf = d.lb.values, d.lf.values
    if kind == "M0":
        return np.c_[lb, lb**2, lb**3]
    if kind == "M1":
        return np.c_[lb, lb**2, lb**3, lf]
    rk = d.forecast_rank.values
    return np.column_stack([lb, lb**2, lb**3, lf] + [(rk == k).astype(float) for k in range(2, 7)])


# --- Walk-forward ---
preds = []
for i in range(3, len(months)):
    tr = c[c.month.isin(months[:i])]
    te = c[c.month == months[i]].copy()
    for kind in ["M0", "M1", "M2"]:
        beta, _, _ = fit_clogit(feats(tr, kind), tr.race.values, tr.win_lose.values.astype(float))
        te["q_" + kind] = predict_clogit(feats(te, kind), te.race.values, beta)
    preds.append(te)
P = pd.concat(preds)
P.to_parquet(out_path("wf_preds.parquet"))
print("OOS meses:", months[3:], "runners", len(P), "races", P.race.nunique())


def st(x):
    if len(x) < 2:
        return (len(x), 0, 0, 0)
    return (len(x), x.sum(), x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


res = []
for kind in ["M0", "M1", "M2"]:
    q, O, w = P["q_" + kind].values, P.bsp.values, P.win_lose.values
    for cc in (0.02, 0.05):
        evb = q * (O - 1) * (1 - cc) - (1 - q)
        evl = (1 - q) * (1 / (O - 1)) * (1 - cc) - q
        for thr in (0.0, 0.02, 0.04, 0.06, 0.1):
            mb, ml = evb > thr, evl > thr
            sb = st(pnl_back(O[mb], w[mb], cc))
            sl = st(pnl_lay_liab(O[ml], w[ml], cc))
            res.append(dict(model=kind, comm=cc, thr=thr, back_n=sb[0], back_pnl=sb[1], back_roi=sb[2], back_t=sb[3],
                            lay_n=sl[0], lay_pnl=sl[1], lay_roi=sl[2], lay_t=sl[3]))
print(pd.DataFrame(res).round(4).to_string())

# --- Detalhe do M1 ---
q, O = P.q_M1.values, P.bsp.values
for cc in (0.02, 0.05):
    P[f"evb{cc}"] = q * (O - 1) * (1 - cc) - (1 - q)
    P[f"evl{cc}"] = (1 - q) / (O - 1) * (1 - cc) - q


def show(mask, kind, cc, by):
    d = P[mask].copy()
    pnl = pnl_back if kind == "back" else pnl_lay_liab
    d["pnl"] = pnl(d.bsp.values, d.win_lose.values, cc)
    print(f"--- {kind} c={cc} por {by}")
    print(d.groupby(by).pnl.agg(["size", "sum", "mean"]).round(4).to_string())
    return d


for cc in (0.02, 0.05):
    d = show(P[f"evb{cc}"] > 0.02, "back", cc, "month")
    d["bb"] = pd.cut(d.bsp, [1, 2, 3, 4, 6, 10, 20, 1000])
    print(d.groupby("bb", observed=True).pnl.agg(["size", "sum", "mean"]).round(4))
    d["vb"] = pd.cut(d.vr, [0, 0.5, 0.7, 0.85, 1, 1.5, 100])
    print(d.groupby("vb", observed=True).pnl.agg(["size", "sum", "mean"]).round(4))
    d = show(P[f"evl{cc}"] > 0.0, "lay", cc, "month")
    d["bb"] = pd.cut(d.bsp, [1, 2, 3, 4, 6, 10, 20, 50, 1000])
    print(d.groupby("bb", observed=True).pnl.agg(["size", "sum", "mean"]).round(4))
    d["vb"] = pd.cut(d.vr, [0, 1, 1.5, 2, 3, 4, 100])
    print(d.groupby("vb", observed=True).pnl.agg(["size", "sum", "mean"]).round(4))

# --- Ruído de execução: treina em set–nov e testa dez–jun ---
tr = c[c.month.isin(months[:3])]
te = c[~c.month.isin(months[:3])].copy()


def X(lb, lf):
    return np.c_[lb, lb**2, lb**3, lf]


beta, _, _ = fit_clogit(X(np.log(tr.p_bsp.values), np.log(tr.p_fc.values)), tr.race.values,
                        tr.win_lose.values.astype(float))
print("beta treino", beta.round(4))
rng = np.random.default_rng(7)
O, w, rid, lf = te.bsp.values, te.win_lose.values, te.race.values, np.log(te.p_fc.values)
_, r = np.unique(rid, return_inverse=True)
rows = []
for sigma in [0, 0.05, 0.10, 0.15, 0.20]:
    for rep in range(5 if sigma > 0 else 1):
        Pr = np.maximum(O * np.exp(sigma * rng.standard_normal(len(O))), 1.01)  # preço visto antes da largada
        ovr = np.bincount(r, weights=1 / Pr)[r]
        pb = (1 / Pr) / ovr
        q = predict_clogit(X(np.log(pb), lf), rid, beta)
        for cc in (0.02, 0.05):
            evb = q * (Pr - 1) * (1 - cc) - (1 - q)
            evl = (1 - q) / (Pr - 1) * (1 - cc) - q
            mb, ml = evb > 0.02, evl > 0.0
            rows.append(dict(sigma=sigma, rep=rep, c=cc, back_n=mb.sum(), back_roi=pnl_back(O[mb], w[mb], cc).mean(),
                             lay_n=ml.sum(), lay_roi=pnl_lay_liab(O[ml], w[ml], cc).mean()))
R = pd.DataFrame(rows)
print(R.groupby(["sigma", "c"])[["back_n", "back_roi", "lay_n", "lay_roi"]].mean().round(4).to_string())
