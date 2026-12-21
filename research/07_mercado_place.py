"""Pergunta 7: o mercado PLACE (colocação) é menos eficiente que o WIN?

  1. calibração do BSP de place por faixa de odds (A/E, ROI de back e de lay);
  2. regressão logística: o BSP de win e o forecast explicam a colocação além do BSP de place?
  3. walk-forward (treina set–nov, testa dez–jun) apostando quando o EV estimado é positivo;
  4. checagens: BSP de place maior que o de win (incoerente) e o modelo de Harville
     (probabilidade de colocação calculada a partir das probabilidades de vitória);
  5. o walk-forward de novo, sem as corridas anômalas.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import SIGNALS_PLACE, load_runners, pnl_back, pnl_lay_liab

p = pd.read_parquet(SIGNALS_PLACE)
p = p[p.entry_type == "back"].rename(columns={"back_target_bsp": "pbsp", "back_target_name": "dog"})
p["race"] = p.track_name + "|" + p.race_time_iso
w = load_runners()[["race", "dog", "bsp", "p_bsp", "p_fc", "clean", "month"]]
m = p.merge(w, on=["race", "dog"], how="inner")
m = m[m.clean & m.pbsp.notna() & (m.pbsp > 1)]
m["placers"] = m.groupby("race").win_lose.transform("sum")
TRAIN_MONTHS = ["2025-09", "2025-10", "2025-11"]

# --- 1. Calibração ---
races = m.drop_duplicates("race")
print("runners", len(m), "placers/race:", races.placers.value_counts().head().to_dict())
print("num_runners vs placers:")
print(pd.crosstab(races.num_runners, races.placers))
m["ob"] = pd.cut(m.pbsp, [1, 1.2, 1.4, 1.6, 2, 2.5, 3, 4, 6, 10, 1000])
r = []
for ob, g in m.groupby("ob", observed=True):
    pp, ww = 1 / g.pbsp.values, g.win_lose.values
    r.append(dict(odds=str(ob), n=len(g), AE=ww.sum() / pp.sum(), z=(ww.sum() - pp.sum()) / np.sqrt((pp * (1 - pp)).sum()),
                  back2=pnl_back(g.pbsp.values, ww, .02).mean(), layL2=pnl_lay_liab(g.pbsp.values, ww, .02).mean()))
print(pd.DataFrame(r).round(4).to_string())


# --- 2. Regressão logística ---
def fit_logit(X, y):
    X = np.c_[np.ones(len(y)), X]

    def f(b):
        return (np.logaddexp(0, X @ b) - y * (X @ b)).sum()

    def g(b):
        return X.T @ (1 / (1 + np.exp(-X @ b)) - y)

    res = minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS")
    pr = 1 / (1 + np.exp(-X @ res.x))
    H = (X * (pr * (1 - pr))[:, None]).T @ X
    return res.x, np.sqrt(np.diag(np.linalg.inv(H))), -res.fun


def features(d):
    x1 = np.log((1 / d.pbsp) / (1 - 1 / d.pbsp).clip(1e-6)).values  # logit da prob. implícita no BSP de place
    return x1, np.log(d.p_bsp.values), np.log(d.p_fc.values)


y = m.win_lose.values.astype(float)
x1, x2, x3 = features(m)
for nm, X in [("placeBSP", x1[:, None]), ("placeBSP+winBSP", np.c_[x1, x2]), ("placeBSP+winBSP+fc", np.c_[x1, x2, x3])]:
    bt, se, ll = fit_logit(X, y)
    print(nm, "beta", bt.round(3), "t", (bt / se).round(2), "LL", round(ll, 1))


# --- 3. Walk-forward ---
def walk_forward(y, x1, x2, x3, O_all, tr, te, thresholds, label=""):
    Xall = np.c_[np.ones(len(y)), x1, x2, x3]

    def f(b):
        return (np.logaddexp(0, Xall[tr] @ b) - y[tr] * (Xall[tr] @ b)).sum()

    def g(b):
        return Xall[tr].T @ (1 / (1 + np.exp(-Xall[tr] @ b)) - y[tr])

    bt = minimize(f, np.zeros(4), jac=g, method="BFGS").x
    if label:
        print("beta", bt.round(3))
    q = 1 / (1 + np.exp(-Xall[te] @ bt))
    O, ww = O_all[te], y[te]
    for cc in (0.02, 0.05):
        evb = q * (O - 1) * (1 - cc) - (1 - q)
        evl = (1 - q) / (O - 1) * (1 - cc) - q
        for thr in thresholds:
            mb, ml = evb > thr, evl > thr
            pb, pl = pnl_back(O[mb], ww[mb], cc), pnl_lay_liab(O[ml], ww[ml], cc)
            tb = pb.mean() / (pb.std() / np.sqrt(len(pb))) if len(pb) > 1 else 0
            tl = pl.mean() / (pl.std() / np.sqrt(len(pl))) if len(pl) > 1 else 0
            print(f"{label}c={cc} thr={thr}: back n={mb.sum():6d} roi={pb.mean() if len(pb) else 0:+.4f} t={tb:+.2f} "
                  f"| lay n={ml.sum():6d} roi_liab={pl.mean() if len(pl) else 0:+.4f} t={tl:+.2f}")


print("== walk-forward place (treino set-nov, teste dez-jun) ==")
tr = m.month.isin(TRAIN_MONTHS).values
walk_forward(y, x1, x2, x3, m.pbsp.values, tr, ~tr, (0, 0.02, 0.05))

# --- 4. Checagens ---
m["ratio"] = m.pbsp / m.bsp  # BSP de place / BSP de win
print(m.ratio.describe(percentiles=[.001, .01, .05, .5, .95, .99, .999]).round(3))
an = m[m.pbsp > m.bsp]  # incoerente: colocar não pode pagar mais que vencer
print("place BSP > win BSP:", len(an), "de", len(m))
print(an[["race", "dog", "bsp", "pbsp", "win_lose", "forecast_odds", "num_runners"]].head(15).to_string())
print("anomalos: placed", an.win_lose.sum(), "esperado pelo place BSP", (1 / an.pbsp).sum().round(1))


def harville(g):
    """Prob. de terminar em 1º ou 2º a partir das probabilidades de vitória (modelo de Harville)."""
    pw = g.p_bsp.values
    out = pw.copy()
    for i in range(len(pw)):
        s = 0
        for j in range(len(pw)):
            if j != i:
                s += pw[j] * pw[i] / (1 - pw[j])
        out[i] = pw[i] + s
    return pd.Series(out, index=g.index)


m["ph"] = m.groupby("race", group_keys=False)[["p_bsp"]].apply(harville)
m["edge_h"] = m.ph * m.pbsp
m["eb"] = pd.cut(m.edge_h, [0, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 100])
r = m.groupby("eb", observed=True)[["win_lose", "pbsp", "ph"]].apply(lambda g: pd.Series(dict(
    n=len(g), AE_place=g.win_lose.sum() / (1 / g.pbsp).sum(), AE_harv=g.win_lose.sum() / g.ph.sum(),
    back2=np.where(g.win_lose == 1, (g.pbsp - 1) * 0.98, -1).mean(),
    back5=np.where(g.win_lose == 1, (g.pbsp - 1) * 0.95, -1).mean())))
print("== por razao Harville(prob place pelo win BSP) x place BSP ==")
print(r.round(4).to_string())

# --- 5. Walk-forward sem as anomalias (Harville x place BSP >= 1,5) ---
keep = (m.edge_h < 1.5).values
y = m.win_lose.values.astype(float)
x1, x2, x3 = features(m)
train = m.month.isin(TRAIN_MONTHS).values
walk_forward(y, x1, x2, x3, m.pbsp.values, train & keep, (~train) & keep, (0, 0.02), label="SEM anomalias ")
