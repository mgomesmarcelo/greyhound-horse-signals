"""Pergunta 8: regras simples de BACK (apostar a favor) funcionam?

Regras intuitivas de apostador, avaliadas nas duas metades do período (H1 set–jan, H2 fev–jun):
favorito do forecast, "steamers" (galgos cujo BSP ficou bem abaixo da odd do forecast) etc.
Depois, o melhor caso (steamer VR <= 0,7) com ruído de execução: na prática a decisão é tomada
num preço antes da largada, não no BSP final.
"""
import numpy as np
import pandas as pd

from common import half, load_runners, pnl_back

b = load_runners()
c = b[b.clean].copy()
c["half"] = half(c.dt)
rules = {
    "Todos os galgos (baseline)": np.ones(len(c), bool),
    "Fav. do forecast (rank1)": (c.forecast_rank == 1).values,
    "Rank1 e BSP<=forecast (VR<=1)": ((c.forecast_rank == 1) & (c.vr <= 1)).values,
    "Rank1 e VR<=0.8": ((c.forecast_rank == 1) & (c.vr <= 0.8)).values,
    "Steamer forte VR<=0.6": (c.vr <= 0.6).values,
    "Steamer VR<=0.7": (c.vr <= 0.7).values,
    "Steamer VR<=0.7 e BSP 2-8": ((c.vr <= 0.7) & (c.bsp >= 2) & (c.bsp <= 8)).values,
    "VR<=0.8 e rank>=3": ((c.vr <= 0.8) & (c.forecast_rank >= 3)).values,
}
rows = []
for nm, msk in rules.items():
    d = c[msk]
    r = dict(regra=nm, n=len(d), bsp_med=d.bsp.median())
    for h in ["H1", "H2"]:
        g = d[d.half == h]
        for cc in (0.02, 0.05):
            r[f"{h}_roi{int(cc * 100)}"] = pnl_back(g.bsp.values, g.win_lose.values, cc).mean()
        x = pnl_back(g.bsp.values, g.win_lose.values, 0.02)
        r[f"{h}_t2"] = x.mean() / (x.std() / np.sqrt(len(x)))
    rows.append(r)
print(pd.DataFrame(rows).round(4).to_string())

# Ruído de execução: decide no preço P = BSP * exp(sigma * z) e liquida
#   (a) no BSP (otimista) ou (b) no próprio P (pessimista)
rng = np.random.default_rng(1)
O, w, fo = c.bsp.values, c.win_lose.values, c.forecast_odds.values
print("\n== Steamer VR<=0.7 com ruido de execucao ==")
for sigma in [0, 0.05, 0.10, 0.15]:
    out = []
    for rep in range(20):
        P = np.maximum(O * np.exp(sigma * rng.standard_normal(len(O))), 1.01)
        msk = (P / fo) <= 0.7
        for cc in (0.02, 0.05):
            out.append((cc, pnl_back(O[msk], w[msk], cc).mean(), pnl_back(P[msk], w[msk], cc).mean(), msk.sum()))
    o = pd.DataFrame(out, columns=["c", "roi_liq_BSP", "roi_liq_P", "n"]).groupby("c").mean()
    print(f"sigma={sigma}:")
    print(o.round(4).to_string())
