"""Pergunta 1: o BSP (Betfair Starting Price) é bem calibrado?

Se o BSP for eficiente, a taxa de vitória em cada faixa de odds fica perto da probabilidade
implícita 1/BSP, ou seja, A/E (vitórias reais / esperadas) ≈ 1, e nenhuma faixa dá lucro
apostando sempre de back ou sempre de lay depois da comissão.

Também olha o value_ratio (BSP / odd do forecast da Timeform): galgos que "encurtaram"
(VR < 1) ou "alongaram" (VR > 1) em relação ao forecast.
"""
import numpy as np
import pandas as pd

from common import load_runners, pnl_back, pnl_lay_liab, pnl_lay_stake

b = load_runners()
c = b[b.clean].copy()
print("runners clean", len(c), "races", c.race.nunique())

# --- A/E e ROI por faixa de BSP ---
bins = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30, 50, 1000]
c["ob"] = pd.cut(c.bsp, bins)
rows = []
for ob, g in c.groupby("ob", observed=True):
    O, w = g.bsp.values, g.win_lose.values
    exp = (1 / g.bsp).sum()
    rows.append(dict(
        odds=str(ob), n=len(g), wins=w.sum(), exp_raw=round(exp, 1), A_over_E=round(w.sum() / exp, 3),
        back_roi_0=round(pnl_back(O, w, 0).mean(), 4),
        back_roi_2=round(pnl_back(O, w, 0.02).mean(), 4),
        lay_roi_liab_2=round(pnl_lay_liab(O, w, 0.02).mean(), 4),
        lay_roi_liab_5=round(pnl_lay_liab(O, w, 0.05).mean(), 4),
        lay_pnl_stake_2=round(pnl_lay_stake(O, w, 0.02).sum(), 1),
    ))
print(pd.DataFrame(rows).to_string())

# Teste z do A/E por faixa (soma de Bernoullis com p = 1/BSP)
print()
for ob, g in c.groupby("ob", observed=True):
    p = 1 / g.bsp.values
    w, e, v = g.win_lose.sum(), p.sum(), (p * (1 - p)).sum()
    print(str(ob), "z=%.2f" % ((w - e) / np.sqrt(v)))

# --- value_ratio ---
print("value_ratio quantis:", c.vr.quantile([.01, .05, .1, .25, .5, .75, .9, .95, .99]).round(2).to_dict())
bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 100]
c["vb"] = pd.cut(c.vr, bins)
rows = []
for vb, g in c.groupby("vb", observed=True):
    p = 1 / g.bsp.values
    w = g.win_lose.values
    e, v = p.sum(), (p * (1 - p)).sum()
    r = dict(vr=str(vb), n=len(g), bsp_med=g.bsp.median(), AE=w.sum() / e, z=(w.sum() - e) / np.sqrt(v))
    for cc in (0, .02, .05):
        r[f"back{int(cc * 100)}"] = pnl_back(g.bsp.values, w, cc).mean()
    for cc in (.02, .05):
        r[f"layL{int(cc * 100)}"] = pnl_lay_liab(g.bsp.values, w, cc).mean()
    r["layS2_sum"] = pnl_lay_stake(g.bsp.values, w, .02).sum()
    rows.append(r)
print(pd.DataFrame(rows).round(4).to_string())
