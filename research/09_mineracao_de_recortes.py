"""Pergunta 9: garimpar recortes que deram lucro no passado encontra algo que continua dando?

Reproduz em grande escala o processo usado para montar as estratégias: testar milhares de
combinações de filtros, escolher as melhores numa metade dos dados (H1) e ver o que acontece
na outra (H2).
  1. LAY de zebras (BSP >= 10) por pista x categoria, no estilo das 50 estratégias;
  2. BACK em quatro níveis de agrupamento (global, categoria, pista, pista x categoria);
  3. carteiras de apostas únicas na H2 a partir dos recortes escolhidos na H1, também com
     ruído de execução de 15%.
Se os recortes escolhidos só capturaram ruído, o resultado na H2 volta para perto do mercado.
"""
import itertools

import numpy as np
import pandas as pd

from common import half, load_runners, pnl_back, pnl_lay_stake
from recortes import BANDS, GROUPINGS, NRS, RANKS, VRS, back_dataset, run, select

# --- 1. Lays de zebra (BSP >= 10), por pista x categoria ---
b = load_runners()
d = b[b.bsp >= 10].copy()
d["half"] = half(d.dt)
bands = [(10, 20), (10, 30), (15, 50), (20, 50), (20, 100), (30, 100), (50, 100), (10, 100)]
ranks = [(1, 2, 3), (3, 4, 5, 6), (4, 5, 6), (5, 6), (6,), (1, 2, 3, 4, 5, 6)]
vrs = [(1, 100), (2, 100), (3, 100), (0, 100)]
nrs = [(5,), (6,), (4, 5, 6)]
H1, H2 = d[d.half == "H1"], d[d.half == "H2"]


def stats(g):
    O, w = g.bsp.values, g.win_lose.values
    return len(g), w.sum(), (1 / O).sum(), pnl_lay_stake(O, w, .02).sum()


gb1 = {k: v for k, v in H1.groupby(["track_name", "category"])}
gb2 = {k: v for k, v in H2.groupby(["track_name", "category"])}
res = []
for key in gb1:
    g1, g2 = gb1[key], gb2.get(key)
    if g2 is None:
        continue
    for (lo, hi), rk, (v0, v1), nr in itertools.product(bands, ranks, vrs, nrs):
        m1 = g1.bsp.between(lo, hi) & g1.forecast_rank.isin(rk) & g1.vr.between(v0, v1) & g1.num_runners.isin(nr)
        if m1.sum() < 30:
            continue
        n1, w1, e1, p1 = stats(g1[m1])
        m2 = g2.bsp.between(lo, hi) & g2.forecast_rank.isin(rk) & g2.vr.between(v0, v1) & g2.num_runners.isin(nr)
        n2, w2, e2, p2 = stats(g2[m2])
        res.append((key, lo, hi, rk, v0, nr, n1, w1, e1, p1, n2, w2, e2, p2))
R = pd.DataFrame(res, columns=["key", "lo", "hi", "rk", "vr0", "nr", "n1", "w1", "e1", "p1", "n2", "w2", "e2", "p2"])
print("recortes testados:", len(R))
for crit, lab in [(R.w1 / R.e1 < 0.35, "A/E H1 < 0.35 (estilo das suas)"), (R.w1 == 0, "0 vencedores em H1"),
                  ((R.p1 > 0) & (R.n1 >= 60), "lucro H1 e n>=60"), (R.p1 == R.p1, "todos")]:
    S = R[crit]
    print(f"{lab:35s} recortes={len(S):5d} | H1: A/E={S.w1.sum() / S.e1.sum():.2f} lucro={S.p1.sum():9.0f} | "
          f"H2: A/E={S.w2.sum() / max(S.e2.sum(), 1e-9):.2f} lucro={S.p2.sum():9.0f} n2={S.n2.sum()}")

print("\n== carteira de apostas UNICAS na H2 dos recortes selecionados em H1 ==")


def lay_portfolio(S):
    H2i = H2.reset_index(drop=True)
    sel = np.zeros(len(H2i), bool)
    for _, r in S.iterrows():
        tk, cat = r.key
        m = ((H2i.track_name == tk) & (H2i.category == cat) & H2i.bsp.between(r.lo, r.hi)
             & H2i.forecast_rank.isin(r.rk) & (H2i.vr >= r.vr0) & H2i.num_runners.isin(r.nr))
        sel |= m.values
    g = H2i[sel]
    O, w = g.bsp.values, g.win_lose.values
    for cc in (0.02, 0.05):
        pl = pnl_lay_stake(O, w, cc)
        print(f"  c={cc}: n={len(g)} wins={w.sum()} exp={(1 / O).sum():.1f} A/E={w.sum() / (1 / O).sum():.3f} "
              f"lucro(stake1)={pl.sum():.0f} ROI/liab={pl.sum() / np.sum(O - 1):+.4%} z={pl.sum() / np.sqrt(np.sum(O - 1)):+.2f}")


print("A/E H1<0.35:")
lay_portfolio(R[R.w1 / R.e1 < 0.35])
print("0 vencedores H1:")
lay_portfolio(R[R.w1 == 0])
print("Referencia: TODOS os lays BSP>=10 na H2:")
O, w = H2.bsp.values, H2.win_lose.values
for cc in (0.02, 0.05):
    pl = pnl_lay_stake(O, w, cc)
    print(f"  c={cc}: n={len(H2)} A/E={w.sum() / (1 / O).sum():.3f} ROI/liab={pl.sum() / np.sum(O - 1):+.4%}")

# --- 2. Recortes de BACK em quatro níveis de agrupamento ---
d = back_dataset()
results = {}
for keys, lab in GROUPINGS:
    R = run(d, keys)
    results[lab] = R
    print(f"\n===== {lab}: recortes testados={len(R)} =====")
    for crit, cl in [(R.t1 >= 2, "t>=2 em H1"), (R.t1 >= 3, "t>=3 em H1"), (R.roi1 >= 0.10, "ROI>=10% em H1"),
                     (R.n1 > 0, "todos")]:
        S = R[crit]
        if len(S) == 0:
            print(f"  {cl:16s} nenhum")
            continue
        n2 = S.n2.sum()
        print(f"  {cl:16s} recortes={len(S):6d} | H1 ROI medio={S.roi1.mean():+.3f} | H2 (soma, c/sobreposicao): "
              f"n={n2} ROI2%={S.pl2.sum() / max(n2, 1):+.4f} ROI5%={S.pl2c5.sum() / max(n2, 1):+.4f} "
              f"A/E={S.w2.sum() / max(S.e2.sum(), 1e-9):.3f}")
    T = R.sort_values("t1", ascending=False).head(10).copy()
    T["regra"] = [f"{k}|BSP{BANDS[b_]}|rk{RANKS[r]}|VR{VRS[v]}|nr{NRS[n]}"
                  for k, b_, r, v, n in zip(T.key, T.b, T.r, T.v, T.n)]
    T["roi2"] = T.pl2 / T.n2.clip(lower=1)
    print("  TOP10 em H1 -> H2:")
    print(T[["regra", "n1", "roi1", "t1", "n2", "roi2"]].round(3).to_string(index=False))

# --- 3. Carteiras de apostas únicas na H2, com e sem ruído de execução ---
print()
H2 = d[d.half == "H2"].reset_index(drop=True)


def back_portfolio(S, keys, lab):
    sel = select(H2, S, keys)
    g = H2[sel]
    O, w = g.bsp.values, g.win_lose.values
    out = f"{lab:45s} recortes={len(S):5d} apostas unicas H2={len(g):6d} A/E={w.sum() / (1 / O).sum():.3f}"
    for cc in (.02, .05):
        p = pnl_back(O, w, cc)
        out += f" | c{int(cc * 100)}%: ROI={p.mean():+.4f} t={p.mean() / (p.std() / np.sqrt(len(p))):+.2f}"
    print(out)
    # Ruído de 15%: o recorte é reaplicado no preço P visto antes da largada, e a aposta é liquidada em P
    rng = np.random.default_rng(7)
    Oall, wall, foall = H2.bsp.values, H2.win_lose.values, H2.forecast_odds.values
    rois = []
    for _ in range(20):
        P = np.maximum(Oall * np.exp(0.15 * rng.standard_normal(len(Oall))), 1.01)
        sel = select(H2, S, keys, price=P, vr=P / foall)
        rois.append([pnl_back(P[sel], wall[sel], cc).mean() for cc in (.02, .05)])
    rr = np.mean(rois, 0)
    print(f"{'':45s}   com ruido 15% (decide e liquida no preco pre-off): ROI c2%={rr[0]:+.4f} c5%={rr[1]:+.4f}")


for keys, lab in GROUPINGS:
    R = results[lab]
    back_portfolio(R[R.t1 >= 2], keys, f"{lab}: t>=2 em H1")
    back_portfolio(R[R.roi1 >= 0.10], keys, f"{lab}: ROI>=10% em H1")
print("\nReferencia H2 apostar em tudo:")
p = pnl_back(H2.bsp.values, H2.win_lose.values, .02)
print(f"ROI c2%={p.mean():+.4f}")
