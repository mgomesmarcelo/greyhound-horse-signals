"""Pergunta 6: o que as apostas reais mostraram, e quanto tempo levaria para provar um edge?

Lê os extratos BetHistory da Betfair (track_record/data, fora do git) das apostas lay que o robô
fez com dinheiro real. Os resultados são impressos só em termos relativos (nº de apostas, A/E,
ROI); como todas as apostas tiveram a mesma stake, o P&L é expresso em unidades de stake.

  1. resumo das apostas reais (A/E, ROI sobre stake e sobre responsabilidade, por pista);
  2. odds conseguidas × BSP (slippage), cruzando com os resultados oficiais de agosto;
  3. simulação de Monte Carlo: com as odds reais, qual a chance de prejuízo em 12 meses e
     quantas apostas seriam precisas para provar um edge pequeno com t = 2.
"""
import glob
import re
import sys

import numpy as np
import pandas as pd

from common import BET_HISTORY_DIR, RESULT_DIR, ROOT, out_path

sys.path.insert(0, str(ROOT))
from src.greyhounds.utils.text import clean_greyhound_name  # noqa: E402

# --- 1. Apostas reais ---
D = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(str(BET_HISTORY_DIR / "*.csv"))],
              ignore_index=True)
print(D.columns.tolist())
print(len(D))


def num(s):
    """Converte '1,234.50' e '(12.00)' (negativo) em float."""
    s = str(s).replace(",", "").strip()
    neg = s.startswith("(")
    v = float(s.strip("()")) if s not in ("", "nan", "--") else np.nan
    return -v if neg else v


for col in ["Odds req.", "Stake (€)", "Liability (€)", "Avg. odds matched", "Profit/Loss (€)"]:
    D[col] = D[col].map(num)
D = D.drop_duplicates("Bet ID")
print("apostas unicas", len(D))
print(D["Bid type"].value_counts(), D.Persistence.value_counts())
D["placed"] = pd.to_datetime(D["Bet placed"].str.replace("Sept", "Sep"), format="%d-%b-%y %H:%M", errors="coerce")
print(D.placed.min(), D.placed.max())

# ROI = P&L total / total apostado (stake) ou / responsabilidade total; não depende de as stakes serem iguais.
D = D.rename(columns={"Stake (€)": "stake", "Liability (€)": "liab", "Profit/Loss (€)": "pl"})
print(f"apostas com a stake mais comum: {(D.stake == D.stake.mode()[0]).mean():.1%}")
D["won_lay"] = D.pl > 0
O = D["Avg. odds matched"].values
lost = int((~D.won_lay).sum())
exp = (1 / O).sum()
print(f"lays perdidos (galgo venceu): {lost}  esperado pelas odds casadas: {exp:.1f}  A/E={lost / exp:.3f}")
p = 1 / O
print(f"z do A/E: {(lost - exp) / np.sqrt((p * (1 - p)).sum()):+.2f}")
print(f"ROI antes da comissao: {D.pl.sum() / D.stake.sum():+.4f} sobre stake | "
      f"{D.pl.sum() / D.liab.sum():+.4%} sobre responsabilidade")
print("odds casadas: med", np.median(O), "media", O.mean().round(1))
print("odds req vs casada (ratio med):", np.median(D["Avg. odds matched"] / D["Odds req."]).round(3))


def roi_table(by):
    g = D.groupby(by).agg(n=("Bet ID", "size"), pl=("pl", "sum"), stake=("stake", "sum"),
                          perdidos=("won_lay", lambda x: (~x).sum()))
    g["roi_stake"] = g.pl / g.stake
    return g[["n", "roi_stake", "perdidos"]].round(3)


D["week"] = D.placed.dt.to_period("W").astype(str)
print(roi_table("week").to_string())
D["track"] = D.Market.str.extract(r"GB / ([A-Za-z ]+?) \d")
print(roi_table("track").sort_values("roi_stake").to_string())
# Comissão estimada: cobrada sobre o lucro líquido de cada mercado
mk = D.groupby("Market").pl.sum()
for c in (0.02, 0.05, 0.065):
    comm = (mk[mk > 0] * c).sum()
    print(f"comissao {c:.1%}: ROI liquido {(D.pl.sum() - comm) / D.stake.sum():+.4f} sobre stake")
D.to_parquet(out_path("real_bets.parquet"))

# --- 2. Odds conseguidas × BSP (resultados de agosto/2026) ---
D["track"] = D.track.str.strip()
D["hhmm"] = D.Market.str.extract(r"/ (\d{2}:\d{2}) ")[0]
D["dog"] = D.Selection.map(lambda s: clean_greyhound_name(re.sub(r"^\s*\d+[\.\s]+", "", s)))
D["day"] = D.placed.dt.strftime("%d-%m-%Y")
R = pd.concat([pd.read_parquet(f) for f in glob.glob(str(RESULT_DIR / "dwbfgreyhoundwin*082026.parquet"))])
R = R[R.region == "UK"].copy()
R["track"] = R.menu_hint.str.replace(r"\s+\d+\w+\s+\w+$", "", regex=True).str.strip()
R["day"] = R.event_dt.str[:10]
R["hhmm"] = R.event_dt.str[11:16]
R["dog"] = R.selection_name.map(lambda s: clean_greyhound_name(re.sub(r"^\s*\d+[\.\s]+", "", str(s))))
M = D.merge(R[["track", "day", "hhmm", "dog", "bsp", "win_lose"]], on=["track", "day", "hhmm", "dog"], how="inner")
print("apostas reais casadas com BSP:", len(M), "de", (D.placed < "2026-08-22").sum())
M["r"] = M["Avg. odds matched"] / M.bsp
print("razao odds casadas / BSP: mediana %.3f  media %.3f  media log %.3f" % (M.r.median(), M.r.mean(),
                                                                            np.log(M.r).mean()))
print("dispersao log(casada/BSP): sd=%.3f" % np.log(M.r).std())
print("% casadas abaixo do BSP (melhor p/ lay):", (M.r < 1).mean().round(2))
O1, O2, w = M["Avg. odds matched"].values, M.bsp.values, M.win_lose.values
print("ROI por stake nas odds casadas:", (np.where(w == 1, -(O1 - 1), 1).sum() / len(M)).round(4),
      " se fosse no BSP:", (np.where(w == 1, -(O2 - 1), 1).sum() / len(M)).round(4))

# --- 3. Monte Carlo com as odds reais ---
odds = D["Avg. odds matched"].values
rng = np.random.default_rng(42)
N_SIM, BETS_M, MONTHS = 20000, 920, 12
n = BETS_M * MONTHS
rows = []
for ae in [1.00, 0.956, 0.92]:
    for cc in [0.02, 0.05]:
        Os = rng.choice(odds, size=(N_SIM, n))
        q = np.minimum(ae / Os, 0.99)
        win = rng.random((N_SIM, n)) < q
        pnl = np.where(win, -(Os - 1), 1 - cc)
        cum = pnl.cumsum(1)
        dd = (cum - np.maximum.accumulate(cum, 1)).min(1)
        tot = cum[:, -1]
        monthly = pnl.reshape(N_SIM, MONTHS, BETS_M).sum(2)
        rows.append(dict(AE=ae, comm=cc, EV_ano=tot.mean().round(0), P_prej=(tot < 0).mean().round(3),
                         p5=np.percentile(tot, 5).round(0), p50=np.percentile(tot, 50).round(0),
                         p95=np.percentile(tot, 95).round(0), DD_med=np.median(dd).round(0),
                         DD_p95=np.percentile(dd, 5).round(0), meses_neg=(monthly < 0).mean().round(2)))
print("Simulacao 12 meses, stake 1 por lay (unidades de stake), odds reais casadas:")
print(pd.DataFrame(rows).to_string())
print("responsabilidade media/aposta", (odds - 1).mean().round(1), " responsabilidade/ano", round((odds - 1).mean() * n))
# Apostas necessárias para detectar A/E = 0,956 com t = 2
q = 0.956 / odds
cc = 0.02
ev_ = ((1 - q) * (1 - cc) - q * (odds - 1)).mean()
sd = np.sqrt((q * (odds - 1)**2 + (1 - q) * (1 - cc)**2 - ((1 - q) * (1 - cc) - q * (odds - 1))**2).mean())
print(f"EV/aposta={ev_:.4f} sd/aposta={sd:.2f}  apostas p/ t=2: {(2 * sd / ev_)**2:,.0f}  "
      f"(~{(2 * sd / ev_)**2 / BETS_M:.0f} meses)")
