"""Pergunta 5: as estratégias funcionaram depois de escolhidas (fora da amostra)?

Usa as dicas que o robô recebeu de verdade na VPS (dados_vps/daily_tips) e as cruza com os
resultados oficiais da Betfair. O período de 29/jun a 20/ago/2026 é posterior à escolha das
50 estratégias, logo é fora da amostra. Rode antes o script 04 (gera strats.pkl).

Só contam as dicas em que o BSP caiu dentro da faixa [MinPrice, MaxPrice] enviada ao robô.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from common import RESULT_DIR, ROOT, VPS_TIPS_DIR, out_path, pnl_lay_stake

sys.path.insert(0, str(ROOT))
from src.greyhounds.utils.text import clean_greyhound_name  # noqa: E402


def strip_trap(s):
    return re.sub(r"^\s*\d+[\.\s]+", "", s)


# --- Dicas da VPS (arquivos por estratégia; o CONSOLIDADO repete as mesmas linhas) ---
rows = []
for f in sorted(glob.glob(str(VPS_TIPS_DIR / "*.csv"))):
    bn = os.path.basename(f)
    if "CONSOLIDADO" in bn:
        continue
    d = pd.read_csv(f, dtype=str)
    d["day"] = bn[:10]
    d["file"] = bn[11:-4]
    rows.append(d)
T = pd.concat(rows, ignore_index=True)
print("tips (arquivos individuais):", len(T), "dias", T.day.nunique(), T.day.min(), T.day.max())
T["mid"] = T.MarketId.str.replace("1.", "", regex=False).str.strip()
T["MinPrice"] = pd.to_numeric(T.MinPrice, errors="coerce")
T["MaxPrice"] = pd.to_numeric(T.MaxPrice, errors="coerce")
T["SelectionId"] = pd.to_numeric(T.get("SelectionId"), errors="coerce")
T["name_clean"] = T.SelectionName.fillna("").map(lambda s: clean_greyhound_name(strip_trap(s)) if s else "")

# --- Resultados oficiais da Betfair (a partir de jun/2026) ---
R = []
for f in glob.glob(str(RESULT_DIR / "dwbfgreyhoundwin*2026.parquet")):
    m = re.search(r"(\d{2})(\d{2})(2026)", f)  # ddmmaaaa
    if (m.group(2), m.group(1)) < ("06", "01"):
        continue
    x = pd.read_parquet(f)
    R.append(x[x.region == "UK"])
R = pd.concat(R)
R["mid"] = R.event_id.astype(str)
R["name_clean"] = R.selection_name.map(lambda s: clean_greyhound_name(strip_trap(str(s))))
R["trap"] = R.selection_name.str.extract(r"^\s*(\d+)").astype(float)
R["nr"] = R.groupby("mid").selection_id.transform("size")
print("result rows", len(R), "markets", R.mid.nunique())

# Cruzamento: pelo SelectionId quando existe; senão, pelo nome do galgo no mesmo mercado
cols = ["mid", "bsp", "win_lose", "trap", "event_dt", "menu_hint", "event_name", "nr"]
a = T[T.SelectionId.notna()].merge(
    R[cols + ["selection_id", "name_clean"]].rename(columns={"selection_id": "SelectionId", "name_clean": "rn"}),
    on=["mid", "SelectionId"], how="left")
bb = T[T.SelectionId.isna()].merge(R[cols + ["name_clean", "selection_id"]], on=["mid", "name_clean"], how="left")
J = pd.concat([a, bb], ignore_index=True)
print("casadas com resultado:", J.bsp.notna().sum(), "de", len(J))
print(J[J.bsp.isna()].day.value_counts().sort_index().tail(40).to_dict())
J.to_parquet(out_path("tips_joined.parquet"))

# --- Avaliação ---
S = pd.read_pickle(out_path("strats.pkl"))
J["is_cur"] = J.file.isin(set(S.file))  # estratégia entre as 50 atuais
J = J[J.bsp.notna()].copy()
J["in_range"] = (J.bsp >= J.MinPrice) & (J.bsp <= J.MaxPrice)


def ev(d, label):
    O, w = d.bsp.values, d.win_lose.values
    p = 1 / O
    pl2, pl5 = pnl_lay_stake(O, w, .02), pnl_lay_stake(O, w, .05)
    var = (p * (1 - p) * O**2).sum()
    print(f"{label:55s} n={len(d):5d} wins={int(w.sum()):4d} exp_wins={p.sum():6.1f} A/E={w.sum() / p.sum():.2f} "
          f"pnl2={pl2.sum():8.1f} pnl5={pl5.sum():8.1f} liab={np.sum(O - 1):8.0f} "
          f"roi_liab2={pl2.sum() / np.sum(O - 1):+.4f} z={pl2.sum() / np.sqrt(var):+.2f}")


oos = J[(J.day >= "2026-06-29") & (J.day <= "2026-08-20")]
ins = J[J.day < "2026-06-29"]
print("=== Periodo pre-29/jun (parcialmente in-sample) ===")
ev(ins[ins.in_range], "todas as dicas, BSP na faixa")
print("=== OOS 29/jun-20/ago ===")
ev(oos[oos.in_range], "todas as dicas, BSP na faixa")
ev(oos[oos.in_range & oos.is_cur], "so as 50 estrategias atuais, BSP na faixa")
ev(oos[oos.in_range & oos.is_cur].drop_duplicates(["mid", "selection_id"]), "50 atuais, apostas unicas")
# Aplicando também o filtro de trap da definição, que o gerador ao vivo ignorava
Sd = S.set_index("file")
o2 = oos[oos.is_cur & oos.in_range].copy()
o2["trap_ok"] = [t in Sd.loc[f, "trap_ms"] for f, t in zip(o2.file, o2.trap)]
ev(o2[o2.trap_ok], "50 atuais + filtro de trap da definicao")

print("\n--- por mes (OOS, 50 atuais, BSP na faixa) ---")
o = oos[oos.in_range & oos.is_cur].copy()
o["m"] = o.day.str[:7]
for m_, g in o.groupby("m"):
    ev(g, m_)
print("\n--- por estrategia (OOS) ---")
rows = []
for f, g in o.groupby("file"):
    O, w = g.bsp.values, g.win_lose.values
    rows.append(dict(strat=f.replace("forecast_odds__forecast__win__lay__", ""), n=len(g), wins=int(w.sum()),
                     exp=round((1 / O).sum(), 1), pnl2=round(pnl_lay_stake(O, w, .02).sum(), 1)))
print(pd.DataFrame(rows).sort_values("pnl2").to_string())
o.to_parquet(out_path("oos_bets.parquet"))
