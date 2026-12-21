"""Pergunta 4: como as 50 estratégias LAY usadas pelo robô se saem no período em que foram escolhidas?

As estratégias foram montadas no dashboard (filtros de pista, categoria, trap, horário, BSP,
rank do forecast, value_ratio...) olhando para os mesmos dados de set/2025–jun/2026.
Este script:
  1. lê as 50 estratégias exportadas (config/bot_strategies/greyhounds);
  2. aplica os filtros de cada uma e mede vitórias reais × esperadas pelo BSP (A/E) e o P&L;
  3. compara com o que um modelo (BSP + forecast) esperava para essas apostas;
  4. confere que os números batem com a função de filtro do próprio dashboard.

Um A/E muito abaixo de 1 dentro da amostra, sem explicação no modelo, é o sinal típico de
filtros escolhidos a dedo sobre o ruído (overfitting). A validação fora da amostra está no script 05.
"""
import ast
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from clogit import fit_clogit, predict_clogit
from common import ROOT, SIGNALS_WIN, STRATEGIES_DIR, load_runners, out_path, pnl_lay_stake

LIST_COLS = ["tracks_ms", "cats_ms", "subcats_ms", "weekdays_ms", "hour_bucket_ms", "trap_ms", "num_runners_ms",
             "forecast_rank_ms"]

# --- 1. As estratégias ---
rows = []
for f in sorted(glob.glob(str(STRATEGIES_DIR / "*.csv"))):
    d = pd.read_csv(f).iloc[0].to_dict()
    d["file"] = os.path.basename(f)[:-4]
    rows.append(d)
S = pd.DataFrame(rows)
for col in LIST_COLS:
    S[col] = S[col].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
S.to_pickle(out_path("strats.pkl"))
pd.set_option("display.max_colwidth", 60)
print(S[["file", "created_at", "entry_type", "market", "num_runners_ms", "bsp_low", "bsp_high", "forecast_rank_ms",
         "value_ratio_min", "value_ratio_max", "only_value_bets"]].to_string())
print(S.hour_bucket_ms.apply(len).value_counts(), S.weekdays_ms.apply(len).value_counts(),
      S.trap_ms.apply(len).value_counts())
print(S.created_at.min(), S.created_at.max())

# --- 2. Resultado dentro da amostra ---
b = load_runners()  # todas as corridas: o dashboard não filtra as "limpas"


def hour_bucket(minutes):
    return np.select([minutes <= 239, minutes <= 479, minutes <= 720, minutes <= 960, minutes <= 1200],
                     ["00:00-03:59", "04:00-07:59", "08:00-12:00", "12:01-16:00", "16:01-20:00"], "20:01-23:59")


b["hb"] = hour_bucket((b.dt.dt.hour * 60 + b.dt.dt.minute).values)


def strategy_mask(s, d):
    m = np.ones(len(d), bool)
    m &= d.track_name.isin(s.tracks_ms).values
    m &= d.trap_number.isin(s.trap_ms).values
    m &= d.hb.isin(s.hour_bucket_ms).values
    m &= d.num_runners.isin(s.num_runners_ms).values
    m &= ((d.bsp >= s.bsp_low) & (d.bsp <= s.bsp_high)).values
    m &= d.category.isin(s.cats_ms).values
    m &= d.category_token.isin(s.subcats_ms).values
    m &= d.forecast_rank.isin(s.forecast_rank_ms).values
    m &= d.vr.between(s.value_ratio_min, s.value_ratio_max).values
    return m


rows, sel = [], []
for i, s in S.iterrows():
    d = b[strategy_mask(s, b)]
    O, w = d.bsp.values, d.win_lose.values
    p = 1 / O
    pl2, pl5 = pnl_lay_stake(O, w, .02), pnl_lay_stake(O, w, .05)
    var = (p * (1 - p) * O**2).sum()  # variância do P&L sob H0 (BSP justo, sem comissão)
    z = pl2.sum() / np.sqrt(var) if var > 0 else np.nan
    rows.append(dict(i=i, name=s.file.replace("forecast_odds__forecast__win__lay__", ""), created=s.created_at[:10],
                     n=len(d), wins=int(w.sum()), exp_wins=round(p.sum(), 1), avg_bsp=round(O.mean(), 1),
                     pnl2=round(pl2.sum(), 1), pnl5=round(pl5.sum(), 1),
                     roi_liab2=round(pl2.sum() / np.sum(O - 1), 4) if len(d) else 0, z=round(z, 2)))
    dd = d.copy()
    dd["strat"] = i
    sel.append(dd)
R = pd.DataFrame(rows)
print(R.to_string())
print("TOTAL n=%d wins=%d exp_wins=%.1f pnl2=%.1f pnl5=%.1f liab=%.0f" % (
    R.n.sum(), R.wins.sum(), R.exp_wins.sum(), R.pnl2.sum(), R.pnl5.sum(), sum((x.bsp - 1).sum() for x in sel)))
A = pd.concat(sel)
A.to_parquet(out_path("strat_insample_bets.parquet"))

# A mesma aposta pode cair em mais de uma estratégia: carteira de apostas únicas
U = A.drop_duplicates(["race", "dog"])
O, w = U.bsp.values, U.win_lose.values
print("unicas:", len(U), "wins", w.sum(), "exp", round((1 / O).sum(), 1), "pnl2", round(pnl_lay_stake(O, w, .02).sum(), 1),
      "pnl5", round(pnl_lay_stake(O, w, .05).sum(), 1))
print(U.groupby("month")[["win_lose", "bsp"]].apply(lambda g: pd.Series(dict(
    n=len(g), wins=g.win_lose.sum(), pnl2=pnl_lay_stake(g.bsp.values, g.win_lose.values, .02).sum()))).round(1).to_string())

# --- 3. O que o modelo BSP + forecast esperava para essas apostas ---
c = b[b.clean].copy().sort_values(["race"]).reset_index(drop=True)
lb, lf = np.log(c.p_bsp.values), np.log(c.p_fc.values)
X = np.c_[lb, lb**2, lb**3, lf]
beta, se, _ = fit_clogit(X, c.race.values, c.win_lose.values.astype(float))
c["q"] = predict_clogit(X, c.race.values, beta)
A2 = A.drop_duplicates(["race", "dog"]).merge(c[["race", "dog", "q"]], on=["race", "dog"], how="inner")
O, w, q = A2.bsp.values, A2.win_lose.values, A2.q.values
print("apostas", len(A2))
print("vitorias reais", w.sum(), " esperadas BSP", (1 / O).sum().round(1), " esperadas modelo", q.sum().round(1),
      " A/E modelo vs BSP", (q.sum() / (1 / O).sum()).round(3))
for cc in (0.02, 0.05, 0.065):
    ev = (1 - q) * (1 - cc) - q * (O - 1)
    print(f"c={cc}: EV modelo por aposta (stake 1) = {ev.mean():+.4f}  | por liability = {ev.sum() / np.sum(O - 1):+.4%}")

# --- 4. Conferência com a função de filtro do dashboard ---
# O dashboard exige login ao ser importado; por isso as funções são extraídas do código-fonte.
sys.path.insert(0, str(ROOT))
from src.core.strategy_filters import compute_hour_bucket_series  # noqa: E402

src_path = ROOT / "scripts" / "greyhounds" / "streamlit_app.py"
src = src_path.read_text(encoding="utf-8")
want = {"_strategy_list", "_build_mask_from_strategy", "_make_dedup_key"}
code = "\n\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body
                   if isinstance(n, ast.FunctionDef) and n.name in want)
ns = {"pd": pd, "np": np, "json": json, "_RACE_TIME_ISO_FORMAT": "%Y-%m-%dT%H:%M",
      "_compute_hour_bucket_series": compute_hour_bucket_series,
      "_rule_label_to_slug": lambda label: "forecast_odds" if "Forecast" in str(label) else label,
      "_build_category_index": lambda: {}, "normalize_track_name": lambda x: x}
exec(code, ns)
df = pd.read_parquet(SIGNALS_WIN)
print("linhas no parquet:", len(df), " periodo:", df.date.min(), "->", df.date.max())
strats = []
for f in sorted(glob.glob(str(STRATEGIES_DIR / "*.csv"))):
    d = pd.read_csv(f).iloc[0].to_dict()
    d["file"] = os.path.basename(f)
    strats.append(d)
rows, sel = [], []
for i, s in enumerate(strats):
    g = df[ns["_build_mask_from_strategy"](df, s)]
    g = g.assign(dedup_key=ns["_make_dedup_key"](g)).drop_duplicates("dedup_key")
    rows.append((i, len(g), int(g.win_lose.sum()), round(g.pnl_stake_fixed_10.sum(), 1), int((A.strat == i).sum()),
                 int(A[A.strat == i].win_lose.sum())))
    sel.append(g)
R = pd.DataFrame(rows, columns=["strat", "n_dash", "wins_dash", "pnl_dash_stake10", "n_meu", "wins_meu"])
print(R.to_string(index=False))
print("diferencas de contagem:", int((R.n_dash != R.n_meu).sum()), " de", len(R))
U = pd.concat(sel).drop_duplicates("dedup_key")
O, w = U.lay_target_bsp.values, U.win_lose.values
print(f"\nCONSOLIDADO como o dashboard (OR + dedup): n={len(U)} vencedores={w.sum()} esperado_BSP={(1 / O).sum():.1f} "
      f"A/E={w.sum() / (1 / O).sum():.3f} pnl(stake10,col. do dashboard)={U.pnl_stake_fixed_10.sum():.0f}")
Um = A.drop_duplicates(["race", "dog"])
print(f"meu consolidado: n={len(Um)} vencedores={Um.win_lose.sum()} A/E={Um.win_lose.sum() / (1 / Um.bsp).sum():.3f}")
