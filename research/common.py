"""Caminhos, carga de dados e funções de P&L compartilhados pelos scripts da pesquisa.

Os dados não fazem parte do repositório: são coletados da Timeform e da Betfair pelo próprio
projeto e ficam em data/ (ignorada pelo git). Os scripts esperam essa estrutura de pastas.
Arquivos intermediários gerados pelos scripts vão para data/research/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SIGNALS_DIR = DATA / "greyhounds" / "processed" / "signals"
SIGNALS_WIN = SIGNALS_DIR / "signals_uk_forecast_win_forecast_odds.parquet"
SIGNALS_PLACE = SIGNALS_DIR / "signals_uk_forecast_place_forecast_odds.parquet"
RESULT_DIR = DATA / "greyhounds" / "processed" / "Result"
STRATEGIES_DIR = ROOT / "config" / "bot_strategies" / "greyhounds"  # as 50 estratégias exportadas do dashboard
VPS_TIPS_DIR = ROOT / "dados_vps" / "daily_tips" / "greyhounds"  # dicas que o robô recebeu na VPS
BET_HISTORY_DIR = ROOT / "track_record" / "data"  # extratos BetHistory da Betfair (apostas reais)
OUT = DATA / "research"

# Divisão do período para validação fora da amostra: H1 = set/2025–jan/2026, H2 = fev–jun/2026.
SPLIT_DATE = "2026-02-01"

pd.set_option("display.width", 250)


def out_path(name: str) -> Path:
    """Caminho de um arquivo intermediário em data/research/ (cria a pasta se preciso)."""
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def load_runners() -> pd.DataFrame:
    """Uma linha por galgo e corrida (mercado WIN, UK), com o BSP, o resultado e o forecast da Timeform.

    Colunas derivadas:
      race      identificador da corrida (pista|horário)
      bsp, dog  BSP e nome do galgo
      clean     corrida "limpa": todos os corredores casados com a Betfair e exatamente 1 vencedor
      p_bsp     probabilidade implícita no BSP, normalizada para somar 1 na corrida
      p_fc      idem, a partir das odds do forecast da Timeform
      vr        value_ratio = BSP / odd do forecast
    """
    df = pd.read_parquet(SIGNALS_WIN)
    b = df[df.entry_type == "back"].copy()
    b = b.rename(columns={"back_target_bsp": "bsp", "back_target_name": "dog"})
    b["race"] = b.track_name + "|" + b.race_time_iso
    b["dt"] = pd.to_datetime(b.race_time_iso)
    b["month"] = b.dt.dt.to_period("M").astype(str)
    g = b.groupby("race")
    b["n_matched"] = g.dog.transform("size")
    b["race_wins"] = g.win_lose.transform("sum")
    b["ovr"] = g.bsp.transform(lambda x: (1 / x).sum())
    b["fc_ovr"] = g.forecast_odds.transform(lambda x: (1 / x).sum())
    b["clean"] = (b.n_matched == b.num_runners) & (b.race_wins == 1)
    b["p_bsp"] = (1 / b.bsp) / b.ovr
    b["p_fc"] = (1 / b.forecast_odds) / b.fc_ovr
    b["vr"] = b.value_ratio
    b = b.sort_values(["dt", "race", "forecast_rank"]).reset_index(drop=True)
    return b


def half(dt: pd.Series) -> np.ndarray:
    """Rótulo H1/H2 de cada data (ver SPLIT_DATE)."""
    return np.where(dt < SPLIT_DATE, "H1", "H2")


# --- P&L por aposta. c = comissão sobre o lucro. ---

def pnl_back(bsp, win, c):
    """Back com stake 1."""
    return np.where(win == 1, (bsp - 1) * (1 - c), -1.0)


def pnl_lay_stake(bsp, win, c):
    """Lay com stake 1 (o valor que o apostador do outro lado arrisca); a responsabilidade é bsp - 1."""
    return np.where(win == 1, -(bsp - 1), 1.0 * (1 - c))


def pnl_lay_liab(bsp, win, c):
    """Lay com responsabilidade fixa = 1."""
    return np.where(win == 1, -1.0, (1 / (bsp - 1)) * (1 - c))


def t_stat(x) -> float:
    """Estatística t da média (desvio-padrão amostral)."""
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
