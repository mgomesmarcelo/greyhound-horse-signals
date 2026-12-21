"""Figuras do relatório (research/REPORT*.md), em português e em inglês.

  fig1_calibracao_bsp: A/E por faixa de BSP, com intervalo de confiança de 95% (pergunta 1).
  fig2_estrategias:    A/E das 50 estratégias LAY no backtest, fora da amostra e com dinheiro
                       real (perguntas 4, 5 e 6).

A figura 2 lê os arquivos intermediários dos scripts 04, 05 e 06: rode-os antes.
As figuras mostram só métricas relativas (nº de apostas e A/E); nenhum valor em dinheiro.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from common import ROOT, load_runners, out_path  # noqa: E402

FIG_DIR = ROOT / "research" / "figures"

# Paleta: um único tom de série sobre fundo branco, tinta de texto em cinza.
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
})

MESES = {
    "pt": "jan fev mar abr mai jun jul ago set out nov dez".split(),
    "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
}

TXT = {
    "pt": dict(
        f1_title="O BSP é bem calibrado, exceto nas zebras",
        f1_sub="{n} galgos em {r} corridas UK, {per} · barras: intervalo de confiança de 95%",
        f1_x="Faixa de BSP (odd decimal)",
        f1_y="A/E (vencedores reais ÷ esperados pelo BSP)",
        ref1="1,0 = calibração perfeita",
        f2_title="As 50 estratégias LAY: a vantagem some fora da amostra",
        f2_sub=("A/E = vencedores reais ÷ esperados pelas odds. Para quem faz lay, abaixo de 1 "
                "é lucro.\nBarras: intervalo de confiança de 95%."),
        f2_x="A/E",
        ref2="1,0 = sem vantagem sobre o mercado",
        rows=["Backtest (dentro da amostra)", "Dicas fora da amostra",
              "Dinheiro real (odds casadas)"],
        bets="apostas",
    ),
    "en": dict(
        f1_title="BSP is well calibrated, except for long shots",
        f1_sub="{n} runners in {r} UK races, {per} · bars: 95% confidence interval",
        f1_x="BSP band (decimal odds)",
        f1_y="A/E (actual winners ÷ winners implied by BSP)",
        ref1="1.0 = perfect calibration",
        f2_title="The 50 LAY strategies: the edge disappears out of sample",
        f2_sub=("A/E = actual winners ÷ winners implied by the odds. For a layer, below 1 "
                "is profit.\nBars: 95% confidence interval."),
        f2_x="A/E",
        ref2="1.0 = no edge over the market",
        rows=["Backtest (in sample)", "Out-of-sample tips", "Real money (matched odds)"],
        bets="bets",
    ),
}


def fmt_num(x: float, lang: str, nd: int = 0) -> str:
    """Número com separador de milhar e decimal de cada idioma."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".") if lang == "pt" else s


def fmt_period(d0: pd.Timestamp, d1: pd.Timestamp, lang: str) -> str:
    m = MESES[lang]
    if lang == "pt":
        if d0.year == d1.year:
            return f"{m[d0.month - 1]}–{m[d1.month - 1]}/{d1.year}"
        return f"{m[d0.month - 1]}/{d0.year}–{m[d1.month - 1]}/{d1.year}"
    if d0.year == d1.year:
        return f"{m[d0.month - 1]}–{m[d1.month - 1]} {d1.year}"
    return f"{m[d0.month - 1]} {d0.year}–{m[d1.month - 1]} {d1.year}"


def ae_ci(win, odds) -> tuple[float, float, float]:
    """A/E e IC 95%: vitórias como soma de Bernoullis com p = 1/odd."""
    p = 1 / np.asarray(odds, float)
    w, e = float(np.sum(win)), p.sum()
    half = 1.96 * np.sqrt((p * (1 - p)).sum()) / e
    return w / e, w / e - half, w / e + half


def style_axes(ax, grid_axis: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def ref_line(ax, value: float, vertical: bool) -> None:
    kw = dict(color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    if vertical:
        ax.axvline(value, **kw)
    else:
        ax.axhline(value, **kw)


def titles(fig, title: str, sub: str) -> None:
    fig.text(0.012, 0.975, title, fontsize=13, fontweight="semibold", color=INK, va="top")
    fig.text(0.012, 0.91, sub, fontsize=9.5, color=INK_2, va="top")


def save(fig, name: str, lang: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.{lang}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("salvo", path.relative_to(ROOT))


# --- Figura 1: calibração do BSP (mesmas faixas do script 01) ---
b = load_runners()
c = b[b.clean].copy()
bins = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30, 50, 1000]
c["ob"] = pd.cut(c.bsp, bins)
cal = pd.DataFrame(
    [ae_ci(g.win_lose, g.bsp) for _, g in c.groupby("ob", observed=True)],
    columns=["ae", "lo", "hi"],
)
print("figura 1 (A/E por faixa):", cal.ae.round(3).tolist())

for lang, t in TXT.items():
    labels = [f"{lo:g}–{hi:g}" for lo, hi in zip(bins[:-2], bins[1:-1])] + [f"{bins[-2]:g}+"]
    if lang == "pt":
        labels = [s.replace(".", ",") for s in labels]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.14)
    x = np.arange(len(cal))
    ref_line(ax, 1.0, vertical=False)
    ax.vlines(x, cal.lo, cal.hi, color=SERIES, linewidth=2, zorder=2)
    ax.plot(x, cal.ae, "o", color=SERIES, markersize=8, markeredgecolor=SURFACE,
            markeredgewidth=2, zorder=3)
    for i in (len(cal) - 2, len(cal) - 1):  # rótulos só nas duas faixas de zebra
        ax.annotate(fmt_num(cal.ae[i], lang, 2), (x[i], cal.lo[i]), xytext=(0, -6),
                    textcoords="offset points", ha="center", va="top", fontsize=9, color=INK)
    ax.text(2.6, 1.06, t["ref1"], color=INK_2, fontsize=9, va="bottom")  # área sem barras
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0.3, 1.3)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, lg=lang: fmt_num(v, lg, 1)))
    ax.set_xlabel(t["f1_x"])
    ax.set_ylabel(t["f1_y"])
    style_axes(ax, "y")
    per = fmt_period(c.dt.min(), c.dt.max(), lang)
    titles(fig, t["f1_title"], t["f1_sub"].format(
        n=fmt_num(len(c), lang), r=fmt_num(c.race.nunique(), lang), per=per))
    save(fig, "fig1_calibracao_bsp", lang)

# --- Figura 2: as 50 estratégias dentro da amostra, fora dela e com dinheiro real ---
ins = pd.read_parquet(out_path("strat_insample_bets.parquet")).drop_duplicates(["race", "dog"])
oos = pd.read_parquet(out_path("oos_bets.parquet"))
real = pd.read_parquet(out_path("real_bets.parquet"))
oos_day = pd.to_datetime(oos.day)
stages = [
    # (vencedores, odds, início, fim, nº de apostas)
    (ins.win_lose, ins.bsp, ins.dt.min(), ins.dt.max(), len(ins)),
    (oos.win_lose, oos.bsp, oos_day.min(), oos_day.max(), len(oos)),
    (~real.won_lay, real["Avg. odds matched"], real.placed.min(), real.placed.max(), len(real)),
]
res = [ae_ci(w, o) for w, o, *_ in stages]
print("figura 2 (A/E backtest, fora da amostra, real):", [round(r[0], 3) for r in res],
      "apostas:", [s[4] for s in stages])

for lang, t in TXT.items():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.74, bottom=0.14)
    y = np.arange(len(stages))[::-1]
    ref_line(ax, 1.0, vertical=True)
    for yi, (ae, lo, hi) in zip(y, res):
        ax.hlines(yi, lo, hi, color=SERIES, linewidth=2, zorder=2)
        ax.plot(ae, yi, "o", color=SERIES, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3)
        ax.annotate(fmt_num(ae, lang, 2), (hi, yi), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9.5, color=INK)
    ylabels = [f"{name}\n{fmt_period(d0, d1, lang)} · {fmt_num(n, lang)} {t['bets']}"
               for name, (_, _, d0, d1, n) in zip(t["rows"], stages)]
    ax.set_yticks(y, ylabels, fontsize=9.5, color=INK)
    ax.set_ylim(-0.6, len(stages) - 0.4)
    ax.set_xlim(0, 1.5)
    ax.text(1.0, len(stages) - 0.45, t["ref2"] + "  ", color=INK_2, fontsize=9, va="bottom",
            ha="right")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, lg=lang: fmt_num(v, lg, 1)))
    ax.set_xlabel(t["f2_x"])
    style_axes(ax, "x")
    titles(fig, t["f2_title"], t["f2_sub"])
    save(fig, "fig2_estrategias", lang)
