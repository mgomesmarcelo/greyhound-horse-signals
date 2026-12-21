"""Pergunta 2: o forecast da Timeform traz informação que o BSP ainda não tem?

Logit condicional por corrida (clogit.py), com a probabilidade implícita no BSP como base.
Se o coeficiente de log p_fc (forecast) for diferente de zero com o BSP no modelo, o forecast
acrescenta informação. Depois:
  A. robustez: controle não linear do BSP, forma alternativa (value_ratio), rank do forecast;
  B. estabilidade: o efeito por mês e por metade do período;
  C. onde o efeito aparece: por faixa de BSP, trap, nº de corredores, categoria, liquidez, pista.
"""
import numpy as np

from clogit import fit_clogit
from common import load_runners

b = load_runners()

# --- Modelos básicos (mesma ordenação do estudo original: corridas por código) ---
c = b[b.clean].copy().reset_index(drop=True)
c["rid"] = c.race.astype("category").cat.codes
c = c.sort_values("rid").reset_index(drop=True)
rid, win = c.rid.values, c.win_lose.values.astype(float)
lb, lf = np.log(c.p_bsp.values), np.log(c.p_fc.values)
for names, X in [(["log_pBSP"], lb[:, None]),
                 (["log_pFC"], lf[:, None]),
                 (["log_pBSP", "log_pFC"], np.c_[lb, lf])]:
    beta, se, ll = fit_clogit(X, rid, win)
    print(names, "beta=", np.round(beta, 4), " se=", np.round(se, 4), " t=", np.round(beta / se, 2),
          " LL=", round(ll, 1), "races", c.rid.nunique())
ll0 = -np.log(c.groupby("rid").size()).sum()
print("LL uniforme", round(ll0, 1))

# --- Robustez e estabilidade ---
c = b[b.clean].copy().sort_values(["race"]).reset_index(drop=True)
rid, win = c.race.values, c.win_lose.values.astype(float)
lb, lf = np.log(c.p_bsp.values), np.log(c.p_fc.values)
lvr = np.log(c.vr.values)

print("== A. controle nao-linear do BSP (quadratico+cubico) ==")
X = np.c_[lb, lb**2, lb**3, lf]
beta, se, ll = fit_clogit(X, rid, win)
print("beta", np.round(beta, 4), "t", np.round(beta / se, 2), "LL", round(ll, 1))
beta0, se0, ll0 = fit_clogit(np.c_[lb, lb**2, lb**3], rid, win)
print("sem fc LL", round(ll0, 1), "LR stat", round(2 * (ll - ll0), 1))

print("== A2. forma alternativa: log(value_ratio) em vez de log p_fc ==")
beta, se, ll = fit_clogit(np.c_[lb, lb**2, lb**3, lvr], rid, win)
print("beta", np.round(beta, 4), "t", np.round(beta / se, 2), "LL", round(ll, 1))

print("== A3. rank do forecast como dummies (controle BSP cubico) ==")
rk = c.forecast_rank.values
D = np.c_[[(rk == k).astype(float) for k in range(2, 7)]].T
beta, se, ll = fit_clogit(np.c_[lb, lb**2, lb**3, D], rid, win)
print("rank2..6 beta", np.round(beta[3:], 3), "t", np.round(beta[3:] / se[3:], 2))

print("== B. estabilidade temporal: coef de log p_fc (controle BSP cubico) por mes ==")
for mth, g in c.groupby("month"):
    idx = g.index.values
    X = np.c_[lb[idx], lb[idx]**2, lb[idx]**3, lf[idx]]
    bt, s_, _ = fit_clogit(X, rid[idx], win[idx])
    print(mth, "n_races", g.race.nunique(), "b_fc=%.3f se=%.3f t=%.2f" % (bt[3], s_[3], bt[3] / s_[3]))

print("== B2. metades ==")
c["half"] = np.where(c.dt < "2026-02-01", "H1 set-jan", "H2 fev-jun")
for h, g in c.groupby("half"):
    idx = g.index.values
    X = np.c_[lb[idx], lb[idx]**2, lb[idx]**3, lf[idx]]
    bt, s_, _ = fit_clogit(X, rid[idx], win[idx])
    print(h, np.round(bt, 3), "t_fc=%.2f" % (bt[3] / s_[3]))

print("== C. interacao com faixa de BSP ==")
for lo, hi in [(1, 3), (3, 6), (6, 12), (12, 25), (25, 1000)]:
    m = ((c.bsp > lo) & (c.bsp <= hi)).values.astype(float)
    bt, s_, _ = fit_clogit(np.c_[lb, lb**2, lb**3, lf * m, lf * (1 - m)], rid, win)
    print(f"BSP ({lo},{hi}] b_fc_in=%.3f t=%.2f" % (bt[3], bt[3] / s_[3]))

# --- Outras interações (base: BSP cúbico + forecast) ---
base = np.c_[lb, lb**2, lb**3, lf]
_, _, llb = fit_clogit(base, rid, win)
print("base LL", round(llb, 1))


def show(label, extra, dof=""):
    bt, se, ll = fit_clogit(np.c_[base, extra], rid, win)
    print(label, np.round(bt[4:], 3), "t", np.round(bt[4:] / se[4:], 2), "LR", round(2 * (ll - llb), 1), dof)


tr = c.trap_number.values
show("trap2..6", np.c_[[(tr == k).astype(float) for k in range(2, 7)]].T, "df5")
n5 = (c.num_runners.values == 5).astype(float)
show("n5 x lb, n5 x lf", np.c_[lb * n5, lf * n5])
for cat in ["D", "O", "H", "B"]:
    m = (c.category.values == cat).astype(float)
    show(f"cat {cat} x lb, x lf", np.c_[lb * m, lf * m])
lv = np.log1p(c.total_matched_volume.values)
lv = lv - lv.mean()
show("logvol x lb, x lf", np.c_[lb * lv, lf * lv])
print("vol quantis", c.total_matched_volume.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())

print("== por pista: b_fc (controle BSP cubico) ==")
for t, g in c.groupby("track_name"):
    idx = g.index.values
    X = np.c_[lb[idx], lb[idx]**2, lb[idx]**3, lf[idx]]
    bt, se, _ = fit_clogit(X, rid[idx], win[idx])
    print(f"{t:15s} races={g.race.nunique():5d} b_fc={bt[3]:+.3f} t={bt[3] / se[3]:+.2f}  b_lb={bt[0]:.3f}")
