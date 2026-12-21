"""Pergunta 10: se existisse um edge pequeno, quanto tempo levaria para prová-lo e quanto renderia?

Usa a carteira de recortes globais de BACK com ROI >= 10% na H1 (script 09) como exemplo de
estratégia candidata e calcula:
  - quantas apostas e meses seriam necessários para provar ROI de 1%, 2% ou 3,5% com t = 2;
  - o volume casado por corrida antes da largada (limite do tamanho das apostas);
  - o lucro esperado por mês em função da stake, se o ROI fosse de 2%.
"""
from common import pnl_back
from recortes import back_dataset, run, select

d = back_dataset()
H2 = d[d.half == "H2"].reset_index(drop=True)
R = run(d, [])
S = R[R.roi1 >= 0.10]
g = H2[select(H2, S, [])]
p = pnl_back(g.bsp.values, g.win_lose.values, .02)
months = H2.month.nunique()
per_month = len(g) / months
print("regras globais escolhidas:", len(S))
print("apostas/mes:", round(per_month), " BSP mediana:", g.bsp.median())
print("ROI:", round(p.mean(), 4), " desvio por aposta:", round(p.std(), 3))
for roi in (0.01, 0.02, 0.035):
    n = (2 * p.std() / roi)**2
    print(f"  p/ provar ROI {roi:.1%} com t=2: {n:,.0f} apostas = {n / per_month:.0f} meses")

print("\nvolume casado pre-off por CORRIDA (mercado WIN inteiro), todas as corridas H2:")
print(H2.groupby("race").total_matched_volume.first().describe(percentiles=[.1, .25, .5, .75, .9]).round(0).to_string())
print("\nvolume da corrida nas apostas selecionadas:")
print(g.total_matched_volume.describe(percentiles=[.1, .25, .5, .75]).round(0).to_string())
for st in (5, 10, 25, 50):
    print(f"  stake EUR{st}: lucro esperado/mes se ROI=2% -> EUR{st * per_month * 0.02:,.0f}; giro/mes EUR{st * per_month:,.0f}")
