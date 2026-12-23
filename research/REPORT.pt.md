# Estudo de caso: existe vantagem nas odds de forecast das corridas de galgos?

*Português · [English](REPORT.md)*

O projeto coletou dados de corridas de galgos no Reino Unido e minerou 50 estratégias de LAY que
pareciam muito lucrativas no backtest. Depois, um robô de apostas executou essas estratégias. A
validação fora da amostra mostrou que a vantagem era overfitting. O projeto foi encerrado e o robô
está desligado. Este relatório documenta a análise que levou a essa decisão.

## Em poucas linhas

- **Pergunta:** as odds previstas pela Timeform (o "forecast"), comparadas com o preço final da
  Betfair (o BSP), permitem apostar com lucro?
- **Resposta:** não de forma explorável. O BSP é muito bem calibrado. O forecast traz uma informação
  real, porém pequena. Ela não sobrevive ao preço de execução real nem à comissão.
- **As 50 estratégias LAY** que o robô usava tiveram A/E de 0,34 no backtest e de 0,99 fora da
  amostra. A/E de 0,34 quer dizer que os galgos apostados contra venceram um terço do que as odds
  previam. Fora da amostra, eles venceram exatamente o previsto.
- **Dinheiro real** (797 apostas): o resultado foi positivo, mas é estatisticamente compatível com
  sorte.
- **Decisão:** não colocar mais dinheiro. A infraestrutura (coleta, sinais, dashboard e robô) fica
  como portfólio, e este relatório, como registro do método.

| Teste | Apostas | A/E | Leitura |
|---|---:|---:|---|
| Backtest das 50 estratégias (set/2025–jun/2026) | 7.526 | 0,34 | parecia muito lucrativo |
| Dicas fora da amostra (29/jun–20/ago/2026) | 1.034 | 0,99 | igual ao mercado |
| Dinheiro real (19/ago–13/set/2026) | 797 | 0,84 | positivo, mas compatível com sorte (z = −1,04) |
| Replicação: recortes escolhidos na 1ª metade dos dados e testados na 2ª | 8.988 | 0,13 → 0,98 | o mesmo colapso |

![A/E das 50 estratégias no backtest, fora da amostra e com dinheiro real](figures/fig2_estrategias.pt.png)

## Contexto

O projeto (veja o [README](../README.pt.md)) tem quatro partes:

1. coleta diária dos cards e do forecast da Timeform e dos resultados, BSPs e volumes da Betfair;
2. geração de sinais: uma linha por galgo e corrida, com o BSP, o resultado, o forecast e o P&L
   de back e de lay;
3. um dashboard em Streamlit para filtrar os sinais (pista, categoria, faixa de odds, posição no
   forecast, trap, horário, dia da semana) e salvar estratégias;
4. um gerador de dicas diárias que transformava as estratégias salvas em ordens para um robô de
   apostas rodando numa VPS.

As 50 estratégias foram montadas no dashboard, olhando o histórico. Esta análise pergunta se elas,
ou qualquer outra regra baseada no forecast, têm vantagem real.

### Dados

| | |
|---|---|
| Período do histórico | 6/set/2025 a 28/jun/2026 |
| Corridas | 33.347 corridas "limpas": todos os galgos casados com a Betfair e exatamente um vencedor |
| Participações | 182.704 (um galgo numa corrida; mercado WIN, Reino Unido) |
| Fontes | Timeform (cards e forecast) e Betfair (BSP, resultado, volume casado) |
| Dicas recebidas pelo robô | 29/jun a 20/ago/2026 |
| Apostas reais | 797 lays, de 19/ago a 13/set/2026 |

### Glossário

- **Back:** apostar que o galgo vence. **Lay:** apostar que ele *não* vence (você faz o papel da
  casa de apostas).
- **BSP (Betfair Starting Price):** a odd final da Betfair, fixada na largada. 1/BSP é a
  probabilidade implícita.
- **Responsabilidade (liability):** quanto um lay perde se o galgo vencer: stake × (odd − 1).
- **A/E (actual/expected):** vencedores reais ÷ vencedores esperados pelas odds (a soma de 1/odd).
  A/E = 1 quer dizer que as odds estavam certas. Para quem faz lay, A/E abaixo de 1 é lucro.
- **Forecast:** as odds previstas que a Timeform publica antes da corrida. **value_ratio (VR)** =
  BSP ÷ odd do forecast. Com VR < 1, o galgo "encurtou" no mercado (steamer); com VR > 1, ele
  "alongou" (drifter).
- **Fora da amostra:** dados que não foram usados para escolher a estratégia.
- **H1 / H2:** as duas metades do histórico, set/2025–jan/2026 e fev–jun/2026.
- **t / z:** a quantos desvios-padrão o resultado está de zero (ou de A/E = 1). Abaixo de 2 em
  valor absoluto, o resultado é compatível com sorte.

## Método

1. **A/E antes de lucro.** O lucro de lays em zebras depende de poucos vencedores. O A/E, com o
   seu desvio-padrão (a soma de variáveis de Bernoulli com p = 1/odd), mostra quanto do resultado é
   ruído.
2. **Validação fora da amostra em três formas:** divisão H1/H2, walk-forward mensal (o modelo
   treina só com os meses anteriores) e as dicas reais, posteriores à escolha das estratégias.
3. **Comissão.** A Betfair cobra comissão sobre o lucro líquido de cada mercado. Os testes usam
   2% (a taxa usada no projeto) e 5%, para comparação.
4. **Preço de execução.** O BSP só é conhecido na largada. Um modelo que usa o BSP como entrada
   precisa ser testado com o preço que existiria na hora da decisão. Esse preço é simulado como
   BSP × e^(σz), com z normal padrão. Nas apostas reais, o σ medido foi de cerca de 0,15.

## Resultados, pergunta por pergunta

### 1. O BSP é bem calibrado? ([01_calibracao_bsp.py](01_calibracao_bsp.py))

Sim. Em 13 das 15 faixas de odds, o A/E fica entre 0,97 e 1,05. A exceção são as zebras: odds de
30 a 50 têm A/E 0,86 (z = −1,67) e odds acima de 50, A/E 0,67 (z = −2,46). É o conhecido viés de
zebra (favourite-longshot bias). Em dinheiro, ele é pequeno: fazer lay de todas as zebras rende de
+0,3% a +0,4% sobre a responsabilidade, com 2% de comissão.

![A/E por faixa de BSP](figures/fig1_calibracao_bsp.pt.png)

### 2. O forecast da Timeform acrescenta informação ao BSP? ([02_forecast_vs_bsp.py](02_forecast_vs_bsp.py))

O modelo é um logit condicional por corrida, o modelo padrão para "qual dos N galgos vence".

- Só com o BSP, o coeficiente é 0,997 (t = 104): o BSP sozinho já é praticamente a probabilidade
  certa.
- Com o forecast junto, o forecast entra com coeficiente −0,077 (t = −4,8). O resultado se mantém
  quando o modelo inclui uma forma não linear do BSP (teste de razão de verossimilhança: 22,9).
- O sinal é estável: negativo em 10 de 10 meses, nas duas metades (t = −2,5 e −4,3) e em todas as
  faixas de BSP. As interações com trap, categoria e volume são fracas.

**Leitura:** dado o BSP, os steamers vencem um pouco mais do que o BSP indica, e os drifters um
pouco menos. O mercado se move na direção certa, mas um pouco menos do que deveria. O efeito é real
e pequeno: se a probabilidade do forecast dobra, com o mesmo BSP, a chance de vitória cai cerca de
5%.

### 3. Um modelo BSP + forecast dá lucro fora da amostra? ([03_modelo_walk_forward.py](03_modelo_walk_forward.py))

O teste é um walk-forward mensal: o modelo treina com os meses anteriores e testa no mês seguinte,
de dez/2025 a jun/2026 (133.548 galgos). Ele aposta quando o valor esperado estimado passa de um
limiar.

- O melhor caso é back com limiar de 2% e comissão de 2%. O modelo BSP + forecast faz 18.870
  apostas, com ROI de +5,05% (t = 2,51); somando o rank do forecast, o t sobe para 2,72.
- Mas esse é o melhor de 30 testes (3 modelos × 5 limiares × 2 comissões). Na mesma configuração,
  até o modelo só com o BSP, que não deveria ter vantagem, dá +4,5% (t = 1,5). Além disso, o
  modelo usa o BSP como entrada, e o BSP só existe na largada.
- Num teste com o modelo treinado em set–nov, o ROI de back com 2% de comissão é de +5,5% sem
  ruído. Com ruído de execução (decidir com um preço anterior à largada), ele cai: σ = 0,05 →
  +3,6%; 0,10 → +2,1%; 0,15 → +1,5%; 0,20 → +0,4%. Com 5% de comissão, ele fica negativo a partir
  de σ = 0,10.

**Leitura:** o resultado está no limite do mensurável. Com o ruído medido nas apostas reais
(σ ≈ 0,15), sobra cerca de +1,5% com 2% de comissão, e nada com 5%.

### 4. As 50 estratégias LAY no backtest ([04_estrategias_in_sample.py](04_estrategias_in_sample.py))

As 50 estratégias que o robô executava foram escolhidas no dashboard, filtrando o histórico por
pista, categoria, faixa de BSP, posição no forecast, trap e horário. O script reaplica os filtros e
confere o resultado com o dashboard: as contagens batem nas 50 estratégias.

- São 7.526 apostas únicas. Venceram 112 galgos, contra 330,1 esperados pelo BSP: A/E = 0,34
  (z = −12,4).
- O modelo da pergunta 2 foi aplicado às 7.459 dessas apostas que caem em corridas limpas. Nelas,
  venceram 110 galgos; o BSP esperava 326,8 e o modelo, 312,4. O A/E do modelo em relação ao BSP é
  de 0,956: a informação disponível explica uma vantagem de cerca de 4%, não de 66%. O resto é
  sorte que foi selecionada.
- Mesmo pelo modelo, o valor esperado era de +0,2% sobre a responsabilidade, com 2% de comissão.

### 5. As estratégias funcionaram depois de escolhidas? ([05_estrategias_fora_da_amostra.py](05_estrategias_fora_da_amostra.py))

O teste usa as dicas que o robô recebeu de verdade, de 29/jun a 20/ago/2026 (depois da escolha
das estratégias), cruzadas com os resultados oficiais. Só contam as dicas em que o BSP caiu dentro
da faixa de odds enviada ao robô.

- São 1.034 apostas: 47 vencedores contra 47,5 esperados. A/E = 0,99 (intervalo de confiança de
  95%: 0,71 a 1,26).
- O ROI foi de +0,27% sobre a responsabilidade, com 2% de comissão: zero, dentro do ruído.
- Por mês: julho 0,99, agosto 0,98. Contando só apostas únicas: 0,95. Com o filtro de trap
  aplicado: 0,94. Nenhum desses recortes muda a conclusão.

### 6. E com dinheiro real? ([06_dinheiro_real.py](06_dinheiro_real.py))

São 797 lays executados pelo robô de 19/ago a 13/set/2026, tirados dos extratos da Betfair. O
relatório mostra só métricas relativas.

- Venceram 35 galgos, contra 41,4 esperados pelas odds casadas: A/E = 0,84 (intervalo de 95%: 0,55
  a 1,14; z = −1,04).
- O ROI antes da comissão foi de +19,9% sobre a stake e de +0,78% sobre a responsabilidade. Depois
  de 2% de comissão, ficou em +18,0% sobre a stake. Em lays de zebra, a stake é pequena perto da
  responsabilidade: a medida de risco correta é a responsabilidade.
- As odds casadas, divididas pelo BSP, têm mediana de 1,00, mas desvio-padrão de 0,15 no log. O
  preço de execução é uma versão ruidosa do BSP.
- Uma simulação de Monte Carlo no ritmo do robô (cerca de 920 apostas por mês), com 2% de comissão,
  dá o seguinte. Se o A/E verdadeiro for 1,00, a chance de fechar 12 meses no prejuízo é de 65%.
  Mesmo com o A/E de 0,956 que o modelo sugere, essa chance é de 30%. Provar esse A/E
  estatisticamente exigiria cerca de 157 mil apostas, ou cerca de 170 meses.

### 7. O mercado PLACE é menos eficiente? ([07_mercado_place.py](07_mercado_place.py))

- O BSP de place também é bem calibrado: o A/E fica entre 0,99 e 1,02 em todas as faixas até a
  odd 10, e em 0,93 acima disso.
- O BSP de win e o forecast acrescentam informação ao BSP de place (forecast: t = −6,3).
- O walk-forward parecia promissor: back com 2% de comissão deu +2,4% (t = 3,6). Mas parte disso
  vinha de preços incoerentes. Em 172 galgos, o BSP de place estava pelo menos 1,5 vez acima do
  preço justo pelo modelo de Harville, e o A/E de place nesse grupo foi de 1,85. Em 92 galgos,
  colocar pagava mais do que vencer (34 colocações contra 17,1 esperadas). São poucos casos, e não
  dá para saber se eram preços realmente negociáveis.
- Sem os 172 casos, o back rende +1,45% (t = 2,3) com 2% de comissão e +0,85% (t = 0,7) com 5%. O
  lay rende cerca de +0,7% sobre a responsabilidade (t = 2,4).

**Leitura:** o mercado place é a pista mais interessante, mas as margens são de cerca de 1% e não
foram testadas com preço real de execução.

### 8. Regras simples de back funcionam? ([08_regras_de_back.py](08_regras_de_back.py))

ROI de back com 2% de comissão, nas duas metades do histórico:

| Regra | Galgos | ROI H1 | ROI H2 |
|---|---:|---:|---:|
| Todos os galgos (referência) | 182.704 | −2,8% | −2,2% |
| Favorito do forecast | 33.347 | −4,0% | −4,5% |
| Steamer (VR ≤ 0,7) | 20.819 | +0,6% | +0,2% |
| Steamer forte (VR ≤ 0,6) | 12.128 | +2,7% (t = 1,3) | +2,4% (t = 1,2) |

O steamer é a única ideia que se repete nas duas metades, e mesmo assim sem significância. Na
prática, o VR é calculado com um preço anterior à largada, e a aposta é liquidada nesse preço. Com
esse ruído, a regra VR ≤ 0,7 cai para −1,9% (σ = 0,10) e −5,3% (σ = 0,15). A regra passa a escolher
justamente os galgos cujo preço da hora está baixo por acaso, e a aposta paga esse preço pior.

### 9. Garimpar recortes encontra algo que continua funcionando? ([09_mineracao_de_recortes.py](09_mineracao_de_recortes.py))

Esta pergunta reproduz, em grande escala, o processo que gerou as 50 estratégias: testar milhares
de combinações de filtros, escolher as melhores na H1 e ver o que acontece na H2.

**Lay de zebras por pista × categoria**, no estilo das 50 estratégias: 15.473 recortes testados.
Os 2.286 recortes com A/E abaixo de 0,35 na H1 (média de 0,13) foram para 0,98 na H2, em 8.988
apostas únicas. O ROI foi de +0,14% sobre a responsabilidade com 2% de comissão: zero.

**Back em quatro níveis de agrupamento**, 32.819 recortes no total. Cada linha mostra os recortes
com ROI ≥ 10% na H1 e o resultado das apostas únicas desses recortes na H2:

| Nível | Recortes testados | Escolhidos | ROI médio H1 | ROI H2 (2%) | t H2 | ROI H2 com ruído de 15% |
|---|---:|---:|---:|---:|---:|---:|
| Global | 911 | 34 | +23,7% | +3,8% | 1,3 | +2,7% |
| Categoria | 3.941 | 564 | +20,0% | +2,7% | 1,6 | +1,2% |
| Pista | 10.981 | 1.833 | +21,1% | −0,1% | −0,1 | −0,05% |
| Pista × categoria | 16.986 | 3.505 | +22,8% | −1,2% | −1,1 | −0,9% |

Como referência, apostar em todos os galgos na H2 dá −2,2%. Quanto mais fino o recorte, pior o
resultado fora da amostra. Escolher pela significância (t ≥ 2 na H1) dá o mesmo quadro: em pista ×
categoria, o ROI vai de +42,7% na H1 para +0,8% na H2. Só as regras globais de steamer mantêm algo,
e sem significância. Com 5% de comissão, elas caem para algo entre +0,7% e +1,2% (t < 0,5).

### 10. Se a vantagem do steamer for real, quanto ela vale? ([10_capacidade.py](10_capacidade.py))

As 34 regras globais da pergunta 9 geram cerca de 1.600 apostas por mês, com BSP mediano de 7,8. O
desvio-padrão por aposta é de 2,6 vezes a stake. Com isso, confirmar um ROI com t = 2 exige:

| ROI verdadeiro | Apostas | Meses |
|---:|---:|---:|
| 1,0% | 272.688 | 170 |
| 2,0% | 68.172 | 43 |
| 3,5% | 22.260 | 14 |

O volume casado antes da largada é de cerca de €14,7 mil por corrida (mediana do mercado WIN
inteiro). Ou seja, o mercado aguenta stakes modestas. Mesmo assim, com ROI de 2% e stake de €10, o
lucro esperado seria de cerca de €320 por mês: pouco para o risco e para o tempo necessário até a
confirmação.

## Problemas encontrados no caminho

- **O robô não executava exatamente a estratégia do backtest.** O gerador de dicas diárias
  ignorava os filtros de trap, faixa horária e dia da semana que o dashboard aplicava. Regerando 59
  dias de dicas (abr–jun/2026) com os filtros, 22% das linhas de dicas (3.231 de 14.530) saem: elas
  estavam fora da definição testada. Numa
  das estratégias (Romford, categoria A), eram 1.821 seleções contra 243 com os filtros. O erro foi
  corrigido nesta revisão: a lógica dos filtros foi para um módulo único
  (`src/core/strategy_filters.py`), usado pelo dashboard e pelo gerador. O efeito no resultado foi
  pequeno: com o filtro de trap, o A/E fora da amostra é de 0,94, em vez de 0,99.
- **Look-ahead leve no backtest.** No histórico, a posição no forecast (`forecast_rank`) e o número
  de corredores (`num_runners`) são calculados com os galgos que de fato correram. Antes da
  corrida, o robô via o card completo. Isso favorece o backtest, mas não explica a queda de 0,34
  para 0,99: a replicação da pergunta 9 usa só dados históricos, com o mesmo look-ahead nas duas
  metades, e mostra o mesmo colapso.
- **Filtros pelo BSP final.** As faixas de odds das estratégias usam o BSP, que só é conhecido na
  largada. O robô decidia com o preço da hora. As perguntas 3, 6 e 8 medem o custo disso.
- **Comparações múltiplas.** O dashboard permite testar milhares de combinações de filtros. Com
  milhares de recortes, muitos parecem excelentes por puro acaso. Nenhum teste de significância
  isolado protege contra isso; só a validação fora da amostra protege.

## Lições

1. Separar os dados de validação **antes** de começar a minerar, e decidir a regra de escolha
   antes de olhar o resultado.
2. Comparar o resultado do backtest com o que um modelo honesto espera (aqui, A/E de 0,956 contra
   0,34). Uma diferença enorme é sinal de seleção, não de vantagem.
3. Testar com o preço disponível na hora da decisão, nunca com o preço final.
4. Calcular quantas apostas são necessárias para confirmar a vantagem antes de arriscar dinheiro.
5. O backtest e a execução ao vivo precisam usar o mesmo código. Aqui, duas implementações dos
   mesmos filtros divergiram sem ninguém perceber.

## Limitações

- O histórico cobre uma temporada (10 meses), só do Reino Unido.
- A amostra de dinheiro real é pequena (797 apostas).
- O ruído de execução é modelado como lognormal e independente entre galgos, o que é uma
  simplificação.
- As corridas "limpas" excluem as corridas com galgos não casados com a Betfair e as que não têm
  exatamente um vencedor (empates ou resultado faltando).

## Como reproduzir

Os scripts desta pasta reorganizam, uma pergunta por script, os scripts originais da análise. As
saídas foram conferidas número a número contra as originais. O código e os comentários estão em
português, como no resto do projeto.

```bash
pip install -r requirements.txt -r research/requirements.txt
cd research
python 01_calibracao_bsp.py      # e assim por diante, até 11_figuras.py
```

- O script 05 precisa do arquivo gerado pelo 04. O script 11 precisa dos arquivos gerados pelos
  scripts 04, 05 e 06.
- Os arquivos intermediários vão para `data/research/`.
- **Os dados não fazem parte do repositório.** Os sinais e resultados vêm da Timeform e da Betfair,
  coletados pelo próprio projeto, e não são redistribuídos (termos de uso das fontes). As 50
  estratégias, as dicas recebidas pelo robô e os extratos de apostas são privados. Os caminhos
  esperados estão em [common.py](common.py).

| Script | Pergunta |
|---|---|
| [01_calibracao_bsp.py](01_calibracao_bsp.py) | O BSP é bem calibrado? |
| [02_forecast_vs_bsp.py](02_forecast_vs_bsp.py) | O forecast acrescenta informação ao BSP? |
| [03_modelo_walk_forward.py](03_modelo_walk_forward.py) | Um modelo BSP + forecast dá lucro fora da amostra? |
| [04_estrategias_in_sample.py](04_estrategias_in_sample.py) | As 50 estratégias no backtest |
| [05_estrategias_fora_da_amostra.py](05_estrategias_fora_da_amostra.py) | As estratégias depois de escolhidas |
| [06_dinheiro_real.py](06_dinheiro_real.py) | As apostas com dinheiro real |
| [07_mercado_place.py](07_mercado_place.py) | O mercado place |
| [08_regras_de_back.py](08_regras_de_back.py) | Regras simples de back |
| [09_mineracao_de_recortes.py](09_mineracao_de_recortes.py) | Mineração de recortes, H1 → H2 |
| [10_capacidade.py](10_capacidade.py) | Tempo de confirmação e liquidez |
| [11_figuras.py](11_figuras.py) | Figuras deste relatório |
| [common.py](common.py), [clogit.py](clogit.py), [recortes.py](recortes.py) | Funções compartilhadas |
