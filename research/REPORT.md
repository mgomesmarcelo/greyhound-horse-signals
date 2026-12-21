# Case study: is there an edge in the forecast odds of greyhound races?

*[Português](REPORT.pt.md) · English*

The project collected data from greyhound races in the United Kingdom and mined 50 LAY strategies
that looked very profitable in the backtest. Then a betting bot ran these strategies. Out-of-sample
validation showed that the edge was overfitting. The project was closed and the bot is switched
off. This report documents the analysis that led to that decision.

## In a few lines

- **Question:** can the odds predicted by Timeform (the "forecast"), compared with the final
  Betfair price (the BSP), be used to bet with a profit?
- **Answer:** not in a way that can be exploited. The BSP is very well calibrated. The forecast
  carries real information, but it is small. It does not survive the real execution price or the
  commission.
- **The 50 LAY strategies** that the bot used had an A/E of 0.34 in the backtest and 0.99 out of
  sample. An A/E of 0.34 means that the dogs that were laid won only one third of what the odds
  predicted. Out of sample, they won exactly what the odds predicted.
- **Real money** (797 bets): the result was positive, but it is statistically compatible with
  luck.
- **Decision:** no more money. The infrastructure (data collection, signals, dashboard and bot)
  stays as a portfolio piece, and this report stays as a record of the method.

| Test | Bets | A/E | Reading |
|---|---:|---:|---|
| Backtest of the 50 strategies (Sep 2025–Jun 2026) | 7,526 | 0.34 | looked very profitable |
| Out-of-sample tips (29 Jun–20 Aug 2026) | 1,034 | 0.99 | same as the market |
| Real money (19 Aug–13 Sep 2026) | 797 | 0.84 | positive, but compatible with luck (z = −1.04) |
| Replication: slices chosen in the 1st half of the data and tested in the 2nd | 8,988 | 0.13 → 0.98 | the same collapse |

![A/E of the 50 strategies in the backtest, out of sample and with real money](figures/fig2_estrategias.en.png)

## Context

The project (see the [README](../README.md)) has four parts:

1. daily collection of the Timeform race cards and forecasts, and of the Betfair results, BSPs and
   volumes;
2. signal generation: one row per dog and race, with the BSP, the result, the forecast and the
   P&L of back and lay bets;
3. a Streamlit dashboard to filter the signals (track, grade, odds range, forecast position, trap,
   time of day, day of the week) and save strategies;
4. a daily tips generator that turned the saved strategies into orders for a betting bot running
   on a VPS.

The 50 strategies were built in the dashboard by looking at the historical data. This analysis asks
if they, or any other rule based on the forecast, have a real edge.

### Data

| | |
|---|---|
| Historical period | 6 Sep 2025 to 28 Jun 2026 |
| Races | 33,347 "clean" races: all dogs matched with Betfair and exactly one winner |
| Runners | 182,704 (one dog in one race; WIN market, United Kingdom) |
| Sources | Timeform (race cards and forecast) and Betfair (BSP, result, matched volume) |
| Tips received by the bot | 29 Jun to 20 Aug 2026 |
| Real bets | 797 lays, from 19 Aug to 13 Sep 2026 |

### Glossary

- **Back:** a bet that the dog wins. **Lay:** a bet that the dog does *not* win (you play the role
  of the bookmaker).
- **BSP (Betfair Starting Price):** the final Betfair odds, set when the race starts. 1/BSP is the
  implied probability.
- **Liability:** how much a lay bet loses if the dog wins: stake × (odds − 1).
- **A/E (actual/expected):** actual winners ÷ winners expected from the odds (the sum of 1/odds).
  A/E = 1 means the odds were right. For a layer, an A/E below 1 means profit.
- **Forecast:** the predicted odds that Timeform publishes before the race. **value_ratio (VR)** =
  BSP ÷ forecast odds. With VR < 1, the dog's price got shorter in the market (a steamer); with
  VR > 1, it got longer (a drifter).
- **Out of sample:** data that was not used to choose the strategy.
- **H1 / H2:** the two halves of the historical data, Sep 2025–Jan 2026 and Feb–Jun 2026.
- **t / z:** how many standard deviations the result is from zero (or from A/E = 1). Below 2 in
  absolute value, the result is compatible with luck.

## Method

1. **A/E before profit.** The profit of lays on long shots depends on a few winners. The A/E, with
   its standard deviation (the sum of Bernoulli variables with p = 1/odds), shows how much of the
   result is noise.
2. **Out-of-sample validation in three ways:** an H1/H2 split, a monthly walk-forward (the model
   trains only on the previous months) and the real tips, sent after the strategies were chosen.
3. **Commission.** Betfair charges commission on the net profit of each market. The tests use 2%
   (the rate used in the project) and 5%, for comparison.
4. **Execution price.** The BSP is only known when the race starts. A model that uses the BSP as
   an input must be tested with the price that existed at the time of the decision. This price is
   simulated as BSP × e^(σz), where z is standard normal. In the real bets, the measured σ was about
   0.15.

## Results, question by question

### 1. Is the BSP well calibrated? ([01_calibracao_bsp.py](01_calibracao_bsp.py))

Yes. In 13 of the 15 odds bands, the A/E is between 0.97 and 1.05. The exception is the long
shots: odds from 30 to 50 have an A/E of 0.86 (z = −1.67) and odds above 50 have an A/E of 0.67
(z = −2.46). This is the well-known favourite-longshot bias. In money, it is small: laying all long
shots returns +0.3% to +0.4% on liability, with 2% commission.

![A/E by BSP band](figures/fig1_calibracao_bsp.en.png)

### 2. Does the Timeform forecast add information to the BSP? ([02_forecast_vs_bsp.py](02_forecast_vs_bsp.py))

The model is a conditional logit per race, the standard model for "which of the N dogs wins".

- With the BSP only, the coefficient is 0.997 (t = 104): the BSP alone is already almost the right
  probability.
- When the forecast is added, its coefficient is −0.077 (t = −4.8). The result holds when the
  model includes a non-linear form of the BSP (likelihood ratio test: 22.9).
- The sign is stable: negative in 10 of 10 months, in both halves (t = −2.5 and −4.3) and in all
  BSP bands. The interactions with trap, grade and volume are weak.

**Reading:** for the same BSP, steamers win a little more than the BSP says, and drifters a little
less. The market moves in the right direction, but a little less than it should. The effect is
real and small: if the forecast probability doubles, with the same BSP, the chance of winning falls
by about 5%.

### 3. Does a BSP + forecast model make a profit out of sample? ([03_modelo_walk_forward.py](03_modelo_walk_forward.py))

The test is a monthly walk-forward: the model trains on the previous months and tests on the next
month, from Dec 2025 to Jun 2026 (133,548 runners). It bets when the estimated expected value is
above a threshold.

- The best case is back bets with a 2% threshold and 2% commission. The BSP + forecast model makes
  18,870 bets, with an ROI of +5.05% (t = 2.51); when the forecast rank is added, t goes up to
  2.72.
- But this is the best of 30 tests (3 models × 5 thresholds × 2 commission rates). In the same
  setup, even the BSP-only model, which should have no edge, gives +4.5% (t = 1.5). Also, the model
  uses the BSP as an input, and the BSP only exists when the race starts.
- In a test with the model trained on Sep–Nov, the back ROI with 2% commission is +5.5% without
  noise. With execution noise (deciding with a price from before the start), it falls: σ = 0.05 →
  +3.6%; 0.10 → +2.1%; 0.15 → +1.5%; 0.20 → +0.4%. With 5% commission, it is negative from
  σ = 0.10.

**Reading:** the result is at the limit of what can be measured. With the noise measured in the
real bets (σ ≈ 0.15), about +1.5% is left with 2% commission, and nothing with 5%.

### 4. The 50 LAY strategies in the backtest ([04_estrategias_in_sample.py](04_estrategias_in_sample.py))

The 50 strategies that the bot ran were chosen in the dashboard by filtering the historical data by
track, grade, BSP range, forecast position, trap and time of day. The script applies the filters
again and checks the result against the dashboard: the counts match for all 50 strategies.

- There are 7,526 unique bets. 112 dogs won, against 330.1 expected from the BSP: A/E = 0.34
  (z = −12.4).
- The model from question 2 was applied to the 7,459 of these bets that are in clean races. In
  them, 110 dogs won; the BSP expected 326.8 and the model expected 312.4. The model's A/E relative
  to the BSP is 0.956: the available information explains an edge of about 4%, not 66%. The rest
  is luck that was selected.
- Even according to the model, the expected value was +0.2% on liability, with 2% commission.

### 5. Did the strategies work after they were chosen? ([05_estrategias_fora_da_amostra.py](05_estrategias_fora_da_amostra.py))

The test uses the tips that the bot really received, from 29 Jun to 20 Aug 2026 (after the
strategies were chosen), joined with the official results. Only tips where the BSP was inside the
odds range sent to the bot are counted.

- There are 1,034 bets: 47 winners against 47.5 expected. A/E = 0.99 (95% confidence interval:
  0.71 to 1.26).
- The ROI was +0.27% on liability, with 2% commission: zero, within the noise.
- By month: July 0.99, August 0.98. Unique bets only: 0.95. With the trap filter applied: 0.94.
  None of these cuts changes the conclusion.

### 6. And with real money? ([06_dinheiro_real.py](06_dinheiro_real.py))

These are 797 lays placed by the bot from 19 Aug to 13 Sep 2026, taken from the Betfair
statements. The report shows only relative metrics.

- 35 dogs won, against 41.4 expected from the matched odds: A/E = 0.84 (95% interval: 0.55 to
  1.14; z = −1.04).
- The ROI before commission was +19.9% on stake and +0.78% on liability. After 2% commission, it
  was +18.0% on stake. In lays on long shots, the stake is small compared with the liability: the
  right measure of risk is the liability.
- The matched odds divided by the BSP have a median of 1.00, but a standard deviation of 0.15 in
  log. The execution price is a noisy version of the BSP.
- A Monte Carlo simulation at the bot's pace (about 920 bets per month), with 2% commission, gives
  the following. If the true A/E is 1.00, the chance of ending 12 months with a loss is 65%. Even
  with the A/E of 0.956 that the model suggests, this chance is 30%. Proving this A/E statistically
  would need about 157 thousand bets, or about 170 months.

### 7. Is the PLACE market less efficient? ([07_mercado_place.py](07_mercado_place.py))

- The place BSP is also well calibrated: the A/E is between 0.99 and 1.02 in all bands up to odds
  of 10, and 0.93 above that.
- The win BSP and the forecast add information to the place BSP (forecast: t = −6.3).
- The walk-forward looked promising: back bets with 2% commission gave +2.4% (t = 3.6). But part of
  this came from prices that made no sense. For 172 runners, the place BSP was at least 1.5 times
  above the fair price from the Harville model, and the place A/E in this group was 1.85. For 92
  runners, a place paid more than a win (34 placed against 17.1 expected). These are few cases, and
  it is not possible to know if they were prices that could really be traded.
- Without the 172 cases, back bets return +1.45% (t = 2.3) with 2% commission and +0.85%
  (t = 0.7) with 5%. Lay bets return about +0.7% on liability (t = 2.4).

**Reading:** the place market is the most interesting lead, but the margins are about 1% and were
not tested with a real execution price.

### 8. Do simple back rules work? ([08_regras_de_back.py](08_regras_de_back.py))

Back ROI with 2% commission, in both halves of the historical data:

| Rule | Runners | ROI H1 | ROI H2 |
|---|---:|---:|---:|
| All runners (reference) | 182,704 | −2.8% | −2.2% |
| Forecast favourite | 33,347 | −4.0% | −4.5% |
| Steamer (VR ≤ 0.7) | 20,819 | +0.6% | +0.2% |
| Strong steamer (VR ≤ 0.6) | 12,128 | +2.7% (t = 1.3) | +2.4% (t = 1.2) |

The steamer is the only idea that repeats in both halves, and even so it is not significant. In
practice, the VR is calculated with a price from before the start, and the bet is settled at that
price. With this noise, the VR ≤ 0.7 rule falls to −1.9% (σ = 0.10) and −5.3% (σ = 0.15). The rule
starts to pick exactly the dogs whose current price is low by chance, and the bet gets that worse
price.

### 9. Does mining data slices find something that keeps working? ([09_mineracao_de_recortes.py](09_mineracao_de_recortes.py))

This question repeats, on a large scale, the process that created the 50 strategies: test thousands
of filter combinations, choose the best ones in H1 and see what happens in H2.

**Lays on long shots by track × grade**, in the style of the 50 strategies: 15,473 slices tested.
The 2,286 slices with an A/E below 0.35 in H1 (average 0.13) went to 0.98 in H2, in 8,988 unique
bets. The ROI was +0.14% on liability with 2% commission: zero.

**Back bets at four grouping levels**, 32,819 slices in total. Each row shows the slices with an
ROI ≥ 10% in H1 and the result of their unique bets in H2:

| Level | Slices tested | Chosen | Average ROI H1 | ROI H2 (2%) | t H2 | ROI H2 with 15% noise |
|---|---:|---:|---:|---:|---:|---:|
| Global | 911 | 34 | +23.7% | +3.8% | 1.3 | +2.7% |
| Grade | 3,941 | 564 | +20.0% | +2.7% | 1.6 | +1.2% |
| Track | 10,981 | 1,833 | +21.1% | −0.1% | −0.1 | −0.05% |
| Track × grade | 16,986 | 3,505 | +22.8% | −1.2% | −1.1 | −0.9% |

For reference, betting on all runners in H2 gives −2.2%. The finer the slice, the worse the result
out of sample. Choosing by significance (t ≥ 2 in H1) gives the same picture: for track × grade,
the ROI goes from +42.7% in H1 to +0.8% in H2. Only the global steamer rules keep something, and
without significance. With 5% commission, they fall to between +0.7% and +1.2% (t < 0.5).

### 10. If the steamer edge is real, how much is it worth? ([10_capacidade.py](10_capacidade.py))

The 34 global rules from question 9 give about 1,600 bets per month, with a median BSP of 7.8. The
standard deviation per bet is 2.6 times the stake. So, to confirm an ROI with t = 2, you need:

| True ROI | Bets | Months |
|---:|---:|---:|
| 1.0% | 272,688 | 170 |
| 2.0% | 68,172 | 43 |
| 3.5% | 22,260 | 14 |

The volume matched before the start is about €14.7 thousand per race (median of the whole WIN
market). This means the market can take modest stakes. Even so, with an ROI of 2% and a €10 stake,
the expected profit would be about €320 per month: little for the risk and for the time needed to
confirm it.

## Problems found along the way

- **The bot did not run exactly the backtest strategy.** The daily tips generator ignored the
  trap, time-of-day and day-of-week filters that the dashboard applied. When 59 days of tips
  (Apr–Jun 2026) are generated again with the filters, 22% of the tip rows (3,231 of 14,530) are
  removed: they were outside the tested definition. In one of the strategies (Romford, grade A),
  there were 1,821 selections against 243 with the filters. The error was fixed in this review:
  the filter logic moved to a single module (`src/core/strategy_filters.py`), used by both the
  dashboard and the generator. The effect on the result was small: with the trap filter, the
  out-of-sample A/E is 0.94 instead of 0.99.
- **Mild look-ahead in the backtest.** In the historical data, the forecast position
  (`forecast_rank`) and the number of runners (`num_runners`) are calculated with the dogs that
  actually ran. Before the race, the bot saw the full race card. This helps the backtest, but it
  does not explain the fall from 0.34 to 0.99: the replication in question 9 uses only historical
  data, with the same look-ahead in both halves, and shows the same collapse.
- **Filters on the final BSP.** The odds ranges of the strategies use the BSP, which is only known
  when the race starts. The bot decided with the current price. Questions 3, 6 and 8 measure the
  cost of this.
- **Multiple comparisons.** The dashboard allows testing thousands of filter combinations. With
  thousands of slices, many look excellent just by chance. No single significance test protects
  against this; only out-of-sample validation does.

## Lessons

1. Set aside the validation data **before** starting to mine, and decide the selection rule before
   looking at the result.
2. Compare the backtest result with what an honest model expects (here, an A/E of 0.956 against
   0.34). A huge difference is a sign of selection, not of an edge.
3. Test with the price available at the time of the decision, never with the final price.
4. Calculate how many bets you need to confirm the edge before risking money.
5. The backtest and the live execution must use the same code. Here, two implementations of the
   same filters drifted apart and nobody noticed.

## Limitations

- The historical data covers one season (10 months), in the United Kingdom only.
- The real-money sample is small (797 bets).
- The execution noise is modelled as lognormal and independent between runners, which is a
  simplification.
- The "clean" races exclude races with dogs not matched with Betfair and races without exactly one
  winner (dead heats or missing results).

## How to reproduce

The scripts in this folder reorganise the original analysis scripts, one question per script. The
outputs were checked number by number against the originals. The code and comments are in
Portuguese, like the rest of the project.

```bash
pip install -r requirements.txt -r research/requirements.txt
cd research
python 01_calibracao_bsp.py      # and so on, up to 11_figuras.py
```

- Script 05 needs the file created by 04. Script 11 needs the files created by scripts 04, 05 and
  06.
- Intermediate files go to `data/research/`.
- **The data is not part of the repository.** The signals and results come from Timeform and
  Betfair, collected by the project itself, and are not redistributed (terms of use of the
  sources). The 50 strategies, the tips received by the bot and the betting statements are
  private. The expected paths are in [common.py](common.py).

| Script | Question |
|---|---|
| [01_calibracao_bsp.py](01_calibracao_bsp.py) | Is the BSP well calibrated? |
| [02_forecast_vs_bsp.py](02_forecast_vs_bsp.py) | Does the forecast add information to the BSP? |
| [03_modelo_walk_forward.py](03_modelo_walk_forward.py) | Does a BSP + forecast model make a profit out of sample? |
| [04_estrategias_in_sample.py](04_estrategias_in_sample.py) | The 50 strategies in the backtest |
| [05_estrategias_fora_da_amostra.py](05_estrategias_fora_da_amostra.py) | The strategies after they were chosen |
| [06_dinheiro_real.py](06_dinheiro_real.py) | The real-money bets |
| [07_mercado_place.py](07_mercado_place.py) | The place market |
| [08_regras_de_back.py](08_regras_de_back.py) | Simple back rules |
| [09_mineracao_de_recortes.py](09_mineracao_de_recortes.py) | Slice mining, H1 → H2 |
| [10_capacidade.py](10_capacidade.py) | Time to confirm and liquidity |
| [11_figuras.py](11_figuras.py) | Figures for this report |
| [common.py](common.py), [clogit.py](clogit.py), [recortes.py](recortes.py) | Shared functions |
