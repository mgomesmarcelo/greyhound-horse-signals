# Betting signals for greyhound and horse racing: a case study of overfitting

*[Português](README.pt.md) · English*

[![CI](https://github.com/mgomesmarcelo/greyhound-horse-signals/actions/workflows/ci.yml/badge.svg)](https://github.com/mgomesmarcelo/greyhound-horse-signals/actions/workflows/ci.yml)

A complete data system for betting on the Betfair Exchange. It collects data every day,
calculates signals with the profit of each bet, shows everything in dashboards and sends orders
to a betting bot. The system ran on a VPS, with real money.

The statistical analysis showed that the edge of the strategies was **overfitting**. The bot was
turned off and the project stays as a case study: the code, the method and what went wrong.

## Main result

- The **50 LAY strategies** built in the dashboard had an **A/E of 0.34** in the backtest: the
  greyhounds we bet against won only one third of what the odds predicted. **Out of sample, the
  A/E was 0.99**: the same as the market.
- With **real money** (797 bets), the result was positive, but statistically consistent with
  luck.
- The final Betfair price (BSP) is very well calibrated. The Timeform forecast has real
  information, but it is too small to pay the commission and the execution price.

![A/E of the 50 strategies in the backtest, out of sample and with real money](research/figures/fig2_estrategias.en.png)

The full report, with the method, the data and the lessons, is in
[research/REPORT.md](research/REPORT.md).

## How the system works

```mermaid
flowchart LR
    A["Timeform, Betfair<br/>and Sporting Life"] -->|"Selenium, every day"| B["data/<br/>CSV and Parquet"]
    B --> C["Signals<br/>back and lay profit<br/>per runner"]
    C --> D["Streamlit dashboards<br/>filters and strategies"]
    D -->|"saved strategies"| E["Daily tips<br/>generator"]
    E --> F["FastAPI API<br/>CSV feed with token"]
    F --> G["Betting bot<br/>(BF Bot Manager)"]
    C --> H["research/<br/>statistical analysis"]
```

1. **Collection.** Scrapers with Selenium and BeautifulSoup read the race cards and the forecast
   from Timeform, the results from Sporting Life and the results, BSPs and volumes from Betfair.
   Runner and track names are normalized to match the sources. For greyhounds alone, this was more
   than 33,000 UK races, from Sep 2025 to Jun 2026.
2. **Signals.** One row per runner and race, with the BSP, the result and the profit of back and
   lay, after the Betfair commission (2% for greyhounds, 6.5% for horses).
3. **Dashboards.** Two Streamlit apps, with login, to filter the signals by track, category, odds
   range, forecast position, trap, time of day and day of the week. They show profit, ROI and
   drawdown, and save the strategy to a CSV file. The greyhound app also simulates a daily stop
   loss.
4. **Execution.** A generator turns the saved strategies into the tips of the day. A FastAPI API
   serves these tips to the betting bot.
5. **Tracking.** A Node.js panel shows the history of real bets, and a dashboard matches the
   Betfair statement with the system signals.

The horse racing part uses the same structure, but it was not part of the study, which is only
about greyhounds.

## My role in the project

A personal project, built over more than a year with AI assistants (Cursor and Claude Code). I
worked as the product owner: I defined what the system should do, checked every delivery and made
the decisions. The AI wrote the code.

- **Product:** I designed the full flow, from the daily data collection to the betting bot: which
  sources to use, which filters and strategies to test, what each dashboard shows and how the tips
  reach the bot.
- **Market knowledge:** I brought the logic of Betfair betting into the system: back and lay, BSP,
  commission and liability.
- **Validation:** I tested each version in the dashboards, checking the numbers against what I
  expected. When something did not match, I described the problem until the fix worked.
- **Data-driven decisions:** I asked for a rigorous test of the strategies on out-of-sample data,
  accepted the negative result and published the project as a case study.

Before publication, the project got automated tests (pytest), linting (ruff) and CI on GitHub
Actions.

## What I learned

- **Separate the validation data before mining.** With thousands of filter combinations, many look
  excellent by pure chance. Only out-of-sample validation protects against this.
- **Distrust a backtest that is too good.** An honest model expected an A/E of 0.956; the backtest
  showed 0.34. A difference this big is a sign of selection, not of an edge.
- **The backtest and the live execution must use the same code.** The tips generator ignored three
  filters that the dashboard applied: 22% of the tips were outside the tested strategy. The fix put
  the filters in a single module, used by both.
- **Test with the price available at the time of the decision**, not with the final price.

## Repository structure

| Folder | Contents |
|---|---|
| [`src/core/`](src/core) | Shared code: login, dates, text, units, strategy filters and CSV, Selenium driver |
| [`src/greyhounds/`](src/greyhounds), [`src/horses/`](src/horses) | Scrapers, signal generation and settings for each sport |
| [`src/greyhounds/dashboard/`](src/greyhounds/dashboard), [`src/horses/dashboard/`](src/horses/dashboard) | Dashboard code, split into modules: data loading, filters, metrics, charts and one module for each area of the screen |
| [`scripts/`](scripts) | Entry points: daily pipeline, historical signals, dashboards, tips generator, API |
| [`scripts/vps_setup/`](scripts/vps_setup) | `.bat` files used on the Windows VPS |
| [`research/`](research) | Statistical analysis scripts and the report |
| [`track_record/`](track_record) | Node.js panel for the history of real bets |
| [`tests/`](tests) | Unit tests (pytest) |

The code and the comments are in Portuguese.

**Technologies:** Python 3.10, pandas, PyArrow, Selenium, BeautifulSoup, Streamlit, Altair,
FastAPI, SciPy, Matplotlib, Node.js/Express, pytest, ruff and GitHub Actions.

## How to run

**The data is not part of the repository.** It is collected from third-party websites and is not
shared again, because of the terms of use of the sources. The betting history is personal. To use
the system, you need to run the collection and create your own data.

Requirements: Python 3.10 or newer and Google Chrome (for the scrapers). Node.js only for
`track_record`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Tests and lint

They do not need data or internet.

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

### Main commands

Run all of them from the repository root.

| What it does | Command |
|---|---|
| Daily collection and tips (greyhounds / horses) | `python -m src.greyhounds.run_daily` / `python -m src.horses.run_daily` |
| Full pipeline: collection, official BSPs, cleaning, Parquet, historical signals | `python scripts/run_all_daily.py` |
| Historical signals (greyhounds / horses) | `python scripts/greyhounds/generate_greyhound_signals.py` / `python scripts/horses/generate_horse_signals.py` |
| Tips of the day from the saved strategies | `python scripts/generate_daily_entries.py --sport greyhounds` |
| Greyhound dashboard (port 8501) | `python scripts/greyhounds/run_greyhounds_streamlit.py` |
| Horse dashboard (port 8502) | `python scripts/horses/run_horses_streamlit.py` |
| Client dashboard (port 8503) | `python scripts/run_dashboard_cliente.py` |
| API for the tips feed | `python scripts/api_server.py` |
| Panel for the betting history | `cd track_record && npm install && node server.js` |
| Statistical analysis | see [research/REPORT.md](research/REPORT.md#how-to-reproduce) |

### Local configuration

These files are not in git:

- `config/auth.yaml`: users and passwords for the dashboards
  ([streamlit-authenticator](https://github.com/mkhorasani/Streamlit-Authenticator)):

  ```yaml
  credentials:
    usernames:
      your_username:
        name: Your Name
        password: "<bcrypt hash of the password>"
  cookie:
    name: signals_dashboard
    key: "<a long random key>"
    expiry_days: 30
  ```

  To create the password hash:
  `python -c "import streamlit_authenticator as s; print(s.Hasher.hash('your-password'))"`
- `.env`: `API_FEED_TOKEN=<token>`, the token that protects the API feed.

## Status

The project is closed. The bot is off and the VPS was cancelled. The repository stays as a
portfolio and a record of the method.

## License

[MIT](LICENSE). You can use, copy and change the code, as long as you keep the copyright notice.
It comes "as is", without any warranty.

The libraries keep their own licenses. The dashboard login uses
[streamlit-authenticator](https://github.com/mkhorasani/Streamlit-Authenticator), by Mohammad
Khorasani, which has its own license.
