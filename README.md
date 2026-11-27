# covid-stock-market-prediction-with-lightgbm-and-lstm

A study of how the COVID crash hit the US stock market, and whether models could have seen it coming.

Live site: [Hugging Face Space](https://huggingface.co/spaces/adwitiyashukla/covid-stock-market-prediction-with-lightgbm-and-lstm)

![Daily S&P 500 moves colored by regime](charts/seismogram.png)

I took the S&P 500 as it stood at the end of 2019 and followed its stocks through COVID, from 2020 to 2022. The first half of the project looks at what actually happened to the market. The second half asks if models could have predicted it. The main prediction models are LightGBM and an LSTM I wrote in numpy, tested against classic baselines like HAR and GARCH. I set up every model using data through 2022 only. Then I scored 2023 to 2025 once, at the end, as a holdout.

The live site has everything below plus a lookup for all 452 stocks, an explorer for the news days and the full model scoreboards.

## The crash in numbers

The S&P 500 fell 33.9% from its high on Feb 19, 2020 to its low on Mar 23. That took 23 trading days. It was back at the old high on Aug 18, 2020, 103 trading days after the bottom. On Mar 16 the index dropped 12.0% in one day and the VIX closed at 82.69, the highest close in my data. The year 2020 had 10 days when the index moved more than 5% either way. The 15 years from 2005 to 2019 had 22 such days in total.

## When did the COVID market start and end?

I fit a three state hidden Markov model to daily S&P 500 returns and the log VIX. Its stress state starts on Feb 24, 2020 and lasts until Mar 11, 2021. A Markov switching model on returns alone agrees on the start but ends the stress on Apr 22, 2020. So the panic itself lasted about two months, but the market stayed jumpy for about a year. It did not spend 21 trading days in a row in the calm state again until June 2023.

Stocks also moved together a lot more. The average correlation between stocks over 63 days peaked at 0.71 on Mar 13, 2020. From 2015 to 2019 it averaged 0.28.

## Fourteen news days

I picked 14 COVID news days, from the first US case in January 2020 to the first Fed rate hike in March 2022. For each one I measured every stock's abnormal return over the event day and the next day. The benchmark is a market model fit on 250 earlier trading days, skipping the crash months. All stocks react on the same day, so a normal t-test is too optimistic, and I used the Kolari and Pynnonen correction for that. I tested each sector and the whole market on each day. Out of those 168 tests, 18 pass the 5% level, which is about twice what chance alone would give.

The biggest one is the Pfizer vaccine news on Nov 9, 2020. Energy stocks beat their market model by 19.3% over the two days (t = 2.97). On the day the WHO called COVID a pandemic, tech stocks beat theirs by 4.8% and utilities fell 11.6% below theirs.

## Who fell hardest and who came back first

![Median crash and rebound by sector](charts/sectors.png)

The median stock fell 39.0% in the crash. Broken down by industry, oil and gas producers had the worst median drop at 73%, then travel services at 72% and airlines at 63%.

Then I counted how many trading days each stock needed after the Mar 23 bottom to get back to its Feb 19 price. The Kaplan-Meier median was 52 days for health care and 53 for tech, but 232 for real estate, 240 for energy and 271 for utilities. A log-rank test says the sectors really differ (p = 6.5e-12). By the end of 2022, 95.8% of the stocks had made it back at least once.

![Share of stocks still below their Feb 19, 2020 price](charts/recovery.png)

What did a stock look like at the end of 2019 if it was going to fall hard? I regressed each stock's crash return on seven traits from 2019, with sector fixed effects and HC3 errors. This uses the 439 stocks with SEC balance sheet data, and the R2 is 0.48. One standard deviation more beta meant a 4.0 point bigger drop (t = -3.9). One standard deviation more cash to assets meant a 2.3 point smaller drop (t = 3.7), and the same for return on assets meant 2.6 points smaller (t = 4.1). Size and debt were not significant once sector was in the model.

## Could models see it coming?

Every model only sees data from before the week it predicts and gets refit as time moves on. All the settings live in config.toml and were frozen using data through 2022. The 2023 to 2025 numbers come from one separate holdout run at the end.

### Volatility

The target is each stock's realized variance over the next five trading days, from the Garman-Klass estimator, on a weekly grid. I compared nine models. Last week's volatility, EWMA, GARCH and GJR-GARCH are the classic ones, with both GARCH models refit every quarter. HAR is fit per stock, and a second HAR adds the VIX and a COVID news index. LightGBM works on log variance, with and without COVID data. The last one is a small LSTM I wrote in numpy. The table shows QLIKE loss relative to HAR, so anything below 1 beats HAR. The crash weeks are Feb 20 to Apr 30, 2020.

| Model | 2018-2019 | Crash weeks | 2020-2022 | 2023-2025 holdout |
|---|---:|---:|---:|---:|
| Last week's volatility | 2.86 | 0.41 | 1.96 | 2.77 |
| EWMA | 1.20 | 0.67 | 1.00 | 1.23 |
| GARCH | 1.06 | 0.94 | 1.03 | 1.09 |
| GJR-GARCH | 1.05 | 0.83 | 1.01 | 1.07 |
| HAR | 1.00 | 1.00 | 1.00 | 1.00 |
| HAR with VIX and news | 1.01 | 0.99 | 1.02 | 1.00 |
| LightGBM | 1.02 | 0.74 | 1.04 | 1.00 |
| LightGBM with COVID data | 1.01 | 0.98 | 1.16 | 0.99 |
| LSTM | 1.04 | 0.74 | 0.98 | 1.01 |

HAR was hard to beat. Nothing beat it before COVID. In the crash weeks, plain last week's volatility had less than half of HAR's loss. HAR, GARCH, LightGBM and the LSTM all forecast too little volatility in those weeks. With only ten weeks, though, none of the crash gaps are significant. Over all of 2020 to 2022 the LSTM was lowest at 0.975, but a Diebold-Mariano test can't tell it apart from HAR (p = 0.79). In the holdout, LightGBM with COVID data was lowest at 0.993 (p = 0.60). In the April 2025 tariff weeks, HAR with the VIX and news did best at 0.939 (p = 0.19).

![Volatility forecast error against each model's calm level](charts/vol_breakdown.png)

At the worst point in March 2020, HAR's four week average loss was 13.0 times its median from 2018 and 2019. GARCH hit 10.5 times and the LSTM 7.8 times. Every model got back under 1.5 times its calm level within four weeks of its peak.

### Return ranking

Each week I ranked all stocks by their predicted return over the next week. Ridge uses 14 features built from each stock's prices and volume. LightGBM gets the same 14 plus the VIX, the VIX term structure and the market's last month, so it can learn when each signal works. Both are refit every four weeks on all the data so far. The portfolio buys the top 10% and shorts the bottom 10%, and pays 10 basis points on everything it trades. I compared them with plain momentum and plain short-term reversal. IC is the average weekly rank correlation with next week's returns.

| Signal | IC 2020-2022 | Net per year 2020-2022 | IC 2023-2025 | Net per year 2023-2025 |
|---|---:|---:|---:|---:|
| Momentum | 0.009 | -13.3% | 0.025 | 3.9% |
| Reversal | 0.039 | 20.2% | 0.017 | -9.7% |
| Ridge | 0.007 | -9.0% | 0.022 | -5.4% |
| LightGBM | 0.012 | -8.3% | 0.015 | -12.9% |
| LightGBM with COVID data | 0.010 | -8.2% | 0.018 | -10.0% |

During COVID, plain reversal was the best signal by far and made 20.2% a year after costs. None of the models beat it, and all three lost money after costs. In the holdout, momentum had the best IC and was the only signal still positive after costs. LightGBM replaced about 75% of its positions every week against 14% for momentum, and the costs ate its small edge.

The vaccine news on Nov 9, 2020 also broke momentum. The Fama-French momentum factor fell 14.4% that day. That is its worst day in the data I have, which goes back to July 1963. My momentum long-short lost 24.3% the same day.

### Early warning

The last task asks if a VIX spike above 30 will start within the next ten trading days. Only spikes that come after at least 20 days with the VIX under 30 count. I trained a logistic regression and LightGBM on 18 market, credit, news and COVID features, using data back to 2006 and refitting every month. A third model only knows the VIX level. Each model raises an alarm when its probability passes the level it hit on its top 10% of training days.

From 2018 to 2022 there were 10 spikes like this. The VIX-only model warned before 8 of them, LightGBM before 7 and the logistic model before 5. The COVID spike started on Feb 27, 2020. The VIX-only and logistic models were both on alarm from the close on Feb 24, the day the index fell 3.4%, which gave 3 trading days of warning. LightGBM fired on Feb 26.

The holdout has two spikes, Aug 5, 2024 and the tariff crash on Apr 3, 2025. The VIX-only model missed both. The logistic model warned 8 trading days before the first and 3 days before the second, and LightGBM warned 1 and 4 days before. The logistic model pays for that with false alarms. It was on alarm on 22% of the days the VIX was under 30 in 2023 to 2025, and 97% of those alarms had no spike within ten days.

![Chance of a VIX spike above 30 in the next ten days](charts/warning.png)

## Data

Everything comes from free public sources. Daily prices are from Yahoo Finance through yfinance. The stocks start in 2015. SPY, RSP, the 11 sector ETFs, the S&P 500 index, the VIX and VIX3M start in 2005 or as far back as Yahoo has them. Rates, credit spreads, oil, jobless claims, the Fed balance sheet, two financial stress indexes and two news based uncertainty indexes come from FRED. Each FRED series is shifted by its release delay, so a model never sees a number before it was public. Factor returns come from the Kenneth French data library and end of 2019 balance sheets from SEC EDGAR. COVID cases and lockdown stringency come from the New York Times, Johns Hopkins and Oxford.

The universe is the S&P 500 list from Dec 23, 2019. I dropped second share classes, mapped 24 changed tickers by hand and fixed two bad price adjustments in Yahoo's data. Another 47 companies were bought out or went under after 2019 and Yahoo no longer has their prices, so they are not in the study. I also left out AIV, because its price history mixes the two companies it split into in December 2020. That leaves 452 stocks. To see how much the missing stocks matter, I compared an equal weight portfolio of my 452 with RSP, the real equal weight S&P 500 ETF, over 2020 to 2022. Mine beat it by 2.4% a year with a daily correlation of 0.996. That gap is small next to the moves this study is about.

## Run it

You need Python 3.11 or newer. I used 3.13. On Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python -m stockpred fetch
python -m stockpred all
```

On Linux or macOS, the activate line is this instead.

```
source .venv/bin/activate
```

The fetch step downloads about 52 MB into data/raw and skips files it already has. The full run took about 19 minutes on my laptop with 8 GB of RAM.

To look at the site locally, run this and open http://localhost:8000.

```
python -m http.server -d site 8000
```

Each step can also run on its own.

| Command | What it does |
|---|---|
| fetch | Downloads the raw data. Add --only prices,fred to pick sources or --force to download again |
| build | Cleans the prices and builds the daily panels in data/work |
| regimes | Hidden Markov model, Markov switching, change points and correlation |
| events | Event study for the 14 news days |
| crash | Crash and recovery stats, survival curves and the regression |
| vol | Volatility forecasts and scores through 2022 |
| rank | Ranking models and portfolios through 2022 |
| warn | Early warning models and scores through 2022 |
| holdout | Scores 2023 to 2025 |
| site | Writes the JSON files the website reads into site/data |
| charts | Draws the charts in this README |
| all | Runs everything after fetch, in order |

Every setting is in config.toml. The loader checks types, ranges and date order and stops with a clear message if something is off.

## Layout

```
config.toml          every setting
src/stockpred/
  fetch.py           downloads
  data.py            cleaning, universe and panels
  features.py        shared feature helpers
  stats.py           Newey-West, Diebold-Mariano, BMP and the model confidence set
  regimes.py         HMM, Markov switching and change points
  events.py          event study
  crash.py           crash, recovery and the regression
  vol.py             volatility models
  lstm.py            the LSTM in numpy
  rank.py            ranking models and portfolios
  warn.py            early warning models
  site.py            JSON export for the website
  charts.py          README charts
site/                the website, plain HTML, CSS and JavaScript with ECharts
charts/              the charts in this README
tests/               pytest
```

## Tests

There are 30 tests. A lot of them check my own code against a second answer, like my Newey-West errors against statsmodels, my GARCH recursion against arch and my LSTM gradients against finite differences. CI runs ruff and pytest on Ubuntu and Windows.

```
pytest -q
ruff check src tests
```
