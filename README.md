<div align="center">
  <a id="pasargad"></a>
  <img src="assets/pasargad-hero.svg" alt="Pasargad — Market Intelligence Engine" width="100%" />
  <p>
    <a href="#installation-and-usage"><img src="https://img.shields.io/badge/RUN%20THE%20SERVER-0ea5e9?style=for-the-badge&logo=fastapi&logoColor=white" alt="Run server" /></a>
    <a href="#pasargad"><img src="https://img.shields.io/badge/READ%20IN%20ENGLISH-7c5cff?style=for-the-badge&logo=readthedocs&logoColor=white" alt="English" /></a>
    <a href="#راهنمای-فارسی"><img src="https://img.shields.io/badge/خواندن%20به%20فارسی-d4a649?style=for-the-badge&logo=bookstack&logoColor=white" alt="Persian" /></a>
  </p>
  <h1>🏛️ Pasargad</h1>
  <strong>Honest FX Signal Research — signals that admit when they are weak.</strong>
  <p>A complete ML pipeline for FX signal research, from historical data to evaluation and a Persian RTL dashboard — with its limitations documented openly.</p>
</div>

<p align="center">
  <a href="https://github.com/here-is-leo/pasargad"><img src="https://img.shields.io/github/stars/here-is-leo/pasargad.svg?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/here-is-leo/pasargad/releases"><img src="https://img.shields.io/github/v/release/here-is-leo/pasargad?display_name=tag" alt="Latest release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT" /></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13" /></a>
  <a href="https://lightgbm.readthedocs.io/"><img src="https://img.shields.io/badge/LightGBM-4.7-9ACD32" alt="LightGBM" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://github.com/ranaroussi/yfinance"><img src="https://img.shields.io/badge/yfinance-1.9-FF6B35" alt="yfinance" /></a>
</p>

| 🏛️ History | 🧠 Model | 📊 Data | 🎯 OOF AUC |
|:---:|:---:|:---:|:---:|
| `2000–2023` | `LightGBM` | `~8M rows` | `~0.52` |

> **Research and education only.** The evaluated model has negative net economics at the documented 1.5 bps cost assumption. Pasargad does not execute real trades or connect to a brokerage account.

<details>
<summary>⚙️ Research pipeline at a glance</summary>

```text
┌──────────┐   ┌────────────┐   ┌──────────┐   ┌─────────┐   ┌───────────┐   ┌──────────┐
│  DATA    │──▶│  FEATURES  │──▶│ LABELING │──▶│  MODEL  │──▶│ BACKTEST  │──▶│ DASHBOARD│
└──────────┘   └────────────┘   └──────────┘   └─────────┘   └───────────┘   └──────────┘
```

| Stage | Role |
|---|---|
| Data | HistData 1m history and recent yfinance 5m observations. |
| Features | 49 return, volatility, momentum, candle, time and MTF features. |
| Labeling | ATR triple-barrier outcomes; entry at the next bar open. |
| Model | LightGBM estimates whether the primary breakout signal reaches TP before SL. |
| Evaluation | Walk-forward validation, block bootstrap and cost-aware sequential backtesting. |
| Dashboard | Local FastAPI service, charts, signal log and research context. |
</details>

## 📚 Table of Contents

- [About](#about) · [Why Pasargad?](#why-pasargad) · [Who Is This For?](#who-is-this-for)
- [What You’ll Learn](#what-youll-learn) · [Project Stats](#project-stats) · [How to Use](#how-to-use-this-repository)
- [Prerequisites](#prerequisites) · [Phases](#phases-overview) · [Technologies](#technologies-and-tools)
- [Repository Structure](#repository-structure) · [Lessons](#key-lessons-learned) · [Roadmap](#roadmap)
- [FAQ](#faq) · [Resources](#related-resources) · [Version History](#version-history)
- [Installation](#installation-and-usage) · [Contributing](#contributing) · [Disclaimer](#disclaimer)
- [License](#license) · [Acknowledgments](#acknowledgments) · [Author](#author) · [راهنمای فارسی](#راهنمای-فارسی)

## 🔎 About

**Pasargad** is an end-to-end machine-learning research pipeline for EURUSD. It covers data ingestion, feature engineering, event labeling, model training, walk-forward validation, cost-aware backtesting and a local dashboard. The aim is to make the research process inspectable rather than hide it behind a prediction endpoint.

It is **not** a money-making bot, broker, investment service or automated execution system. The scheduled server refreshes research output; it does not place orders. A working dashboard is evidence that software components run, not evidence that a signal is economically viable.

The project’s rule is simple: report the result produced by the experiments. OOF scores are close to random, 1h and 4h holdouts deteriorate, and measured economics are negative at the tested cost. Those findings belong in the README, not in a footnote.

## 🏛️ Why Pasargad?

Pasargad takes its name from the ancient capital associated with Cyrus the Great. Its themes of structure, thought and long-term perspective make a fitting metaphor for a research environment: organize data, state assumptions, test a hypothesis and preserve the evidence — including evidence against it. The name is an identity, not a promise of market prediction.

## 👥 Who Is This For?

- ML engineers exploring financial time series and classification.
- Quant-research students learning validation and evaluation.
- Developers studying an end-to-end signal pipeline and FastAPI service.
- Statistics learners examining walk-forward splits and block bootstrap.
- Backend and frontend developers building chart-led, RTL dashboards.
- Researchers who value transparent negative results as much as positive ones.

## 🧭 What You’ll Learn

- OHLC ingestion, resampling and timezone normalization.
- Financial feature engineering across returns, volatility, momentum and candles.
- ATR-based triple-barrier labeling and meta-labeling.
- Walk-forward validation, embargo and leakage audits.
- Block bootstrap and dependence-aware uncertainty analysis.
- Cost-aware sequential evaluation rather than classifier metrics alone.
- Serving research output with FastAPI, APScheduler and SQLite.
- Building a Persian RTL interface with TradingView lightweight-charts.
- Reporting weak results without turning them into profitability claims.

## 📊 Project Stats

| Metric | Recorded project details |
|---|---|
| Historical data | HistData.com · EURUSD 1-minute OHLC · 2000–2023 · ~8M rows |
| Recent data | yfinance · EURUSD 5-minute · last 60 days · ~15k rows |
| Volume | Not available; spot FX is decentralized |
| Features | 49 total: 29 base + 20 MTF |
| Model | LightGBM binary classifier with meta-labeling |
| Validation | 5 walk-forward folds · embargo 60 · minimum train fraction 0.4 |
| OOF AUC | 5m **0.521** · 1h **0.523** · 4h **0.512** |
| Holdout AUC | 5m **0.532*** · 1h **0.474** · 4h **0.494** |
| Economics | Negative net result at 1.5 bps transaction cost |
| Bootstrap | Reported `P(PF > 1) = 0%` |
| Code lines | Not measured in the project brief (`—`) |
| Languages / license | Python · HTML · JavaScript / MIT |

`*` The 5m holdout covers June–November 2026 and is described as **in-regime**, not a true out-of-period test. The 1h and 4h holdouts fail to generalize. Four independent experiment rounds are recorded; the table lists the supplied timeframe summary.

### Feature inventory

| Group | Features |
|---|---|
| Returns | `ret_1`, `ret_3`, `ret_5`, `ret_10`, `ret_20` |
| Volatility | `vol_10`, `vol_20`, `vol_50`, `atr_14`, `atr_50`, `atr_14_norm` |
| Momentum | `rsi_14`, `dist_ma_20/50/100`, `macd`, `macd_signal`, `macd_hist` |
| Range / candles | `range_pos_20`, `range_pos_50`, `body_ratio`, `upper_wick`, `lower_wick` |
| Time | `hour_utc`, `dow`, `session`, `hour_sin`, `hour_cos` |
| Multi-timeframe | `tf15_*`, `tf30_*`, `tf60_*`, `tf240_*` — 5 features per timeframe |

### Labeling and model

| Component | Configuration |
|---|---|
| Labeling | ATR-based triple barrier; TP = 2 × ATR; SL = 2 × ATR |
| Horizon | 18 candles (90 minutes on 5m); entry at next bar open |
| Ambiguity | Same-bar TP/SL hits excluded; `1` = TP, `0` = SL, `-1` = timeout, `NaN` = ambiguous |
| Primary signal | `breakout_lb15` — 15-bar high/low breakout |
| Meta target | Did TP occur before SL? Binary target; model estimates `P(success)` |
| LightGBM | `num_leaves=7`, `max_depth=3`, `learning_rate=0.02`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.7`, `reg_lambda=5.0`, `reg_alpha=1.0` |
| Validation | 5 walk-forward folds; embargo 60; minimum training fraction 0.4 |

OOF AUC around 0.52 is a weak statistical separation, not an economic edge. The project analysis reports statistical significance above 99%, but the net result at 1.5 bps remains negative. On the 1h OOF experiment, the reported profit factor moves from 0.825 (baseline) to 1.08 (meta-model); this does not prove positive holdout performance.

## 🧪 How to Use This Repository

1. Clone and inspect the source revision.
2. Create an isolated Python environment and install dependencies.
3. Prepare historical data using the HistData scripts.
4. Run the documented training and evaluation pipeline.
5. Load the saved model and start the local dashboard.
6. Review charts and research metrics as educational output only.

## 🧰 Prerequisites

| Required | Recommended |
|---|---|
| Python 3.13, Git and `requirements.txt` | pandas / NumPy familiarity |
| HistData EURUSD 1m file for the historical pipeline | Basic statistics and classification metrics |
| Internet for the documented data download | FastAPI, SQL and time-series validation basics |

The historical download is approximately 48 MB in the project notes. Provider availability and data coverage may vary.

## 🧱 Phases Overview

| Phase | Stage | Technique | Level |
|---:|---|---|---|
| 01 | Data ingestion | yfinance + HistData | 🟢 Easy |
| 02 | Time normalization | EST → UTC | 🟢 Easy |
| 03 | Feature engineering | 49 features | 🟢 Easy |
| 04 | Labeling | ATR triple barrier | 🟡 Medium |
| 05 | Leakage investigation | 3 leakage issues reported | 🔴 Hard |
| 06 | Validation | 5 folds + embargo 60 | 🟡 Medium |
| 07 | Bootstrap | Day-block, 1,000 replications | 🟡 Medium |
| 08 | Cost-aware backtest | Spread + slippage | 🟡 Medium |
| 09 | Regime analysis | Holdout deterioration | 🔴 Very Hard |
| 10 | Risk calculations | Position size and R:R | 🟢 Easy |
| 11 | Local service | FastAPI + scheduler | 🟡 Medium |
| 12 | Chart / Position Box | lightweight-charts | 🟡 Medium |
| 13 | Forecast Cone | ATR × √n over 18 candles | 🟡 Medium |
| 14 | Honest reporting | Publish limitations | 🔴 Very Hard |

```text
14 phases total
├── 🟢 Easy   : 4  (data, time, features, risk)
├── 🟡 Medium : 7  (labeling, validation, bootstrap, costs, service, chart, forecast)
└── 🔴 Hard   : 3  (leakage, regime, reporting)
```

## 🧩 Technologies and Tools

| Category | Topics |
|---|---|
| Research | OHLC, resampling, triple barrier, meta-labeling, walk-forward |
| Evaluation | AUC, profit factor, block bootstrap, spread and slippage |
| Backend | FastAPI, uvicorn, APScheduler, SQLite |
| UI | Jinja2, Vanilla JS, Persian RTL |
| Charts / fonts | lightweight-charts v4.2, Vazirmatn, Manrope |

| Tool | Purpose |
|---|---|
| Python 3.13 / LightGBM | Pipeline runtime / binary meta-model |
| HistData / yfinance | Historical 1m / recent 5m EURUSD data |
| FastAPI / uvicorn | Local application server |
| APScheduler | Analysis every 5 minutes, at second 15 |
| SQLite | Signal log |
| lightweight-charts | 500-candle chart, bundled for offline use |
| Jinja2 / Vanilla JS | RTL dashboard and interactions |

### Dashboard features

The local dashboard includes a TradingView-style Position Box (entry, TP and SL zones), a Forecast Cone (±1σ / ±2σ across 18 candles), four-timeframe confluence, low/normal/high-volatility regime labels, a 0–100 strength meter (`p_success × MTF × ATR × freshness`), recent/fired signal tables and a health panel. These are visualization and research features, not evidence of predictive reliability or trade execution.

## 🗂️ Repository Structure

The top-level folders match the current repository listing. Child paths under `src/` and `server/` follow the project structure supplied for this README; child contents of `configs/` and `notebooks/` are intentionally not guessed.

```text
pasargad/
├── configs/                         # Configuration files
├── notebooks/                       # Research notebooks
├── src/                             # Research pipeline (~40 modules)
│   ├── data_loader.py               # yfinance 5m
│   ├── download_histdata_old.py     # HistData 2000–2023
│   ├── process_histdata_old.py      # Extract and resample
│   ├── features.py                  # Base features (29)
│   ├── features_v2_mtf_only.py      # MTF features (49 total)
│   ├── labeling.py                  # Triple-barrier labels
│   ├── meta_model.py                # LightGBM + walk-forward
│   ├── backtest.py                  # Sequential cost-aware evaluation
│   ├── bootstrap.py                 # Block bootstrap
│   ├── risk.py                      # Position sizing calculations
│   ├── pipeline_*.py                # 5m / 1h / 4h pipelines
│   └── save_model*.py               # Model persistence
├── server/
│   ├── app.py                       # FastAPI + scheduler
│   ├── predictor.py                 # Model loader + forecast
│   ├── storage.py                   # SQLite signal log
│   ├── risk.py                      # Risk calculator
│   ├── config.py                    # Local settings
│   ├── notifier.py                  # Bale notification integration
│   ├── static/lightweight-charts.js # Bundled chart library
│   └── templates/dashboard.html     # Persian RTL UI
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 🧠 Key Lessons Learned

### 1. Leakage is silent
**Why:** A target-derived `label` feature once pushed AUC to 1.0. **Learned:** a perfect score can mean the model saw the answer. **Practice:** audit feature timestamps and lineage; exclude labels from inputs.

### 2. Regime shift matters
**Why:** The 2000–2023 history did not generalize reliably to the 2024–2026 1h/4h holdouts. **Learned:** a long history cannot guarantee the next regime. **Practice:** keep chronological holdouts and report regime context.

### 3. OOF AUC is not economic edge
**Why:** AUC near 0.52 becomes negative net economics at 1.5 bps. **Learned:** ranking quality omits execution costs and outcome distribution. **Practice:** use sequential, cost-aware evaluation.

### 4. Meta-labeling helps, but is not enough
**Why:** 1h OOF profit factor rose from 0.825 to 1.08. **Learned:** a better research metric does not prove robust generalization. **Practice:** retain baselines and evaluate untouched holdouts.

### 5. Costs can erase a weak signal
**Why:** The project estimates spread/slippage consume 62% of 5m TP distance; 4h cost/TP is reported near 3%. **Learned:** execution assumptions matter. **Practice:** show costs beside every result and test sensitivity.

### 6. The final fold is a warning
**Why:** Fold 4, closest to holdout, was reported as the weakest. **Learned:** average scores can hide recent deterioration. **Practice:** inspect each fold, not just the mean.

### 7. Bootstrap must respect dependence
**Why:** Trade outcomes are not necessarily independent. **Learned:** day-block resampling preserves more temporal structure than naive per-trade sampling. **Practice:** document blocks and replications (1,000 in this project).

### 8. Sizing cannot create an edge
**Why:** Exposure limits do not change a negative-expectancy signal. **Learned:** scaling changes outcome size, not signal quality. **Practice:** keep risk calculations separate from claims of viability.

### 9. A working dashboard is not validation
**Why:** Schedulers and charts can make a weak model look production-ready. **Learned:** operational health and predictive evidence are different. **Practice:** show caveats beside visual output.

### 10. Honesty is an engineering feature
**Why:** Weak AUC and failed holdouts are more useful than invented win rates. **Learned:** failed hypotheses can produce reusable knowledge. **Practice:** preserve experiments and make limitations visible.

## 🛣️ Roadmap

- [ ] Cross-asset features (DXY, yields, gold).
- [ ] Order-flow / tick-data research.
- [ ] Complete the 4h predictor research path (currently a stub in project notes).
- [ ] Telegram alerts and hardened Bale webhook.
- [ ] Validate FIRE signals against later outcomes.
- [ ] Separate regime-detection model.
- [ ] WebSocket dashboard updates.
- [ ] Docker Compose deployment.
- [ ] Feature-engineering regression tests.

## ❓ FAQ

**Is Pasargad profitable?** No. Net economics are negative at the tested 1.5 bps cost.

**Does it trade real money?** No. It is an educational research codebase and does not execute orders.

**Why is AUC around 0.52?** The measured predictive separation is weak; noise, regime changes and costs further reduce practical value.

**Why publish failed holdouts?** They show the gap between development metrics and later-period generalization.

**Is HistData required?** The documented historical pipeline expects the EURUSD 1m dataset (about 48 MB in project notes); recent data is separate.

**How long does training take?** The notes estimate about 1–2 minutes for the 5m model in the recorded environment.

**Can I transfer the result to another pair?** No. Other pairs need separate data checks, leakage audits and out-of-sample evaluation.

**Is there a Persian dashboard?** Yes, a local RTL interface built with Jinja2 and lightweight-charts.

## 🔗 Related Resources

| Resource | Purpose |
|---|---|
| [HistData](https://www.histdata.com/) | Historical FX data |
| [yfinance](https://github.com/ranaroussi/yfinance) | Market-data library |
| [LightGBM](https://lightgbm.readthedocs.io/) | Model documentation |
| [Advances in Financial Machine Learning](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086) | Financial ML and meta-labeling reference |
| [lightweight-charts](https://github.com/tradingview/lightweight-charts) | Chart library |
| [FastAPI](https://fastapi.tiangolo.com/) | API framework |
| [Vazirmatn](https://github.com/rastikerdar/vazirmatn) | Persian typeface |

## 🏷️ Version History

| Version | Date | Notes | Source |
|---|---|---|---|
| `v1.0.0` | 2026-12-31 | Initial documented pipeline, from historical data to evaluation and local dashboard. This README entry does not imply a published GitHub Release tag. | [Current source ZIP](https://github.com/here-is-leo/pasargad/archive/refs/heads/main.zip) |

## 🚀 Installation and Usage

<details>
<summary>Show setup commands</summary>

```bash
git clone https://github.com/here-is-leo/pasargad.git
cd pasargad
python -m venv venv

# Windows PowerShell:
# .\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
python src/download_histdata_old.py
python src/process_histdata_old.py
python src/holdout_split.py
python src/pipeline_hist.py
python src/save_model.py
cd server
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.
</details>

These commands describe the workflow in the project brief. Confirm that each script exists in the checked-out revision and that the required data files are available. The example binds to localhost; no brokerage connection or order execution is included.

## 🤝 Contributing

Contributions that improve reproducibility and correctness are welcome. Explain the research question, preserve chronological boundaries, add tests for data/feature changes, and report fold-level metrics, holdout results and cost assumptions. Do not remove weak experiments just because they lower a headline score. Never commit credentials, API keys or private data.

## ⚠️ Disclaimer

**Educational and research use only.** Pasargad is not financial advice, investment advice, a broker or an investment service. It does not place or manage real trades. The model has not demonstrated positive net value at the documented 1.5 bps cost. Historical and OOF metrics do not guarantee future behavior. Treat dashboard output as research material, not as an instruction to trade.

## 📄 License

MIT License. See [`LICENSE`](LICENSE) for the full text. Copyright © 2025 Leo (Ilya Farahani).

## 🙏 Acknowledgments

Cyrus the Great (project namesake) · HistData.com · Ran Aroussi / yfinance · Microsoft / LightGBM · Sebastián Ramírez / FastAPI · TradingView / lightweight-charts · Saber Rastikerdar / Vazirmatn · Marcos López de Prado / financial ML research.

## 👤 Author

<div align="center">
  <strong>Leo (Ilya Farahani)</strong><br />
  <em>Backend development · application security · software engineering</em><br /><br />
  <a href="https://github.com/here-is-leo">GitHub</a> ·
  <a href="https://www.linkedin.com/in/ilya-farahani-2160103b0">LinkedIn</a> ·
  <a href="https://t.me/Here_is_leo">Telegram</a> ·
  <a href="mailto:ilyafarahanii@gmail.com">Email</a> ·
  <a href="https://here-is-leo.ir">Website</a> ·
  <a href="https://www.coffeebede.com/leo">Coffee</a>
</div>

---

<a id="راهنمای-فارسی"></a>
<div dir="rtl">

# 🏛️ پاسارگاد | موتور هوشمندی بازار

**پژوهش صادقانه‌ی سیگنال‌های بازار ارز؛ سیگنال‌هایی که ضعف خودشان را پنهان نمی‌کنند.**

پاسارگاد یک خط لوله‌ی کامل یادگیری ماشین برای پژوهش روی EURUSD است؛ از دریافت داده و مهندسی ویژگی تا برچسب‌گذاری، آموزش، ارزیابی و داشبورد فارسی RTL. محدودیت‌ها و شکست آزمایش‌ها نیز بخشی از مستندات‌اند.

> **صرفاً پژوهشی و آموزشی است.** مدل با فرض هزینه‌ی ۱٫۵ bps بازده اقتصادی خالص مثبت نشان نداده و پروژه معامله‌ی واقعی اجرا نمی‌کند یا به کارگزاری متصل نمی‌شود.

## 📚 فهرست مطالب فارسی

- [معرفی](#معرفی-پروژه) · [چرا پاسارگاد؟](#چرا-پاسارگاد) · [مخاطبان](#مخاطبان)
- [آموخته‌ها](#آموختهها) · [آمار پروژه](#آمار-پروژه) · [روش استفاده](#روش-استفاده)
- [پیش‌نیازها](#پیشنیازها) · [مراحل](#مراحل-پروژه) · [فناوری‌ها](#فناوریها)
- [ساختار مخزن](#ساختار-مخزن) · [درس‌ها](#درسهای-پروژه) · [نقشه‌ی راه](#نقشهی-راه)
- [پرسش‌های متداول](#پرسشهای-متداول) · [منابع](#منابع) · [نسخه‌ها](#نسخهها)
- [نصب و اجرا](#نصب-و-اجرا) · [مشارکت](#مشارکت) · [سلب مسئولیت](#سلب-مسئولیت)
- [مجوز](#مجوز) · [قدردانی](#قدردانی) · [سازنده](#سازنده)

## 🔎 معرفی پروژه

**پاسارگاد** خط لوله‌ی پژوهشی ML برای EURUSD است: دریافت داده، ساخت ویژگی، برچسب‌گذاری رویداد، آموزش مدل، Walk-forward، بک‌تست هزینه‌محور و داشبورد محلی. هدف، قابل‌بررسی کردن فرایند تحقیق است؛ نه پنهان کردن آن پشت یک API پیش‌بینی.

این پروژه ربات درآمدزایی، کارگزار، سرویس سرمایه‌گذاری یا سامانه‌ی اجرای خودکار نیست. زمان‌بند سرور خروجی پژوهش را به‌روزرسانی می‌کند و سفارشی ثبت نمی‌کند. کار کردن داشبورد، سلامت نرم‌افزار را نشان می‌دهد؛ نه سودآوری مدل را.

اصل پروژه این است: نتیجه‌ی واقعی آزمایش را گزارش کن. امتیازهای OOF نزدیک تصادفی‌اند، Holdoutهای ۱ و ۴ ساعته افت می‌کنند و نتیجه‌ی اقتصادی با هزینه‌ی آزموده‌شده منفی است. این موارد باید آشکار باشند.

## 🏛️ چرا پاسارگاد؟

نام پروژه از پایتخت باستانی مرتبط با کوروش بزرگ گرفته شده است. نظم، اندیشه و نگاه بلندمدت، استعاره‌ای برای محیط پژوهشی‌اند: داده را مرتب کن، فرض‌ها را بنویس، فرضیه را بیازما و شواهد مخالف را هم نگه دار. این نام هویت پروژه است، نه وعده‌ی پیش‌بینی بازار.

## 👥 مخاطبان

- مهندسان ML و دانشجویان پژوهش کمی.
- علاقه‌مندان آمار، اعتبارسنجی زمانی و Bootstrap.
- توسعه‌دهندگان Backend و FastAPI.
- توسعه‌دهندگان رابط کاربری و داشبوردهای RTL.
- پژوهشگرانی که مستندسازی نتیجه‌ی منفی را ارزشمند می‌دانند.

## 🧭 آموخته‌ها

- دریافت OHLC، بازنمونه‌گیری و اصلاح منطقه‌ی زمانی.
- مهندسی ویژگی‌های بازده، نوسان، مومنتوم و کندل.
- برچسب‌گذاری Triple Barrier مبتنی بر ATR و Meta-labeling.
- Walk-forward، Embargo و ممیزی Data Leakage.
- Block Bootstrap و تحلیل عدم قطعیت وابسته به زمان.
- ارزیابی ترتیبی با لحاظ هزینه، نه فقط معیار طبقه‌بندی.
- ارائه‌ی خروجی پژوهش با FastAPI، APScheduler و SQLite.
- ساخت رابط فارسی RTL با lightweight-charts.

## 📊 آمار پروژه

| معیار | اطلاعات ثبت‌شده |
|---|---|
| داده‌ی تاریخی | HistData، کندل یک‌دقیقه‌ای EURUSD، از ۲۰۰۰ تا ۲۰۲۳، حدود ۸ میلیون ردیف |
| داده‌ی جدید | yfinance، کندل ۵ دقیقه‌ای، پنجره‌ی ۶۰ روزه، حدود ۱۵ هزار ردیف |
| حجم | داده‌ی Volume موجود نیست؛ بازار Spot FX غیرمتمرکز است |
| ویژگی‌ها | ۴۹ ویژگی؛ ۲۹ پایه و ۲۰ چندتایم‌فریمی |
| مدل | طبقه‌بند دودویی LightGBM با Meta-labeling |
| اعتبارسنجی | ۵ Fold از نوع Walk-forward، Embargo برابر ۶۰، حداقل سهم آموزش ۰٫۴ |
| OOF AUC | ۵ دقیقه: **۰٫۵۲۱** · ۱ ساعت: **۰٫۵۲۳** · ۴ ساعت: **۰٫۵۱۲** |
| Holdout AUC | ۵ دقیقه: **۰٫۵۳۲*** · ۱ ساعت: **۰٫۴۷۴** · ۴ ساعت: **۰٫۴۹۴** |
| اقتصاد مدل | بازده خالص منفی با هزینه‌ی ۱٫۵ bps |
| Bootstrap | مقدار گزارش‌شده: `P(PF > 1) = 0%` |
| خطوط کد | اندازه‌گیری نشده (`—`) |
| زبان / مجوز | Python، HTML، JavaScript / MIT |

`*` بازه‌ی Holdout پنج‌دقیقه‌ای ژوئن تا نوامبر ۲۰۲۶ است و طبق توضیح پروژه درون‌رژیمی است؛ آزمون واقعی خارج از دوره نیست. Holdoutهای ۱ و ۴ ساعته تعمیم مناسبی نشان نمی‌دهند. چهار دور آزمایش مستقل ثبت شده و جدول، خلاصه‌ی تایم‌فریم‌های ارائه‌شده را نشان می‌دهد.

### فهرست ویژگی‌ها

| گروه | ویژگی‌ها |
|---|---|
| بازده | `ret_1`, `ret_3`, `ret_5`, `ret_10`, `ret_20` |
| نوسان | `vol_10`, `vol_20`, `vol_50`, `atr_14`, `atr_50`, `atr_14_norm` |
| مومنتوم | `rsi_14`, `dist_ma_20/50/100`, `macd`, `macd_signal`, `macd_hist` |
| محدوده و کندل | `range_pos_20`, `range_pos_50`, `body_ratio`, `upper_wick`, `lower_wick` |
| زمان | `hour_utc`, `dow`, `session`, `hour_sin`, `hour_cos` |
| چندتایم‌فریمی | `tf15_*`, `tf30_*`, `tf60_*`, `tf240_*`؛ برای هر تایم‌فریم ۵ ویژگی |

### برچسب‌گذاری و مدل

| بخش | تنظیمات |
|---|---|
| روش برچسب‌گذاری | Triple Barrier مبتنی بر ATR؛ TP = ۲×ATR و SL = ۲×ATR |
| افق | ۱۸ کندل؛ در ۵ دقیقه برابر ۹۰ دقیقه؛ ورود در Open کندل بعدی |
| ابهام | برخورد TP و SL در یک کندل حذف می‌شود؛ `1`=TP، `0`=SL، `-1`=Timeout، `NaN`=مبهم |
| سیگنال پایه | `breakout_lb15`؛ شکست سقف/کف ۱۵ کندل |
| هدف Meta | آیا TP زودتر از SL رخ داد؟ هدف دودویی برای تخمین `P(success)` |
| LightGBM | `num_leaves=7`, `max_depth=3`, `learning_rate=0.02`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.7`, `reg_lambda=5.0`, `reg_alpha=1.0` |
| اعتبارسنجی | ۵ Fold، Embargo=60، حداقل سهم آموزش=0.4 |

AUC نزدیک ۰٫۵۲ جداسازی آماری ضعیفی است، نه مزیت اقتصادی. تحلیل پروژه معناداری آماری بیش از ۹۹٪ را گزارش می‌کند؛ بااین‌حال نتیجه‌ی خالص در هزینه‌ی ۱٫۵ bps منفی است. در آزمایش OOF یک‌ساعته، Profit Factor از ۰٫۸۲۵ در Baseline به ۱٫۰۸ با Meta-model رسیده؛ این به معنی موفقیت Holdout نیست.

## 🧪 روش استفاده

۱. مخزن را Clone و نسخه‌ی کد را بررسی کنید.
۲. محیط مجازی بسازید و وابستگی‌ها را نصب کنید.
۳. داده‌ی تاریخی را با اسکریپت‌های HistData آماده کنید.
۴. خط لوله‌ی آموزش و ارزیابی مستندشده را اجرا کنید.
۵. مدل ذخیره‌شده و داشبورد محلی را اجرا کنید.
۶. نمودار و معیارها را صرفاً به‌عنوان خروجی پژوهشی بررسی کنید.

## 🧰 پیش‌نیازها

| ضروری | پیشنهادی |
|---|---|
| Python 3.13، Git و `requirements.txt` | آشنایی با pandas و NumPy |
| فایل EURUSD یک‌دقیقه‌ای HistData | مبانی آمار و معیارهای طبقه‌بندی |
| اینترنت برای دریافت داده | آشنایی مقدماتی با FastAPI، SQL و اعتبارسنجی سری زمانی |

حجم دریافت تاریخی طبق یادداشت پروژه حدود ۴۸ مگابایت است. دسترسی و پوشش داده‌ی ارائه‌دهنده ممکن است تغییر کند.

## 🧱 مراحل پروژه

| مرحله | بخش | روش | سطح |
|---:|---|---|---|
| ۰۱ | دریافت داده | yfinance + HistData | 🟢 آسان |
| ۰۲ | اصلاح زمان | EST → UTC | 🟢 آسان |
| ۰۳ | ویژگی‌ها | ۴۹ ویژگی | 🟢 آسان |
| ۰۴ | برچسب‌گذاری | Triple Barrier مبتنی بر ATR | 🟡 متوسط |
| ۰۵ | بررسی نشت | ۳ مورد گزارش‌شده | 🔴 دشوار |
| ۰۶ | اعتبارسنجی | ۵ Fold و Embargo=60 | 🟡 متوسط |
| ۰۷ | Bootstrap | روزمحور، ۱۰۰۰ تکرار | 🟡 متوسط |
| ۰۸ | بک‌تست | Spread و Slippage | 🟡 متوسط |
| ۰۹ | تحلیل رژیم | افت Holdout | 🔴 بسیار دشوار |
| ۱۰ | محاسبات ریسک | اندازه موقعیت و R:R | 🟢 آسان |
| ۱۱ | سرویس محلی | FastAPI و Scheduler | 🟡 متوسط |
| ۱۲ | نمودار | lightweight-charts و Position Box | 🟡 متوسط |
| ۱۳ | Forecast Cone | ATR × √n طی ۱۸ کندل | 🟡 متوسط |
| ۱۴ | گزارش صادقانه | انتشار محدودیت‌ها | 🔴 بسیار دشوار |

```text
۱۴ مرحله
├── 🟢 آسان       : ۴ مرحله
├── 🟡 متوسط      : ۷ مرحله
└── 🔴 دشوار      : ۳ مرحله
```

## 🧩 فناوری‌ها

| دسته | فناوری / موضوع |
|---|---|
| پژوهش | OHLC، Triple Barrier، Meta-labeling و Walk-forward |
| ارزیابی | AUC، Profit Factor، Block Bootstrap و هزینه‌ی اجرا |
| Backend | FastAPI، uvicorn، APScheduler و SQLite |
| رابط | Jinja2، JavaScript خالص و RTL |
| نمودار و قلم | lightweight-charts 4.2، Vazirmatn و Manrope |

| ابزار | کاربرد |
|---|---|
| Python 3.13 / LightGBM | محیط خط لوله / مدل دودویی |
| HistData / yfinance | داده‌ی تاریخی ۱ دقیقه / داده‌ی جدید ۵ دقیقه |
| FastAPI / uvicorn | سرور محلی |
| APScheduler | تحلیل هر ۵ دقیقه، در ثانیه‌ی ۱۵ |
| SQLite | ثبت سیگنال |
| lightweight-charts | نمودار ۵۰۰ کندلی، بسته‌بندی‌شده برای اجرای آفلاین |

### امکانات داشبورد

داشبورد شامل Position Box با خط ورود و محدوده‌های TP/SL، مخروط پیش‌بینی ±۱σ و ±۲σ برای ۱۸ کندل، هم‌گرایی چهار تایم‌فریم، تشخیص رژیم نوسان کم/عادی/زیاد، امتیاز قدرت ۰ تا ۱۰۰ (`p_success × MTF × ATR × freshness`)، جدول سیگنال‌های اخیر و اجراشده و پنل سلامت سرویس است. این‌ها امکانات نمایش پژوهش‌اند، نه نشانه‌ی اعتبار پیش‌بینی یا اجرای معامله.

## 🗂️ ساختار مخزن

پوشه‌های سطح اول با فهرست فعلی GitHub تطبیق داده شده‌اند. مسیرهای فرعی `src/` و `server/` از بریف پروژه آمده‌اند؛ محتوای داخلی `configs/` و `notebooks/` حدس زده نشده است.

```text
pasargad/
├── configs/                         # پیکربندی
├── notebooks/                       # دفترچه‌های پژوهشی
├── src/                             # خط لوله‌ی پژوهش (حدود ۴۰ ماژول)
│   ├── data_loader.py               # yfinance 5m
│   ├── download_histdata_old.py     # HistData 2000–2023
│   ├── process_histdata_old.py      # استخراج و بازنمونه‌گیری
│   ├── features.py                  # ۲۹ ویژگی پایه
│   ├── features_v2_mtf_only.py      # مجموعاً ۴۹ ویژگی
│   ├── labeling.py                  # Triple Barrier
│   ├── meta_model.py                # LightGBM و Walk-forward
│   ├── backtest.py                  # ارزیابی هزینه‌محور
│   ├── bootstrap.py                 # Block Bootstrap
│   ├── risk.py                      # محاسبات اندازه‌ی موقعیت
│   ├── pipeline_*.py                # خط لوله‌های ۵m / 1h / 4h
│   └── save_model*.py               # ذخیره‌ی مدل
├── server/
│   ├── app.py                       # FastAPI و زمان‌بند
│   ├── predictor.py                 # بارگذاری مدل و پیش‌بینی
│   ├── storage.py                   # ثبت سیگنال در SQLite
│   ├── risk.py                      # محاسبه‌گر ریسک
│   ├── config.py                    # تنظیمات محلی
│   ├── notifier.py                  # اتصال اعلان بله
│   ├── static/lightweight-charts.js # کتابخانه‌ی نمودار
│   └── templates/dashboard.html     # رابط فارسی RTL
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## 🧠 درس‌های پروژه

### ۱. نشت اطلاعات بی‌صداست
**اهمیت:** ویژگی `label` در یک آزمایش AUC را به ۱ رساند. **آموخته:** مدل پاسخ را دیده بود. **راهکار:** زمان و منشأ ویژگی‌ها را ممیزی و Label را از ورودی حذف کنید.

### ۲. تغییر رژیم مهم است
**اهمیت:** تاریخچه‌ی ۲۰۰۰–۲۰۲۳ به Holdoutهای ۲۰۲۴–۲۰۲۶ در ۱h و ۴h تعمیم قابل‌اعتمادی نداد. **آموخته:** تاریخچه‌ی طولانی تضمین آینده نیست. **راهکار:** Holdout زمانی را حفظ کنید.

### ۳. OOF AUC مزیت اقتصادی نیست
**اهمیت:** AUC حدود ۰٫۵۲ با هزینه‌ی ۱٫۵ bps به نتیجه‌ی خالص منفی رسید. **آموخته:** رتبه‌بندی مدل هزینه‌ی اجرا را پوشش نمی‌دهد. **راهکار:** ارزیابی ترتیبی و هزینه‌محور انجام دهید.

### ۴. Meta-labeling کافی نیست
**اهمیت:** PF یک‌ساعته از ۰٫۸۲۵ به ۱٫۰۸ رسید. **آموخته:** معیار بهتر OOF تعمیم را ثابت نمی‌کند. **راهکار:** Baseline و Holdout را حفظ کنید.

### ۵. هزینه مزیت ضعیف را حذف می‌کند
**اهمیت:** مصرف ۶۲٪ فاصله‌ی TP پنج‌دقیقه‌ای با Spread و Slippage گزارش شده؛ نسبت هزینه به TP در ۴h حدود ۳٪ است. **راهکار:** فرض هزینه را کنار هر نتیجه بیاورید.

### ۶. آخرین Fold هشدار است
**اهمیت:** Fold چهارم، نزدیک Holdout، ضعیف‌ترین گزارش شده است. **راهکار:** Foldها را جداگانه بررسی کنید؛ فقط میانگین را نبینید.

### ۷. Bootstrap باید وابستگی را حفظ کند
**اهمیت:** نتایج معاملات لزوماً مستقل نیستند. **آموخته:** Day-block وابستگی زمانی را بهتر حفظ می‌کند. **راهکار:** واحد نمونه‌گیری و ۱۰۰۰ تکرار را مستند کنید.

### ۸. اندازه موقعیت مزیت نمی‌سازد
**اهمیت:** محدودیت مواجهه امید ریاضی منفی را مثبت نمی‌کند. **راهکار:** محاسبه‌ی ریسک را از ادعای اعتبار راهبرد جدا کنید.

### ۹. داشبورد، اعتبارسنجی نیست
**اهمیت:** نمودار و زمان‌بند می‌توانند مدل ضعیف را آماده‌ی تولید نشان دهند. **راهکار:** سلامت سرویس و شواهد پیش‌بینی را جدا نمایش دهید.

### ۱۰. صداقت یک قابلیت مهندسی است
**اهمیت:** AUC ضعیف و Holdout ناموفق از نرخ برد ساختگی مفیدترند. **راهکار:** آزمایش‌ها را نگه دارید و محدودیت‌ها را آشکار کنید.

## 🛣️ نقشه‌ی راه

- [ ] ویژگی‌های بین‌بازاری DXY، بازده اوراق و طلا.
- [ ] پژوهش Order Flow و Tick Data.
- [ ] تکمیل مسیر پژوهشی ۴h (طبق یادداشت فعلی Stub است).
- [ ] اعلان Telegram و مقاوم‌سازی Webhook بله.
- [ ] ارزیابی سیگنال‌های FIRE در برابر نتایج بعدی.
- [ ] مدل مستقل تشخیص رژیم.
- [ ] به‌روزرسانی داشبورد با WebSocket.
- [ ] Docker Compose و تست رگرسیون ویژگی‌ها.

## ❓ پرسش‌های متداول

**آیا پاسارگاد سودده است؟** خیر؛ نتیجه‌ی خالص با هزینه‌ی ۱٫۵ bps منفی است.

**معامله‌ی واقعی اجرا می‌کند؟** خیر؛ مخزن آموزشی و پژوهشی است.

**چرا AUC حدود ۰٫۵۲ است؟** جداسازی پیش‌بینی ضعیف است و نویز، تغییر رژیم و هزینه‌ها ارزش عملی را کم می‌کنند.

**چرا Holdout ناموفق منتشر شده؟** برای نشان دادن فاصله‌ی معیار توسعه با تعمیم به دوره‌ی بعدی.

**HistData لازم است؟** خط لوله‌ی تاریخی به EURUSD یک‌دقیقه‌ای نیاز دارد؛ حدود ۴۸ مگابایت طبق یادداشت پروژه.

**آموزش چقدر طول می‌کشد؟** برای مدل ۵m در محیط ثبت‌شده حدود ۱ تا ۲ دقیقه برآورد شده است.

**نتیجه به جفت‌ارز دیگر منتقل می‌شود؟** خیر؛ هر جفت‌ارز به بررسی داده، نشت و ارزیابی مستقل نیاز دارد.

**داشبورد فارسی دارد؟** بله؛ رابط RTL محلی با Jinja2 و lightweight-charts.

## 🔗 منابع

| منبع | کاربرد |
|---|---|
| [HistData](https://www.histdata.com/) | داده‌ی تاریخی ارز |
| [yfinance](https://github.com/ranaroussi/yfinance) | کتابخانه‌ی داده‌ی بازار |
| [LightGBM](https://lightgbm.readthedocs.io/) | مستندات مدل |
| [Advances in Financial Machine Learning](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086) | مرجع ML مالی و Meta-labeling |
| [lightweight-charts](https://github.com/tradingview/lightweight-charts) | کتابخانه‌ی نمودار |
| [FastAPI](https://fastapi.tiangolo.com/) | چارچوب API |
| [Vazirmatn](https://github.com/rastikerdar/vazirmatn) | قلم فارسی |

## 🏷️ نسخه‌ها

| نسخه | تاریخ | توضیح | منبع |
|---|---|---|---|
| `v1.0.0` | ۲۰۲۶-۱۲-۳۱ | مستندات اولیه‌ی خط لوله، از داده تا ارزیابی و داشبورد. این سطر به معنی انتشار Tag در GitHub نیست. | [دریافت ZIP سورس فعلی](https://github.com/here-is-leo/pasargad/archive/refs/heads/main.zip) |

## 🚀 نصب و اجرا

<details>
<summary>نمایش دستورها</summary>

```bash
git clone https://github.com/here-is-leo/pasargad.git
cd pasargad
python -m venv venv

# Windows PowerShell:
# .\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
python src/download_histdata_old.py
python src/process_histdata_old.py
python src/holdout_split.py
python src/pipeline_hist.py
python src/save_model.py
cd server
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

سپس **http://127.0.0.1:8000** را باز کنید.
</details>

این گردش کار از بریف پروژه گرفته شده است. پیش از اجرا وجود اسکریپت‌ها و فایل‌های داده را در نسخه‌ی دریافت‌شده بررسی کنید. سرور نمونه روی localhost اجرا می‌شود و شامل اتصال کارگزاری یا اجرای سفارش نیست.

## 🤝 مشارکت

برای تغییرات، پرسش پژوهشی و رفتار مورد انتظار را توضیح دهید؛ مرزهای زمانی را حفظ کنید؛ برای تبدیل داده و ویژگی‌ها تست بنویسید؛ نتایج هر Fold، Holdout و فرض هزینه را گزارش کنید. آزمایش ضعیف را فقط برای بهتر شدن عدد اصلی حذف نکنید. کلید API، اعتبارنامه و داده‌ی خصوصی را Commit نکنید.

## ⚠️ سلب مسئولیت

**فقط برای آموزش و پژوهش.** پاسارگاد مشاوره‌ی مالی یا سرمایه‌گذاری، کارگزار یا سرویس سرمایه‌گذاری نیست و معامله‌ی واقعی انجام نمی‌دهد. مدل با هزینه‌ی ۱٫۵ bps ارزش خالص مثبت نشان نداده است. معیارهای تاریخی و OOF آینده را تضمین نمی‌کنند. خروجی داشبورد را دستور معامله تلقی نکنید.

## 📄 مجوز

مجوز **MIT**؛ متن کامل در [`LICENSE`](LICENSE) قرار دارد. Copyright © 2025 Leo (Ilya Farahani).

## 🙏 قدردانی

کوروش بزرگ (الهام نام پروژه) · HistData.com · Ran Aroussi / yfinance · Microsoft / LightGBM · Sebastián Ramírez / FastAPI · TradingView / lightweight-charts · Saber Rastikerdar / Vazirmatn · Marcos López de Prado / پژوهش ML مالی.

## 👤 سازنده

<div align="center">
  <strong>لئو (ایلیا فراهانی)</strong><br />
  <em>توسعه‌ی Backend · امنیت برنامه‌های کاربردی · مهندسی نرم‌افزار</em><br /><br />
  <a href="https://github.com/here-is-leo">GitHub</a> ·
  <a href="https://www.linkedin.com/in/ilya-farahani-2160103b0">LinkedIn</a> ·
  <a href="https://t.me/Here_is_leo">Telegram</a> ·
  <a href="mailto:ilyafarahanii@gmail.com">Email</a> ·
  <a href="https://here-is-leo.ir">Website</a> ·
  <a href="https://www.coffeebede.com/leo">Coffee</a>
</div>

</div>

<p align="center"><strong>Honest signals. Honest research.</strong><br /><sub>Built by Leo · <a href="https://github.com/here-is-leo">here-is-leo</a></sub></p>
