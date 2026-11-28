# Trading Behaviour Dashboard

This project turns the trading-analysis notebook into a Streamlit dashboard.
The existing synthetic trade generation, market feature engineering, user
features, and anomaly detection logic are retained in separate Python files.

## Run

```powershell
python -m pip install -r requirements.txt
python app.py
```

The first launch generates the synthetic trading history and downloads market
history used by feature engineering, so an internet connection is required.
Generated CSV files are reused on later launches. To regenerate the data and
rerun all analysis stages:

```powershell
python app.py --refresh
```

The dashboard offers a user selector, performance and risk charts, behaviour
flags, anomaly event details, and a filterable trade history with CSV download.
Classification evaluation metrics are printed by the analysis script to the
terminal and are not displayed in the dashboard.

The Trading discipline tab shows a 0–100 score, all five weighted component
scores, and each indicator's observed value and scoring rule. The overall
score is the weighted mean of Risk management (30%), Loss management (25%),
Trading frequency (15%), Consistency (15%), and Portfolio concentration
(15%). The tab explains the scoring steps and the market-move, drawdown, and
trade-value measures used in the score.

For Streamlit Community Cloud, set the main file path to `dashboard.py`.
If generated CSV files are not present, the dashboard prepares them on startup.
The first run requires internet access to download market history.

## Personalized report

Set `GROQ_API_KEY` in the terminal before starting the app to enable the
Personalized report tab. For example, in PowerShell:

```powershell
$env:GROQ_API_KEY = "<your-groq-api-key>"
python app.py
```

The default model is `qwen/qwen3.8-27b`; set `GROQ_MODEL` to override it.
Check your Groq account for current model availability, free-tier quotas, and
pricing before generating reports.

Report generation is on demand and requires consent. The app sends Groq a
compact set of aggregate statistics only; it excludes user IDs, symbols, trade
IDs, and individual trade rows. Aggregate financial statistics may still be
sensitive. Groq usage may be subject to account limits or charges. The PDF
includes the aggregate statistics, recent-vs-prior trade comparisons,
performance plots, and educational risk observations. It is not financial
advice.

The synthetic generator creates five distinct profiles: `U001` is generally
consistent, `U002` exhibits bursts of overtrading, `U003` exhibits revenge
trading, `U004` exhibits poor position sizing, and `U005` combines multiple
behaviours. The dashboard selector displays all five users and their
user-specific detected behaviour flags. Existing single-user data is
automatically regenerated when the app starts.

## Project layout

- `app.py` launches the application.
- `modules/` contains the dashboard and analysis modules.
- `simulation/` contains the synthetic data generator.
- `csv/` contains generated trade data and user features.
- `results/` contains per-user anomaly analysis outputs.
