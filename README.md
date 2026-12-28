# 🛡️ MsgShield — Explainable SMS Spam & Risk Signal Analyzer

An end-to-end, explainable **SMS spam detection web app** built with **scikit-learn**, **Plotly**, and **Streamlit**.
Rather than returning a black-box label, MsgShield explains *why* every message is flagged by combining:

- **Calibrated ML probabilities** with an interactive risk gauge and adjustable decision threshold
- **Exact per-token attribution** (`TF-IDF × Logistic Regression coefficient`) with inline color-coded highlights and hover tooltips
- **Heuristic risk signal detectors** catching phishing URLs/shorteners, phone numbers/shortcodes, prize/currency bait, urgency cues, credential requests, obfuscation (`fr33`, `c@sh`), excessive CAPS, and repeated punctuation
- **Multi-page insights dashboard** covering the risk signal guide, confusion matrix, ROC/PR curves, threshold trade-offs, and global top model terms

---

## 📊 Held-Out Model Performance

Trained on the UCI SMS Spam Collection (5,572 messages, stratified 80/20 split, `TF-IDF (1–2 n-gram) + balanced Logistic Regression`):

| Metric | Score (@ 0.50 threshold) |
| :--- | :---: |
| Accuracy | **97.76%** |
| Precision | **91.33%** |
| Recall | **91.95%** |
| F1 Score | **91.64%** |
| ROC-AUC | **0.9873** |
| PR-AUC | **0.9668** |

> Run `python scripts/train.py` anytime to retrain and regenerate `artifacts/spam_pipeline.joblib` and `artifacts/metrics.json`.

---

## 🗂️ Project Structure

```text
spamdetection/
├── .github/workflows/ci.yml      # GitHub Actions: ruff lint, train smoke test, pytest
├── .streamlit/config.toml        # Custom Streamlit theme
├── config/settings.yaml          # Paths, hyperparameters, risk tier cutoffs
├── data/raw/SMSSpamCollection    # Public UCI SMS Spam Collection dataset
├── artifacts/                    # Saved pipeline & evaluation metrics JSON
├── scripts/train.py              # CLI training & artifact export script
├── src/msgshield/
│   ├── config.py                 # Typed YAML config loader
│   ├── preprocessing.py          # Lightweight text normalization
│   ├── data.py                   # Dataset loader, stats, stratified split
│   ├── signals.py                # 9 rule-based heuristic risk signal detectors
│   ├── explain.py                # Linear token attribution, safe HTML highlights, summaries
│   ├── predictor.py              # High-level SpamAnalyzer inference service
│   ├── train_pipeline.py         # Training, curve generation, artifact saving
│   └── ui.py                     # Shared CSS & Plotly visualization helpers
├── pages/
│   ├── 1_Risk_Signals_Guide.py   # Signal reference catalog & live rule-only tester
│   └── 2_Model_Insights.py       # Confusion matrix, ROC/PR curves, threshold sweep, top terms
├── tests/                        # pytest unit & integration suite
├── app.py                        # Main Streamlit page: Message Analyzer
├── pyproject.toml                # Package metadata, pytest & ruff config
├── requirements.txt              # Minimal runtime dependencies
└── requirements-dev.txt          # Development dependencies (pytest, ruff)
```

---

## ⚡ Quick Start

### 1. Create a virtual environment & install dependencies

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2. (Optional) Retrain the model & regenerate metrics

```bash
python scripts/train.py
```

### 3. Launch the multi-page Streamlit app

```bash
streamlit run app.py
```

Open the URL shown in your terminal (default `http://localhost:8501`) and explore:
1. **MsgShield (Message Analyzer)** — paste a message or click a preset sample to inspect the gauge, inline highlights, risk signals, and per-term attribution chart.
2. **Risk Signals Guide** — browse all 9 heuristic detectors and test patterns live.
3. **Model Insights** — inspect held-out metrics, confusion matrix, ROC/PR curves, threshold trade-offs, and global top weighted terms.

---

## 🧪 Testing & Code Quality

```bash
pytest
ruff check src scripts pages tests app.py
```

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this repository to your GitHub account.
2. Visit [share.streamlit.io](https://share.streamlit.io), select your repository and branch.
3. Set the main file path to `app.py` and click **Deploy**.

Because `artifacts/spam_pipeline.joblib` and `artifacts/metrics.json` are included, the app works immediately on deploy.

---

## 🚀 Publishing to Your Own GitHub Account

```bash
git init -b main
git add .
git commit -m "Initial commit: MsgShield explainable SMS spam analyzer"
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## 📚 Data & Attribution

- **Dataset:** [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — Almeida, T.A., Gómez Hidalgo, J.M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM Symposium on Document Engineering.
- **Note on Reuse:** If you fork or adapt ideas from an existing repository, review its license on GitHub and include proper attribution before publishing.
