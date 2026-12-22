# Real-Time Fraud Detection Platform

Streaming fraud detection on **6.3M mobile-money transactions** (PaySim, a simulator built from
real mobile-money logs), scored end to end through
**Kafka → Spark Structured Streaming → an ML model → FastAPI → a live dashboard**.

The served model uses **only information available before a payment is approved**, and it is
evaluated on **later transactions than it was trained on**. It catches 4,257 of 4,258 frauds with
26 false alarms in 552,504 held-out transactions.

**The more interesting result is why that score is so high.** I tested whether post-transaction
balances were inflating it. They weren't. The real reason is that PaySim's simulated fraudsters
almost always empty the whole account (97.7% of frauds), a pattern real fraud doesn't follow this
reliably. So this project demonstrates the **streaming and serving engineering**. PaySim can't show
how good the model would be on real fraud. See [What the score does and doesn't show](#what-the-score-does-and-doesnt-show).

![Streamlit dashboard streaming monitor](docs/Monitor.png)

---

## The problem

Banks score every transaction as it happens. A transfer has to be judged fraudulent or legitimate
in milliseconds, at thousands per second, and the model has to be good enough that blocking a real
customer stays rare.

The difficulty is not the classifier. It is that **fraud is 0.129% of transactions** — 8,213 in
6,362,620. A model that predicts "never fraud" is 99.87% accurate and completely worthless. That
imbalance shapes every decision in this project, including which metric to report.

## Results (PaySim, 6,362,620 transactions)

I trained the same Random Forest four ways to separate two possible sources of an inflated score:
features that use balances **after** the payment, and a train/test split that mixes past and future.
Run it yourself with `python scripts/compare_feature_sets.py`.

| Features | Split | PR-AUC | ROC-AUC | Precision | Recall | Frauds caught | False alarms |
|---|---|---|---|---|---|---|---|
| full (12, incl. post-payment balances) | random | 0.9980 | 0.9985 | 0.9756 | 0.9970 | 1,638 of 1,643 | 41 |
| full | time | 1.0000 | 1.0000 | 0.9977 | 0.9995 | 4,256 of 4,258 | 10 |
| pre_auth (8, before approval only) | random | 0.9974 | 0.9986 | 0.9641 | 0.9963 | 1,637 of 1,643 | 61 |
| **pre_auth** | **time** | **1.0000** | **1.0000** | **0.9939** | **0.9998** | **4,257 of 4,258** | **26** |

**The served model is the last row.** It is trained on steps 1–354 and tested on every later step,
using only features a bank could compute before approving the payment.

**Confusion matrix** for the served model (552,504 held-out transactions):

|  | Predicted legit | Predicted fraud |
|---|---|---|
| **Actually legit** | 548,220 | 26 |
| **Actually fraud** | 1 | 4,257 |

### What the score does and doesn't show

**Post-transaction leakage was not the cause.** Removing every feature built from after-payment
balances moved PR-AUC from 0.9980 to 0.9974: one fewer fraud caught and 20 more false alarms.

**The time split scores higher, not lower, and that's about the test set.** The later steps contain
much more fraud relative to genuine traffic (0.77% against 0.30% in the random split). PR-AUC rises
when the positive class is more common, so the 1.000 doesn't mean the model got better.

**The real driver is how PaySim simulates fraud.** In the served model, two features carry 69% of
the decision. Both compare the payment with the balance before it:

| Feature (served model) | Importance |
|---|---|
| `amount_to_oldOrg` | **0.391** |
| `amount_exceeds_balance` | **0.300** |
| `oldbalanceOrg` | 0.151 |
| `oldbalanceDest` | 0.075 |
| `amount` | 0.053 |

In the data, **97.7% of frauds move (almost) the entire balance**, against 42.8% of genuine
TRANSFER and CASH_OUT transactions. Draining alone isn't decisive, but combined with balance size it
separates fraud almost perfectly. That's a rule of the simulator. Real fraudsters vary amounts,
split payments and test accounts first.

**So what does this project prove?** That the pipeline works end to end. Features are computed
identically in training, the API and the Spark stream. The model is evaluated without
look-ahead. Everything is containerised and tested. It does **not** prove the model would score
near 1.0 on real fraud. On a real dataset I would expect much lower precision at the same recall,
and the threshold and cost trade-off below would matter far more.

**PR-AUC is the headline, not ROC-AUC.** At a 0.13% base rate the true-negative pool is so large
that false positives barely move the false-positive *rate* — ROC-AUC flatters almost any model on
data this imbalanced. Precision-recall is the honest measure.

### The tradeoff

Those 26 false positives and 1 false negative are not a defect. They are a *choice*, made at
`decision_threshold = 0.5`:

- **26 false positives** = 26 customers whose payment is blocked. They call the bank.
- **1 false negative** = 1 fraud that goes through, and is likely reimbursed.

Which error costs more depends on the amounts involved and the price of a support call versus a
chargeback. A real fraud team tunes that threshold against a cost matrix and revisits it as fraud
patterns shift. The model does not decide this; the business does. The threshold is exposed in
`config/config.yaml` for exactly that reason.

---

## Architecture

```
                 ┌──────────────┐     ┌───────────────────────────┐     ┌─────────────┐
  PaySim CSV ──▶ │ Kafka        │ ──▶ │ Spark Structured Streaming│ ──▶ │ Kafka       │
  (producer)     │ transactions │     │  • parse JSON             │     │ fraud-scores│
                 └──────────────┘     │  • pandas_udf(model)      │     └─────────────┘
                                      │  • threshold → alert      │           │
                                      └───────────┬───────────────┘           ▼
                                                  │                    ┌─────────────┐
                                          parquet ▼  scores            │  Streamlit  │
                                      ┌───────────────────┐            │  dashboard  │
                                      │  data/scored/*.pq │ ─────────▶ │             │
                                      └───────────────────┘            └─────────────┘

  FastAPI scoring service ── same model, same feature code ──────────────────┘
      POST /score   POST /score/batch   GET /health   GET /model   GET /metrics
```

**The design decision that matters: one feature module, no train/serve skew.**

Training (pandas, batch), the FastAPI service (single transaction), and the Spark scorer (micro-batch
`pandas_udf`) all call the same `build_features`. Train/serve skew — where features computed in
production drift subtly from those computed at training time — is one of the most common and most
expensive failure modes in deployed ML. Sharing the code path eliminates it structurally rather than
hoping a test catches it.

**Proof it works:** the streaming run scored 30,000 live transactions and predicted 84 frauds against
84 actual — 83 true positives, 1 false positive, 1 false negative. The online numbers track the
offline evaluation.

---

## The signal: balance-error features (and why the served model doesn't use them)

Fraud in PaySim has a signature, and finding it is the difference between throwing columns at a
classifier and understanding the domain. This section describes the **full** feature set I started
with. The served model now uses the `pre_auth` set, because these error terms need the balances
*after* the payment, which a real-time scorer wouldn't have.

Genuine transactions obey accounting identities: money out of one account equals money into another.
Fraud breaks them. So:

```python
errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg   # 0 when consistent
errorBalanceDest = oldbalanceDest + amount - newbalanceDest
```

The model trained on the full feature set (random split) put most of its weight here:

| Feature | Importance |
|---|---|
| `errorBalanceOrig` | **0.356** |
| `amount_to_oldOrg` | 0.274 |
| `oldbalanceOrg` | 0.117 |
| `newbalanceOrig` | 0.057 |
| `newbalanceDest` | 0.049 |
| `orig_zeroed_out` | 0.048 |

Over a third of that model's decision came from a balance identity. Removing these features (see
Results) barely changed the score, because `amount_to_oldOrg`, computed before the payment, carries
the same "drained account" signal.

Two further domain rules are enforced in code rather than learned:

- **Fraud only ever occurs in `TRANSFER` and `CASH_OUT`.** The other 3.6M transactions are never
  scored — they cannot be fraud, so troubling the model with them only adds noise.
- **Fraudsters drain the account.** `amount == oldbalanceOrg`, `newbalanceOrig == 0`.

The raw data shows the attack pattern plainly. Flagged transactions come in pairs at identical
amounts — a `TRANSFER` out of the victim's account, then an immediate `CASH_OUT`:

| type | amount | fraud_probability |
|---|---|---|
| TRANSFER | 1,996.17 | 1.00 |
| CASH_OUT | 1,996.17 | 1.00 |
| TRANSFER | 181.00 | 1.00 |
| CASH_OUT | 181.00 | 1.00 |

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python scripts/download_data.py    # PaySim via Kaggle, or a synthetic fallback
fraud-train                        # -> models/fraud_model.joblib + metadata

uvicorn fraud_platform.serving.app:app --port 8000   # http://localhost:8000/docs
streamlit run fraud_platform/dashboard/app.py        # http://localhost:8501
```

**The full streaming pipeline**, Kafka and Spark in containers — no local Java needed:

```bash
docker compose -f docker-compose.streaming.yml up --build
```

Then open the dashboard's **Streaming monitor** tab.

Score a transaction directly:

```bash
curl -X POST http://localhost:8000/score -H 'Content-Type: application/json' -d '{
  "type": "TRANSFER", "amount": 181000,
  "oldbalanceOrg": 181000, "newbalanceOrig": 0,
  "oldbalanceDest": 0, "newbalanceDest": 0, "nameDest": "C1666544295"
}'
# -> {"fraud_probability": 1.0, "is_fraud": true, "threshold": 0.5, "scored": true}
```

---

## Engineering

Not a notebook. A system.

| | |
|---|---|
| **30 passing tests** | Feature layer, data validation, model wrapper, all four algorithms, FastAPI endpoints via `TestClient`. No Kafka or Spark needed, so they run anywhere and in CI. |
| **CI** | ruff + black + pytest on Python 3.10 / 3.11 / 3.12, every push. |
| **Config-driven** | One `config.yaml`, env-var overridable. No magic numbers scattered through the code. |
| **Containerised** | Whole Kafka + Spark pipeline in one command. |
| **Graceful degradation** | No Kaggle account? A synthetic generator with the same schema and fraud dynamics means a fresh clone runs end to end. |
| **Executor-side model cache** | The Spark UDF loads the model once per executor, not once per micro-batch. |

### A note on the synthetic fallback

The synthetic generator produces **ROC-AUC 1.0000** — perfect precision, perfect recall, zero errors.
That is not a good result; it means the generator encodes the fraud rule so cleanly that the classes
separate trivially. It is useful for smoke-testing the pipeline and worthless as a measure of the
model.

Every number in this README comes from the real 6.3M-row dataset. A perfect score is a red flag, not
an achievement.

---

## Project layout

```
fraud_platform/
  config.py                   Config loader, env-var overrides
  data/                       Synthetic generator + schema validation
  features/engineering.py     Single source of truth for features
  training/train.py           Train, evaluate, persist
  serving/
    model.py                  Model wrapper — used by API and Spark alike
    app.py                    FastAPI scoring service
  streaming/
    producer.py               Kafka producer replaying PaySim
    spark_stream.py           Spark Structured Streaming scorer (pandas_udf)
  dashboard/app.py            Streamlit dashboard
tests/                        30 tests
config/config.yaml            Central config
docker-compose.streaming.yml  One-command Kafka + Spark pipeline
.github/workflows/ci.yml      CI: ruff + black + pytest
notebooks/eda.ipynb           Exploratory analysis
```

## Model options

`random_forest` (default), `xgboost` (with `scale_pos_weight` for the imbalance),
`gradient_boosting`, `logistic` — selectable via `fraud-train --algorithm`.

## Stack

Python · scikit-learn · XGBoost · Apache Kafka · Apache Spark (Structured Streaming) ·
FastAPI · Streamlit · Docker · pytest · GitHub Actions

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) — a 6.3M-row simulation of mobile-money
transactions built from real African mobile-money logs, with labelled fraud. Real fraud data is
confidential; this is the closest public proxy.
