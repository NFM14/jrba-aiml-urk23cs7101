# jrba-aiml-urk23cs7101 – Malligai Fibernet churn model and ticket classifier

Student name: NELSON FRANCIS I M
Register number: URK23CS7101
College: KARUNYA INSTITUTE OF TECHNOLOGY AND SCIENCES (college code 777)
Selected job role: AI / ML Developer (JRBA Section 2)
Project / scenario: Malligai Fibernet (MFN)

## Project overview
This repository cleans MFN's customer data and explores it with charts, trains and compares churn models against a baseline (with a leakage experiment and a rural/urban fairness check), sorts WhatsApp support tickets with a TF-IDF + Naive Bayes classifier that hands unsure tickets to a person, and fixes six bugs in the previous developer's `ml_utils.py`, proving each fix with a pytest test that runs on GitHub Actions.

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Run every command from the repository's top folder.

| Command | Task | What it does |
|---|---|---|
| `python prep.py [path]` | Task 1 | Cleans `data/customers.csv` (rules R1–R8), prints 4 summary lines, writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Task 2 | Trains baseline, logistic, logistic_balanced and tree, prints 5-fold CV, the leakage run and the rural/urban group report, writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Task 3 | Trains on all tickets and prints the category and probability, or `needs_human (p) - send to a support agent` |
| `python -m pytest -v` | Task 4 | Runs the 26 tests in `tests/test_ml.py` |

## Files
| File | Used for |
|---|---|
| `prep.py` | Task 1 – load, clean and explore the customer data |
| `data/customers.csv`, `data/tickets.csv` | Starter-pack data, unchanged |
| `train.py` | Task 2 – churn models, leakage run, fairness check |
| `MODEL_CARD.md` | Task 2 – model card |
| `tickets.py` | Task 3 – support-ticket classifier and command |
| `ml_utils.py` | Task 4 – helper module, 6 bugs fixed |
| `tests/test_ml.py` | Task 4 – automated tests |
| `.github/workflows/tests.yml` | Task 4 – runs the tests on GitHub Actions |
| `BUGS.md` | Task 4 – list of the 6 bugs fixed |

## Tools used
Python 3.12, pandas, scikit-learn, matplotlib, pytest, Git / GitHub Actions, VS Code. AI assistant: Claude (see the AI_Log in the Drive folder). Code blocks written with AI help are marked `# AI-assisted (Claude), checked by me`.

## Demo and AI Usage Log
Google Drive folder: JRBA_AIML_777_URK23CS7101_NelsonFrancis (Report, AI_Log and demo video).
