# Supply Chain Intelligence Experiments (CRC_046)

Code, results, and figures for the book chapter:

Satish Namballa, "Advanced Technologies and Innovations in Supply Chains: Artificial Intelligence, Machine Learning, IoT, Robotics, and Automation," in *Distributed Intelligence: Enhancing Operations and Supply Chain Management using Distributed Computing*, CRC Press, Taylor & Francis (forthcoming).

## Contents

| Folder | What it contains |
|---|---|
| `experiments/` | Scripts for experiments E1 to E4, the benchmarks and the sensitivity analysis (Section 10.6) |
| `llm_eval/` | Shadow-mode evaluation and calibration of the LLM confidence gate (Algorithm 5, Sections 8.2 and 8.3) |
| `results/` | JSON result files for every result in Sections 8.3 and 10 (LLM shadow evaluation in `results/llm_eval/`) |
| `figures/` | Script that draws Figures 1 to 5 |
| `data/` | Place the M5 CSV files here (not included) |

## Experiments and chapter tables

| Script | Experiment | Chapter table |
|---|---|---|
| `e1_forecast.py`, `e1_eval.py` | E1: stacked demand forecasting on 300 M5 series | Table 3 |
| `e2_inventory.py` | E2: replenishment simulation and layer ablation | Table 4 |
| `e3_robots.py` | E3: multi-robot task allocation (discrete-event simulation) | Table 5 |
| `e4_coldchain.py` | E4: cold chain exposure estimation | Section 10.5 (text) |
| `e5_bench.py` | Single-node computational benchmarks | Section 10.6 (text) |
| `sens.py` | Sensitivity analysis for E2 to E4 | Section 10.6 (full tables in `results/`) |
| `../llm_eval/llm_eval.py` | Shadow evaluation of the LLM confidence gate (Qwen2.5 7B via Ollama) | Table 2 |

## Data

The M5 forecasting competition data (evaluation release) are available from the M5 competition on Kaggle and as `datasets/m5.zip` in the public repository github.com/Nixtla/m5-forecasts. Copy `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` into `data/`.

## Environment

Python 3.13; see `requirements.txt`. The reported runs used a 2-core Intel Xeon (2.10 GHz) virtual machine with 7.8 GB RAM and no GPU.

## How to reproduce

```
pip install -r requirements.txt
python experiments/e1_forecast.py        # about 4 minutes on 2 cores
python experiments/e1_eval.py
python experiments/e2_inventory.py 0.05  # also 0.0 and 0.1 for the record-error sensitivity
python experiments/e3_robots.py
python experiments/e4_coldchain.py
python experiments/e5_bench.py
python experiments/sens.py               # about 4 minutes
```

All random seeds are fixed. Benchmark timings (E5) depend on hardware.

## License

Code: MIT License. Result files: CC BY 4.0. The M5 data are subject to their own terms.
