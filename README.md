# Simulation-Final

Interactive Python solutions for the **CIT 324 — Simulation and Modeling Sessional** lab series (Labs 01–20), based on Averill M. Law's *Simulation Modeling and Analysis*.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

Each script is a self-contained, menu-driven program that covers one or more lab exercises. A script prompts for model parameters (with suggested defaults shown in brackets), runs the simulation or statistical experiment, prints result tables to the console with `tabulate`, and plots the results with Matplotlib.

The theory used by each lab (formulas, assumptions and the relevant textbook chapter) is summarised in the docstring at the top of its file.

## Labs

| Script | Lab(s) | Topic |
|---|---|---|
| `lab01_mm1_queue.py` | 01 | M/M/1 queue, next-event time advance, sensitivity analysis over ρ |
| `lab02_inventory (1).py` | 02 | (s, Q) inventory simulation with Poisson demand and uniform lead time |
| `lab03_continuous_review.py` | 03 | (s, S) continuous-review inventory with normal demand and lead time |
| `lab04_05_06_distributions.py` | 04, 05, 06 | Bernoulli (microchip QC), Binomial (network packets), Poisson (call center) |
| `lab07_08_normal_exponential.py` | 07, 08 | Normal (unimodal, multimodal, blood pressure) and Exponential (COVID waves) distributions |
| `lab09_10_modeling_machines.py` | 09, 10 | Input modeling with MLE and Q-Q plots; machine breakdown and repair simulation |
| `lab11_lcg.py` | 11 | Linear Congruential Generator with presets, Hull–Dobell check and randomness tests |
| `lab12_13_inverse_transform.py` | 12, 13 | Random variates by the inverse-transform method; 5000 exponential variates |
| `lab14_15_trace_ci.py` | 14, 15 | DES trace and verification; confidence intervals from independent replications |
| `lab16_17_steady_atm.py` | 16, 17 | Steady-state warm-up detection (Welch's method); M/M/c bank ATM simulation |
| `lab18_19_20_driveER_stat.py` | 18, 19, 20 | Drive-thru tandem queue bottleneck, ER priority patient flow, statistical output analysis |

## Tech Stack

- Python 3
- [NumPy](https://numpy.org/) for random number generation and numerics
- [SciPy](https://scipy.org/) (`scipy.stats`) for distributions, fitting and tests
- [Matplotlib](https://matplotlib.org/) for plots
- [tabulate](https://pypi.org/project/tabulate/) for console tables

## Getting Started

### Prerequisites

- Python 3 with `pip`

### Installation

```bash
git clone https://github.com/epsilonnotpstu/Simulation-Final.git
cd Simulation-Final
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy scipy matplotlib tabulate
```

### Output directory

Every script saves its figures to the absolute path `/mnt/user-data/outputs/` before showing them (for example `/mnt/user-data/outputs/lab01_mm1_results.png`). If that directory does not exist on your machine, `plt.savefig` raises `FileNotFoundError`. Either create the directory (it may need elevated permissions on Linux) or change the `plt.savefig(...)` paths in the script to a local folder.

## Usage

Run any lab script directly and answer the prompts:

```bash
python lab01_mm1_queue.py
python "lab02_inventory (1).py"      # quote the name: it contains a space
python lab04_05_06_distributions.py
```

- Scripts that cover several labs show a menu first. Enter a lab number (for example `5`) or `0` to run all of them.
- Every prompt shows an example value, such as `[e.g. 2.0]`. If you enter a value that cannot be parsed, the script falls back to its built-in defaults.
- Most simulations take a random seed (default `42`), so results are reproducible.

## Project Structure

```text
Simulation-Final/
├── lab01_mm1_queue.py
├── lab02_inventory (1).py
├── lab03_continuous_review.py
├── lab04_05_06_distributions.py
├── lab07_08_normal_exponential.py
├── lab09_10_modeling_machines.py
├── lab11_lcg.py
├── lab12_13_inverse_transform.py
├── lab14_15_trace_ci.py
├── lab16_17_steady_atm.py
└── lab18_19_20_driveER_stat.py
```

## Contributing

This is coursework. Issues and suggestions are welcome; please open an issue before you submit a larger change.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Md. Afridi Alom Pranto** — Patuakhali Science and Technology University (PSTU), Bangladesh
GitHub: [@epsilonnotpstu](https://github.com/epsilonnotpstu)
