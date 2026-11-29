# Dual-Modal Temporal Fusion for Converter Steelmaking

**2026 APMCM (Asia and Pacific Mathematical Contest in Modeling) — Problem B**
Team **apmcm26312220**

Continuous spectral reconstruction, evidence-based delay identification, and causal
flue-gas prediction for ten converter heats.

---

## Abstract

Converter steelmaking relies on two signals with very different temporal characters:
flame spectra at the converter mouth respond almost instantaneously, while flue-gas
concentrations at the duct bend arrive after a transport delay. This repository develops
a dual-modal fusion framework for the ten heats of the 2026 APMCM Problem B data and
contains everything needed to reproduce the paper: raw attachments, model code, numerical
results, figures, the compiled paper, and the acceptance records.

- **Question 1** — A two-stage robust screen separates isolated spikes from genuine
  emission lines and saturation, and a local quadratic surface reconstructs the spectrum
  between measured nodes. In paired leave-point-out tests with 5,000 hidden observations
  per heat, the mean absolute error falls from **2,080 to 1,245 W/cm²** and the mean R²
  rises from **0.783 to 0.920** relative to bilinear interpolation. Continuous
  three-dimensional fields are generated for all ten heats.
- **Question 2** — Six process signals are reconstructed with shape-preserving PCHIP.
  The integral of reconstructed lance flow closes the oxygen increment to within
  10⁻⁸ m³. CO₂ yield per 100 m³ oxygen decreases from 409.8 to 249.9 m³ while CO yield
  rises from 25.1 to 877.4 m³. Seven of 88 candidate event–gas pairs pass the checks;
  CO₂ delays are **17.0 s at 5.39 m³/s** and **37.5 s at 10.64 m³/s**, with a constrained
  nominal delay of **27.25 s**.
- **Question 3** — A 51-dimensional causal feature vector, a time-spline baseline and a
  kernel ridge predictor are retained. Under ten-heat leave-one-heat-out validation the
  20 s MAEs are **2.02 m³/s for CO₂** and **6.12 m³/s for CO** (R² 0.576 and 0.760),
  **22.8 % and 3.8 %** lower than the time-only baseline; at 40 s the MAEs are 2.23 and
  6.76 m³/s. Pooled training outperforms per-heat ensembles, but similarity-weighted
  selection does not consistently improve on uniform selection.

**Keywords:** converter steelmaking · dual-modal fusion · spectral field · causal prediction

---

## Results at a glance

| Task | Metric | Result |
|---|---|---|
| Q1 spectral reconstruction | MAE, 5,000 held-out points / heat | 2,080 → **1,245 W/cm²** |
| Q1 spectral reconstruction | mean R² | 0.783 → **0.920** |
| Q2 signal reconstruction | lance-flow integral vs. oxygen increment | **< 10⁻⁸ m³** |
| Q2 delay identification | candidate pairs passing all checks | **7 / 88** |
| Q2 delay identification | CO₂ delay at 5.39 / 10.64 m³/s | **17.0 s / 37.5 s** |
| Q3 prediction (20 s lead) | MAE CO₂ / CO | **2.02 / 6.12 m³/s** (R² 0.576 / 0.760) |
| Q3 prediction (40 s lead) | MAE CO₂ / CO | **2.23 / 6.76 m³/s** |

Per-heat numbers, ablations and the four combination schemes (pooled training, per-heat
ensemble, similar-heat ensemble, group transfer) are in
[`第三问_分布适配版/结果/`](第三问_分布适配版/结果) and in the paper.

---

## Data

`Data/` holds the ten official attachments (`Attachment 1 … 10`, `.xlsb`, 6.6–13.2 MB each).
Each workbook is one heat: a sample index column, **2,047 wavelength channels**
(340.5–1,028.0 nm for heats 1–4, 339.4–1,023.3 nm for heats 5–10) sampled every **0.5 s**,
followed by cumulative oxygen and flue-gas columns. Intensity is in W/cm².

The problem statement itself is **not** redistributed here; it is available from the
contest organiser. Reading the `.xlsb` files requires `python-calamine` (see
`requirements-lock.txt`).

---

## Repository layout

```
.
├── Data/                       Ten competition attachments (raw .xlsb)
├── 第一问/                     Q1 — flame-spectrum cleaning, repair and 3-D field
│   └── 结果/                   Continuous spectral models (.npz), 3-D figures,
│                               repair log, per-heat validation summary
├── 第二问/                     Q2 — six process signals, PCHIP reconstruction,
│   └── 结果/                   event detection, windowed delay search, O₂–emission relation
├── 第三问_分布适配版/           Q3 — final model: causal features, spline baseline,
│   └── 结果/                   Nyström kernel ridge, leave-one-heat-out predictions
├── 第三问_阶段残差版/           Q3 — stage-residual variant kept as an ablation
├── 论文/                       Paper: LaTeX sources, compiled PDF/DOCX, figures, tables
├── 复现.py                     One-shot reproduction driver
├── 核验补全.py                 Data completion and label-alignment verification
├── 十炉补全评估报告.pdf / .txt  Stand-alone evaluation report (Chinese)
├── 使用说明.txt                Package usage note (Chinese)
├── 数据核验记录.txt             Record of the data-alignment checks
├── 文件校验清单.json            File integrity manifest
├── 补全来源.json                Provenance of the completed heat 1 flue-gas data
├── 新旧附件逐项核对.json         Attachment-by-attachment reconciliation
└── requirements-lock.txt       Pinned Python dependencies
```

Chinese folder names are kept because the reproduction scripts and the paper's LaTeX
sources reference them by path; renaming them would break `复现.py`.

---

## Reproduce

Python **3.13** is required (the pinned wheels target it).

```powershell
python -m pip install -r requirements-lock.txt
python 复现.py
```

`复现.py` rebuilds Question 2, both Question 3 variants, the transfer/combination study,
the verification records, the report and the paper figures, in that order. To rebuild
Question 1 from the raw attachments:

```powershell
cd 第一问
python solve_q1.py
```

To compile the paper:

```powershell
cd 论文
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex   # second pass for references
```

### Reproducibility notes

- Leave-one-heat-out protocol: in every fold one heat is held out for testing and the
  other nine are used for training; model selection is nested inside the nine.
- Random seeds are fixed: **2026** for the Q1 held-out sampling and **42** for the Q3
  Nyström landmark selection.
- `OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 1` is set by the driver so that the kernel
  ridge results are bit-stable across machines.
- The Q1 `.npz` files are the stored continuous fields; they are inputs to Q2/Q3 and do
  not need to be regenerated unless the screen parameters change.

### Data-completion disclosure

Attachment 1's flue-gas channels contain a gap. The gap was completed and the completion
is documented in `补全来源.json`, `数据核验记录.txt` and `十炉补全评估报告.pdf`; the Q2/Q3
results in this repository are computed on the completed ten-heat table. The completion
code is `核验补全.py`, and every affected number is flagged in the report.

---

## Documentation

| File | Contents |
|---|---|
| [`论文/十炉补全版论文.pdf`](论文/十炉补全版论文.pdf) | Final paper (English, compiled) |
| [`论文/十炉补全版论文.docx`](论文/十炉补全版论文.docx) | Editable version of the same paper |
| [`论文/`](论文) | LaTeX sources (`main.tex`, `sec1–8.tex`), figures, tables |
| [`十炉补全评估报告.pdf`](十炉补全评估报告.pdf) | Independent evaluation report (Chinese) |
| [`使用说明.txt`](使用说明.txt) | How the package is organised and run (Chinese) |
| [`第一问/README.md`](第一问/README.md) | Detailed Q1 method walk-through (Chinese) |

---

## What is *not* in this repository

To keep the repository within GitHub's limits and useful to a reader, the following were
left out of the committed tree:

- Python virtual environments, `__pycache__`, LaTeX build artefacts (`.aux`, `.log`,
  `.toc`, `.out`) — all reproducible;
- interim archives (`*.zip`, up to 200 MB each) that only bundle earlier versions of the
  folders above;
- superseded working directories for Question 3 (seven exploratory variants) and the
  draft paper builds — the surviving variant is kept as
  [`第三问_阶段残差版/`](第三问_阶段残差版);
- signed competition forms (control sheet, summary sheet), which contain personal
  signatures and are intentionally never published.

Every committed file is below GitHub's 25 MB per-file web-upload limit; the largest is
the 13.2 MB attachment `Attachment 7. Heat No. 6C02059.xlsb`.

---

## Citation

```bibtex
@misc{apmcm2026b26312220,
  title  = {Dual-Modal Temporal Fusion for Converter Steelmaking:
            Continuous Spectral Reconstruction, Delay Identification,
            and Causal Flue-Gas Prediction},
  author = {{Team apmcm26312220}},
  year   = {2026},
  note   = {2026 APMCM Problem B},
  url    = {https://github.com/ShaoLing0114/apmcm-2026-b-26312220}
}
```

## License

Code is released under the [MIT License](LICENSE). The paper, figures and reports are
the team's original work — please cite this repository instead of redistributing them.
The ten attachments in `Data/` remain the property of the contest organiser and are
included only to make the results reproducible.

---

## 中文说明

本仓库是 2026 年亚太赛（APMCM）B 题参赛队 **apmcm26312220** 的完整支撑材料，内容与论文一一对应：

- `Data/`：赛题十炉原始附件（.xlsb，0.5 s 采样，2 047 个波长通道）；
- `第一问/`：火焰光谱异常筛查、修补、双线性基线与局部二次曲面重建，含十炉连续三维光谱模型；
- `第二问/`：六条连续工艺信号（PCHIP 重建）、事件—烟气时滞识别、耗氧与排烟关系；
- `第三问_分布适配版/`：51 维因果特征、时间样条基线、Nyström 核岭回归与十炉留一热验证（最终模型）；
- `第三问_阶段残差版/`：阶段残差对照模型；
- `论文/`：英文论文 LaTeX 源码、图表与编译好的 PDF/DOCX；
- `复现.py`：一键复现第二问、第三问、评估报告与论文图件。

复现环境为 Python 3.13，先 `python -m pip install -r requirements-lock.txt`，再 `python 复现.py`。
第一问如需从原始附件重建，进入 `第一问/` 运行 `python solve_q1.py`。

结论速览：第一问留点平均绝对误差由 2 080 降至 1 245 W/cm²，平均 R² 由 0.783 升至 0.920；
第二问 88 对候选时滞中 7 对通过复核，5.39 m³/s 与 10.64 m³/s 流量下 CO₂ 时滞分别为 17.0 s 与 37.5 s，
约束后的名义时滞为 27.25 s；第三问十炉留一热验证下 20 s 提前量 CO₂/CO 的 MAE 为 2.02/6.12 m³/s，
较纯时间基线分别降低 22.8% 与 3.8%。

> 1 号炉烟气通道存在缺测，补全过程与影响范围记录在 `补全来源.json`、`数据核验记录.txt`
> 与 `十炉补全评估报告.pdf` 中；仓库内的第二、三问结果均基于补全后的十炉数据。
