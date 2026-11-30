# CH-SIMS Multimodal Sentiment Analysis

Research notes, dataset checks, preprocessing, PyTorch exercises, baseline code, and experimental results for TFN, LMF, MFN, MulT, MISA, and MAG-BERT on CH-SIMS.

## Latest results

The recorded benchmark contains 30 test runs: six models with seeds 1111–1115. The split contains 1,368 training, 456 validation, and 457 test examples.

Read [the revised report](reports/CH-SIMS_Revision_ZH.md) for the complete results, reference comparisons, metric scales, and MAG-BERT diagnostics. The revised report supersedes the diagnostic conclusions in the earlier reproduction report and PDF.

| Model | Acc-2 (%) | MAE | Corr |
|---|---:|---:|---:|
| TFN | 77.33 ± 1.91 | 0.4394 ± 0.0157 | 0.5731 ± 0.0168 |
| LMF | 77.11 ± 1.30 | 0.4388 ± 0.0091 | 0.5845 ± 0.0199 |
| MFN | 77.24 ± 0.80 | 0.4412 ± 0.0069 | 0.5692 ± 0.0070 |
| MulT | 77.37 ± 1.09 | 0.4432 ± 0.0024 | 0.5809 ± 0.0107 |
| MISA | 76.98 ± 1.15 | 0.4497 ± 0.0104 | 0.5641 ± 0.0072 |
| MAG-BERT | 69.37 ± 0.00 | 0.5896 ± 0.0019 | 0.0821 ± 0.0825 |

Values are means ± population standard deviations across five seeds. MAG-BERT's identical classification metrics indicate a failed run configuration requiring investigation. A retained checkpoint predicted the non-positive class for all 457 test examples. The training root cause remains unresolved.

## Repository contents

- `src/` — dataset exploration, masked preprocessing, Ridge evaluation, and exercise checkers.
- `notebooks/` — bilingual exercises (start here): `CH-SIMS_练习_中英对照.ipynb` (data cleaning), then `PyTorch_全套练习.ipynb` (81 drills + 7 CH-SIMS tasks).
- `notebooks/solutions/` — answer keys and the full walkthrough notebook. Outputs are cleared.
- `results/` — all 30 test records (raw export and CSV).
- `reports/` — latest revision, reproduction report, short PDF, dataset audit, NLP/CV reviews.
- `reports/msa_survey/` — MSA literature report (six models, bottlenecks 2023–2026) with LaTeX source.
- `docs/` — experiment design v2 and dataset description; LaTeX sources in `docs/latex/`.
- `web/msa_teaching_page.html` — self-contained interactive teaching page (open in a browser).
- `tools/` — scripts that generate the exercise notebooks and answer keys.

## Run the local exercises and baseline

Use Python 3.10. Install dependencies appropriate to your machine:

```bash
python -m pip install numpy pandas scikit-learn scipy matplotlib tabulate torch jupyter
```

Obtain CH-SIMS from the original dataset distribution linked through [MMSA](https://github.com/thuiar/MMSA). Prepare this local layout:

```text
CH-SIMS/
  label.csv
  Processed/unaligned_39.pkl
```

The original feature-file SHA-256 is `c9e20c13ec0454d98bb9c1e520e490c75146bfa2dfeeea78d84de047dbdd442f`.

```bash
python src/explore_chsims.py --root /absolute/path/to/CH-SIMS
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
jupyter notebook notebooks/
```

In notebooks, set the dataset root to the directory above. The existing Ridge script loads the current working directory as the dataset root, so run it from that directory with the repository's `src/` directory on `PYTHONPATH`.

The exercise preprocessing clips and standardizes audio/visual features with training-only statistics. It is an exercise/baseline pipeline. The 30 recorded MMSA runs used MMSA's default regression configuration and their own recorded setup, detailed in the reproduction report.

## Files still on DSMLP

The original `run_all.py`, `resume_remaining.py`, full `run_all.log` and `resume_remaining.log`, model checkpoints, and `diagnostics/magbert_checkpoint_predictions.csv` remain to be retrieved. Their results and diagnostic summaries are documented, but these original files are currently absent from this snapshot. Full rerunning of the six-model benchmark requires recovering the original launch scripts and configuration. No training was rerun while assembling this repository.

Dataset features, raw videos, and model weights must be obtained separately. This repository collects the user's research work using public CH-SIMS/MMSA resources and is not an official ByteDance repository.

## Sources

- [MMSA toolkit and dataset access](https://github.com/thuiar/MMSA)
- [MMSA reference results](https://github.com/thuiar/MMSA/blob/master/results/result-stat.md#sims)
- [M-SENA paper](https://aclanthology.org/2022.acl-demo.20/)

Upstream model implementations and dataset materials retain their original attribution and terms.
