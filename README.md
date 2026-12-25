# Predicting vulnerability severity from text when the label source changes

Code, data and results for the paper **"Temporal Vulnerability Severity Prediction under Label-Source Shift: Evidence from NVD and CNA Assessments"** (Thabet Slimani, Applied College, Taif University). The paper studies how well CVSS severity (Low, Medium, High, Critical) can be predicted from a CVE description, and what happens when the severity label comes from the CVE Numbering Authority (CNA) instead of NVD analysts.

Everything reported in the paper comes from the scripts and result files in this repository. No number was estimated by hand.

## Contents

| Path | What it is |
|---|---|
| `build_dataset.py` | Builds the labelled dataset from the yearly NVD feeds (label rule: CVSS v3.x, NVD assessment preferred over CNA, source of every label stored). |
| `cvss.py` | CVSS v3.x base-score formula (reproduces 100% of the NVD scores in the data). |
| `cyberonto_engine.py` | The three original engines (rule-based, keyword, n-gram) from the earlier benchmark, unchanged. |
| `run_real.py` | Main comparison on real records, abstention, per-class results (Tables 3 to 7). |
| `run_extra.py` | Label source, training window, agreement, duplicates and Naive Bayes (Tables 8, 9, 11). |
| `run_disentangle.py` | Adds 2024 records of one label source at a time (Table 10). |
| `run_transformer.py`, `run_transformer_v2.py` | Fine-tuned DistilRoBERTa; v2 takes a training window and a seed (Table 12). GPU needed. |
| `run_diagnostics.py` | Confusion matrices, calibration (ECE), class composition of deferred records, paired bootstrap and class weighting for the linear model (Section 5.12, Tables 13 to 15). |
| `run_paired_comparison.py` | Paired bootstrap and McNemar comparison of the transformer and the logistic regression on identical records (Section 5.12, Table 16). Needs `results/tf_probs/*_probs.npz`. |
| `make_figures.py` | Fig. 1 to Fig. 5 (EPS, PDF, 600-dpi PNG). |
| `notebooks/` | Google Colab notebooks that run the transformer jobs on a free T4 GPU. |
| `data/nvd_severity.csv.gz.*.part` | The derived dataset (304,343 records, 2016 to 2026; the paper uses 2016 to 2025), split into 15 MB parts so it can be uploaded through the GitHub web page. |
| `data/*.json` | The earlier benchmark files, used only to reproduce the earlier numbers. |
| `results/` | The result files behind every table and figure (`tf_results/` holds the five transformer runs). |
| `figures/` | The figures as used in the paper. |
| `logs/` | Console output of the main runs. |

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
cat data/nvd_severity.csv.gz.*.part | gunzip > nvd_severity.csv
# Windows (PowerShell): cmd /c "copy /b data\nvd_severity.csv.gz.*.part nvd_severity.csv.gz" , then unzip with 7-Zip or gunzip
```

The transformer scripts also need `torch`, `transformers`, `datasets` and `accelerate` (see `requirements.txt`) and a GPU.

## Order of execution

```bash
python run_real.py                     # results/results_real.json          (about 5 min on a laptop)
python run_extra.py                    # results/results_extra.json
python run_disentangle.py              # results/results_disentangle.json   (about 3 min)
python run_diagnostics.py nvd_severity.csv results/results_diagnostics.json   # about 4 min
python run_paired_comparison.py nvd_severity.csv results/tf_probs results/results_paired_comparison.json   # about 3 min
python make_figures.py                 # figures/Fig1..Fig5
# GPU (Colab or Kaggle):
python run_transformer.py nvd_severity.csv results/results_transformer.json distilroberta-base
python run_transformer_v2.py nvd_severity.csv tf_results 2024 0      # args: csv out_dir TRAIN_END SEED
```

`notebooks/transformer_refit_colab.ipynb` runs the five transformer jobs of Section 5.11 in one go (about 40 minutes on a T4). `notebooks/transformer_probs_colab.ipynb` runs the same jobs with the current `run_transformer_v2.py`, which also saves the predicted probabilities of every test record (`*_probs.npz`) and adds calibration, confusion matrices and deferral composition to each result file.

Splits: train 2016 to 2022, validation 2023, test 2024 and test 2025 (refit runs train on 2016 to 2024 and test on 2025).

## Rebuilding the dataset from the raw feeds

The raw yearly files come from the community mirror [fkie-cad/nvd-json-data-feeds](https://github.com/fkie-cad/nvd-json-data-feeds) (downloaded on 15 December 2026). They are 95 MB, so they are not stored here; see the release attached to this repository, or download `CVE-2016.json.xz` to `CVE-2026.json.xz` from the mirror into `nvd_feeds/` and run:

```bash
python build_dataset.py
```

The mirror synchronises with the NVD every two hours and builds its release archives daily, so a new download changes the partial 2026 counts and may change a few older records. The derived file in `data/` is the exact one used in the paper.

## Notes

* Reproducibility: logistic-regression accuracy can differ in the fourth decimal between runs because the SAGA solver is not deterministic. Transformer accuracy varies by seed (three seeds are reported).
* `data/synthetic_1200.json` contains template-generated descriptions with identifiers that exist in NVD for unrelated vulnerabilities. Do not present them as real records.
* The AI assistant Claude (Anthropic) was used to write the analysis scripts, run most of the experiments and draft the manuscript; see the paper for the full statement.

## License

Code: MIT (see `LICENSE`). The NVD data is public domain work of the U.S. government; the mirror is distributed under its own terms.

## Citation

If you use this repository, please cite the paper (reference to be added after publication).
