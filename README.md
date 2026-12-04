# O-RAPID demo

O-RAPID predicts whether the mRS outcome is **good** or **poor** from Raman spectra.

Each ID has several spectra. Each spectrum is turned into a wavelet image, and a CNN scores it with P(poor). The scores are averaged over the ID's spectra: an ID whose mean is ≥ the cutoff is predicted poor, otherwise good.

The demo input spectra are **synthetic, not from real patients**.

## Running the demo

Requires Python 3.9, torch 2.7 and pandas.

```bash
python predictor.py
```

Example output:

```
cutoff = 0.346  (mean P(poor) >= cutoff -> poor)

[ID: DEMO_G01]
True label: good
==> Mean P(poor) = 0.198  ->  Prediction: good (Correct)
```

To run on another set of IDs, pass the folder that holds them:

```bash
python predictor.py <DATA_DIR>
```

Each `O-RAPID_DATA__<ID>.pickle` file in that folder is a pandas DataFrame with the columns `ID`, `true_label`, and then one column per Raman shift. The shifts must cover 497–1721 cm⁻¹.

## Folders

| Folder | Contents |
|---|---|
| `InputData_demo/` | Demo input: synthetic spectra, one pickle per ID |
| `source_data/model_small_cnn2d_manual_morl/` | O-RAPID model (`o_rapid.pt`, TorchScript) and its settings, including the cutoff (`config.pkl`) |
| `source_data/source_data.xlsx` | Data for the paper figures, one sheet per table: per-trial AUCs (`all_id_aucs`, `all_spectra_aucs_B`, `all_spectra_aucs_C`) and the ROC curves of every trial (`roc_<model>`) |
| `source_data/predictions.xlsx` | Predictions behind the paper figures, one sheet per table: the median trial of each model at ID level (`id_<model>`) and spectrum level (`spec_<model>`), and the train/test scores for the violin plot (`violin_train`, `violin_test`) |
| `outputs/` | Paper figures |

The paper figures are made by `plot_roc_curve_distribution.py`, `spectra_auc_distribution.py` and `volin_plot.py`. Run each one from `paper script/` with `python <file name>`. They need matplotlib, seaborn, scikit-learn, click and openpyxl.
