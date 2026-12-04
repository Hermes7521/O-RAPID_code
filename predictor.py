"""O-RAPID predictor (demo).

For every ID data file in a folder (default ./InputData_demo): Raman spectra ->
O-RAPID model (source_data/model_small_cnn2d_manual_morl/o_rapid.pt,
TorchScript) -> P(poor) per spectrum -> mean over the ID's spectra -> poor if
the mean is >= the cutoff in config.pkl (the Youden threshold of the training
IDs), otherwise good.

    python predictor.py [DATA_DIR]
Each O-RAPID_DATA__<ID>.pickle in DATA_DIR is a DataFrame with columns ID,
true_label, then one column per Raman shift; it must cover the shift range in
config.pkl. The spectra in InputData_demo are synthetic.
"""
import pathlib
import pickle
import sys

import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent
MODEL_DIR = ROOT / "source_data" / "model_small_cnn2d_manual_morl"


def load_model():
    with open(MODEL_DIR / "config.pkl", "rb") as f:
        config = pickle.load(f)
    model = torch.jit.load(str(MODEL_DIR / "o_rapid.pt"), map_location="cpu")
    model.eval()
    return model, config


def predictor(spectra: pd.DataFrame, model, config):
    lo, hi = config["shift_range"]
    X = torch.tensor(spectra.loc[:, lo:hi].values, dtype=torch.float64)
    with torch.no_grad():
        pred = model(X).numpy()
    score = float(pred.mean())
    prediction = config["labels"][int(score >= config["cutoff"])]
    return prediction, score, pred


if __name__ == "__main__":
    data_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "InputData_demo"
    model, config = load_model()
    print(f"cutoff = {config['cutoff']:.3f}  (mean P(poor) >= cutoff -> poor)")
    for path in sorted(data_dir.glob("O-RAPID_DATA__*.pickle")):
        data = pd.read_pickle(path)
        spectra = data.drop(columns=["ID", "true_label"])
        spectra.columns = spectra.columns.astype(float)
        prediction, score, _ = predictor(spectra, model, config)
        truth = data["true_label"].iloc[0]
        check = "Correct" if prediction == truth else "Incorrect"
        print(f"\n[ID: {data['ID'].iloc[0]}]")
        print(f"True label: {truth}")
        print(f"==> Mean P(poor) = {score:.3f}  ->  Prediction: {prediction} ({check})")
