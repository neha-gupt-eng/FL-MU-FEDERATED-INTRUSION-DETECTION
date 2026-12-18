import argparse
from pathlib import Path
import torch
from fl_nids.data import load_clients
from fl_nids.train import run_experiments

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="dataset")
p.add_argument("--files", nargs=3, default=["c1_data.csv","c2_data.csv","c3_data.csv"])
p.add_argument("--target-column", required=True)
p.add_argument("--output-dir", default="results")
p.add_argument("--rounds", type=int, default=20)
p.add_argument("--local-epochs", type=int, default=2)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--learning-rate", type=float, default=0.01)
p.add_argument("--mu", type=float, default=0.01)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
a = p.parse_args()
if a.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
clients, d, c, names, features = load_clients(Path(a.data_dir), a.files, a.target_column, seed=a.seed)
print(f"Loaded 3 clients, {d} numeric features, {c} classes; labels={names}")
run_experiments(clients, d, c, names, features, Path(a.output_dir),
                rounds=a.rounds, local_epochs=a.local_epochs,
                batch_size=a.batch_size, learning_rate=a.learning_rate,
                mu=a.mu, seed=a.seed, device=device)
