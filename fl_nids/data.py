from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_clients(data_dir, filenames, target_column, test_size=0.2, seed=42):
    frames = []
    for filename in filenames:
        path = Path(data_dir) / filename
        if not path.exists():
            raise FileNotFoundError(f"Cannot find {path}")
        df = pd.read_csv(path)
        if target_column not in df:
            raise ValueError(f"Target '{target_column}' not found in {path}; columns={list(df.columns)}")
        frames.append(df)
    common = set(frames[0].columns)
    for df in frames[1:]:
        common &= set(df.columns)
    features = [c for c in frames[0].columns if c in common and c != target_column
                and all(pd.api.types.is_numeric_dtype(df[c]) for df in frames)]
    if not features:
        raise ValueError("No common numeric feature columns found.")
    if any(len(features) != len(df.columns)-1 for df in frames):
        warnings.warn("Only common numeric columns are used; nonnumeric/noncommon columns are excluded.")
    enc = LabelEncoder()
    if any(df[target_column].isna().any() for df in frames):
        raise ValueError("Missing target labels; clean them before training.")
    labels = pd.concat([df[target_column].astype(str) for df in frames], ignore_index=True)
    enc.fit(labels)
    if len(enc.classes_) < 2:
        raise ValueError("At least two target classes are required.")
    clients = []
    offset = 0
    for i, df in enumerate(frames):
        X = df[features].replace([np.inf, -np.inf], np.nan)
        y = enc.transform(df[target_column].astype(str))
        ids = np.arange(len(df))
        counts = np.bincount(y, minlength=len(enc.classes_))
        stratify = y if counts.min() >= 2 else None
        tr, te = train_test_split(ids, test_size=test_size, random_state=seed, stratify=stratify)
        xtr, xte = X.iloc[tr].copy(), X.iloc[te].copy()
        med = xtr.median().fillna(0)
        xtr, xte = xtr.fillna(med), xte.fillna(med)
        scaler = StandardScaler()
        xtr = np.clip(scaler.fit_transform(xtr), -10, 10).astype("float32")
        xte = np.clip(scaler.transform(xte), -10, 10).astype("float32")
        clients.append({
            "name": f"Client {i+1}",
            "x_train": torch.tensor(xtr, dtype=torch.float32),
            "y_train": torch.tensor(y[tr], dtype=torch.long),
            "x_test": torch.tensor(xte, dtype=torch.float32),
            "y_test": torch.tensor(y[te], dtype=torch.long)
        })
    return clients, len(features), len(enc.classes_), list(enc.classes_), features
