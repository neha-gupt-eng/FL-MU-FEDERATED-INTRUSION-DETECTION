# FL-MU Federated Intrusion Detection

Three-client federated learning reference implementation comparing FedAvg, FedProx, and FedSGD using an MLP classifier.

## Dataset

Put `c1_data.csv`, `c2_data.csv`, and `c3_data.csv` in `dataset/`. Each CSV must contain the same target-label column and consistent numeric feature columns. `FL_MU.csv` can remain as the original combined dataset; this script trains from the three client CSVs.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Replace `LABEL_COLUMN` with the exact target column name in your CSVs:

```bash
python main.py --target-column LABEL_COLUMN
```

Optional settings:

```bash
python main.py --target-column LABEL_COLUMN --rounds 20 --local-epochs 2 --batch-size 256 --learning-rate 0.01 --mu 0.01 --seed 42
```

## Methods

- **FedAvg:** sample-size-weighted aggregation of local model parameters.
- **FedProx:** local optimization with a proximal penalty relative to global parameters.
- **FedSGD:** one local mini-batch gradient per client per round, followed by weighted gradient aggregation and a server update.

Each algorithm is run independently from a fresh MLP initialization.

## Default model and settings

MLP hidden layers: 128 and 64; ReLU; dropout 0.2; SGD learning rate 0.01; 20 communication rounds; two local epochs for FedAvg/FedProx; batch size 256; FedProx coefficient 0.01; seed 42.

## Preprocessing and evaluation

Only numeric feature columns common to all three client CSVs are used. Each client is split independently into training and test partitions (default 80:20). Median imputation and standardization are fitted on each client's training partition. The global model is evaluated on the concatenation of all three client test partitions.

Metrics: accuracy, macro precision, macro recall, macro F1, weighted F1, AUC, confusion matrix, and classification report.

**Research transparency:** This is an experimental simulation, not a production privacy-preserving system. It combines label vocabulary metadata across clients and centrally evaluates on concatenated test partitions. Client-local scaling also means feature transformations are client-specific. Document these choices in the paper.

## Outputs

`results/` contains the metric comparison CSV and plot, trained model checkpoints, per-algorithm confusion matrices and classification reports, and the FedAvg confusion-matrix plot.

## Reproducibility

This is a reference implementation and will not necessarily reproduce metrics previously reported in a manuscript unless the exact target column, features, preprocessing, split, model settings, and training procedure match the original experiment. Validate against the original experiment before reporting reproduced results.
