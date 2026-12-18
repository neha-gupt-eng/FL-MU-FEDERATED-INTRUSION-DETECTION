# FL-MU-FEDERATED-INTRUSION-DETECTION
Three- client Federated Learning Frameowrk for network intrusion detection using FedAvg, FedProx, FedSGD on the FL-MU Dataset
Comparative Performance Analysis of Federated Learning Optimization Strategies for Network Intrusion Detection Using the FL-MU Dataset
Overview
This repository presents a three-client Federated Learning (FL) framework for network intrusion detection using the FL-MU dataset. The study investigates the performance of three federated optimization algorithms: Federated Averaging (FedAvg), Federated Proximal (FedProx), and Federated Stochastic Gradient Descent (FedSGD).

A common Multilayer Perceptron (MLP) classification architecture is employed across three distributed clients to evaluate the effectiveness of different federated optimization strategies.

The primary objective is to investigate how different aggregation and optimization mechanisms influence classification performance in distributed network intrusion detection environments.

Research Objectives
Develop a three-client federated learning framework for network intrusion detection.

Implement FedAvg, FedProx, and FedSGD optimization strategies.

Evaluate the performance of federated optimization algorithms using a common MLP architecture.

Compare classification performance using standard evaluation metrics.

Analyse global model performance through confusion matrix and comparative visualizations.

Proposed Framework
The framework consists of three participating clients:

Client 1

Client 2

Client 3

Each client performs local model training using its respective dataset. The central server coordinates federated optimization by aggregating local model parameters or gradients, depending on the selected algorithm.

The experimental workflow consists of:

FL-MU dataset preparation.

Data preprocessing and client distribution.

Local MLP model initialization.

Federated optimization using FedAvg, FedProx, and FedSGD.

Global model aggregation.

Performance evaluation and comparative analysis.

Federated Learning Algorithms
1. FedAvg
FedAvg aggregates locally trained model parameters using sample-size-weighted averaging.

2. FedProx
FedProx introduces a proximal regularization term into the local optimization objective to constrain local model updates relative to the global model.

3. FedSGD
FedSGD aggregates local gradients computed by participating clients to update the global model.

Experimental Configuration
Parameter	Configuration
Dataset	FL-MU
Number of clients	3
Classification model	MLP
Hidden layers	128, 64
Activation function	ReLU
Dropout	0.2
Optimizer	SGD
Learning rate	0.01
Communication rounds	20
Local epochs (FedAvg/FedProx)	2
Batch size	256
FedProx coefficient	0.01
Random seed	42
Evaluation Metrics
The proposed framework is evaluated using:

Accuracy

Precision

Recall

Macro F1-score

Weighted F1-score

Area Under the ROC Curve (AUC)

Confusion Matrix

Experimental Results
The reported experimental results are summarized below.

Algorithm	Accuracy	Macro F1	AUC
FedAvg	0.999975	0.999884	1.000000
FedProx	0.999975	0.999884	1.000000
FedSGD	0.826100	0.647709	0.993994
The results indicate that FedAvg and FedProx achieve higher classification performance than FedSGD under the evaluated experimental configuration.

Repository Structure
FL-MU-Federated-Intrusion-Detection/
│
├── dataset/
│   ├── FL_MU.csv
│   ├── c1_data.csv
│   ├── c2_data.csv
│   └── c3_data.csv
│
├── preprocessing/
│   └── data_preprocessing.py
│
├── models/
│   └── mlp_model.py
│
├── algorithms/
│   ├── fedavg.py
│   ├── fedprox.py
│   └── fedsgd.py
│
├── evaluation/
│   ├── metrics.py
│   ├── confusion_matrix.py
│   └── visualization.py
│
├── results/
│   ├── performance_comparison.png
│   └── fedavg_confusion_matrix.png
│
├── main.py
├── requirements.txt
├── LICENSE
└── README.md
Note: This is the suggested repository organization. The filenames should be aligned with the actual implementation.

Installation
Clone the repository:

git clone https://github.com/USERNAME/FL-MU-Federated-Intrusion-Detection.git

cd FL-MU-Federated-Intrusion-Detection
Install the required dependencies:

pip install -r requirements.txt
Execution
Run the main experimental program:

python main.py
The implementation should execute the preprocessing, client initialization, federated training, global aggregation, and performance evaluation stages.

Technologies Used
Python

PyTorch

NumPy

Pandas

Scikit-learn

Matplotlib

Seaborn

Research Contribution
This work provides a comparative experimental investigation of three federated optimization strategies for network intrusion detection in a three-client distributed environment. It examines the impact of parameter aggregation and gradient aggregation on global classification performance using a common neural network architecture and evaluation protocol.

Reproducibility
The experimental configuration, model architecture, optimization parameters, and evaluation metrics are documented to support reproducibility. The dataset partitions and preprocessing protocol should be maintained consistently when reproducing the reported results.
