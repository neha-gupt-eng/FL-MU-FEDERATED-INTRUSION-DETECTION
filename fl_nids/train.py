from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report)
from .model import MLP
from .algorithms import copy_state, weighted_average, local_train, local_gradient, evaluate

def metrics(y,p,prob,nclasses):
    try:
        auc=roc_auc_score(y,prob[:,1]) if nclasses==2 else roc_auc_score(y,prob,multi_class="ovr",average="macro")
    except ValueError:
        auc=float("nan")
    return {"accuracy":accuracy_score(y,p),
      "precision_macro":precision_score(y,p,average="macro",zero_division=0),
      "recall_macro":recall_score(y,p,average="macro",zero_division=0),
      "macro_f1":f1_score(y,p,average="macro",zero_division=0),
      "weighted_f1":f1_score(y,p,average="weighted",zero_division=0),"auc":auc}

def run_experiments(clients,input_dim,num_classes,class_names,feature_names,output_dir,
    rounds=20,local_epochs=2,batch_size=256,learning_rate=0.01,mu=0.01,seed=42,device="cpu"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output_dir.mkdir(parents=True,exist_ok=True)
    all_results=[]
    for method in ["FedAvg","FedProx","FedSGD"]:
        print(f"Training {method}")
        model=MLP(input_dim,num_classes).to(device); state=copy_state(model)
        for t in range(rounds):
            sizes=[len(c["y_train"]) for c in clients]
            if method in ("FedAvg","FedProx"):
                states=[local_train(state,c,input_dim,num_classes,device,local_epochs,batch_size,
                                    learning_rate,mu if method=="FedProx" else 0.0) for c in clients]
                state=weighted_average(states,sizes)
            else:
                grads=[local_gradient(state,c,input_dim,num_classes,device,batch_size,
                                      seed+t*len(clients)+k) for k,c in enumerate(clients)]
                model.load_state_dict(state)
                with torch.no_grad():
                    for name,param in model.named_parameters():
                        g=sum(grads[k][name]*(sizes[k]/sum(sizes)) for k in range(len(clients)))
                        param.sub_(learning_rate*g.to(device))
                state=copy_state(model)
            model.load_state_dict(state)
            y,p,prob=evaluate(model,clients,device)
            print(f"  round {t+1}/{rounds}: accuracy={accuracy_score(y,p):.6f}")
        y,p,prob=evaluate(model,clients,device)
        row=metrics(y,p,prob,num_classes); row["algorithm"]=method; all_results.append(row)
        torch.save({"model_state_dict":state,"input_dim":input_dim,"num_classes":num_classes,
                    "class_names":class_names,"feature_names":feature_names},
                   output_dir/f"{method.lower()}_global_model.pt")
        cm=confusion_matrix(y,p,labels=list(range(num_classes)))
        pd.DataFrame(cm,index=class_names,columns=class_names).to_csv(
            output_dir/f"{method.lower()}_confusion_matrix.csv")
        pd.DataFrame(classification_report(y,p,labels=list(range(num_classes)),
            target_names=[str(x) for x in class_names],output_dict=True,zero_division=0)).T.to_csv(
            output_dir/f"{method.lower()}_classification_report.csv")
        if method=="FedAvg":
            fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,interpolation="nearest")
            ax.set(title="FedAvg Confusion Matrix",xlabel="Predicted class",ylabel="True class")
            ax.set_xticks(range(num_classes),[str(x) for x in class_names],rotation=45)
            ax.set_yticks(range(num_classes),[str(x) for x in class_names])
            for i in range(num_classes):
                for j in range(num_classes): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
            fig.colorbar(im); fig.tight_layout(); fig.savefig(output_dir/"fedavg_confusion_matrix.png",dpi=300); plt.close(fig)
    df=pd.DataFrame(all_results).set_index("algorithm")
    df.to_csv(output_dir/"performance_comparison.csv")
    ax=df.plot(kind="bar",figsize=(10,5)); ax.set_ylim(0,1.05)
    ax.set_ylabel("Score"); ax.set_xlabel("Federated algorithm")
    ax.set_title("FL-MU: FedAvg vs FedProx vs FedSGD")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(output_dir/"performance_comparison.png",dpi=300); plt.close()
    print(df); print(f"Results saved to {output_dir.resolve()}")
