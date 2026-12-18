import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .model import MLP

def copy_state(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items()}

def weighted_average(states, sizes):
    total = float(sum(sizes))
    return {key: sum(states[i][key] * (sizes[i]/total) for i in range(len(states)))
            for key in states[0]}

def local_train(global_state, client, input_dim, classes, device, epochs, batch,
                lr, mu=0.0):
    model = MLP(input_dim, classes).to(device)
    model.load_state_dict(global_state)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(client["x_train"], client["y_train"]),
                        batch_size=batch, shuffle=True)
    model.train()
    for _ in range(epochs):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            opt.zero_grad()
            loss=loss_fn(model(x),y)
            if mu:
                prox=sum(((param-global_state[name].to(device))**2).sum()
                         for name,param in model.named_parameters())
                loss=loss+(mu/2)*prox
            loss.backward()
            opt.step()
    return copy_state(model)

def local_gradient(global_state, client, input_dim, classes, device, batch, seed):
    torch.manual_seed(seed)
    model=MLP(input_dim,classes).to(device)
    model.load_state_dict(global_state)
    n=len(client["y_train"])
    ids=torch.randperm(n)[:min(batch,n)]
    x=client["x_train"][ids].to(device); y=client["y_train"][ids].to(device)
    model.train(); model.zero_grad()
    nn.CrossEntropyLoss()(model(x),y).backward()
    return {name:(p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for name,p in model.named_parameters()}

def evaluate(model, clients, device):
    model.eval(); ys=[]; preds=[]; probs=[]
    with torch.no_grad():
        for cl in clients:
            pr=torch.softmax(model(cl["x_test"].to(device)),dim=1).cpu()
            ys.append(cl["y_test"]); preds.append(pr.argmax(1)); probs.append(pr)
    return torch.cat(ys).numpy(),torch.cat(preds).numpy(),torch.cat(probs).numpy()
