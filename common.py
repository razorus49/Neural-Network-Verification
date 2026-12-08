import numpy as np

    
"Return lists Ws, bs. W has shape (out, in)"
def load_model(path="model.npz"):
    d = np.load(path)
    n_layers = len([k for k in d.files if k.startswith("W")])
    Ws = [d[f"W{i}"].astype(np.float64) for i in range(1, n_layers + 1)]
    bs = [d[f"b{i}"].astype(np.float64) for i in range(1, n_layers + 1)]
    return Ws, bs


"Logits for one flattened image x (shape (196,)). ReLU on every layer except last."
def forward(Ws, bs, x):
    h = np.asarray(x, dtype=np.float64)
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = W @ h + b
        if i < len(Ws) - 1:
            h = np.maximum(h, 0.0)
    return h


"Flattened 14x14 test images in [0, 1] (shape (N, 196)) and  labels."
def load_test_set(path="test_14x14.npz"):
    d = np.load(path)
    return d["X"].astype(np.float64), d["y"].astype(np.int64)

"The L-infinity ball of radius eps around x0, clipped to valid pixels [0, 1]."
def input_box(x0, eps):
    return np.clip(x0 - eps, 0.0, 1.0), np.clip(x0 + eps, 0.0, 1.0)


def load_torch_model(path="model.npz"):
    import torch
    import torch.nn as nn

    Ws, bs = load_model(path)
    layers = []
    for i, (W, b) in enumerate(zip(Ws, bs)):
        lin = nn.Linear(W.shape[1], W.shape[0])
        lin.weight.data = torch.tensor(W, dtype=torch.float32)
        lin.bias.data = torch.tensor(b, dtype=torch.float32)
        layers.append(lin)
        if i < len(Ws) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers).eval()
