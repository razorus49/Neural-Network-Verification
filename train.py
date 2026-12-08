"""Train a 196-20-20-10 ReLU network on 14x14 MNIST; save weights and the test set as NumPy arrays."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common import forward, load_model

torch.manual_seed(0)

"(1, 28, 28) -> (1, 14, 14) "
def to_14x14(img):
    return F.avg_pool2d(img, 2)


# No Normalize(): keep pixels in [0, 1] so eps is measured in pixel units.
tf = transforms.Compose([transforms.ToTensor(), transforms.Lambda(to_14x14)])
train_set = datasets.MNIST("data", train=True, download=True, transform=tf)
test_set = datasets.MNIST("data", train=False, download=True, transform=tf)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(196, 20), nn.ReLU(),
    nn.Linear(20, 20), nn.ReLU(),
    nn.Linear(20, 10),
)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def accuracy(loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


for epoch in range(15):
    model.train()
    for x, y in train_loader:
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    print(f"epoch {epoch + 1:2d}  test accuracy {accuracy(test_loader):.4f}")

# Save weights as plain arrays: W has shape (out, in), b has shape (out,).
linears = [m for m in model if isinstance(m, nn.Linear)]
arrays = {}
for i, lin in enumerate(linears, start=1):
    arrays[f"W{i}"] = lin.weight.detach().numpy()
    arrays[f"b{i}"] = lin.bias.detach().numpy()
np.savez("model.npz", **arrays)

# Save the preprocessed test set 
X = torch.cat([x.flatten(1) for x, _ in test_loader]).numpy()
Y = torch.cat([y for _, y in test_loader]).numpy()
np.savez("test_14x14.npz", X=X, y=Y)

# Sanity check: the NumPy forward pass must agree with PyTorch.
Ws, bs = load_model("model.npz")
np_pred = np.array([forward(Ws, bs, x).argmax() for x in X[:1000]])
with torch.no_grad():
    torch_pred = model(torch.tensor(X[:1000])).argmax(1).numpy()
assert (np_pred == torch_pred).all(), "NumPy and PyTorch disagree: check weight shapes"
print("Saved model.npz and test_14x14.npz; NumPy forward pass matches PyTorch.")
