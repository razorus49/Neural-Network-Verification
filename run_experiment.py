import argparse
import csv
import os
import time

import numpy as np

from common import forward, load_model, load_test_set
from ibp import ibp_verify, ibp_verify_naive
from milp import milp_verify

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=100, help="number of test images")
parser.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1])
parser.add_argument("--time-limit", type=float, default=60.0, help="seconds per MILP image")
parser.add_argument("--model", default="model.npz")
parser.add_argument("--test", default="test_14x14.npz")
args = parser.parse_args()

Ws, bs = load_model(args.model)
X, Y = load_test_set(args.test)
os.makedirs("results", exist_ok=True)

try:                                   # double-check counterexamples
    import torch
    from common import load_torch_model
    torch_net = load_torch_model(args.model)
except ImportError:
    torch_net = None


def torch_predicts(x):
    if torch_net is None:
        return None
    with torch.no_grad():
        return int(torch_net(torch.tensor(x, dtype=torch.float32)).argmax())


# Only correctly classified images: robustness of a wrong answer is meaningless.
picked = [i for i in range(len(X)) if forward(Ws, bs, X[i]).argmax() == Y[i]][: args.n]
print(f"Using {len(picked)} correctly classified test images")

fields = ["image", "label", "eps", "ibp_naive", "ibp", "ibp_time",
          "milp", "milp_time", "n_binaries", "n_queries", "min_margin", "adv_class"]
with open("results/results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for eps in args.eps:
        for idx in picked:
            x0, c = X[idx], int(Y[idx])

            t0 = time.perf_counter()
            naive = ibp_verify_naive(Ws, bs, x0, c, eps)
            ibp = ibp_verify(Ws, bs, x0, c, eps)
            ibp_time = time.perf_counter() - t0

            r = milp_verify(Ws, bs, x0, c, eps, time_limit=args.time_limit)

            # Soundness check: IBP may never prove something the MILP refutes.
            assert not (ibp and r["result"] == "not_robust"), f"bug: image {idx}, eps {eps}"

            if r["result"] == "not_robust":
                tp = torch_predicts(r["x_adv"])
                assert tp is None or tp != c, f"counterexample not confirmed by PyTorch: {idx}"
                np.savez(f"results/cex_{idx}_eps{eps}.npz", x0=x0, x_adv=r["x_adv"],
                         label=c, adv_class=r["adv_class"], eps=eps)

            writer.writerow(dict(
                image=idx, label=c, eps=eps, ibp_naive=naive, ibp=ibp,
                ibp_time=f"{ibp_time:.6f}", milp=r["result"], milp_time=f"{r['time']:.3f}",
                n_binaries=r["n_binaries"], n_queries=r["n_queries"],
                min_margin=f"{r['min_margin']:.4f}", adv_class=r["adv_class"],
            ))
            f.flush()                          # keep partial results if you stop early
            print(f"eps={eps:<5} img={idx:<5} IBP={'proved' if ibp else 'unknown':8} "
                  f"MILP={r['result']:10} {r['time']:6.2f}s  binaries={r['n_binaries']}")
