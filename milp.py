"""Exact verification as a mixed-integer linear program (MILP), solved by HiGHS via SciPy.

Variable vector v = [ x (input pixels) | y_1 (hidden layer 1) | ... | y_K | a (binaries) ]
"""
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from common import forward, input_box
from ibp import interval_bounds, margin_lower_bounds




def build_milp(Ws, bs, x0, eps):
    """Build every constraint that does not depend on the target class j.

    Returns a dict with the constraint matrix, variable bounds, integrality,
    the column index of each layer, and the IBP bounds used for big-M.
    """

    lo, hi = input_box(x0, eps)
    bounds = interval_bounds(Ws, bs, lo, hi)
    hidden = len(Ws) - 1

    # Column index of each layer's variables: layer 0 is the input x.
    sizes = [Ws[0].shape[1]] + [W.shape[0] for W in Ws[:hidden]]
    starts = np.cumsum([0] + sizes)
    n_cont = starts[-1]

    # One binary per *unstable* neuron (l < 0 < u). Stable ones need none.
    unstable = []                                  # (layer, neuron) pairs
    for k in range(hidden):
        l, u = bounds[k]
        unstable += [(k, i) for i in np.where((l < 0) & (u > 0))[0]]
    a_col = {key: n_cont + t for t, key in enumerate(unstable)}
    n_vars = n_cont + len(unstable)

    var_lo = np.zeros(n_vars)
    var_hi = np.ones(n_vars)
    var_lo[: sizes[0]], var_hi[: sizes[0]] = lo, hi            # the eps-box
    integrality = np.zeros(n_vars)
    integrality[n_cont:] = 1                                   # binaries are 0/1 integers

    rows, row_lo, row_hi = [], [], []

    def add(coeffs, low, high):
        rows.append(coeffs)
        row_lo.append(low)
        row_hi.append(high)

    for k in range(hidden):
        W, b = Ws[k], bs[k]
        l, u = bounds[k]
        prev = slice(starts[k], starts[k + 1])     # columns of the layer feeding in
        for i in range(W.shape[0]):
            y = starts[k + 1] + i                  # column of y_i
            var_hi[y] = max(u[i], 0.0)
            # z_i = W[i] . prev + b[i] is an expression, not a variable.
            if u[i] <= 0:                          # always off: y = 0
                var_hi[y] = 0.0
            elif l[i] >= 0:                        # always on: y = z
                r = np.zeros(n_vars); r[y] = 1; r[prev] = -W[i]
                add(r, b[i], b[i])
            else:                                  # unstable: big-M encoding
                a = a_col[(k, i)]
                # y >= z         ->  W.prev - y <= -b
                r = np.zeros(n_vars); r[prev] = W[i]; r[y] = -1
                add(r, -np.inf, -b[i])
                # y <= z - l(1-a) ->  y - W.prev - l*a <= b - l
                r = np.zeros(n_vars); r[y] = 1; r[prev] = -W[i]; r[a] = -l[i]
                add(r, -np.inf, b[i] - l[i])
                # y <= u*a        ->  y - u*a <= 0
                r = np.zeros(n_vars); r[y] = 1; r[a] = -u[i]
                add(r, -np.inf, 0.0)
                # y >= 0 is already in the variable bounds.

    A = np.array(rows) if rows else np.zeros((0, n_vars))
    return dict(
        A=A, row_lo=np.array(row_lo), row_hi=np.array(row_hi),
        var_lo=var_lo, var_hi=var_hi, integrality=integrality,
        last_hidden=slice(starts[hidden], starts[hidden + 1]),
        n_inputs=sizes[0], n_binaries=len(unstable), bounds=bounds,
    )


def min_margin(model, Ws, bs, c, j, time_limit):
    "Minimise f_c - f_j over the encoded region. Returns (status, value, x)"
    W, b = Ws[-1], bs[-1]
    obj = np.zeros(len(model["var_lo"]))
    obj[model["last_hidden"]] = W[c] - W[j]
    const = b[c] - b[j]
    constraints = []
    if len(model["A"]):
        constraints = [LinearConstraint(model["A"], model["row_lo"], model["row_hi"])]
    res = milp(
        obj,
        integrality=model["integrality"],
        bounds=Bounds(model["var_lo"], model["var_hi"]),
        constraints=constraints,
        options={"time_limit": time_limit, "disp": False},
    )
    x = None if res.x is None else res.x[: model["n_inputs"]]
    value = None if res.x is None else res.fun + const
    status = {0: "optimal", 1: "timeout"}.get(res.status, f"error-{res.status}")
    return status, value, x


def milp_verify(Ws, bs, x0, c, eps, time_limit=60.0):
    """Exact check; returns a dict with result in {'robust', 'not_robust', 'timeout'}

    for a 'not_robust' answer the dict also holds the counterexample x_adv
    """
    t0 = time.perf_counter()
    model = build_milp(Ws, bs, x0, eps)
    lo, hi = input_box(x0, eps)
    # Classes IBP already rules out need no MILP at all.
    ibp_lower = margin_lower_bounds(Ws, bs, x0, c, eps, bounds=model["bounds"])
    todo = [j for j in range(len(bs[-1])) if j != c and ibp_lower[j] <= 0]
    # Hardest classes first: a counterexample, if any, is usually found there.
    todo.sort(key=lambda j: ibp_lower[j])

    out = dict(result="robust", min_margin=np.inf, x_adv=None, adv_class=None,
               n_binaries=model["n_binaries"], n_queries=0)
    for j in todo:
        remaining = time_limit - (time.perf_counter() - t0)
        if remaining <= 0:
            out["result"] = "timeout"
            break
        status, value, x = min_margin(model, Ws, bs, c, j, remaining)
        out["n_queries"] += 1
        if value is not None and value <= 0:
            # Any feasible point with f_c <= f_j is a counterexample, even if the
            # solver stopped early. Confirm it on the real network before trusting it.
            x = np.clip(x, lo, hi)
            logits = forward(Ws, bs, x)
            if logits.argmax() != c:
                out.update(result="not_robust", min_margin=value, x_adv=x,
                           adv_class=int(logits.argmax()))
                break
            # Solver rounding produced a point on the boundary; treat as unresolved.
            out["result"] = "timeout" if status == "timeout" else "tie"
            out["min_margin"] = min(out["min_margin"], value)
            continue
        if status != "optimal":
            out["result"] = "timeout"          # no proof for this j within the limit
            break
        out["min_margin"] = min(out["min_margin"], value)
    out["time"] = time.perf_counter() - t0
    return out
