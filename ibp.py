import numpy as np

from common import input_box



"""Pre-activation bounds [l, u] for every layer, given input box [lo, hi].

Returns a list with one (l, u) pair per layer; the last pair bounds the logits.
"""
def interval_bounds(Ws, bs, lo, hi):
    bounds = []
    for k, (W, b) in enumerate(zip(Ws, bs)):
        W_pos = np.maximum(W, 0.0)
        W_neg = np.minimum(W, 0.0)
        # Smallest output: positive weights meet the low end, negative weights the high end.
        l = W_pos @ lo + W_neg @ hi + b
        u = W_pos @ hi + W_neg @ lo + b
        bounds.append((l, u))
        if k < len(Ws) - 1:          # ReLU
            lo, hi = np.maximum(l, 0.0), np.maximum(u, 0.0)
    return bounds

"Robust if the lowest f_c >  highest f_j for every j != c."
def ibp_verify_naive(Ws, bs, x0, c, eps):
    lo, hi = input_box(x0, eps)
    l_out, u_out = interval_bounds(Ws, bs, lo, hi)[-1]
    return all(l_out[c] > u_out[j] for j in range(len(l_out)) if j != c)



"""Lower bound on f_c - f_j for every j, bounding the difference directly.

f_c - f_j = (W[c] - W[j]) . h + (b[c] - b[j]), where h is the last hidden layer.
Folding the subtraction into one weight row lets shared terms cancel.
"""
def margin_lower_bounds(Ws, bs, x0, c, eps, bounds=None):

    if bounds is None:
        lo, hi = input_box(x0, eps)
        bounds = interval_bounds(Ws, bs, lo, hi)
    l_h, u_h = bounds[-2]                       # last hidden layer, before ReLU
    h_lo, h_hi = np.maximum(l_h, 0.0), np.maximum(u_h, 0.0)
    W, b = Ws[-1], bs[-1]
    D = W[c] - W                                 # row j = W[c] - W[j]
    d = b[c] - b
    lower = np.maximum(D, 0.0) @ h_lo + np.minimum(D, 0.0) @ h_hi + d
    lower[c] = np.inf                            # f_c - f_c is not a real constraint
    return lower


def ibp_verify(Ws, bs, x0, c, eps):
    """Tighter IBP: robust if every margin lower bound is > 0."""
    return bool(np.all(margin_lower_bounds(Ws, bs, x0, c, eps) > 0))
