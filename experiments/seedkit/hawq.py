"""HAWQ-V3-style dense mixed-precision baseline: Hessian-trace sensitivity + integer linear program under a storage budget.

Pure parts (cost model, ILP) need only numpy/scipy. Torch parts (Hutchinson trace, quantization perturbation) are marked.
Perturbation (HAWQ-V2/V3): Omega_{l,b} = Tr(H_l)/n_l * ||Q_b(W_l) - W_l||_2^2.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix


def dense_cost(n_weights: int, bits: int, cout: int) -> int:
    """Enhanced storage of a dense quantized layer (bytes): 4-byte-aligned packed weights + 4 B/output-channel scale + 8 B activation metadata.
    Reproduces all 228 dense rows of shufflenet_enhanced_candidate_costs.csv exactly (see tests)."""
    packed = (n_weights * bits + 7) // 8
    return ((packed + 3) // 4) * 4 + 4 * cout + 8


def solve_dense_ilp(layers, omega, budget_bytes, fixed_bytes=0, bits=(2, 4, 6, 8), time_limit=60):
    """layers: list of dict(name, n_weights, cout). omega: {name: {bits: float}}.
    Minimise sum Omega subject to sum cost <= budget - fixed, one bit-width per layer. Returns None if infeasible."""
    var = [(l['name'], b) for l in layers for b in bits]; idx = {v: i for i, v in enumerate(var)}
    cost = np.array([dense_cost(next(l for l in layers if l['name'] == n)['n_weights'], b, next(l for l in layers if l['name'] == n)['cout']) for n, b in var], float)
    c = np.array([omega[n][b] for n, b in var], float)
    A = lil_matrix((len(layers) + 1, len(var)))
    for r, l in enumerate(layers):
        for b in bits: A[r, idx[(l['name'], b)]] = 1
    A[len(layers), :] = cost
    lo = [1] * len(layers) + [-np.inf]; hi = [1] * len(layers) + [budget_bytes - fixed_bytes]
    res = milp(c, constraints=LinearConstraint(csr_matrix(A), lo, hi), integrality=np.ones(len(var)), bounds=Bounds(0, 1), options=dict(time_limit=time_limit))
    if res.x is None or res.status not in (0, 1):
        return None
    sel = {n: b for (n, b), v in zip(var, res.x) if v > 0.5}
    total = fixed_bytes + sum(dense_cost(next(l for l in layers if l['name'] == n)['n_weights'], b, next(l for l in layers if l['name'] == n)['cout']) for n, b in sel.items())
    return dict(bits=sel, storage_bytes=int(total), objective=float(sum(omega[n][b] for n, b in sel.items())))


def to_configuration(bits_by_layer):
    """Configuration dict in the format used by braq_v2_operators.build_compressed_model."""
    return {n: dict(form='dense', rank=0, weight_bits=int(b), activation_bits=8) for n, b in bits_by_layer.items()}


# ---------------------------------------------------------------- torch parts (run in Colab; see notebook smoke test)
def hutchinson_traces(model, layer_modules, loader, device, n_probes=20, n_batches=8):
    """Per-layer Hessian trace of the loss w.r.t. each layer's weight, by Hutchinson's estimator (Rademacher probes).
    layer_modules: {name: nn.Conv2d/nn.Linear} taken from the FP32 model in eval mode."""
    import torch, torch.nn.functional as F
    model.eval(); names = list(layer_modules); params = [layer_modules[n].weight for n in names]
    totals = {n: 0.0 for n in names}; count = 0
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(n_probes):
            vs = [torch.randint_like(p, 0, 2) * 2 - 1 for p in params]
            hv = torch.autograd.grad(grads, params, grad_outputs=vs, retain_graph=True)
            for n, v, h in zip(names, vs, hv):
                totals[n] += float((v * h).sum().item())
        count += n_probes
    return {n: totals[n] / max(count, 1) for n in names}


def perturbation_table(layer_modules, traces, bits=(2, 4, 6, 8)):
    """Omega_{l,b} = Tr(H_l)/n_l * ||Q_b(W)-W||^2 using the same symmetric per-output-channel quantizer as the pipeline."""
    import torch
    from baseline_quantization import weight_codes_scales
    out = {}
    for name, m in layer_modules.items():
        w = m.weight.detach().float(); n = w.numel(); out[name] = {}
        for b in bits:
            codes, scales = weight_codes_scales(w, b)
            err = float(((codes * scales - w) ** 2).sum().item())
            out[name][b] = max(traces[name], 0.0) / n * err
    return out
