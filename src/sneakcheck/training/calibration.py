"""Temperature scaling calibration (Guo et al., 2017).

An overconfident classifier is dangerous for a legit check: announcing
"98% counterfeit" when the true error rate is 20% destroys trust. We learn
a scalar T > 0 on the validation set that softens the logits
(p = softmax(z / T)) without changing the argmax decision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Optimize T with LBFGS by minimizing the validation NLL."""
    logits = logits.detach().float()
    labels = labels.detach().long()
    log_t = torch.zeros(1, requires_grad=True)  # T = exp(log_t) > 0 guaranteed
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=80)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.exp().clamp(0.2, 10.0))
    return temperature
