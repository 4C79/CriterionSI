"""
MDS core: D_target construction and incremental MDS optimization.
"""

from __future__ import annotations
import numpy as np


# ── D_target construction ─────────────────────────────────────────────────────

def build_target_distances(
    D_visual: np.ndarray,
    drag_constraints: list[tuple[int, int, float]],
    criterion_classes: np.ndarray | None,
    beta: float = 0.3,
    drag_mode: str = "hard",
    drag_alpha: float = 0.7,
) -> np.ndarray:
    """
    Construct the target distance matrix by fusing:
      1. Visual distances (baseline)
      2. Criterion propagation: same class → pull closer, diff class → push apart
      3. Drag constraints: override (hard) or blend (soft) specific pairs

    Args:
        D_visual:          (N, N) visual distances, normalized to [0, 1]
        drag_constraints:  list of (i, j, target_d) — user drag signals
        criterion_classes: (N,) int array of class indices, or None
        beta:              propagation strength (0 = no effect, 1 = double/zero)
        drag_mode:         "hard" = override (v1), "soft" = blend with criterion propagation
        drag_alpha:        soft blend weight: D_final = alpha * drag_td + (1-alpha) * D_criterion

    Returns:
        D_target: (N, N) symmetric distance matrix
    """
    D = D_visual.copy()

    # Criterion propagation (vectorized)
    if criterion_classes is not None:
        c = np.asarray(criterion_classes)
        same = c[:, None] == c[None, :]          # (N,N) bool
        D[same]  *= (1.0 - beta)
        D[~same] *= (1.0 + beta)
        np.fill_diagonal(D, 0.0)

    # Drag constraints
    if drag_mode == "hard":
        for i, j, td in drag_constraints:
            D[i, j] = td
            D[j, i] = td
    else:  # soft blend
        for i, j, td in drag_constraints:
            D[i, j] = drag_alpha * td + (1.0 - drag_alpha) * D[i, j]
            D[j, i] = D[i, j]

    return np.clip(D, 0.0, 2.0)   # allow up to 2× for pushed-apart pairs


# ── Initial MDS layout ────────────────────────────────────────────────────────

def compute_initial_mds(D_visual: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Compute initial 2D layout from visual distances using sklearn MDS."""
    from sklearn.manifold import MDS
    mds = MDS(
        n_components=2, dissimilarity="precomputed",
        random_state=random_state, max_iter=300, n_init=1,
        normalized_stress=True,
    )
    return mds.fit_transform(D_visual).astype(np.float32)


def compute_mds_stress(positions: np.ndarray, D_target: np.ndarray) -> float:
    """Normalized stress: sum((D_curr - D_target)^2) / sum(D_target^2)."""
    N = len(positions)
    diff = positions[:, None, :] - positions[None, :, :]  # (N,N,2)
    D_curr = np.sqrt((diff**2).sum(-1) + 1e-8)             # (N,N)
    denom = (D_target**2).sum()
    return float(((D_curr - D_target)**2).sum() / (denom + 1e-8))


# ── Incremental MDS optimization ──────────────────────────────────────────────

def mds_update(
    positions: np.ndarray,
    D_target: np.ndarray,
    n_iters: int = 100,
    lr: float = 0.01,
    pinned: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """
    Run Adam gradient descent to minimize normalized MDS stress from current
    positions, with optional pinned points (held fixed at user-specified coords).

    Args:
        positions:  (N, 2) current layout coordinates
        D_target:   (N, N) target distance matrix
        n_iters:    optimization steps
        lr:         Adam learning rate
        pinned:     dict {idx: (2,) array} — these points are frozen

    Returns:
        (new_positions, final_stress)
    """
    import torch

    pos_np = positions.astype(np.float32).copy()
    pin_indices: list[int] = []

    # Inject pinned positions before creating the tensor
    if pinned:
        for idx, p in pinned.items():
            pos_np[idx] = p
            pin_indices.append(idx)

    pos = torch.tensor(pos_np, dtype=torch.float32, requires_grad=True)
    D_t = torch.tensor(D_target, dtype=torch.float32)
    D_sq_sum = (D_t ** 2).sum().clamp_min(1e-8)

    optimizer = torch.optim.Adam([pos], lr=lr)

    for _ in range(n_iters):
        optimizer.zero_grad()
        diff    = pos.unsqueeze(0) - pos.unsqueeze(1)        # (N,N,2)
        D_curr  = torch.sqrt((diff ** 2).sum(-1) + 1e-8)     # (N,N)
        stress  = ((D_curr - D_t) ** 2).sum() / D_sq_sum
        stress.backward()

        # Freeze pinned points: zero out their gradients
        if pin_indices:
            pos.grad.data[pin_indices] = 0.0

        optimizer.step()

    # Compute final stress without gradient
    with torch.no_grad():
        diff   = pos.unsqueeze(0) - pos.unsqueeze(1)
        D_curr = torch.sqrt((diff ** 2).sum(-1) + 1e-8)
        final_stress = float(((D_curr - D_t) ** 2).sum() / D_sq_sum)

    result = pos.detach().numpy().astype(np.float32)

    # Ensure pinned points are exactly at their targets
    if pinned:
        for idx, p in pinned.items():
            result[idx] = p

    return result, final_stress
