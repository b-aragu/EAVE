"""Eave Eye Contact — Pure-Python Personal DeepWarp Gaze Model Trainer.

Zero UI framework (PyQt6) dependencies. Designed to run in a background thread
inside `service.py` using CPU-only PyTorch with bounded threads so Eave and
video calls remain responsive.

Writes both:
  - `<model_path>` (atomic `.tmp` + `os.replace` checkpoint)
  - `<model_path_stem>.meta.json` (tiny JSON sidecar so Eave can inspect
    model metadata without ever importing PyTorch on startup)
"""

import json
import os
import time
import numpy as np


def _augment_batch(bi, bt, bo):
    """Consistent random photometric + horizontal-flip augmentations."""
    import torch

    b = bi.shape[0]
    device = bi.device

    # Random brightness (0.75 - 1.25)
    bright = 0.75 + 0.50 * torch.rand((b, 1, 1, 1), device=device)
    bi = bi * bright
    bt = bt * bright

    # Random contrast (0.85 - 1.15)
    contrast = 0.85 + 0.30 * torch.rand((b, 1, 1, 1), device=device)
    bi = contrast * (bi - 0.5) + 0.5
    bt = contrast * (bt - 0.5) + 0.5

    # Mild matched Gaussian noise
    noise_mask = (torch.rand((b, 1, 1, 1), device=device) > 0.5).float()
    sigma = (torch.rand((b, 1, 1, 1), device=device) * 0.015) * noise_mask
    noise = torch.randn_like(bi) * sigma
    bi = torch.clamp(bi + noise, 0.0, 1.0)
    bt = torch.clamp(bt + noise, 0.0, 1.0)

    # Random horizontal flip (invert offset_x)
    flip_mask = torch.rand(b, device=device) > 0.5
    if flip_mask.any():
        bi = bi.clone()
        bt = bt.clone()
        bo = bo.clone()
        bi[flip_mask] = torch.flip(bi[flip_mask], dims=[3])
        bt[flip_mask] = torch.flip(bt[flip_mask], dims=[3])
        bo[flip_mask, 0] = -bo[flip_mask, 0]

    return bi, bt, bo


def meta_sidecar_path(model_path):
    root, _ext = os.path.splitext(model_path)
    return f"{root}.meta.json"


def read_model_meta_sidecar(model_path):
    sidecar = meta_sidecar_path(model_path)
    if not os.path.isfile(sidecar):
        return None
    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_json_atomic(path, payload):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def train_personal_gaze_model(
    pairs,
    model_path,
    epochs=25,
    batch_size=16,
    lr=2.5e-3,
    num_threads=2,
    cancel_event=None,
    progress_cb=None,
):
    """Train a personalized lightweight DeepWarp GazeCorrectionNet on eye pairs.

    Args:
        pairs: list of dicts {'input': HxWx3 uint8, 'target': HxWx3 uint8, 'offset': (2,) float32}
        model_path: destination `.pth` path (written atomically)
        epochs: training epochs (default 25)
        batch_size: mini-batch size (default 16)
        lr: initial learning rate (default 2.5e-3)
        num_threads: CPU thread cap (default 2)
        cancel_event: optional threading.Event to abort cleanly
        progress_cb: optional callback(epoch_1based, total_epochs, val_loss, pct_0_100)

    Returns:
        dict with {'ok', 'cancelled'?, 'val_loss', 'baseline_loss', 'num_pairs', 'epochs', 'model_path', 'trained_at'}
    """
    if len(pairs) < 40:
        raise ValueError(f"Need at least 40 eye pairs to train (collected {len(pairs)}).")

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from core.gaze_model import GazeCorrectionNet, compute_gaze_loss

    try:
        torch.set_num_threads(max(1, int(num_threads)))
    except Exception:
        pass

    inputs_u8 = np.stack([p["input"] for p in pairs]).astype(np.uint8)
    targets_u8 = np.stack([p["target"] for p in pairs]).astype(np.uint8)
    offsets = np.stack([p["offset"] for p in pairs]).astype(np.float32)

    inputs = np.transpose(inputs_u8.astype(np.float32) / 255.0, (0, 3, 1, 2))
    targets = np.transpose(targets_u8.astype(np.float32) / 255.0, (0, 3, 1, 2))

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(inputs))
    split = max(1, int(len(inputs) * 0.8))
    train_idx = idx[:split]
    val_idx = idx[split:] if split < len(inputs) else train_idx

    train_ds = TensorDataset(
        torch.from_numpy(inputs[train_idx]),
        torch.from_numpy(targets[train_idx]),
        torch.from_numpy(offsets[train_idx]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(inputs[val_idx]),
        torch.from_numpy(targets[val_idx]),
        torch.from_numpy(offsets[val_idx]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=(len(train_ds) > batch_size),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_channels, depthwise, use_warp = 16, True, True
    model = GazeCorrectionNet(
        in_channels=3,
        offset_dim=2,
        base_channels=base_channels,
        depthwise=depthwise,
        use_warp=use_warp,
    ).to(device)

    with torch.no_grad():
        base_loss = 0.0
        for bi, bt, _ in val_loader:
            bi, bt = bi.to(device), bt.to(device)
            base_loss += compute_gaze_loss(bi, bt, bi).item() * len(bi)
        base_loss /= max(1, len(val_ds))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    best_val = float("inf")
    best_state = None
    best_res = 0.0
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    for epoch in range(epochs):
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "cancelled": True}

        model.train()
        for bi, bt, bo in train_loader:
            if cancel_event is not None and cancel_event.is_set():
                return {"ok": False, "cancelled": True}
            bi, bt, bo = bi.to(device), bt.to(device), bo.to(device)
            bi, bt, bo = _augment_batch(bi, bt, bo)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bi, bo)
            loss = compute_gaze_loss(pred, bt, bi)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        val_loss = 0.0
        res_sum = 0.0
        with torch.no_grad():
            for bi, bt, bo in val_loader:
                bi, bt, bo = bi.to(device), bt.to(device), bo.to(device)
                pred = model(bi, bo)
                val_loss += compute_gaze_loss(pred, bt, bi).item() * len(bi)
                res_sum += float(torch.abs(pred - bi).mean().item()) * len(bi)
        val_loss /= max(1, len(val_ds))
        mean_res = (res_sum / max(1, len(val_ds))) * 255.0

        if val_loss < best_val:
            best_val = val_loss
            best_res = mean_res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if progress_cb is not None:
            pct = int(round(((epoch + 1) / float(epochs)) * 100))
            progress_cb(epoch + 1, epochs, float(val_loss), pct)

    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "cancelled": True}

    trained_at = time.time()
    checkpoint = {
        "model_state_dict": best_state if best_state is not None else model.state_dict(),
        "input_shape": (3, 64, 64),
        "offset_dim": 2,
        "base_channels": base_channels,
        "depthwise": depthwise,
        "use_warp": use_warp,
        "val_loss": float(best_val),
        "baseline_loss": float(base_loss),
        "mean_abs_residual": float(best_res),
        "num_pairs": int(len(pairs)),
        "epochs": int(epochs),
        "trained_at": trained_at,
        "personalized": True,
    }

    tmp_path = f"{model_path}.tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, model_path)

    _write_json_atomic(
        meta_sidecar_path(model_path),
        {
            "source": "personalized",
            "num_pairs": int(len(pairs)),
            "val_loss": round(float(best_val), 6),
            "baseline_loss": round(float(base_loss), 6),
            "epochs": int(epochs),
            "trained_at": trained_at,
        },
    )

    return {
        "ok": True,
        "val_loss": float(best_val),
        "baseline_loss": float(base_loss),
        "num_pairs": int(len(pairs)),
        "epochs": int(epochs),
        "model_path": model_path,
        "trained_at": trained_at,
    }
