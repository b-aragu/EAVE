"""Eave Eye Contact — Pure-Python Personal DeepWarp Gaze Model Trainer.

Zero UI framework (PyQt6) dependencies. Designed to run in a background thread
inside `service.py` using CPU-only PyTorch with bounded threads so Eave and
video calls remain responsive.

Key upgrades:
  - Directional bucketing (center/left/right/up/down) & near-duplicate rejection
  - Incremental personal dataset persistence (`personal_pairs.npz`) so users can
    add new lighting/angles without throwing away previous sessions
  - Warm-start fine-tuning from bundled/existing checkpoint (matching arch)
  - Stratified train/val split + bucket-balanced WeightedRandomSampler
  - Richer photometric + color-temperature + gamma + flip augmentation
  - Warmup + CosineAnnealingLR + EMA shadow weights + early stopping
  - Upgraded Charbonnier + skin-anchor + edge + flow TV + delta-sparsity loss
  - Validation quality metrics (`improvement_pct`, `sharpness_ratio`, `quality_grade`)
  - Safety gate: never overwrites a working model if val_loss does not beat baseline

Writes atomically:
  - `<model_path>` (`.tmp` + `os.replace`)
  - `<model_path_stem>.meta.json` (lightweight sidecar read without importing torch)
  - `<dataset_path>` (optional compressed `.npz` dataset for incremental training)
"""

import json
import math
import os
import time
import numpy as np

GAZE_BUCKETS = ("center", "left", "right", "up", "down")


def classify_gaze_bucket(offset):
    """Assign a normalized (ox, oy) gaze offset into one of 5 directional buckets.

    Vertical eye displacement is naturally ~2-3x smaller than horizontal because
    of the eyelid opening, so scale `oy` when assigning buckets to keep Up/Down balanced.
    """
    ox = float(offset[0])
    oy = float(offset[1])
    scaled_y = oy * 2.2
    if math.hypot(ox, scaled_y) < 0.065:
        return "center"
    if abs(ox) >= abs(scaled_y):
        return "left" if ox < 0.0 else "right"
    return "up" if oy < 0.0 else "down"


def summarize_coverage(pairs):
    """Count pairs across each of the 5 gaze direction buckets."""
    counts = {b: 0 for b in GAZE_BUCKETS}
    for p in pairs:
        counts[classify_gaze_bucket(p["offset"])] += 1
    return counts


def is_near_duplicate_pair(new_pair, existing_pairs, pixel_thresh=2.2, offset_thresh=0.015):
    """Return True if `new_pair` is very close in both pixels and offset to recent same-bucket pairs."""
    if not existing_pairs:
        return False
    bucket = classify_gaze_bucket(new_pair["offset"])
    new_off = np.asarray(new_pair["offset"], dtype=np.float32)
    new_inp = new_pair["input"].astype(np.float32)

    checked = 0
    for prev in reversed(existing_pairs):
        if classify_gaze_bucket(prev["offset"]) != bucket:
            continue
        prev_off = np.asarray(prev["offset"], dtype=np.float32)
        if float(np.linalg.norm(new_off - prev_off)) < offset_thresh:
            mad = float(np.abs(new_inp - prev["input"].astype(np.float32)).mean())
            if mad < pixel_thresh:
                return True
        checked += 1
        if checked >= 6:
            break
    return False


def personal_pairs_path(model_path):
    """Default `.npz` location sitting beside the user's personalized `.pth` model."""
    return os.path.join(os.path.dirname(model_path) or ".", "personal_pairs.npz")


def load_personal_pairs(path):
    """Load saved eye pairs from compressed `.npz`, returning a list of dicts."""
    if not path or not os.path.isfile(path):
        return []
    try:
        with np.load(path, allow_pickle=False) as data:
            inputs = data["inputs"]
            targets = data["targets"]
            offsets = data["offsets"]
        n = min(len(inputs), len(targets), len(offsets))
        return [
            {
                "input": inputs[i].astype(np.uint8, copy=True),
                "target": targets[i].astype(np.uint8, copy=True),
                "offset": offsets[i].astype(np.float32, copy=True),
            }
            for i in range(n)
        ]
    except Exception:
        return []


def save_personal_pairs(path, pairs):
    """Atomically write compressed `.npz` dataset (uint8 images + float32 offsets)."""
    if not path or not pairs:
        return False
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp.npz"
    inputs = np.stack([p["input"] for p in pairs]).astype(np.uint8)
    targets = np.stack([p["target"] for p in pairs]).astype(np.uint8)
    offsets = np.stack([p["offset"] for p in pairs]).astype(np.float32)
    np.savez_compressed(tmp_path, inputs=inputs, targets=targets, offsets=offsets)
    os.replace(tmp_path, path)
    return True


def merge_and_cap_pairs(old_pairs, new_pairs, max_per_bucket=120):
    """Merge old and new pairs, keeping up to `max_per_bucket` newest pairs per bucket."""
    buckets = {b: [] for b in GAZE_BUCKETS}
    for p in list(old_pairs or []) + list(new_pairs or []):
        buckets[classify_gaze_bucket(p["offset"])].append(p)
    merged = []
    for b in GAZE_BUCKETS:
        items = buckets[b]
        if len(items) > max_per_bucket:
            items = items[-max_per_bucket:]
        merged.extend(items)
    return merged


def _augment_batch(bi, bt, bo):
    """Consistent photometric, color-temperature, gamma, noise, and flip augmentations."""
    import torch

    b = bi.shape[0]
    device = bi.device

    # Random brightness (0.72 - 1.28)
    bright = 0.72 + 0.56 * torch.rand((b, 1, 1, 1), device=device)
    bi = bi * bright
    bt = bt * bright

    # Mild per-channel color-temperature shift (0.92 - 1.08) for warm/cool room lighting
    tint_mask = (torch.rand((b, 1, 1, 1), device=device) > 0.3).float()
    tint = 1.0 + (torch.rand((b, 3, 1, 1), device=device) * 0.16 - 0.08) * tint_mask
    bi = bi * tint
    bt = bt * tint

    # Random contrast (0.82 - 1.18)
    contrast = 0.82 + 0.36 * torch.rand((b, 1, 1, 1), device=device)
    bi = contrast * (bi - 0.5) + 0.5
    bt = contrast * (bt - 0.5) + 0.5

    # Mild gamma jitter (0.88 - 1.12)
    gamma_mask = (torch.rand((b, 1, 1, 1), device=device) > 0.4).float()
    gamma = 1.0 + (torch.rand((b, 1, 1, 1), device=device) * 0.24 - 0.12) * gamma_mask
    bi = torch.clamp(bi, 1e-4, 1.0).pow(gamma)
    bt = torch.clamp(bt, 1e-4, 1.0).pow(gamma)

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


def _stratified_split(pairs, val_frac=0.2, seed=42):
    """Split indices 80/20 stratified across gaze direction buckets."""
    rng = np.random.default_rng(seed)
    by_bucket = {b: [] for b in GAZE_BUCKETS}
    for i, p in enumerate(pairs):
        by_bucket[classify_gaze_bucket(p["offset"])].append(i)

    train_idx = []
    val_idx = []
    for b in GAZE_BUCKETS:
        idxs = by_bucket[b]
        if not idxs:
            continue
        perm = rng.permutation(idxs).tolist()
        if len(perm) == 1:
            train_idx.extend(perm)
        else:
            n_val = max(1, int(round(len(perm) * val_frac)))
            n_val = min(n_val, len(perm) - 1)
            val_idx.extend(perm[:n_val])
            train_idx.extend(perm[n_val:])

    if not val_idx:
        val_idx = list(train_idx)
    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64)


def _evaluate_model(model, val_loader, device, compute_gaze_loss):
    """Evaluate validation loss, mean residual (0..255), and changed-eye sharpness ratio."""
    import torch

    model.eval()
    val_loss = 0.0
    res_sum = 0.0
    pred_grad_sum = 0.0
    tgt_grad_sum = 0.0
    total = 0

    with torch.no_grad():
        for bi, bt, bo in val_loader:
            bi, bt, bo = bi.to(device), bt.to(device), bo.to(device)
            pred, flow, delta = model(bi, bo, return_aux=True)
            n = len(bi)
            val_loss += compute_gaze_loss(pred, bt, bi, flow=flow, delta=delta).item() * n
            res_sum += float(torch.abs(pred - bi).mean().item()) * n

            # Sharpness ratio inside changed eye/iris region (ignores static skin)
            change_mask = (torch.abs(bt - bi).mean(dim=1, keepdim=True) > 0.015).float()
            mask_x = torch.maximum(change_mask[:, :, :, 1:], change_mask[:, :, :, :-1])
            mask_y = torch.maximum(change_mask[:, :, 1:, :], change_mask[:, :, :-1, :])
            pred_c = torch.clamp(pred, 0.0, 1.0)
            p_g = (
                (torch.abs(pred_c[:, :, :, 1:] - pred_c[:, :, :, :-1]) * mask_x).sum(dim=(1, 2, 3))
                + (torch.abs(pred_c[:, :, 1:, :] - pred_c[:, :, :-1, :]) * mask_y).sum(dim=(1, 2, 3))
            )
            t_g = (
                (torch.abs(bt[:, :, :, 1:] - bt[:, :, :, :-1]) * mask_x).sum(dim=(1, 2, 3))
                + (torch.abs(bt[:, :, 1:, :] - bt[:, :, :-1, :]) * mask_y).sum(dim=(1, 2, 3))
            )
            has_change = t_g > 1e-3
            if has_change.any():
                pred_grad_sum += float(p_g[has_change].sum().item())
                tgt_grad_sum += float(t_g[has_change].sum().item())
            total += n

    denom = max(1, total)
    sharpness_ratio = (pred_grad_sum / tgt_grad_sum) if tgt_grad_sum > 1e-3 else 1.0
    return (
        val_loss / denom,
        (res_sum / denom) * 255.0,
        float(min(1.5, max(0.0, sharpness_ratio))),
    )


def _compute_quality_grade(improvement_pct, sharpness_ratio, coverage):
    min_cov = min(coverage.values()) if coverage else 0
    if improvement_pct >= 40.0 and sharpness_ratio >= 0.80 and min_cov >= 4:
        return "excellent"
    if improvement_pct >= 20.0 and sharpness_ratio >= 0.68:
        return "good"
    return "fair"


def train_personal_gaze_model(
    pairs,
    model_path,
    epochs=35,
    batch_size=16,
    lr=None,
    num_threads=2,
    cancel_event=None,
    progress_cb=None,
    init_model_path=None,
    dataset_path=None,
    append_existing=False,
    max_per_bucket=120,
    patience=8,
    min_early_stop_epoch=15,
):
    """Train or warm-start a personalized lightweight DeepWarp GazeCorrectionNet.

    Args:
        pairs: list of dicts {'input': HxWx3 uint8, 'target': HxWx3 uint8, 'offset': (2,) float32}
        model_path: destination `.pth` path (written atomically)
        epochs: maximum training epochs (default 35)
        batch_size: mini-batch size (default 16)
        lr: peak learning rate (auto: 1.5e-3 when warm-starting, 2.5e-3 when cold-starting)
        num_threads: CPU thread cap (default 2)
        cancel_event: optional threading.Event to abort cleanly
        progress_cb: optional callback(epoch_1based, total_epochs, val_loss, pct_0_100)
        init_model_path: optional checkpoint path to warm-start from (must match arch)
        dataset_path: optional `.npz` path to persist merged training dataset
        append_existing: if True and dataset_path exists, merge old + new pairs first
        max_per_bucket: cap per gaze bucket when merging datasets (default 120, max 600 total)
        patience: early stopping patience in epochs (default 8)
        min_early_stop_epoch: earliest epoch allowed for early stopping (default 15)

    Returns:
        dict with training outcome, quality metrics, coverage, and model path.
    """
    existing_pairs = load_personal_pairs(dataset_path) if (append_existing and dataset_path) else []
    all_pairs = merge_and_cap_pairs(existing_pairs, pairs, max_per_bucket=max_per_bucket) if existing_pairs else list(pairs)

    if len(all_pairs) < 40:
        raise ValueError(f"Need at least 40 eye pairs to train (collected {len(all_pairs)}).")

    import torch
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
    from core.gaze_model import GazeCorrectionNet, compute_gaze_loss

    try:
        torch.set_num_threads(max(1, int(num_threads)))
    except Exception:
        pass

    inputs_u8 = np.stack([p["input"] for p in all_pairs]).astype(np.uint8)
    targets_u8 = np.stack([p["target"] for p in all_pairs]).astype(np.uint8)
    offsets = np.stack([p["offset"] for p in all_pairs]).astype(np.float32)
    coverage = summarize_coverage(all_pairs)

    inputs = np.transpose(inputs_u8.astype(np.float32) / 255.0, (0, 3, 1, 2))
    targets = np.transpose(targets_u8.astype(np.float32) / 255.0, (0, 3, 1, 2))

    train_idx, val_idx = _stratified_split(all_pairs, val_frac=0.2, seed=42)

    # Balanced per-bucket sampling weights so Up/Down/Center aren't drowned out
    train_buckets = [classify_gaze_bucket(all_pairs[i]["offset"]) for i in train_idx]
    b_counts = {}
    for b in train_buckets:
        b_counts[b] = b_counts.get(b, 0) + 1
    sample_weights = torch.tensor(
        [1.0 / max(1, b_counts[b]) for b in train_buckets], dtype=torch.double
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_idx),
        replacement=True,
    )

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
        sampler=sampler,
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

    warm_started = False
    if init_model_path and os.path.isfile(init_model_path):
        try:
            ckpt = torch.load(init_model_path, map_location=device, weights_only=False)
            if (
                int(ckpt.get("base_channels", 32)) == base_channels
                and bool(ckpt.get("depthwise", False)) == depthwise
                and bool(ckpt.get("use_warp", False)) == use_warp
                and "model_state_dict" in ckpt
            ):
                model.load_state_dict(ckpt["model_state_dict"])
                warm_started = True
        except Exception:
            warm_started = False

    peak_lr = float(lr) if lr is not None else (1.5e-3 if warm_started else 2.5e-3)

    # Identity baseline loss on validation split (predicting untouched input)
    with torch.no_grad():
        base_loss = 0.0
        for bi, bt, _ in val_loader:
            bi, bt = bi.to(device), bt.to(device)
            base_loss += compute_gaze_loss(bi, bt, bi).item() * len(bi)
        base_loss /= max(1, len(val_ds))

    # Track EMA shadow weights alongside live model for smoother, sharper predictions
    ema_decay = 0.98
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_model = GazeCorrectionNet(
        in_channels=3,
        offset_dim=2,
        base_channels=base_channels,
        depthwise=depthwise,
        use_warp=use_warp,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=1e-4)
    warmup_epochs = min(3, max(1, epochs // 8))

    def _lr_lambda(ep_idx):
        if ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = float(ep_idx - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_val = float("inf")
    best_state = None
    best_res = 0.0
    best_sharp = 0.0
    no_improve = 0
    epochs_run = 0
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
            pred, flow, delta = model(bi, bo, return_aux=True)
            loss = compute_gaze_loss(pred, bt, bi, flow=flow, delta=delta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Update EMA shadow weights
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k].copy_(v.detach())

        scheduler.step()
        epochs_run = epoch + 1

        # Evaluate live model and EMA shadow weights; keep whichever is better
        live_val, live_res, live_sharp = _evaluate_model(model, val_loader, device, compute_gaze_loss)
        ema_model.load_state_dict(ema_state)
        ema_val, ema_res, ema_sharp = _evaluate_model(ema_model, val_loader, device, compute_gaze_loss)

        if ema_val <= live_val:
            cur_val, cur_res, cur_sharp = ema_val, ema_res, ema_sharp
            cur_state_src = ema_state
        else:
            cur_val, cur_res, cur_sharp = live_val, live_res, live_sharp
            cur_state_src = model.state_dict()

        if cur_val < best_val - 1e-5:
            best_val = cur_val
            best_res = cur_res
            best_sharp = cur_sharp
            best_state = {k: v.detach().cpu().clone() for k, v in cur_state_src.items()}
            no_improve = 0
        else:
            no_improve += 1

        if progress_cb is not None:
            pct = int(round((epochs_run / float(epochs)) * 100))
            progress_cb(epochs_run, epochs, float(best_val), pct)

        if epochs_run >= min_early_stop_epoch and no_improve >= patience:
            break

    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "cancelled": True}

    improvement_pct = round(
        max(0.0, (1.0 - float(best_val) / max(float(base_loss), 1e-6)) * 100.0), 1
    )
    quality_grade = _compute_quality_grade(improvement_pct, best_sharp, coverage)

    # Validation safety gate: never overwrite a working model with an unimproved one
    if float(best_val) >= float(base_loss) * 0.98:
        return {
            "ok": False,
            "rejected": True,
            "error": (
                "Training did not improve eye clarity enough "
                "(check front lighting and look clearly at each target)."
            ),
            "val_loss": float(best_val),
            "baseline_loss": float(base_loss),
            "improvement_pct": improvement_pct,
            "sharpness_ratio": round(float(best_sharp), 3),
            "quality_grade": quality_grade,
            "coverage": coverage,
            "num_pairs": int(len(all_pairs)),
        }

    # Save merged dataset atomically for future incremental sessions
    if dataset_path:
        try:
            save_personal_pairs(dataset_path, all_pairs)
        except Exception:
            pass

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
        "improvement_pct": improvement_pct,
        "sharpness_ratio": round(float(best_sharp), 3),
        "quality_grade": quality_grade,
        "coverage": coverage,
        "mean_abs_residual": float(best_res),
        "num_pairs": int(len(all_pairs)),
        "epochs": int(epochs_run),
        "warm_started": bool(warm_started),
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
            "num_pairs": int(len(all_pairs)),
            "val_loss": round(float(best_val), 6),
            "baseline_loss": round(float(base_loss), 6),
            "improvement_pct": improvement_pct,
            "sharpness_ratio": round(float(best_sharp), 3),
            "quality_grade": quality_grade,
            "coverage": coverage,
            "epochs": int(epochs_run),
            "warm_started": bool(warm_started),
            "trained_at": trained_at,
        },
    )

    return {
        "ok": True,
        "val_loss": float(best_val),
        "baseline_loss": float(base_loss),
        "improvement_pct": improvement_pct,
        "sharpness_ratio": round(float(best_sharp), 3),
        "quality_grade": quality_grade,
        "coverage": coverage,
        "num_pairs": int(len(all_pairs)),
        "epochs": int(epochs_run),
        "warm_started": bool(warm_started),
        "model_path": model_path,
        "trained_at": trained_at,
    }
