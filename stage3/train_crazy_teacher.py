"""Train the Stage 3 Dual-Head Crazy Teacher (zero-sum Value Head + Per-Color Style Head).

Eliminates odd/even-ply negamax parity cancellation by supervising:
  - Value Head (`value_out: 32 -> 1`) strictly on zero-sum side-to-move outcomes.
  - Style Head (`style_out: 32 -> 2`) on unsigned `(s_stm, s_opp)` targets from M2 ceta.

Total objective:
  L = value_weight * BCE(v_logit, outcome_stm)
    + style_weight * 0.5 * (BCE(s_logit_stm, s_stm) + BCE(s_logit_opp, s_opp))
with defaults value_weight=0.4, style_weight=0.6.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

STAGE3_DIR = Path(__file__).resolve().parent
if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))

from dual_nnue import ARCHITECTURE, DualHeadNNUE, FEATURE_SET, PADDING, SLOT_COUNT, load_dual_model
from prepare_stage3_cache import CACHE_SCHEMA, STYLE_TARGET, sha256, verify_positions_dir


SPLITS = ("train", "validation", "test")


def replace_file(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-stage3-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_fn(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, value: dict | list) -> None:
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
    replace_file(path, lambda p: p.write_bytes(raw))


def csv_bytes(header: tuple[str, ...], rows) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_line(path: Path, message: str) -> None:
    line = f"[{now_iso()}] {message}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
    print(line, end="", flush=True)


class DualPositionCache:
    """Read-only mmap view over shared HalfKP features and Stage 3 dual targets."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.resolve()
        manifest_path = self.cache_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.manifest_sha = sha256(manifest_path)
        if self.manifest.get("schema") != CACHE_SCHEMA or self.manifest.get("style_target") != STYLE_TARGET:
            raise ValueError("Incompatible Stage 3 dual cache schema or style target")
        if self.manifest.get("feature_set") != FEATURE_SET:
            raise ValueError("Incompatible HalfKP feature_set in Stage 3 cache")

        self.positions_dir = (self.cache_dir / self.manifest["positions_dir"]).resolve()
        pos_manifest, pos_sha = verify_positions_dir(self.positions_dir)
        if pos_sha != self.manifest["positions_manifest_sha256"]:
            raise ValueError("Underlying positions manifest SHA-256 changed since cache build")

        n = int(self.manifest["positions"])
        if n != int(pos_manifest["positions"]):
            raise ValueError("Position count mismatch between Stage 3 cache and positions dir")

        self.features = np.load(self.positions_dir / "features.npy", mmap_mode="r", allow_pickle=False)
        self.game_id = np.load(self.positions_dir / "game_id.npy", mmap_mode="r", allow_pickle=False)
        self.result = np.load(self.positions_dir / "result.npy", mmap_mode="r", allow_pickle=False)
        if self.features.shape != (n, 2, SLOT_COUNT) or self.features.dtype != np.uint16:
            raise ValueError("Unexpected features.npy shape or dtype")

        for name, dtype in (("style_stm", np.float32), ("style_opp", np.float32), ("phase_id", np.uint8)):
            fname = f"{name}.npy"
            fp = self.cache_dir / fname
            meta = self.manifest["files"][fname]
            if fp.stat().st_size != meta["bytes"] or sha256(fp) != meta["sha256"]:
                raise ValueError(f"Cache file fingerprint mismatch: {fp}")
            arr = np.load(fp, mmap_mode="r", allow_pickle=False)
            if arr.shape != (n,) or arr.dtype != dtype:
                raise ValueError(f"Unexpected {fname} shape or dtype")
            setattr(self, name, arr)

        self.games, self.starts, self.game_slot, self.counts = np.unique(
            self.game_id, return_index=True, return_inverse=True, return_counts=True
        )
        self.game_slot = self.game_slot.ravel()
        if len(self.games) != int(self.manifest["games"]):
            raise ValueError("Game count mismatch in positions array")

        # Load canonical whole-game split from positions/game-split.csv
        split_path = self.positions_dir / "game-split.csv"
        self.split_bytes = split_path.read_bytes()
        self.split_sha = sha256(split_path)
        split_map = {}
        with split_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                split_map[int(row["game_id"])] = SPLITS.index(row["split"])
        if len(split_map) != len(self.games):
            raise ValueError("game-split.csv game count disagrees with positions array")
        self.game_split = np.array([split_map[int(g)] for g in self.games], dtype=np.uint8)
        pos_split = self.game_split[self.game_slot]
        self.indices = {name: np.flatnonzero(pos_split == i) for i, name in enumerate(SPLITS)}
        if any(len(v) == 0 for v in self.indices.values()):
            raise ValueError("Every split (train, validation, test) must contain at least one position")

        tr = self.indices["train"]
        self.train_means = {
            "value": float(self.result[tr].mean(dtype=np.float64)),
            "style_stm": float(self.style_stm[tr].mean(dtype=np.float64)),
            "style_opp": float(self.style_opp[tr].mean(dtype=np.float64)),
        }

    def batch(self, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bags = self.features[indices].reshape(2 * len(indices), SLOT_COUNT)
        active = bags != PADDING
        lengths = active.sum(axis=1, dtype=np.int64)
        offsets = np.empty(len(lengths), dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths[:-1], out=offsets[1:])
        ids = torch.from_numpy(bags[active].astype(np.int64))
        off = torch.from_numpy(offsets)
        y_val = torch.from_numpy(np.array(self.result[indices], dtype=np.float32, copy=True))
        y_style = torch.from_numpy(
            np.stack((self.style_stm[indices], self.style_opp[indices]), axis=1).astype(np.float32, copy=False)
        )
        return ids, off, y_val, y_style


def constant_bce(target_mean: float, pred_const: float) -> float:
    p = float(np.clip(pred_const, 1e-12, 1.0 - 1e-12))
    return -target_mean * math.log(p) - (1.0 - target_mean) * math.log1p(-p)


def run_pass(
    model: DualHeadNNUE,
    cache: DualPositionCache,
    indices: np.ndarray,
    batch_size: int,
    *,
    value_weight: float,
    style_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    log_path: Path | None = None,
    epoch: int = 0,
) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_val_bce = 0.0
    total_s_stm_bce = 0.0
    total_s_opp_bce = 0.0
    pred_val = None if training else np.empty(len(indices), dtype=np.float32)
    pred_style = None if training else np.empty((len(indices), 2), dtype=np.float32)

    started = time.monotonic()
    next_report = started + 20.0
    with torch.set_grad_enabled(training):
        for start in range(0, len(indices), batch_size):
            chosen = indices[start : start + batch_size]
            ids, offsets, y_val, y_style = cache.batch(chosen)
            if training:
                optimizer.zero_grad(set_to_none=True)
            v_logit, s_logits = model(ids, offsets)
            v_loss = F.binary_cross_entropy_with_logits(v_logit, y_val)
            s_stm_loss = F.binary_cross_entropy_with_logits(s_logits[:, 0], y_style[:, 0])
            s_opp_loss = F.binary_cross_entropy_with_logits(s_logits[:, 1], y_style[:, 1])
            s_loss = 0.5 * (s_stm_loss + s_opp_loss)
            loss = value_weight * v_loss + style_weight * s_loss

            b_loss = float(loss.item())
            if not math.isfinite(b_loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, pos {start}")
            if training:
                loss.backward()
                optimizer.step()
            else:
                pred_val[start : start + len(chosen)] = v_logit.sigmoid().numpy()
                pred_style[start : start + len(chosen)] = s_logits.sigmoid().numpy()

            n_batch = len(chosen)
            total_loss += b_loss * n_batch
            total_val_bce += float(v_loss.item()) * n_batch
            total_s_stm_bce += float(s_stm_loss.item()) * n_batch
            total_s_opp_bce += float(s_opp_loss.item()) * n_batch

            processed = start + n_batch
            if log_path is not None and (start == 0 and epoch == 1 or time.monotonic() >= next_report):
                speed = processed / max(time.monotonic() - started, 1e-6)
                log_line(
                    log_path,
                    f"Epoch {epoch}: {processed:,}/{len(indices):,} pos ({speed:,.0f} pos/s) "
                    f"loss={total_loss/processed:.6f} v_bce={total_val_bce/processed:.6f} "
                    f"s_bce={0.5*(total_s_stm_bce+total_s_opp_bce)/processed:.6f}",
                )
                next_report = time.monotonic() + 20.0

    n = len(indices)
    mean_v = float(cache.result[indices].mean(dtype=np.float64))
    mean_s_stm = float(cache.style_stm[indices].mean(dtype=np.float64))
    mean_s_opp = float(cache.style_opp[indices].mean(dtype=np.float64))
    c_val = constant_bce(mean_v, cache.train_means["value"])
    c_style = 0.5 * (
        constant_bce(mean_s_stm, cache.train_means["style_stm"])
        + constant_bce(mean_s_opp, cache.train_means["style_opp"])
    )
    val_bce = total_val_bce / n
    s_stm_bce = total_s_stm_bce / n
    s_opp_bce = total_s_opp_bce / n
    s_bce = 0.5 * (s_stm_bce + s_opp_bce)
    metrics = {
        "positions": n,
        "batches": math.ceil(n / batch_size),
        "total_loss": total_loss / n,
        "constant_total_loss": value_weight * c_val + style_weight * c_style,
        "value_bce": val_bce,
        "value_constant_bce": c_val,
        "style_bce": s_bce,
        "style_stm_bce": s_stm_bce,
        "style_opp_bce": s_opp_bce,
        "style_constant_bce": c_style,
        "mean_target_value": mean_v,
        "mean_target_style_stm": mean_s_stm,
        "mean_target_style_opp": mean_s_opp,
    }
    if pred_val is not None and pred_style is not None:
        metrics["mean_pred_value"] = float(pred_val.mean(dtype=np.float64))
        metrics["value_brier"] = float(np.mean((pred_val - cache.result[indices]) ** 2, dtype=np.float64))
        metrics["mean_pred_style_stm"] = float(pred_style[:, 0].mean(dtype=np.float64))
        metrics["mean_pred_style_opp"] = float(pred_style[:, 1].mean(dtype=np.float64))
        metrics["style_rmse"] = float(
            np.sqrt(
                0.5 * (
                    np.mean((pred_style[:, 0] - cache.style_stm[indices]) ** 2, dtype=np.float64)
                    + np.mean((pred_style[:, 1] - cache.style_opp[indices]) ** 2, dtype=np.float64)
                )
            )
        )
    return metrics, pred_val, pred_style


def style_agreement_report(
    cache: DualPositionCache,
    indices: np.ndarray,
    pred_val: np.ndarray,
    pred_style: np.ndarray,
    csv_out: Path | None,
) -> dict:
    """Measure per-(game, side) style correlation inside outcome strata using decoupled heads."""
    slot = cache.game_slot[indices]
    is_black = ((indices - cache.starts[slot]) & 1).astype(np.int64)
    # Reconstruct unsigned per-color predictions & targets across all plies of each game
    pred_uw = np.where(is_black == 1, pred_style[:, 1], pred_style[:, 0])
    pred_ub = np.where(is_black == 1, pred_style[:, 0], pred_style[:, 1])
    targ_sw = np.where(is_black == 1, cache.style_opp[indices], cache.style_stm[indices])
    targ_sb = np.where(is_black == 1, cache.style_stm[indices], cache.style_opp[indices])
    # Side-to-move value oriented to White perspective
    pred_vw = np.where(is_black == 1, 1.0 - pred_val, pred_val)
    targ_rw = np.where(is_black == 1, 1.0 - cache.result[indices], cache.result[indices])

    unique_slots = np.unique(slot)
    rows = []
    res_arr, s_arr, p_arr = [], [], []
    for s_idx in unique_slots:
        mask = slot == s_idx
        gid = int(cache.games[s_idx])
        n_pos = int(mask.sum())
        w_res = float(targ_rw[mask].mean())
        for side_name, r_side, s_mean, p_mean, v_mean in (
            ("white", w_res, float(targ_sw[mask].mean()), float(pred_uw[mask].mean()), float(pred_vw[mask].mean())),
            ("black", 1.0 - w_res, float(targ_sb[mask].mean()), float(pred_ub[mask].mean()), 1.0 - float(pred_vw[mask].mean())),
        ):
            rows.append((gid, side_name, r_side, s_mean, p_mean, v_mean, n_pos))
            res_arr.append(r_side)
            s_arr.append(s_mean)
            p_arr.append(p_mean)

    if csv_out is not None:
        raw = csv_bytes(
            ("game_id", "side", "result", "mean_style_target", "mean_style_pred", "mean_value_pred", "positions"),
            rows,
        )
        replace_file(csv_out, lambda p: p.write_bytes(raw))

    res_np = np.asarray(res_arr, dtype=np.float64)
    s_np = np.asarray(s_arr, dtype=np.float64)
    p_np = np.asarray(p_arr, dtype=np.float64)

    def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
        if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    grouped = {}
    cs, cp = [], []
    for outcome, name in ((0.0, "loss"), (0.5, "draw"), (1.0, "win")):
        keep = np.isclose(res_np, outcome)
        sk, pk = s_np[keep], p_np[keep]
        grouped[name] = {"game_sides": int(len(sk)), "correlation": pearson(sk, pk)}
        if len(sk):
            cs.extend(sk - sk.mean())
            cp.extend(pk - pk.mean())

    report = {
        "game_sides": len(rows),
        "overall_style_correlation": pearson(s_np, p_np),
        "centered_within_outcome_correlation": pearson(np.asarray(cs), np.asarray(cp)),
        "grouped_by_result": grouped,
    }
    if csv_out is not None:
        report["csv_sha256"] = sha256(csv_out)
    return report


def early_stop(history: list[dict], min_epochs: int, patience: int, min_delta: float) -> bool:
    best = math.inf
    stale = 0
    for row in history:
        val = row["validation"]["total_loss"]
        if val < best - min_delta:
            best = val
            stale = 0
        else:
            stale += 1
    return len(history) >= min_epochs and stale >= patience


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.run.mkdir(parents=True, exist_ok=True)
    log_path = args.run / "progress.log"
    log_line(log_path, "Verifying Stage 3 dual cache and initializing/resuming Crazy Teacher")

    cache = DualPositionCache(args.cache)
    split_path = args.run / "game-split.csv"
    settings = {
        "architecture": ARCHITECTURE,
        "feature_set": FEATURE_SET,
        "seed": args.seed,
        "cache_manifest_sha256": cache.manifest_sha,
        "positions_manifest_sha256": cache.manifest["positions_manifest_sha256"],
        "prompt": cache.manifest["prompt"],
        "style_target": STYLE_TARGET,
        "value_weight": args.value_weight,
        "style_weight": args.style_weight,
        "minimum_epochs": args.min_epochs,
        "maximum_epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "optimizer": "SGD without momentum",
        "threads": args.threads,
        "device": "cpu",
        "validation_only": bool(args.validation_only),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "split_sha256": cache.split_sha,
        "split_counts": {
            s: {"games": int((cache.game_split == i).sum()), "positions": len(cache.indices[s])}
            for i, s in enumerate(SPLITS)
        },
        "code_sha256": {
            "train_crazy_teacher.py": sha256(Path(__file__)),
            "dual_nnue.py": sha256(STAGE3_DIR / "dual_nnue.py"),
            "prepare_stage3_cache.py": sha256(STAGE3_DIR / "prepare_stage3_cache.py"),
        },
        "selection": (
            "Lowest validation weighted total_loss (0.4*value_bce + 0.6*style_bce) across whole epochs. "
            "Evaluate reserved test split once on selected model unless --validation-only."
        ),
        "order": "PCG64 permutation of all training positions once per epoch via SeedSequence([seed, epoch, 3]).",
    }

    run_config = args.run / "config.json"
    if run_config.is_file() and json.loads(run_config.read_text(encoding="utf-8")) != settings:
        raise ValueError("Run settings or input files changed; choose a fresh run directory")
    if split_path.is_file() and split_path.read_bytes() != cache.split_bytes:
        raise ValueError("Stored game-split.csv differs from canonical positions split")
    if not split_path.exists():
        replace_file(split_path, lambda p: p.write_bytes(cache.split_bytes))
    if not run_config.exists():
        write_json(run_config, settings)
    config_hash = sha256(run_config)

    final_path = args.run / "teacher.pt"
    receipt_path = args.run / "complete.json"
    if receipt_path.is_file():
        published = json.loads(receipt_path.read_text(encoding="utf-8"))
        for name, digest in published["files"].items():
            if sha256(args.run / name) != digest:
                raise ValueError(f"Published file disagrees with receipt: {name}")
        log_line(log_path, "Verified existing completed Dual-Head Crazy Teacher")
        return published

    epochs_dir = args.run / "epochs"
    epochs_dir.mkdir(exist_ok=True)
    history: list[dict] = []
    model = DualHeadNNUE()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)

    saved_epochs = sorted(epochs_dir.glob("epoch-*.pt"))
    for ep_idx, ep_file in enumerate(saved_epochs, 1):
        ck = torch.load(ep_file, map_location="cpu", weights_only=True)
        if ck["epochs"] != ep_idx or ck["config_sha256"] != config_hash:
            raise ValueError("Saved epoch checkpoints are non-contiguous or belong to another run")
        history.append(ck["metrics"])
        if ep_idx == len(saved_epochs):
            model.load_state_dict(ck["model_state"])
            optimizer.load_state_dict(ck["optimizer_state"])
    if history:
        log_line(log_path, f"Resuming after epoch {len(history)}")

    log_line(
        log_path,
        f"Pool: train={len(cache.indices['train']):,} val={len(cache.indices['validation']):,} "
        f"test={len(cache.indices['test']):,} positions",
    )

    for epoch in range(len(history) + 1, args.epochs + 1):
        if early_stop(history, args.min_epochs, args.patience, args.min_delta):
            break
        t0 = time.monotonic()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch, 3]))
        order = rng.permutation(cache.indices["train"])
        started_iso = now_iso()

        tr_metrics, _, _ = run_pass(
            model,
            cache,
            order,
            args.batch_size,
            value_weight=args.value_weight,
            style_weight=args.style_weight,
            optimizer=optimizer,
            log_path=log_path,
            epoch=epoch,
        )
        va_metrics, va_pv, va_ps = run_pass(
            model,
            cache,
            cache.indices["validation"],
            args.batch_size,
            value_weight=args.value_weight,
            style_weight=args.style_weight,
        )
        va_metrics["style_agreement"] = style_agreement_report(
            cache, cache.indices["validation"], va_pv, va_ps, None
        )
        row = {
            "epoch": epoch,
            "started": started_iso,
            "finished": now_iso(),
            "wall_seconds": round(time.monotonic() - t0, 3),
            "order_sha256": hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
            "train": tr_metrics,
            "validation": va_metrics,
        }
        ck = {
            "architecture": ARCHITECTURE,
            "feature_set": FEATURE_SET,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epochs": epoch,
            "config_sha256": config_hash,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "value_weight": args.value_weight,
            "style_weight": args.style_weight,
            "stage": "stage3_dual_crazy_teacher",
            "prompt": settings["prompt"],
            "metrics": row,
        }
        ep_file = epochs_dir / f"epoch-{epoch:03d}.pt"
        replace_file(ep_file, lambda p: torch.save(ck, p))
        history.append(row)
        write_json(args.run / "curve.json", history)
        corr = va_metrics["style_agreement"]["centered_within_outcome_correlation"]
        corr_str = "n/a" if corr is None else f"{corr:.4f}"
        log_line(
            log_path,
            f"Epoch {epoch}: train={tr_metrics['total_loss']:.6f} val={va_metrics['total_loss']:.6f} "
            f"(v_bce={va_metrics['value_bce']:.5f}, s_bce={va_metrics['style_bce']:.5f}, "
            f"style_r={corr_str}) in {row['wall_seconds']:.1f}s",
        )

    best = min(history, key=lambda r: r["validation"]["total_loss"])
    best_path = epochs_dir / f"epoch-{best['epoch']:03d}.pt"
    if final_path.exists():
        if sha256(final_path) != sha256(best_path):
            raise ValueError("Existing teacher.pt disagrees with selected epoch")
    else:
        os.link(best_path, final_path)

    selected = load_dual_model(final_path)
    va_check, va_pv, va_ps = run_pass(
        selected,
        cache,
        cache.indices["validation"],
        args.batch_size,
        value_weight=args.value_weight,
        style_weight=args.style_weight,
    )
    if not math.isclose(va_check["total_loss"], best["validation"]["total_loss"], rel_tol=0.0, abs_tol=2e-6):
        raise ValueError("Reloaded teacher.pt failed to reproduce selected validation loss")
    va_check["style_agreement"] = style_agreement_report(cache, cache.indices["validation"], va_pv, va_ps, None)

    published_files = [run_config, split_path, final_path, args.run / "curve.json"]
    endpoints: dict = {}
    if not args.validation_only:
        te_metrics, te_pv, te_ps = run_pass(
            selected,
            cache,
            cache.indices["test"],
            args.batch_size,
            value_weight=args.value_weight,
            style_weight=args.style_weight,
        )
        te_csv = args.run / "test-game-sides.csv"
        endpoints = {
            "test": te_metrics,
            "test_style_agreement": style_agreement_report(cache, cache.indices["test"], te_pv, te_ps, te_csv),
        }
        published_files.append(te_csv)

    receipt = {
        "finished": now_iso(),
        "trained_epochs": len(history),
        "selected_epoch": best["epoch"],
        "stop_reason": "patience" if len(history) < args.epochs else "epoch limit",
        "trainable_parameters": sum(p.numel() for p in selected.parameters()),
        "train_means": cache.train_means,
        "validation": va_check,
        **endpoints,
        "first_epoch_started": history[0]["started"],
        "config_sha256": config_hash,
        "files": {p.name: sha256(p) for p in published_files},
    }
    write_json(receipt_path, receipt)
    log_line(
        log_path,
        f"Selected epoch {best['epoch']} | val total_loss={va_check['total_loss']:.6f} "
        f"(v_bce={va_check['value_bce']:.5f}, s_bce={va_check['style_bce']:.5f})",
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Stage 3 dual cache directory")
    parser.add_argument("--run", type=Path, required=True, help="Stage 3 training output directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min-epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--value-weight", type=float, default=0.4)
    parser.add_argument("--style-weight", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if (
        not 1 <= args.min_epochs <= args.epochs
        or min(args.patience, args.batch_size, args.threads) <= 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
        or not math.isfinite(args.min_delta)
        or args.min_delta < 0
        or not (0.0 <= args.value_weight <= 1.0 and 0.0 <= args.style_weight <= 1.0)
        or not math.isclose(args.value_weight + args.style_weight, 1.0, abs_tol=1e-6)
    ):
        parser.error("Invalid training settings")

    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
