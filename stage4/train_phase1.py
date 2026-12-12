"""Train the Stage 4 Phase 1 Dual-Head Student on teacher-labeled historical positions.

Targets:
  - Value Head (strictly zero-sum): (1/3) * teacher_v + (2/3) * outcome_stm
  - Style Head (unsigned per-color): (1/2) * teacher_u + (1/2) * m2_ceta_style
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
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

DEC12_ROOT = Path(__file__).resolve().parents[1]
for sub in ("stage3", "stage4"):
    p = str(DEC12_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dual_nnue import ARCHITECTURE, DualHeadNNUE, FEATURE_SET, PADDING, SLOT_COUNT, load_dual_model
from prepare_stage3_cache import sha256, verify_positions_dir


SPLITS = ("train", "validation", "test")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def replace_file(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-s4p1-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_fn(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, data: dict | list) -> None:
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    replace_file(path, lambda p: p.write_bytes(raw))


def log_line(path: Path, msg: str) -> None:
    line = f"[{now_iso()}] {msg}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


class Phase1Dataset:
    """Indexed view over Phase 1 teacher-labeled historical positions."""

    def __init__(self, labels_dir: Path) -> None:
        self.labels_dir = labels_dir.resolve()
        self.manifest = json.loads((self.labels_dir / "manifest.json").read_text(encoding="utf-8"))
        self.manifest_sha = sha256(self.labels_dir / "manifest.json")
        if self.manifest.get("schema") != "betal-stage4-phase1-labels-v1":
            raise ValueError("Incompatible Phase 1 labels manifest")

        for fname, meta in self.manifest["files"].items():
            fp = self.labels_dir / fname
            if fp.stat().st_size != meta["bytes"] or sha256(fp) != meta["sha256"]:
                raise ValueError(f"Phase 1 label file mismatch: {fp}")

        self.stage3_cache = (self.labels_dir / self.manifest["stage3_cache"]).resolve()
        s3_manifest = json.loads((self.stage3_cache / "manifest.json").read_text(encoding="utf-8"))
        self.positions_dir = (self.stage3_cache / s3_manifest["positions_dir"]).resolve()
        verify_positions_dir(self.positions_dir)

        self.features = np.load(self.positions_dir / "features.npy", mmap_mode="r", allow_pickle=False)
        game_id_all = np.load(self.positions_dir / "game_id.npy", mmap_mode="r", allow_pickle=False)
        result_all = np.load(self.positions_dir / "result.npy", mmap_mode="r", allow_pickle=False)
        s3_stm_all = np.load(self.stage3_cache / "style_stm.npy", mmap_mode="r", allow_pickle=False)
        s3_opp_all = np.load(self.stage3_cache / "style_opp.npy", mmap_mode="r", allow_pickle=False)

        self.pos_idx = np.load(self.labels_dir / "pos_idx.npy", allow_pickle=False)
        tv = np.load(self.labels_dir / "teacher_v.npy", allow_pickle=False)
        tus = np.load(self.labels_dir / "teacher_u_stm.npy", allow_pickle=False)
        tuo = np.load(self.labels_dir / "teacher_u_opp.npy", allow_pickle=False)

        self.game_ids = np.array(game_id_all[self.pos_idx], dtype=np.int32)
        self.outcomes = np.array(result_all[self.pos_idx], dtype=np.float32)
        s3_stm = np.array(s3_stm_all[self.pos_idx], dtype=np.float32)
        s3_opp = np.array(s3_opp_all[self.pos_idx], dtype=np.float32)

        # Phase 1 targets: 1/3 teacher + 2/3 outcome (Value), 1/2 teacher + 1/2 M2 ceta (Style)
        self.y_val = ((1.0 / 3.0) * tv + (2.0 / 3.0) * self.outcomes).astype(np.float32)
        self.y_style = np.stack((0.5 * tus + 0.5 * s3_stm, 0.5 * tuo + 0.5 * s3_opp), axis=1).astype(np.float32)

        split_map: dict[int, int] = {}
        with (self.positions_dir / "game-split.csv").open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                split_map[int(row["game_id"])] = SPLITS.index(row["split"])
        pos_split = np.fromiter((split_map[int(g)] for g in self.game_ids), dtype=np.uint8, count=len(self.game_ids))
        self.indices = {name: np.flatnonzero(pos_split == i) for i, name in enumerate(SPLITS)}

    def batch(self, local_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        global_idx = self.pos_idx[local_indices]
        bags = self.features[global_idx].reshape(2 * len(local_indices), SLOT_COUNT)
        active = bags != PADDING
        lengths = active.sum(axis=1, dtype=np.int64)
        offsets = np.empty(len(lengths), dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths[:-1], out=offsets[1:])
        return (
            torch.from_numpy(bags[active].astype(np.int64)),
            torch.from_numpy(offsets),
            torch.from_numpy(self.y_val[local_indices]),
            torch.from_numpy(self.y_style[local_indices]),
        )


def run_pass(
    model: DualHeadNNUE,
    ds: Phase1Dataset,
    indices: np.ndarray,
    batch_size: int,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    tot_loss = tot_v = tot_s = 0.0
    v_sq = s_sq = 0.0
    with torch.set_grad_enabled(training):
        for start in range(0, len(indices), batch_size):
            chosen = indices[start : start + batch_size]
            ids, offsets, yv, ys = ds.batch(chosen)
            if training:
                optimizer.zero_grad(set_to_none=True)
            vl, sl = model(ids, offsets)
            v_loss = F.binary_cross_entropy_with_logits(vl, yv)
            s_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(sl[:, 0], ys[:, 0])
                + F.binary_cross_entropy_with_logits(sl[:, 1], ys[:, 1])
            )
            loss = 0.5 * v_loss + 0.5 * s_loss
            if not math.isfinite(float(loss.item())):
                raise FloatingPointError("Non-finite Phase 1 loss")
            if training:
                loss.backward()
                optimizer.step()
            else:
                pv = vl.sigmoid().numpy()
                ps = sl.sigmoid().numpy()
                v_sq += float(np.sum((pv - ds.outcomes[chosen]) ** 2, dtype=np.float64))
                s_sq += float(np.sum((ps - ds.y_style[chosen]) ** 2, dtype=np.float64))
            nb = len(chosen)
            tot_loss += float(loss.item()) * nb
            tot_v += float(v_loss.item()) * nb
            tot_s += float(s_loss.item()) * nb

    n = len(indices)
    out = {
        "positions": n,
        "total_loss": tot_loss / n,
        "value_bce": tot_v / n,
        "style_bce": tot_s / n,
    }
    if not training:
        out["outcome_brier"] = v_sq / n
        out["style_rmse"] = math.sqrt(s_sq / (2 * n))
    return out


def train_phase1(
    *,
    labels_dir: Path,
    run_dir: Path,
    epochs: int = 15,
    min_epochs: int = 6,
    patience: int = 4,
    batch_size: int = 256,
    learning_rate: float = 0.05,
    seed: int = 20261212,
    threads: int = 4,
) -> dict:
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "progress.log"
    ds = Phase1Dataset(labels_dir)
    log_line(
        log_path,
        f"Stage 4 Phase 1 Student | train={len(ds.indices['train']):,} "
        f"val={len(ds.indices['validation']):,} test={len(ds.indices['test']):,}",
    )

    model = DualHeadNNUE()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    epochs_dir = run_dir / "epochs"
    epochs_dir.mkdir(exist_ok=True)

    history = []
    best_val = math.inf
    stale = 0
    for ep in range(1, epochs + 1):
        if ep > min_epochs and stale >= patience:
            break
        t0 = time.monotonic()
        order = np.random.default_rng(np.random.SeedSequence([seed, ep, 41])).permutation(ds.indices["train"])
        tr = run_pass(model, ds, order, batch_size, optimizer=optimizer)
        va = run_pass(model, ds, ds.indices["validation"], batch_size)
        row = {"epoch": ep, "wall_seconds": round(time.monotonic() - t0, 2), "train": tr, "validation": va}
        history.append(row)
        ck = {
            "architecture": ARCHITECTURE,
            "feature_set": FEATURE_SET,
            "model_state": model.state_dict(),
            "epochs": ep,
            "stage": "stage4_phase1_student",
            "prompt": ds.manifest["prompt"],
            "labels_manifest_sha256": ds.manifest_sha,
            "metrics": row,
        }
        replace_file(epochs_dir / f"epoch-{ep:03d}.pt", lambda p, c=ck: torch.save(c, p))
        write_json(run_dir / "curve.json", history)
        log_line(
            log_path,
            f"Epoch {ep:02d}: train={tr['total_loss']:.5f} val={va['total_loss']:.5f} "
            f"(v_bce={va['value_bce']:.5f}, s_bce={va['style_bce']:.5f}, brier={va['outcome_brier']:.5f}) "
            f"in {row['wall_seconds']:.1f}s",
        )
        if va["total_loss"] < best_val - 1e-4:
            best_val = va["total_loss"]
            stale = 0
        else:
            stale += 1

    best = min(history, key=lambda r: r["validation"]["total_loss"])
    best_src = epochs_dir / f"epoch-{best['epoch']:03d}.pt"
    final_pt = run_dir / "student-phase1.pt"
    if final_pt.exists():
        final_pt.unlink()
    os.link(best_src, final_pt)

    reloaded = load_dual_model(final_pt)
    va_chk = run_pass(reloaded, ds, ds.indices["validation"], batch_size)
    te_res = run_pass(reloaded, ds, ds.indices["test"], batch_size)
    report = {
        "finished": now_iso(),
        "prompt": ds.manifest["prompt"],
        "trained_epochs": len(history),
        "selected_epoch": best["epoch"],
        "labels_manifest_sha256": ds.manifest_sha,
        "validation": va_chk,
        "test": te_res,
        "checkpoint_sha256": sha256(final_pt),
    }
    write_json(run_dir / "complete.json", report)
    log_line(
        log_path,
        f"Phase 1 selected epoch {best['epoch']} | val={va_chk['total_loss']:.5f} test={te_res['total_loss']:.5f} "
        f"(test outcome_brier={te_res['outcome_brier']:.5f}, style_rmse={te_res['style_rmse']:.5f})",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train_phase1(
        labels_dir=args.labels,
        run_dir=args.run,
        epochs=args.epochs,
        min_epochs=args.min_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
