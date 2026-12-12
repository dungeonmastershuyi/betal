"""Build the 20k-game MECE move-tree SQLite cache using locked Stage 1 phase labels.

Reads ../data/derived/frozen-v1/games.sqlite and dec12run/runs/stage1/cohort-20k.csv
read-only, verifies checksums, and atomically publishes mece-cache-20k.sqlite + manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

import chess
import numpy as np

from move_tree import (
    AXES,
    DEFAULT_PRIOR_CHOICES,
    DEFAULT_PRIOR_RECAPTURE,
    EVALUATOR_VERSION,
    LEAVES,
    SIDES,
    classify_game,
    compute_axis_scores,
)

DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
DEFAULT_RELEASE = PROJECT_ROOT / "data/derived/frozen-v1"
DEFAULT_PHASES = DEC12_ROOT / "runs/stage1/cohort-20k.csv"
DEFAULT_OUTPUT = DEC12_ROOT / "runs/stage2/mece-cache-20k.sqlite"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readonly_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def load_stage1_phases(phases_csv: Path, release_manifest_sha: str) -> tuple[dict[int, tuple[int, int | None, int | None]], str]:
    manifest_path = phases_csv.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_sha = sha256(phases_csv)
    if csv_sha != manifest["output_sha256"]:
        raise ValueError(f"Stage 1 CSV checksum disagrees with manifest: {phases_csv}")
    if manifest["source_sha256"] != release_manifest_sha:
        raise ValueError("Stage 1 phase labels belong to a different frozen release")

    labels = {}
    with phases_csv.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source_sha256"] != release_manifest_sha:
                raise ValueError("Row release hash mismatch in Stage 1 CSV")
            gid = int(row["game_id"])
            plies = int(row["ply_count"])
            mid = int(row["middlegame_ply"]) if row["middlegame_ply"] else None
            end = int(row["endgame_ply"]) if row["endgame_ply"] else None
            if gid in labels:
                raise ValueError(f"Duplicate game_id in Stage 1 CSV: {gid}")
            labels[gid] = (plies, mid, end)
    if len(labels) != manifest["games"]:
        raise ValueError("Stage 1 row count disagrees with manifest")
    return labels, manifest["rule_version"]


def create_tables(db: sqlite3.Connection) -> None:
    cols = ", ".join(f'"{leaf}" INTEGER NOT NULL' for leaf in LEAVES)
    db.executescript(f"""
        PRAGMA foreign_keys = ON;
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE games (game_id INTEGER PRIMARY KEY);
        CREATE TABLE leaf_counts (
            game_id INTEGER NOT NULL REFERENCES games,
            side TEXT NOT NULL CHECK(side IN ('white', 'black')),
            phase TEXT NOT NULL CHECK(phase IN ('opening', 'middlegame', 'endgame')),
            {cols},
            PRIMARY KEY (game_id, side, phase)
        ) WITHOUT ROWID;
    """)


def build_cache(release: Path, phases_csv: Path, output: Path, *, progress: bool = True) -> dict:
    output = output.resolve()
    if not output.is_relative_to(DEC12_ROOT.resolve()):
        raise ValueError(f"Output must stay inside {DEC12_ROOT}: {output}")
    manifest_out = output.with_suffix(".manifest.json")
    if os.path.lexists(output) or os.path.lexists(manifest_out):
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    release_manifest_path = release / "manifest.json"
    release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
    release_manifest_sha = sha256(release_manifest_path)
    frozen_db = release / "games.sqlite"
    if sha256(frozen_db) != release_manifest["files"]["games.sqlite"]["sha256"]:
        raise ValueError("Frozen SQLite hash mismatch")

    ranges, stage1_rule = load_stage1_phases(phases_csv, release_manifest_sha)
    ordered_ids = sorted(ranges)
    id_to_slot = {gid: i for i, gid in enumerate(ordered_ids)}
    matrix = np.zeros((len(ordered_ids), 2, len(LEAVES)), dtype=np.int32)
    by_phase = {p: Counter() for p in ("opening", "middlegame", "endgame")}

    placeholders = ", ".join("?" for _ in range(3 + len(LEAVES)))
    insert_sql = f"INSERT INTO leaf_counts VALUES ({placeholders})"

    metadata = {
        "evaluator_version": EVALUATOR_VERSION,
        "leaves": json.dumps(list(LEAVES), separators=(",", ":")),
        "axes": json.dumps(list(AXES), separators=(",", ":")),
        "release": release_manifest["release"],
        "release_manifest_sha256": release_manifest_sha,
        "frozen_database_sha256": release_manifest["files"]["games.sqlite"]["sha256"],
        "stage1_rule_version": stage1_rule,
        "stage1_phases_sha256": sha256(phases_csv),
        "move_tree_sha256": sha256(Path(__file__).with_name("move_tree.py")),
        "python_chess_version": chess.__version__,
        "game_count": str(len(ordered_ids)),
    }

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mece-cache-") as tmp:
        staged = Path(tmp) / "cache.sqlite"
        with closing(sqlite3.connect(staged)) as db, closing(readonly_sqlite(frozen_db)) as src:
            create_tables(db)
            with db:
                db.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
                for idx, gid in enumerate(ordered_ids, 1):
                    plies, mid, end = ranges[gid]
                    fen, expected_plies = src.execute(
                        """SELECT b.fen, g.ply_count FROM games g
                           JOIN boards b ON b.board_id = g.start_board_id
                           WHERE g.game_id = ?""",
                        (gid,),
                    ).fetchone()
                    if expected_plies != plies:
                        raise ValueError(f"Ply count mismatch on game {gid}")
                    moves = [
                        chess.Move.from_uci(u)
                        for u, in src.execute("SELECT uci FROM moves WHERE game_id = ? ORDER BY ply", (gid,))
                    ]
                    measured = classify_game(chess.Board(fen), moves, mid, end)
                    db.execute("INSERT INTO games VALUES (?)", (gid,))
                    slot = id_to_slot[gid]
                    for (side, phase), leaf_map in measured.items():
                        side_i = SIDES.index(side)
                        vals = [leaf_map[leaf] for leaf in LEAVES]
                        db.execute(insert_sql, [gid, side, phase, *vals])
                        matrix[slot, side_i, :] += vals
                        for leaf, cnt in zip(LEAVES, vals, strict=True):
                            by_phase[phase][leaf] += cnt
                    if progress and idx % 4000 == 0:
                        print(f"Classified {idx:,}/{len(ordered_ids):,} games ({time.monotonic() - started:.1f}s)", flush=True)
        os.link(staged, output)

    shrunk, priors = compute_axis_scores(
        matrix, prior_choices=DEFAULT_PRIOR_CHOICES, prior_recapture=DEFAULT_PRIOR_RECAPTURE
    )
    total_choices = int(matrix.sum())
    leaf_totals = {leaf: int(matrix[:, :, i].sum()) for i, leaf in enumerate(LEAVES)}
    summary = {
        "evaluator_version": EVALUATOR_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage1_rule_version": stage1_rule,
        "stage1_phases_sha256": metadata["stage1_phases_sha256"],
        "release_manifest_sha256": release_manifest_sha,
        "output_sqlite": output.name,
        "output_sha256": sha256(output),
        "code_sha256": {
            "move_tree.py": metadata["move_tree_sha256"],
            "build_mece_cache.py": sha256(Path(__file__)),
        },
        "games": len(ordered_ids),
        "total_choices": total_choices,
        "leaf_counts": leaf_totals,
        "leaf_shares": {k: round(v / total_choices, 6) for k, v in leaf_totals.items()},
        "phase_leaf_shares": {
            phase: {
                leaf: round(by_phase[phase][leaf] / max(1, sum(by_phase[phase].values())), 6)
                for leaf in LEAVES
            }
            for phase in ("opening", "middlegame", "endgame")
        },
        "axis_priors": {k: round(v, 6) for k, v in priors.items()},
        "shrunk_axis_std": {
            axis: round(float(shrunk[:, :, i].std()), 6) for i, axis in enumerate(AXES)
        },
        "shrinkage_defaults": {
            "prior_choices": DEFAULT_PRIOR_CHOICES,
            "prior_recapture": DEFAULT_PRIOR_RECAPTURE,
        },
        "wall_seconds": round(time.monotonic() - started, 3),
    }

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=".mece-manifest-", delete=False
    ) as mtmp:
        mtmp_path = Path(mtmp.name)
        json.dump(summary, mtmp, indent=2, allow_nan=False)
        mtmp.write("\n")
        mtmp.flush()
        os.fsync(mtmp.fileno())
    os.link(mtmp_path, manifest_out)
    mtmp_path.unlink()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--phases", type=Path, default=DEFAULT_PHASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    summary = build_cache(args.release, args.phases, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
