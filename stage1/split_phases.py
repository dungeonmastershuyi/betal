"""Standalone Stage 1 CLI: label game phase boundaries for frozen releases or local PGNs.

Outputs an atomic CSV plus a JSON manifest with source checksums and phase statistics.
Reads upstream releases read-only; writes strictly inside the requested output directory.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

import chess
import chess.pgn

from phase_rules import PHASES, RULE_VERSION, split_game


DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
DEFAULT_RELEASE = PROJECT_ROOT / "data/derived/frozen-v1"
DEFAULT_COHORT = PROJECT_ROOT / "data/derived/style-evaluator-v1-pilot/cohort.txt"
DEFAULT_OUTPUT = DEC12_ROOT / "runs/stage1/cohort-20k.csv"

CSV_COLUMNS = (
    "rule_version",
    "source",
    "source_sha256",
    "game_id",
    "pgn_game",
    "ply_count",
    "middlegame_ply",
    "middlegame_reason",
    "endgame_ply",
    "endgame_reason",
)


class _MainlineVisitor(chess.pgn.GameBuilder):
    """Parse main-line moves while skipping comments and side variations."""

    def begin_variation(self):
        return chess.pgn.SKIP

    def end_variation(self):
        pass

    def visit_comment(self, comment):
        pass

    def handle_error(self, error):
        self.game.errors.append(error)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readonly_sqlite(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def iter_pgn_rows(path: Path, encoding: str):
    fingerprint = sha256(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding=encoding) as stream:
        number = 0
        while (game := chess.pgn.read_game(stream, Visitor=_MainlineVisitor)) is not None:
            number += 1
            if game.errors:
                raise ValueError(f"{path}, game {number}: {game.errors[0]}")
            phases = split_game(game.board(), game.mainline_moves())
            yield path.name, fingerprint, None, number, phases


def iter_frozen_rows(release: Path, cohort: Path | None):
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    release_name = manifest["release"]
    fingerprint = sha256(manifest_path)
    with closing(readonly_sqlite(release / "games.sqlite")) as db:
        if cohort is None:
            ids = [row[0] for row in db.execute("SELECT game_id FROM games ORDER BY game_id")]
        else:
            ids = [int(line) for line in cohort.read_text(encoding="ascii").splitlines() if line.strip()]
            if not ids or len(ids) != len(set(ids)):
                raise ValueError("Cohort must list nonempty distinct integer game IDs")
            ids.sort()
        for game_id in ids:
            row = db.execute(
                """SELECT b.fen, g.ply_count FROM games g
                   JOIN boards b ON b.board_id = g.start_board_id
                   WHERE g.game_id = ?""",
                (game_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Game {game_id} absent from release {release_name}")
            fen, expected_plies = row
            moves = db.execute("SELECT uci FROM moves WHERE game_id = ? ORDER BY ply", (game_id,))
            phases = split_game(chess.Board(fen), (chess.Move.from_uci(uci) for uci, in moves))
            if phases.ply_count != expected_plies:
                raise ValueError(f"Move count mismatch in {release_name}, game {game_id}")
            yield release_name, fingerprint, game_id, None, phases


def build_labels(output: Path, *, release: Path | None = None, cohort: Path | None = None,
                 pgn: Path | None = None, encoding: str = "utf-8-sig") -> dict:
    output = output.resolve()
    if not output.is_relative_to(DEC12_ROOT.resolve()):
        raise ValueError(f"Output must stay inside {DEC12_ROOT}: {output}")
    manifest_out = output.with_suffix(".manifest.json")
    if os.path.lexists(output) or os.path.lexists(manifest_out):
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    rows = iter_pgn_rows(pgn, encoding) if pgn is not None else iter_frozen_rows(release or DEFAULT_RELEASE, cohort)

    games = 0
    total_positions = 0
    phase_positions = Counter()
    mid_reasons = Counter()
    end_reasons = Counter()
    reached_mid = 0
    reached_end = 0
    source_name = source_hash = None

    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=output.parent, prefix=".stage1-", delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            writer = csv.writer(tmp, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            for source, fingerprint, game_id, pgn_game, phases in rows:
                source_name, source_hash = source, fingerprint
                writer.writerow((
                    RULE_VERSION,
                    source,
                    fingerprint,
                    "" if game_id is None else game_id,
                    "" if pgn_game is None else pgn_game,
                    phases.ply_count,
                    "" if phases.middlegame_ply is None else phases.middlegame_ply,
                    "" if phases.middlegame_reason is None else phases.middlegame_reason,
                    "" if phases.endgame_ply is None else phases.endgame_ply,
                    "" if phases.endgame_reason is None else phases.endgame_reason,
                ))
                games += 1
                counts = phases.phase_counts()
                for name in PHASES:
                    phase_positions[name] += counts[name]
                total_positions += phases.ply_count + 1
                if phases.middlegame_ply is not None:
                    reached_mid += 1
                    mid_reasons[phases.middlegame_reason] += 1
                else:
                    mid_reasons["none"] += 1
                if phases.endgame_ply is not None:
                    reached_end += 1
                    end_reasons[phases.endgame_reason] += 1
                else:
                    end_reasons["none"] += 1
            if games == 0:
                raise ValueError("Input contained zero games")
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    os.link(tmp_path, output)
    tmp_path.unlink()

    summary = {
        "rule_version": RULE_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": source_name,
        "source_sha256": source_hash,
        "cohort_path": str(cohort.resolve().relative_to(PROJECT_ROOT)) if cohort and cohort.resolve().is_relative_to(PROJECT_ROOT) else (str(cohort) if cohort else None),
        "cohort_sha256": sha256(cohort) if cohort else None,
        "output_csv": output.name,
        "output_sha256": sha256(output),
        "code_sha256": {
            "phase_rules.py": sha256(Path(__file__).with_name("phase_rules.py")),
            "split_phases.py": sha256(Path(__file__)),
        },
        "games": games,
        "positions": total_positions,
        "reached_middlegame": reached_mid,
        "reached_endgame": reached_end,
        "position_counts": {k: phase_positions[k] for k in PHASES},
        "position_shares": {k: round(phase_positions[k] / total_positions, 6) for k in PHASES},
        "middlegame_reasons": dict(sorted(mid_reasons.items())),
        "endgame_reasons": dict(sorted(end_reasons.items())),
        "wall_seconds": round(time.monotonic() - started, 3),
    }

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=".stage1-manifest-", delete=False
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
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--pgn", type=Path, help="Local multi-game .pgn or .pgn.gz file")
    src.add_argument("--release", type=Path, default=DEFAULT_RELEASE, help="Frozen release directory")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT,
                        help="Frozen subset game IDs (pass --full-release to omit cohort filter)")
    parser.add_argument("--full-release", action="store_true", help="Label all games in --release")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New CSV path inside dec12run/")
    args = parser.parse_args()
    if args.pgn and args.full_release:
        parser.error("--full-release applies only to --release")
    cohort = None if (args.pgn or args.full_release) else args.cohort
    summary = build_labels(args.output, release=args.release, cohort=cohort, pgn=args.pgn, encoding=args.encoding)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
