"""Run the locked 20-start test-panel evaluation and Stockfish 19 audit for Betal."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

STAGE4_DIR = Path(__file__).resolve().parent
if str(STAGE4_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE4_DIR))

from eval_matches import evaluate_match, parse_target_axes


def main() -> None:
    t0 = time.monotonic()
    root = Path("dec12run/runs")
    out_dir = root / "stage4/flagship-p1/final-test-eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = root / "stage3/flagship-p1/cal-lr004/teacher.pt"
    p1 = root / "stage4/flagship-p1/phase1-fit/student-phase1.pt"
    p2 = root / "stage4/flagship-p1/selfplay/student-phase2.pt"
    p3 = root / "stage4/flagship-p1/selfplay/student-phase3.pt"
    axes = parse_target_axes("white:4b_immediate_tactical_threat,black:4a_defensive_consolidation")

    matches = {
        "p3_d2_styled_vs_neutral": evaluate_match(
            ckpt_a=p3, ckpt_b=p3, split="test", depth_a=2, style_a=0.5, depth_b=2, style_b=0.0,
            workers=8, target_axes=axes, stockfish_samples=160, stockfish_depth=10,
        ),
        "p3_d3_styled_vs_neutral_odd_parity": evaluate_match(
            ckpt_a=p3, ckpt_b=p3, split="test", depth_a=3, style_a=0.5, depth_b=3, style_b=0.0,
            workers=8, target_axes=axes, stockfish_samples=120, stockfish_depth=10,
        ),
        "p3_vs_teacher": evaluate_match(
            ckpt_a=p3, ckpt_b=teacher, split="test", depth_a=2, style_a=0.5, depth_b=2, style_b=0.6,
            workers=8, target_axes=axes,
        ),
        "teacher_vs_p3_sf": evaluate_match(
            ckpt_a=teacher, ckpt_b=p3, split="test", depth_a=2, style_a=0.6, depth_b=2, style_b=0.5,
            workers=8, target_axes=axes, stockfish_samples=160, stockfish_depth=10,
        ),
        "p3_vs_p1": evaluate_match(
            ckpt_a=p3, ckpt_b=p1, split="test", depth_a=2, style_a=0.5, depth_b=2, style_b=0.5,
            workers=8, target_axes=axes,
        ),
        "p2_vs_p1": evaluate_match(
            ckpt_a=p2, ckpt_b=p1, split="test", depth_a=2, style_a=0.5, depth_b=2, style_b=0.5,
            workers=8, target_axes=axes,
        ),
        "p1_styled_vs_neutral": evaluate_match(
            ckpt_a=p1, ckpt_b=p1, split="test", depth_a=2, style_a=0.5, depth_b=2, style_b=0.0,
            workers=8, target_axes=axes, stockfish_samples=160, stockfish_depth=10,
        ),
    }

    (out_dir / "results.json").write_text(json.dumps(matches, indent=2) + "\n", encoding="utf-8")
    print(f"Completed all 7 locked test evaluations in {time.monotonic() - t0:.1f}s\n")
    for name, r in matches.items():
        sf = r.get("stockfish_a")
        sf_str = (
            f" | SF ACPL={sf['acpl']} med={sf['median_cpl']} blund={sf['blunder_rate_200cp']}"
            if sf
            else ""
        )
        wa = r["engine_a"]["mece"]["white"]["4b_immediate_tactical_threat"]
        wb = r["engine_b"]["mece"]["white"]["4b_immediate_tactical_threat"]
        ba = r["engine_a"]["mece"]["black"]["4a_defensive_consolidation"]
        bb = r["engine_b"]["mece"]["black"]["4a_defensive_consolidation"]
        wchk_a = r["engine_a"]["mece"]["white"]["branch_checking"]
        wchk_b = r["engine_b"]["mece"]["white"]["branch_checking"]
        print(
            f"{name:36s}: score={r['score_rate']:.3f} ({r['wins']}W-{r['draws']}D-{r['losses']}L, "
            f"Elo {r['elo_diff_vs_b']:+.1f}) | target={r['a_target_style_score']:.4f} vs "
            f"{r['b_target_style_score']:.4f} ({r['target_style_delta']:+.4f}) "
            f"[W_4b:{wa:.4f} vs {wb:.4f}, B_4a:{ba:.4f} vs {bb:.4f}, W_chk:{wchk_a:.4f} vs {wchk_b:.4f}]"
            f"{sf_str}"
        )


if __name__ == "__main__":
    main()
