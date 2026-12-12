"""Unit tests for Stage 2 open-source LLM prompt bank sanitization, split isolation, and color-swap checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
if str(STAGE2_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE2_DIR))

from build_llm_prompts import (
    AXIS_SPECS,
    clean_clause,
    compose_prompt_rows,
    flip_colors,
    parse_llm_output,
    publish_prompt_bank,
)
from move_tree import AXES


class PromptBankTests(unittest.TestCase):
    def test_every_axis_has_spec(self):
        self.assertEqual(set(AXIS_SPECS), set(AXES))

    def test_clause_cleaning_and_color_rejection(self):
        self.assertEqual(
            clean_clause('1. "The player actively seeks equal piece trades."'),
            "actively seeks equal piece trades",
        )
        self.assertIsNone(clean_clause("White actively seeks equal trades"))
        self.assertIsNone(clean_clause("attacks black's king aggressively"))
        self.assertIsNone(clean_clause("too short"))
        self.assertIsNone(clean_clause("initiates quiet开局moves to set up threats"))
        self.assertIsNone(clean_clause("Here are some chess style clauses for you"))

    def test_json_and_line_parsing(self):
        arr = parse_llm_output('```json\n["seeks equal piece trades actively", "defends its king tightly"]\n```')
        self.assertEqual(len(arr), 2)

    def test_compose_split_isolation_and_publish(self):
        synthetic = {
            axis: [f"demonstrates variant number {k} of {axis.replace('_', ' ')} play" for k in range(8)]
            for axis in AXES
        }
        rows = compose_prompt_rows(synthetic)
        by_split = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
        self.assertEqual(len(by_split["validation"]), len(AXES) * 2 * 2 + len(AXES) * 2 * 2)  # 68 single + 68 compound
        self.assertEqual(len(by_split["test"]), len(AXES) * 2 * 2 + len(AXES) * 2 * 2)
        for r in rows:
            self.assertEqual(flip_colors(flip_colors(r["text"])), r["text"])

        runs_dir = Path(__file__).resolve().parents[1] / "runs"
        runs_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runs_dir) as tmp:
            out = Path(tmp) / "prompts"
            manifest = publish_prompt_bank(out, synthetic, {"model_id": "mock-llm"})
            self.assertEqual(manifest["total_prompts"], len(rows))
            loaded = json.loads((out / "manifest.json").read_text())
            self.assertEqual(loaded["prompt_sha256"], manifest["prompt_sha256"])


if __name__ == "__main__":
    unittest.main()
