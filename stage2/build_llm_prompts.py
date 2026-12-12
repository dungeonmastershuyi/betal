"""Generate a frozen, split-isolated Stage 2 style prompt bank using a local open-source LLM.

Expands the 17 per-side MECE move-tree axes (13 leaves + 3 main parent branches +
conditional recapture neglect) into varied natural-language action clauses via an
open-source instruct LLM (default: Qwen/Qwen2.5-1.5B-Instruct, Apache-2.0), partitions
clauses strictly across train/validation/test with zero lexical clause overlap, and
composes color-paired single and compound prompts verified for White/Black reversibility.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import tempfile

from move_tree import AXES, EVALUATOR_VERSION


DEC12_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = DEC12_ROOT / "runs/stage2/llm-prompts"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CACHE_DIR = DEC12_ROOT / "runs/stage2/hf-cache"
SPLITS = ("train", "validation", "test")

# Exact buzzwords and concise chess descriptions fed to the open-source LLM for each axis.
AXIS_SPECS: dict[str, tuple[str, str]] = {
    "1a_passive_recapture": (
        "passive recapture, clean recapturing, direct recapture",
        "immediately recaptures on the square where the opponent just took a piece, keeping play straightforward",
    ),
    "1b_active_neglect_recapture": (
        "neglecting recapture, zwischenzug, intermezzo, counter-attack instead of recapturing",
        "declines an available recapture in favor of an in-between move, counter-attack, or tempo gambit",
    ),
    "2a_checking_capture": (
        "checking capture, forcing capture with check, violent tactical strike",
        "captures an enemy piece while simultaneously delivering check to the opposing king",
    ),
    "2b_quiet_check": (
        "quiet check, non-capturing check, king harassment",
        "delivers non-capturing checks to harass, displace, or restrict the opposing king",
    ),
    "3a_free_or_winning_capture": (
        "winning capture, taking hanging material, material grab",
        "wins undefended pieces or captures higher-value enemy targets for material gain",
    ),
    "3b_active_equal_exchange": (
        "active trade seeking, equal piece exchange, board simplification",
        "actively initiates equal piece trades to liquidate material and simplify the board",
    ),
    "3c_active_unequal_exchange": (
        "unequal exchange, material sacrifice, exchange sacrifice",
        "enters unequal exchanges by giving up a higher-value piece for a defended lower-value target",
    ),
    "4a_defensive_consolidation": (
        "defensive consolidation, brick wall defense, king safety, piece rescue",
        "defends solidly like a brick wall by relieving pressure on its king zone and rescuing threatened pieces",
    ),
    "4b_immediate_tactical_threat": (
        "immediate tactical threat, one-move threat, fork, attacking undefended piece",
        "plays quiet moves that create immediate tactical threats against undefended or higher-value pieces",
    ),
    "4c_tactical_buildup_plan": (
        "tactical buildup, attacking preparation, pawn break, open file battery",
        "builds multi-step attacking plans by increasing king pressure, pushing pawn breaks, and seizing open files",
    ),
    "4d_positional_opening": (
        "opening development, classical opening setup, quiet opening play",
        "develops calmly in the opening with quiet structural and central setup moves",
    ),
    "4e_positional_middlegame": (
        "positional middlegame, quiet maneuvering, strategic repositioning",
        "plays patient positional middlegame maneuvers focused on space, structure, and piece placement",
    ),
    "4f_positional_endgame": (
        "positional endgame, endgame technique, king and pawn endgame maneuvering",
        "plays patient positional moves in the endgame to improve pieces, activate the king, and push pawns",
    ),
    "branch_checking": (
        "checking play, frequent checks, relentless king checks",
        "keeps the opposing king under frequent checks and forcing king moves",
    ),
    "branch_capture": (
        "capture-heavy play, frequent captures, trading and grabbing material",
        "plays a capture-heavy game full of exchanges and material confrontations",
    ),
    "branch_quiet": (
        "quiet play, non-forcing maneuvering, calm strategic chess",
        "prefers quiet, non-forcing strategic moves over constant captures and checks",
    ),
    "cond_neglect_recapture": (
        "skipping recaptures, frequent intermezzo, counter-attacking instead of taking back",
        "frequently ignores available recaptures to play sharp in-between moves or counterplay",
    ),
}

# Per-axis anchor regexes: every LLM-generated clause must express the actual move category.
AXIS_ANCHORS: dict[str, re.Pattern[str]] = {
    "1a_passive_recapture": re.compile(r"\b(?:recaptur|takes?\s+back|retak|reclaim|captures?\s+(?:back|immediately)|regain\w*)\w*", re.I),
    "1b_active_neglect_recapture": re.compile(r"\b(?:recaptur|zwischenzug|intermezzo|in-between|declin|ignor|skip|bypass|neglect|counter-?attack|instead\s+of\s+(?:tak|recaptur))\w*", re.I),
    "2a_checking_capture": re.compile(r"\b(?:check\w*.*(?:captur|tak|grab|win)|(?:captur|tak|grab|win)\w*.*check)\w*", re.I),
    "2b_quiet_check": re.compile(r"\b(?:check|checks|checking)\b", re.I),
    "3a_free_or_winning_capture": re.compile(r"\b(?:undefended|hanging|free|unprotected|higher-?value|win\w*\s+material|grab\w*|snatch|takes?\s+(?:free|undefended|unprotected|hanging)|captur\w*\s+(?:free|undefended|unprotected|hanging|more\s+valuable|higher))\w*", re.I),
    "3b_active_equal_exchange": re.compile(r"\b(?:equal|simplif|liquidat|trad|exchang|swap)\w*", re.I),
    "3c_active_unequal_exchange": re.compile(r"\b(?:sacrific|unequal|gives?\s+up|offers?\s+(?:a\s+|material|exchange)|trades?\s+(?:down|a\s+(?:rook|queen|major))|higher-?value|lower-?value|surrender\w*\s+material|imbalance)\w*", re.I),
    "4a_defensive_consolidation": re.compile(r"\b(?:defend|defens|consolidat|brick\s+wall|king\s+safety|reliev|rescu|protect|shield|fortif|safe|safeguard|neutraliz)\w*", re.I),
    "4b_immediate_tactical_threat": re.compile(r"\b(?:threat|fork|attack\w*\s+(?:undefended|higher|two|multiple|valuable|unprotected)|double\s+attack|tactical|immediate)\w*", re.I),
    "4c_tactical_buildup_plan": re.compile(r"\b(?:build|prepar|plan|pawn\s+break|open\s+file|half-?open|king\s+pressure|pressure|battery|storm|mobiliz|attack\w*\s+(?:setup|plan))\w*", re.I),
    "4d_positional_opening": re.compile(r"\b(?:opening|develop|castl|early|center|centre|setup|calm)\w*", re.I),
    "4e_positional_middlegame": re.compile(r"\b(?:middlegame|midgame|maneuver|manoeuvr|position|reposition|space|structur|patient|strateg)\w*", re.I),
    "4f_positional_endgame": re.compile(r"\b(?:endgame|ending|late|king\s+activ|passed\s+pawn|pawn\s+end|technique)\w*", re.I),
    "branch_checking": re.compile(r"\b(?:check|checks|checking)\b", re.I),
    "branch_capture": re.compile(r"\b(?:captur|exchang|trad|material|takes?|taking)\w*", re.I),
    "branch_quiet": re.compile(r"\b(?:quiet|non-?forcing|calm|maneuver|manoeuvr|strateg|patient|positional|avoid\w*\s+(?:captur|check))\w*", re.I),
    "cond_neglect_recapture": re.compile(r"\b(?:recaptur|zwischenzug|intermezzo|in-between|ignor|skip|declin|neglect|counterplay|counter-?attack)\w*", re.I),
}

_COLOR_WORD = re.compile(r"\b(?:white|black|white's|black's)\b", re.I)
_LEADING_SUBJECT = re.compile(
    r"^(?:the\s+player|this\s+side|a\s+player|player|one\s+side|they|he|she|it)\s+", re.I
)
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_BAD_PREFIX = re.compile(r"^(?:find|look|search|discover|explore|locate|identify|seek|determine|show|select|choose)\b", re.I)
_IMPOSSIBLE_CHESS = re.compile(r"\b(?:lost\s+king|recaptur\w*\s+(?:a\s+|the\s+|lost\s+)?king|king\s+sacrific|captur\w*\s+(?:a\s+|the\s+)?king|takes?\s+(?:a\s+|the\s+)?king)\b", re.I)


def normalize_key(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def flip_colors(text: str) -> str:
    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        new = "black" if word.lower() == "white" else "white"
        return new.title() if word.istitle() else new

    return re.sub(r"\b(?:White|Black)\b", swap, text, flags=re.I)


def clean_clause(raw: str, axis: str | None = None) -> str | None:
    """Normalize one LLM-generated line into a clean color-free third-person verb clause."""
    text = _LIST_PREFIX.sub("", raw.strip())
    text = text.strip(" \t\"'`“”‘’")
    text = re.sub(r"^find\s+games\s+where\s+(?:white|black|the\s+player|a\s+player)\s+", "", text, flags=re.I)
    text = _LEADING_SUBJECT.sub("", text).strip()
    text = re.sub(r"\s+", " ", text).rstrip(" .;,!?:")
    if not text or not text.isascii():
        return None
    if _COLOR_WORD.search(text) or _BAD_PREFIX.search(text) or _IMPOSSIBLE_CHESS.search(text):
        return None
    if any(sep in text for sep in (". ", "! ", "? ", "\n", ":", ";")):
        return None
    words = text.split()
    if not 4 <= len(words) <= 16:
        return None
    if text[0].isupper() and (len(text) == 1 or not text[1].isupper()):
        text = text[0].lower() + text[1:]
    lower = text.casefold()
    if any(bad in lower for bad in ("here are", "sure,", "certainly", "example", "buzzword", "category")):
        return None
    if axis is not None and not AXIS_ANCHORS[axis].search(text):
        return None
    return text


def build_llm_request(axis: str, buzzwords: str, definition: str, count: int) -> list[dict[str, str]]:
    system = (
        "You paraphrase a chess action predicate into varied short English verb clauses. "
        "Output ONLY a valid JSON array of strings. No markdown, no numbering, no extra text."
    )
    demo_user = (
        "Rephrase this chess action predicate into 3 varied verb clauses (5-12 words each, "
        "starting with a third-person singular verb, no 'White'/'Black', no 'Find games'):\n"
        "Action: advances pawns rapidly to seize territory across the board\n"
        "Keywords: pawn storm, space expansion"
    )
    demo_asst = json.dumps([
        "pushes pawns rapidly forward to claim board territory",
        "launches an ambitious pawn storm to grab extra space",
        "drives pawns up the board aggressively to restrict the opponent",
    ])
    user = (
        f"Rephrase this chess action predicate into {count} varied verb clauses (5-12 words each, "
        "starting with a third-person singular verb, no 'White'/'Black', no 'Find games', "
        "stay strictly faithful to the exact chess meaning below—never mention capturing a king):\n"
        f"Action: {definition}\n"
        f"Keywords: {buzzwords}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": demo_user},
        {"role": "assistant", "content": demo_asst},
        {"role": "user", "content": user},
    ]


def parse_llm_output(raw_text: str) -> list[str]:
    """Extract candidate phrases from a JSON array or line-separated LLM response."""
    raw_text = raw_text.strip()
    # Try JSON array extraction first
    start = raw_text.find("[")
    end = raw_text.rfind("]")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw_text[start : end + 1])
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return [line for line in raw_text.splitlines() if line.strip()]


def resolve_local_snapshot(model_id: str, cache_dir: Path) -> Path | None:
    repo_dir = cache_dir / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    snaps = sorted(p for p in repo_dir.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None


def generate_clauses_with_llm(
    model_id: str,
    cache_dir: Path,
    *,
    device: str = "auto",
    seed: int = 20261212,
    needed_per_axis: int = 8,
) -> tuple[dict[str, list[str]], dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        chosen_device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        chosen_device = device

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_snap = resolve_local_snapshot(model_id, cache_dir)
    source = str(local_snap) if local_snap is not None else model_id
    load_kwargs = {"local_files_only": True} if local_snap is not None else {"cache_dir": str(cache_dir)}
    tokenizer = AutoTokenizer.from_pretrained(source, **load_kwargs)
    # Use bfloat16 on MPS to avoid Qwen2.5 float16 numerical overflow; float32 on CPU.
    dtype = torch.bfloat16 if chosen_device == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **load_kwargs).to(chosen_device)
    model.eval()

    clauses_by_axis: dict[str, list[str]] = {}
    global_seen: set[str] = set()

    for idx, axis in enumerate(AXES):
        buzzwords, definition = AXIS_SPECS[axis]
        collected: list[str] = []
        attempt = 0
        while len(collected) < needed_per_axis and attempt < 6:
            attempt += 1
            torch.manual_seed(seed + idx * 100 + attempt)
            messages = build_llm_request(axis, buzzwords, definition, needed_per_axis + 6)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(chosen_device)
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=450,
                    do_sample=True,
                    temperature=0.65 + 0.06 * (attempt - 1),
                    top_p=0.90,
                    pad_token_id=tokenizer.eos_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            for candidate in parse_llm_output(raw_text):
                cleaned = clean_clause(candidate, axis=axis)
                if cleaned is None:
                    continue
                sig = normalize_key(cleaned)
                if sig in global_seen:
                    continue
                global_seen.add(sig)
                collected.append(cleaned)
                if len(collected) >= needed_per_axis:
                    break
        if len(collected) < needed_per_axis:
            raise RuntimeError(f"LLM only produced {len(collected)}/{needed_per_axis} valid clauses for {axis}")
        clauses_by_axis[axis] = collected[:needed_per_axis]
        print(f"Generated {len(clauses_by_axis[axis])} clauses for {axis} ({idx + 1}/{len(AXES)})", flush=True)

    meta = {
        "model_id": model_id,
        "snapshot": local_snap.name if local_snap is not None else None,
        "device": chosen_device,
        "dtype": str(dtype),
        "torch_version": str(torch.__version__),
        "seed": seed,
        "clauses_per_axis": needed_per_axis,
    }
    return clauses_by_axis, meta


def compose_prompt_rows(clauses_by_axis: dict[str, list[str]]) -> list[dict]:
    """Compose split-isolated keyword, single, and two-color compound prompts.

    Expects >= 8 disjoint clauses per axis:
      train:      clauses[0:4]
      validation: clauses[4:6]
      test:       clauses[6:8]
    """
    if set(clauses_by_axis) != set(AXES):
        raise ValueError("Clauses must cover exactly the 17 MECE axes")
    split_slices = {"train": slice(0, 4), "validation": slice(4, 6), "test": slice(6, 8)}

    # Enforce strict zero clause overlap across all axes and splits
    seen_clauses: set[str] = set()
    for axis in AXES:
        items = clauses_by_axis[axis]
        if len(items) < 8:
            raise ValueError(f"Need at least 8 disjoint clauses for {axis}, got {len(items)}")
        for clause in items[:8]:
            sig = normalize_key(clause)
            if sig in seen_clauses or _COLOR_WORD.search(clause):
                raise ValueError(f"Duplicate or color-leaking clause in {axis}: {clause!r}")
            seen_clauses.add(sig)

    rows: list[dict] = []
    seen_texts: set[str] = set()

    def add_row(split: str, kind: str, axes: list[tuple[str, str]], text: str) -> None:
        swapped = flip_colors(text)
        if swapped == text or flip_colors(swapped) != text:
            raise ValueError(f"Prompt failed reversible color swap check: {text!r}")
        sig = normalize_key(text)
        if sig in seen_texts:
            raise ValueError(f"Duplicate prompt text: {text!r}")
        seen_texts.add(sig)
        rows.append({"split": split, "kind": kind, "axes": axes, "text": text})

    for split_idx, split in enumerate(SPLITS):
        sl = split_slices[split]
        for i, axis in enumerate(AXES):
            phrases = clauses_by_axis[axis][sl]
            label = axis.split("_", 1)[1].replace("_", " ") if axis[0].isdigit() else axis.replace("_", " ")
            for side in ("white", "black"):
                if split == "train":
                    add_row(split, "keyword", [(side, axis)], f"{side.title()} {label}")
                for phrase in phrases:
                    add_row(split, "single", [(side, axis)], f"Find games where {side.title()} {phrase}.")

            # Compound two-color pairs: train covers every ordered pair; val/test sample 2 disjoint offsets.
            offsets = (range(1, len(AXES)), (1, 5), (2, 7))[split_idx]
            for offset in offsets:
                j = (i + offset) % len(AXES)
                partner = AXES[j]
                partner_phrases = clauses_by_axis[partner][sl]
                first = phrases[j % len(phrases)]
                second = partner_phrases[i % len(partner_phrases)]
                for side, other in (("white", "black"), ("black", "white")):
                    add_row(
                        split,
                        "compound",
                        [(side, axis), (other, partner)],
                        f"Find games where {side.title()} {first} while {other.title()} {second}.",
                    )
    return rows


def publish_prompt_bank(output: Path, clauses_by_axis: dict[str, list[str]], generator_meta: dict) -> dict:
    output = output.resolve()
    if not output.is_relative_to(DEC12_ROOT.resolve()):
        raise ValueError(f"Output must stay inside {DEC12_ROOT}: {output}")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = compose_prompt_rows(clauses_by_axis)
    counts = Counter(f"{r['split']}/{r['kind']}" for r in rows)

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".llm-prompts-") as scratch:
        stage = Path(scratch) / "release"
        stage.mkdir()
        prompts_path = stage / "prompts.jsonl"
        with prompts_path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        clauses_path = stage / "clauses.json"
        clauses_path.write_text(json.dumps(clauses_by_axis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest = {
            "evaluator_version": EVALUATOR_VERSION,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "method": "Open-source instruct LLM paraphrase bank over 17 MECE move-tree axes, strictly split-isolated across train/validation/test.",
            "generator": generator_meta,
            "axes": list(AXES),
            "counts": dict(sorted(counts.items())),
            "total_prompts": len(rows),
            "prompt_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
            "clauses_sha256": hashlib.sha256(clauses_path.read_bytes()).hexdigest(),
            "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HuggingFace open-source instruct model ID")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    clauses, meta = generate_clauses_with_llm(args.model, args.cache_dir, device=args.device, seed=args.seed)
    manifest = publish_prompt_bank(args.output, clauses, meta)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
