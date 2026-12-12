"""Train, evaluate, and export the Stage 2 20k-game ranker using direct per-game MECE supervision.

Uses frozen chess-adapted BERT-Mini token states, direct empirical-Bayes shrunk per-game
MECE move-tree percentiles (34 White/Black axes from mece-cache-20k.sqlite), the local
open-source LLM prompt bank (dec12run/runs/stage2/llm-prompts), and read-only player
membership / literature profile files from ../data/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass
from datetime import datetime
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import tempfile
import time
import unicodedata

import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

from build_llm_prompts import flip_colors, normalize_key
from move_tree import (
    AXES,
    DEFAULT_PRIOR_CHOICES,
    DEFAULT_PRIOR_RECAPTURE,
    EVALUATOR_VERSION,
    LEAVES,
    SIDES,
    compute_axis_scores,
)


DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
UPSTREAM_DERIVED = PROJECT_ROOT / "data/derived"
COHORT_PATH = UPSTREAM_DERIVED / "style-evaluator-v1-pilot/cohort.txt"
FROZEN_MANIFEST = UPSTREAM_DERIVED / "frozen-v1/manifest.json"
MEMBERS_PATH = UPSTREAM_DERIVED / "stage2-readiness-v1/pilot-player-candidates.csv.gz"
NOTES_PATH = UPSTREAM_DERIVED / "stage2-readiness-v1/pilot-commentary.jsonl"
PROFILES_PATH = UPSTREAM_DERIVED / "style-literature-v2/profiles.jsonl"

DEFAULT_CACHE = DEC12_ROOT / "runs/stage2/mece-cache-20k.sqlite"
DEFAULT_PROMPTS = DEC12_ROOT / "runs/stage2/llm-prompts/prompts.jsonl"
DEFAULT_ENCODER = DEC12_ROOT / "runs/stage2/encoder/checkpoint"
DEFAULT_OUT = DEC12_ROOT / "runs/stage2/ranker"

COLOR_AXES = [(side, axis) for side in SIDES for axis in AXES]
ARCH = "frozen-bert256-selfattn128x2-single-mha-query-20000-mece-v1"
MAX_LENGTH = 96
SEED = 20261212

MEMBER_WORDING = (
    "{name} played as {side}.",
    "Find the games of {name} with the {side} pieces.",
    "Who played {side}? {name}.",
)
MEMBER_VALID = "Games in which the player handling {side} was {name}."
NAME_WORDING = (
    "Show games where {side} plays like {name}.",
    "I want the style of {name} from the player with the {side} pieces.",
    "Choose {name} as the model for how {side} plays.",
)
NAME_VALID = "Find the style of {name} in the moves played by {side}."


@dataclass(frozen=True)
class StylePrompt:
    text: str
    axes: tuple[int, ...]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-" + path.name + "-", delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, obj) -> None:
    def native(val):
        if isinstance(val, np.generic):
            return val.item()
        raise TypeError(f"Unsupported type: {type(val)}")

    atomic_write(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False, default=native) + "\n"))


def save_torch(path: Path, obj) -> None:
    atomic_write(path, lambda p: torch.save(obj, p))


def json_lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def load_cohort() -> list[int]:
    ids = sorted(int(x) for x in COHORT_PATH.read_text().splitlines() if x.strip())
    if len(ids) != 20_000 or len(set(ids)) != len(ids):
        raise ValueError("Expected exactly 20,000 distinct cohort game IDs")
    return ids


def load_mece_percentiles(
    cache_path: Path,
    ids: list[int],
    *,
    prior_choices: float = DEFAULT_PRIOR_CHOICES,
    prior_recapture: float = DEFAULT_PRIOR_RECAPTURE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Load exact raw 13-leaf counts from SQLite and return per-game shrunk percentiles [20000, 34]."""
    places = {gid: i for i, gid in enumerate(ids)}
    leaf_cols = ", ".join(f'SUM("{leaf}")' for leaf in LEAVES)
    matrix = np.zeros((len(ids), 2, len(LEAVES)), dtype=np.int32)
    uri = f"{cache_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        if (
            meta.get("evaluator_version") != EVALUATOR_VERSION
            or tuple(json.loads(meta["leaves"])) != LEAVES
            or tuple(json.loads(meta["axes"])) != AXES
        ):
            raise ValueError("MECE cache version or schema mismatch")
        seen_games = {gid for gid, in db.execute("SELECT game_id FROM games")}
        if seen_games != set(ids):
            raise ValueError("MECE cache game IDs disagree with the 20k cohort")
        for gid, side, *vals in db.execute(f"SELECT game_id, side, {leaf_cols} FROM leaf_counts GROUP BY game_id, side"):
            matrix[places[gid], SIDES.index(side), :] = vals

    shrunk, priors = compute_axis_scores(
        matrix, prior_choices=prior_choices, prior_recapture=prior_recapture
    )
    # Flatten [N, 2, 17] -> [N, 34] matching COLOR_AXES order (all white axes, then all black axes)
    flat = shrunk.reshape(len(ids), len(COLOR_AXES))
    pct = np.empty_like(flat, dtype=np.float32)
    for col in range(flat.shape[1]):
        pct[:, col] = (rankdata(flat[:, col], method="average") - 0.5) / len(ids)
    return pct, priors


def load_prompt_splits(path: Path, *, include_test: bool = True) -> dict[str, list[StylePrompt]]:
    splits = ("train", "validation", "test") if include_test else ("train", "validation")
    out: dict[str, list[StylePrompt]] = {s: [] for s in splits}
    seen = {}
    for row in json_lines(path):
        split = row["split"]
        if split == "test" and not include_test:
            continue
        text = row["text"].strip()
        axes = tuple(sorted(COLOR_AXES.index(tuple(a)) for a in row["axes"]))
        if not text or not 1 <= len(axes) <= 2 or len(set(axes)) != len(axes):
            raise ValueError(f"Invalid prompt row: {row!r}")
        sig = normalize_key(text)
        if sig in seen:
            if (split, axes) != seen[sig]:
                raise ValueError("Conflicting duplicate prompt across splits or axes")
            continue
        seen[sig] = (split, axes)
        out[split].append(StylePrompt(text, axes))
    for split, rows in out.items():
        if not rows or len({a for r in rows for a in r.axes}) != len(COLOR_AXES):
            raise ValueError(f"Prompt split {split!r} does not cover all {len(COLOR_AXES)} color/MECE axes")
    return out


def load_membership_examples(ids: list[int]):
    lookup = {gid: i for i, gid in enumerate(ids)}
    release_hash = sha256(FROZEN_MANIFEST)
    cohort_hash = sha256(COHORT_PATH)
    keys_for_name = defaultdict(set)
    games_by_key = defaultdict(set)
    counts_by_key = defaultdict(Counter)
    seen = set()
    with gzip.open(MEMBERS_PATH, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            idx, side = lookup[int(row["game_id"])], row["side"]
            if (idx, side) in seen or side not in SIDES:
                raise ValueError("Repeated or invalid player side")
            if (row["release_manifest_sha256"], row["pilot_cohort_sha256"]) != (release_hash, cohort_hash):
                raise ValueError("Player membership fingerprint mismatch")
            seen.add((idx, side))
            key, name = row["player_key"], row["normalized_name"]
            keys_for_name[name].add(key)
            games_by_key[key, side].add(idx)
            counts_by_key[key][name] += 1
    if len(seen) != 2 * len(ids):
        raise ValueError("Incomplete player membership")

    names = []
    for (key, side), games in sorted(games_by_key.items()):
        unique_names = [s for s, _ in counts_by_key[key].most_common() if len(keys_for_name[s]) == 1]
        if unique_names:
            names.append((unique_names[0], side, sorted(games)))

    by_text = defaultdict(set)
    spelling = {}
    for row in json_lines(NOTES_PATH):
        gid = int(row["game_id"])
        if row.get("split", "train") != "train" or gid not in lookup:
            continue
        text = row["text"].strip()
        if text:
            sig = normalize_key(text)
            spelling[sig] = text
            by_text[sig].add(lookup[gid])

    train_notes, valid_notes = [], []
    for sig, games in sorted(by_text.items()):
        held = [stable_int(f"annotation-game {ids[i]}") % 7 == 0 for i in games]
        if all(held):
            valid_notes.append((spelling[sig], sorted(games)))
        elif not any(held):
            train_notes.append((spelling[sig], sorted(games)))

    name_hold = random.Random(SEED + 43).sample(
        [r for r in names if len(r[2]) >= 2], min(384, sum(len(r[2]) >= 2 for r in names))
    )
    return names, train_notes, valid_notes, name_hold


def anonymize(text: str, subject: str, aliases: Iterable[str]) -> str:
    def strip_accents(s: str) -> str:
        return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))

    hidden = set()
    for spelling in (subject, *aliases):
        hidden.update(re.findall(r"[^\W\d_]+", strip_accents(spelling).casefold()))
    clean = strip_accents(text)
    clean = re.sub(r"[^\W\d_]+", lambda m: "the player" if m[0].casefold() in hidden else m[0], clean)
    return re.sub(r"\bthe player(?:[\s,.-]+the player)+\b", "the player", clean)


def load_profile_splits(path: Path, *, include_test: bool = True) -> dict[str, dict[str, list[str]]]:
    grouped: dict[str, dict[str, list[str]]] = {"train": defaultdict(list), "validation": defaultdict(list)}
    if include_test:
        grouped["test"] = defaultdict(list)
    rows = [r for r in json_lines(path) if include_test or r["split"] != "test"]
    aliases = defaultdict(set)
    for r in rows:
        aliases[r["subject"]].update(r.get("aliases") or [])
    for r in rows:
        split = r["split"]
        if split not in grouped:
            continue
        clean = anonymize(r["text"], r["subject"], aliases[r["subject"]])
        if len(clean.split()) >= 6:
            grouped[split][r["subject"]].append(clean)
    return {s: {p: sorted(set(ts)) for p, ts in sorted(d.items())} for s, d in grouped.items()}


def axis_evidence(percentiles: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """Minimum percentile across requested axes (exact intersection for compound prompts)."""
    return np.min(percentiles[:, axes], axis=1)


def direct_target_logits(percentiles: np.ndarray, axes_list: list[tuple[int, ...]], temperature: float) -> np.ndarray:
    """Build exact per-game target logits directly from shrunk MECE percentiles (no group noise)."""
    rows = []
    for axes in axes_list:
        raw = axis_evidence(percentiles, axes)
        z = (raw - raw.mean()) / max(float(raw.std()), 1e-8)
        rows.append(np.clip(z, -5.0, 5.0) / temperature)
    return np.asarray(rows, dtype=np.float32)


def opposite_axes(axes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        sorted(
            COLOR_AXES.index(("black" if side == "white" else "white", ax))
            for side, ax in (COLOR_AXES[a] for a in axes)
        )
    )


def evaluate_style_predictions(
    prompts: list[StylePrompt],
    percentiles: np.ndarray,
    original_logits: np.ndarray,
    swapped_logits: np.ndarray,
    top_k: int = 100,
) -> dict:
    raw_cache = {}
    rows = []
    by_type = defaultdict(list)
    seen_pairs = set()

    for prompt, pred, rev in zip(prompts, original_logits, swapped_logits, strict=True):
        if prompt.axes not in raw_cache:
            raw_cache[prompt.axes] = axis_evidence(percentiles, prompt.axes)
        opp = opposite_axes(prompt.axes)
        if opp not in raw_cache:
            raw_cache[opp] = axis_evidence(percentiles, opp)
        vals = raw_cache[prompt.axes]
        diff = vals - raw_cache[opp]

        chosen = np.argsort(-pred, kind="stable")[:top_k]
        rev_chosen = np.argsort(-rev, kind="stable")[:top_k]
        top_mean = float(vals[chosen].mean())
        cat_mean = float(vals.mean())
        orig_gap = float(diff[chosen].mean())
        rev_gap = float(-diff[rev_chosen].mean())
        gap = 0.5 * (orig_gap + rev_gap)

        rev_text = flip_colors(prompt.text)
        pair = tuple(sorted([prompt.text, rev_text]))
        kind = "single" if len(prompt.axes) == 1 else "compound"
        if pair not in seen_pairs:
            by_type[kind].append(gap)
            seen_pairs.add(pair)
        rows.append({
            "text": prompt.text,
            "axes": [list(COLOR_AXES[a]) for a in prompt.axes],
            "top100": top_mean,
            "catalogue": cat_mean,
            "lift": top_mean - cat_mean,
            "paired_role_margin": gap,
            "shared_top100": len(set(chosen).intersection(rev_chosen)),
        })

    summary: dict = {}
    for count, kind in ((1, "single"), (2, "compound")):
        lifts = [r["lift"] for r in rows if len(r["axes"]) == count]
        if lifts:
            summary[kind] = {
                "count": len(lifts),
                "mean_lift": float(np.mean(lifts)),
                "above_catalogue": int(np.count_nonzero(np.array(lifts) > 0)),
                "literal_color_swap": {
                    "unique_pairs": len(by_type[kind]),
                    "mean_paired_margin": float(np.mean(by_type[kind])),
                    "positive_pairs": int(np.count_nonzero(np.array(by_type[kind]) > 0)),
                },
            }
    summary["balanced_mean_lift"] = float(np.mean([summary[k]["mean_lift"] for k in ("single", "compound") if k in summary]))
    return {"summary": summary, "requests": rows}


def lexical_baseline(
    train_prompts: list[StylePrompt],
    queries: list[str],
    percentiles: np.ndarray,
    temperature: float,
) -> np.ndarray:
    """TF-IDF unigram+bigram nearest training prompt control using identical MECE targets."""
    def terms(text: str) -> Counter[str]:
        words = normalize_key(text).split()
        return Counter([*words, *(" ".join(p) for p in zip(words, words[1:]))])

    docs = [terms(p.text) for p in train_prompts]
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log((1 + len(docs)) / (1 + n)) + 1.0 for t, n in df.items()}

    def unit(doc: Counter[str]) -> dict[str, float]:
        w = {t: n * idf[t] for t, n in doc.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in w.values())) or 1.0
        return {t: v / norm for t, v in w.items()}

    unit_docs = [unit(d) for d in docs]
    combos = sorted({p.axes for p in train_prompts})
    target_map = dict(zip(combos, direct_target_logits(percentiles, combos, temperature), strict=True))
    preds = []
    for q in queries:
        qv = unit(terms(q))
        sims = np.array([sum(qv.get(t, 0.0) * v for t, v in d.items()) for d in unit_docs])
        winners = np.flatnonzero(np.isclose(sims, sims.max()))
        preds.append(np.mean([target_map[train_prompts[i].axes] for i in winners], axis=0))
    return np.stack(preds)


class TextBackbone:
    """Frozen chess-adapted BERT-Mini returning token representations."""

    def __init__(self, path: Path, device: str):
        from transformers import BertForMaskedLM, BertTokenizerFast

        self.path = Path(path)
        self.device = device
        self.tokenizer = BertTokenizerFast.from_pretrained(self.path, local_files_only=True)
        self.encoder = BertForMaskedLM.from_pretrained(self.path, local_files_only=True).bert.to(device)
        self.encoder.requires_grad_(False).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str]):
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        ).to(self.device)
        return self.encoder(**batch).last_hidden_state, batch.attention_mask.bool()


class TokenCache:
    """Caches frozen BERT token representations in CPU float16 memory."""

    def __init__(self, backbone: TextBackbone):
        self.backbone = backbone
        self.rows: dict[str, torch.Tensor] = {}

    def prepare(self, texts) -> None:
        new = sorted(set(texts).difference(self.rows), key=lambda t: (len(t), t))
        for start in range(0, len(new), 96):
            batch = new[start : start + 96]
            states, mask = self.backbone(batch)
            states = states.detach().to(device="cpu", dtype=torch.float16)
            lengths = mask.sum(1).tolist()
            for text, row, length in zip(batch, states, lengths, strict=True):
                self.rows[text] = row[:length].clone()

    def batch(self, texts: list[str]):
        self.prepare(texts)
        rows = [self.rows[t] for t in texts]
        states = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        lengths = torch.tensor([r.shape[0] for r in rows])
        mask = torch.arange(states.shape[1])[None, :] < lengths[:, None]
        return states.to(self.backbone.device, dtype=torch.float32), mask.to(self.backbone.device)


class Ranker(nn.Module):
    def __init__(self, width: int = 256, games: int = 20_000):
        super().__init__()
        self.project = nn.Linear(width, 128)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(128, 4, 256, 0.1, activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.memory_norm = nn.LayerNorm(128)
        self.query = nn.Parameter(torch.randn(1, 1, 128) / math.sqrt(128))
        self.cross = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.cross_norm = nn.LayerNorm(128)
        self.expand = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128))
        self.final_norm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(0.1)
        self.games = nn.Linear(128, games)

    def forward(self, states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        memory = self.project(states)
        for block in self.blocks:
            memory = block(memory, src_key_padding_mask=~mask)
        memory = self.memory_norm(memory)
        query = self.query.expand(memory.shape[0], -1, -1)
        readout, _ = self.cross(query, memory, memory, key_padding_mask=~mask, need_weights=False)
        pooled = self.cross_norm(query + self.dropout(readout)).squeeze(1)
        return self.games(self.final_norm(pooled + self.dropout(self.expand(pooled))))


def member_loss(logits: torch.Tensor, positives: list[list[int]]) -> torch.Tensor:
    rows, cols, weights = [], [], []
    for r, games in enumerate(positives):
        rows.extend([r] * len(games))
        cols.extend(games)
        weights.extend([1.0 / len(games)] * len(games))
    log_p = logits.log_softmax(dim=1)
    d = logits.device
    return -(log_p[torch.tensor(rows, device=d), torch.tensor(cols, device=d)] * torch.tensor(weights, device=d)).sum() / len(positives)


def kl_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.kl_div(logits.log_softmax(dim=-1), targets, reduction="batchmean")


@torch.no_grad()
def predict_batch(model: Ranker, cache: TokenCache, texts: list[str], batch_size: int = 96) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        chunks.append(model(*cache.batch(texts[start : start + batch_size])).cpu().numpy())
    return np.concatenate(chunks)


def encoder_fingerprint(path: Path) -> dict[str, str]:
    weights = [p for p in (path / "model.safetensors", path / "pytorch_model.bin") if p.exists()]
    if len(weights) != 1:
        raise ValueError(f"Expected one local BERT weight file in {path}")
    return {"weights": sha256(weights[0]), "vocab": sha256(path / "vocab.txt"), "config": sha256(path / "config.json")}


def load_ranker(checkpoint: Path, device: str = "cpu") -> tuple[Ranker, TextBackbone, list[int]]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    enc_path = PROJECT_ROOT / ck["encoder"]
    if (
        ck["architecture"] != ARCH
        or ck["encoder_sha256"] != encoder_fingerprint(enc_path)
        or ck["ids"] != load_cohort()
    ):
        raise ValueError("Ranker checkpoint failed architecture, encoder, or cohort verification")
    backbone = TextBackbone(enc_path, device)
    model = Ranker(backbone.encoder.config.hidden_size, len(ck["ids"])).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, backbone, ck["ids"]


def log_msg(path: Path, text: str) -> None:
    line = f"{datetime.now().astimezone().isoformat(timespec='seconds')}  {text}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def train_ranker(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = args.out / "progress.log"
        ids = load_cohort()
        device = "mps" if (args.device == "auto" and torch.backends.mps.is_available()) else ("cpu" if args.device == "auto" else args.device)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        enc_rel = str(args.encoder.resolve().relative_to(PROJECT_ROOT))
        config = {
            "architecture": ARCH,
            "evaluator_version": EVALUATOR_VERSION,
            "supervision": "direct-per-game-shrunk-mece-percentiles",
            "seed": args.seed,
            "device": device,
            "encoder": enc_rel,
            "encoder_sha256": encoder_fingerprint(args.encoder),
            "mece_cache_sha256": sha256(args.cache),
            "prompts_sha256": sha256(args.prompts),
            "profiles_sha256": sha256(args.profiles),
            "epochs": args.epochs,
            "style_steps": args.style_steps,
            "name_steps": args.name_steps,
            "interval": args.interval,
            "temperature": args.temperature,
            "prior_choices": DEFAULT_PRIOR_CHOICES,
            "prior_recapture": DEFAULT_PRIOR_RECAPTURE,
        }
        write_json(args.out / "config.json", config)

        started = time.monotonic()
        percentiles, _ = load_mece_percentiles(args.cache, ids)
        splits = load_prompt_splits(args.prompts, include_test=True)
        members = load_membership_examples(ids)
        profiles = load_profile_splits(args.profiles, include_test=True)
        backbone = TextBackbone(args.encoder, device)
        cache = TokenCache(backbone)
        model = Ranker(backbone.encoder.config.hidden_size, len(ids)).to(device)
        log_msg(log, f"Starting {ARCH} on {device}; {sum(p.numel() for p in model.parameters()):,} trainable params")

        def save_bundle(stage_name: str, state: dict) -> None:
            save_torch(
                args.out / f"{stage_name}.pt",
                {
                    "architecture": ARCH,
                    "encoder": enc_rel,
                    "encoder_sha256": config["encoder_sha256"],
                    "state": state,
                    "ids": ids,
                    "stage": stage_name,
                    "max_length": MAX_LENGTH,
                    "axes": COLOR_AXES,
                },
            )

        def clone_state() -> dict:
            return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        def opt_step(loss: torch.Tensor, opt: torch.optim.Optimizer) -> None:
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite ranker loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

        # Phase 1: Membership
        names, train_notes, valid_notes, held_names = members
        valid_name_prompts = [(MEMBER_VALID.format(name=n, side=s), ix) for n, s, ix in held_names]

        def member_score() -> float:
            vals = []
            for group in (valid_notes, valid_name_prompts):
                logits = predict_batch(model, cache, [t for t, _ in group])
                ranks = [float(np.searchsorted(np.sort(sc), sc[ix]).mean() / (len(sc) - 1)) for sc, (_, ix) in zip(logits, group)]
                vals.append(float(np.mean(ranks)))
            return 0.5 * sum(vals)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        best_mem, best_mem_state, mem_hist = -math.inf, None, []
        for ep in range(1, args.epochs + 1):
            rng = random.Random(args.seed + ep)
            torch.manual_seed(args.seed + ep)
            rows = [(MEMBER_WORDING[(ep + i) % len(MEMBER_WORDING)].format(name=n, side=s), ix) for i, (n, s, ix) in enumerate(names)]
            rows += train_notes * 4
            rng.shuffle(rows)
            cache.prepare(t for t, _ in rows)
            model.train()
            loss_sum = 0.0
            for start in range(0, len(rows), 96):
                batch = rows[start : start + 96]
                texts, pos = zip(*batch)
                loss = member_loss(model(*cache.batch(list(texts))), list(pos))
                opt_step(loss, opt)
                loss_sum += loss.item() * len(texts)
            sc = member_score()
            mem_hist.append({"epoch": ep, "train_ce": loss_sum / len(rows), "val_score": sc})
            if sc > best_mem:
                best_mem, best_mem_state = sc, clone_state()
            log_msg(log, f"membership epoch {ep}/{args.epochs} ce={loss_sum/len(rows):.4f} val={sc:.5f}")
        model.load_state_dict(best_mem_state)
        save_bundle("membership", best_mem_state)
        write_json(args.out / "membership-curve.json", mem_hist)

        # Phase 2: Direct per-game MECE style supervision
        train_prompts = splits["train"]
        val_prompts = splits["validation"]
        unique_axes = sorted({p.axes for p in train_prompts})
        axis_to_idx = {a: i for i, a in enumerate(unique_axes)}
        target_probs = torch.from_numpy(direct_target_logits(percentiles, unique_axes, args.temperature)).softmax(1).to(device)
        by_len = defaultdict(list)
        for p in train_prompts:
            by_len[len(p.axes)].append(p)
        by_axes = {length: defaultdict(list) for length in by_len}
        for length, ps in by_len.items():
            for p in ps:
                by_axes[length][p.axes].append(p)
        pools = {length: [group for _, group in sorted(d.items())] for length, d in by_axes.items()}

        def sample_style(count: int, rng: random.Random):
            lengths = sorted(pools)
            chosen = [rng.choice(rng.choice(pools[lengths[i % len(lengths)]])) for i in range(count)]
            rng.shuffle(chosen)
            return [p.text for p in chosen], target_probs[[axis_to_idx[p.axes] for p in chosen]]

        def sample_member_replay(count: int, rng: random.Random):
            out_rows = []
            for _ in range(count // 2):
                n, s, ix = rng.choice(names)
                out_rows.append((rng.choice(MEMBER_WORDING).format(name=n, side=s), ix))
            out_rows.extend(rng.choices(train_notes, k=count - len(out_rows)))
            return out_rows

        def eval_split(prompt_list: list[StylePrompt]) -> dict:
            orig = [p.text for p in prompt_list]
            swapped = [flip_colors(t) for t in orig]
            preds = predict_batch(model, cache, orig + swapped)
            return evaluate_style_predictions(prompt_list, percentiles, preds[: len(orig)], preds[len(orig) :])

        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
        best_style, best_style_state, style_hist = -math.inf, None, []
        running_kl = 0.0
        for step in range(1, args.style_steps + 1):
            rng = random.Random(args.seed + 10_000 + step)
            torch.manual_seed(args.seed + 10_000 + step)
            s_texts, s_targets = sample_style(48, rng)
            replay = sample_member_replay(12, rng)
            model.train()
            scores = model(*cache.batch(s_texts + [r[0] for r in replay]))
            s_loss = kl_loss(scores[: len(s_texts)], s_targets)
            m_loss = member_loss(scores[len(s_texts) :], [r[1] for r in replay])
            opt_step(s_loss + 0.07 * m_loss, opt)
            running_kl += s_loss.item()
            if step % args.interval == 0 or step == args.style_steps:
                ev = eval_split(val_prompts)["summary"]
                lift = ev["balanced_mean_lift"]
                style_hist.append({"step": step, "train_kl": running_kl / ((step - 1) % args.interval + 1), "val": ev})
                if lift > best_style:
                    best_style, best_style_state = lift, clone_state()
                log_msg(log, f"style step {step}/{args.style_steps} kl={style_hist[-1]['train_kl']:.4f} val_lift={lift:.5f}")
                running_kl = 0.0
        model.load_state_dict(best_style_state)
        save_bundle("descriptive", best_style_state)
        write_json(args.out / "descriptive-curve.json", style_hist)

        # Phase 3: Player-name profile distillation
        def build_profile_bank(split_map: dict[str, list[str]]) -> tuple[list[tuple[str, str]], torch.Tensor]:
            keys, probs = [], []
            for person, passages in split_map.items():
                for side in SIDES:
                    per_p = []
                    for passage in passages:
                        words = passage.split()
                        windows = [f"Find games where {side} demonstrates this style: {' '.join(words[i:i+48])}" for i in range(0, len(words), 48)]
                        logits = predict_batch(model, cache, windows)
                        per_p.append(torch.from_numpy(logits).softmax(1).mean(0))
                    keys.append((person, side))
                    probs.append(torch.stack(per_p).mean(0))
            return keys, torch.stack(probs)

        tr_keys, tr_probs = build_profile_bank(profiles["train"])
        va_keys, va_probs = build_profile_bank(profiles["validation"])
        tr_probs_dev = tr_probs.to(device)

        @torch.no_grad()
        def name_val(keys, targets) -> float:
            preds = torch.from_numpy(predict_batch(model, cache, [NAME_VALID.format(name=n, side=s) for n, s in keys])).softmax(1)
            ranks = []
            for side in SIDES:
                idxs = [i for i, (_, s) in enumerate(keys) if s == side]
                if len(idxs) < 2:
                    continue
                t = targets[idxs].clamp_min(1e-20).log()
                p = preds[idxs].clamp_min(1e-20).log()
                sim = F.normalize(p - p.mean(0)) @ F.normalize(t - t.mean(0)).T
                for i in range(len(idxs)):
                    others = torch.cat([sim[i, :i], sim[i, i + 1 :]])
                    ranks.append(float(((sim[i, i] > others).float() + 0.5 * (sim[i, i] == others).float()).mean()))
            return float(np.mean(ranks)) if ranks else 0.5

        floor = best_style - max(0.025, 0.08 * abs(best_style))
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
        best_name, best_name_state, name_hist = -math.inf, clone_state(), []
        for step in range(1, args.name_steps + 1):
            rng = random.Random(args.seed + 100_000 + step)
            torch.manual_seed(args.seed + 100_000 + step)
            picks = rng.choices(range(len(tr_keys)), k=24)
            n_texts = [rng.choice(NAME_WORDING).format(name=tr_keys[i][0], side=tr_keys[i][1]) for i in picks]
            s_texts, s_targets = sample_style(24, rng)
            replay = sample_member_replay(8, rng)
            model.train()
            scores = model(*cache.batch(n_texts + s_texts + [r[0] for r in replay]))
            n_loss = kl_loss(scores[:24], tr_probs_dev[picks])
            s_loss = kl_loss(scores[24:48], s_targets)
            m_loss = member_loss(scores[48:], [r[1] for r in replay])
            opt_step(n_loss + s_loss + 0.06 * m_loss, opt)
            if step % args.interval == 0 or step == args.name_steps:
                ev = eval_split(val_prompts)["summary"]
                lift = ev["balanced_mean_lift"]
                n_acc = 0.5 * (name_val(tr_keys, tr_probs) + name_val(va_keys, va_probs))
                sc = n_acc + 0.1 * lift if lift >= floor else -2.0 + lift
                name_hist.append({"step": step, "name_acc": n_acc, "val_lift": lift, "score": sc})
                if sc > best_name:
                    best_name, best_name_state = sc, clone_state()
                log_msg(log, f"names step {step}/{args.name_steps} name_acc={n_acc:.4f} val_lift={lift:.5f} score={sc:.4f}")
        model.load_state_dict(best_name_state)
        save_bundle("final", best_name_state)
        write_json(args.out / "names-curve.json", name_hist)

        # Held-out test evaluation vs TF-IDF lexical baseline
        test_prompts = splits["test"]
        test_eval = eval_split(test_prompts)
        test_orig = [p.text for p in test_prompts]
        test_swap = [flip_colors(t) for t in test_orig]
        lex_preds = lexical_baseline(train_prompts, test_orig + test_swap, percentiles, args.temperature)
        lex_eval = evaluate_style_predictions(test_prompts, percentiles, lex_preds[: len(test_orig)], lex_preds[len(test_orig) :])

        report = {
            "checkpoint_sha256": sha256(args.out / "final.pt"),
            "wall_seconds": round(time.monotonic() - started, 2),
            "validation_best_lift": best_style,
            "heldout_test_ranker": test_eval["summary"],
            "heldout_test_lexical": lex_eval["summary"],
            "ranker_minus_lexical_lift": test_eval["summary"]["balanced_mean_lift"] - lex_eval["summary"]["balanced_mean_lift"],
        }
        write_json(args.out / "complete.json", report)
        log_msg(
            log,
            f"Finished in {report['wall_seconds']}s | test lift={test_eval['summary']['balanced_mean_lift']:.5f} "
            f"(lexical={lex_eval['summary']['balanced_mean_lift']:.5f})",
        )


def export_ranking(args) -> None:
    receipt = args.output.with_suffix(".json")
    if receipt == args.output:
        raise ValueError("Output must be a .csv path")
    device = "mps" if (args.device == "auto" and torch.backends.mps.is_available()) else ("cpu" if args.device == "auto" else args.device)
    model, backbone, ids = load_ranker(args.checkpoint, device)
    cache = TokenCache(backbone)
    scores = predict_batch(model, cache, [args.prompt])[0]
    probs = torch.from_numpy(scores.astype(np.float64)).softmax(0).numpy()
    if not np.isfinite(probs).all() or not math.isclose(probs.sum(), 1.0):
        raise RuntimeError("Invalid exported softmax probabilities")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        csv_tmp = Path(tmp) / "ranking.csv"
        with csv_tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("rank", "game_id", "softmax"))
            for rank, i in enumerate(np.argsort(-scores, kind="stable"), 1):
                w.writerow((rank, ids[i], f"{probs[i]:.17g}"))
        export_sha = sha256(csv_tmp)
        os.replace(csv_tmp, args.output)
    write_json(
        receipt,
        {
            "prompt": args.prompt,
            "checkpoint_sha256": sha256(args.checkpoint),
            "export_sha256": export_sha,
            "release_manifest_sha256": sha256(FROZEN_MANIFEST),
            "cohort_sha256": sha256(COHORT_PATH),
            "max_softmax": float(probs.max()),
            "min_softmax": float(probs.min()),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    tr = subs.add_parser("train")
    tr.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    tr.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    tr.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    tr.add_argument("--profiles", type=Path, default=PROFILES_PATH)
    tr.add_argument("--out", type=Path, default=DEFAULT_OUT)
    tr.add_argument("--epochs", type=int, default=12)
    tr.add_argument("--style-steps", type=int, default=1800)
    tr.add_argument("--name-steps", type=int, default=900)
    tr.add_argument("--interval", type=int, default=100)
    tr.add_argument("--temperature", type=float, default=0.65)
    tr.add_argument("--seed", type=int, default=SEED)
    tr.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")

    rk = subs.add_parser("rank")
    rk.add_argument("--checkpoint", type=Path, default=DEFAULT_OUT / "final.pt")
    rk.add_argument("--prompt", required=True)
    rk.add_argument("--output", type=Path, default=DEC12_ROOT / "runs/stage2/ranking.csv")
    rk.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")

    args = parser.parse_args()
    if args.action == "train":
        train_ranker(args)
    else:
        export_ranking(args)


if __name__ == "__main__":
    main()
