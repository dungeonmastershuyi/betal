"""Continue BERT-Mini pretraining on the expanded chess-language release."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from transformers import BertForMaskedLM, BertTokenizerFast

from run_progress import ProgressLog
from train_style_encoder import MODEL, ROOT, REVISION, batches, digest, run_pass, write_metrics

LITERATURE = ROOT / "data/derived/style-literature-v2"
OUTPUT = ROOT / "data/runs/stage2/encoder"


def packed_chunks(path, tokenizer, length):
    """Pack passages of the same work; a separator token delimits each paragraph."""
    work = defaultdict(list)
    counts = Counter()
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            source = r["source_id"]
            text = (f"{r['subject']}. " if r["subject"] else "") + r["text"]
            work[source, r["corpus"]].append(text)
    chunks = defaultdict(list)
    for (_, genre), passages in sorted(work.items()):
        ids = []
        buckets = chunks[genre]
        for start in range(0, len(passages), 512):
            encoded = tokenizer(passages[start:start+512], add_special_tokens=False, verbose=False)["input_ids"]
            for sequence in encoded:
                counts[genre] += len(sequence)
                ids.extend(sequence)
                ids.append(tokenizer.sep_token_id)
        for start in range(0,len(ids),length-2):
            section = ids[start:start+length-2]
            if section and section[-1] == tokenizer.sep_token_id:
                section.pop()
            if section:
                buckets.append([tokenizer.cls_token_id, *section, tokenizer.sep_token_id])
    return chunks, dict(counts)


def evaluation_sets(genres, seed, limit):
    rng = random.Random(seed)
    return {genre: rng.sample(items, min(limit,len(items))) for genre, items in sorted(genres.items())}


def evaluate(model, groups, tok, args, offset):
    per_genre = {genre:run_pass(model, rows, tok, args.device, args.batch_size,
                                args.seed + offset + i) for i, (genre, rows) in enumerate(groups.items())}
    return {"macro_loss":sum(v["mean_loss"] for v in per_genre.values()) / len(per_genre),
            "by_source_type":per_genre}


def fit(args):
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal unavailable in this process")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    manifest = json.loads((LITERATURE/"manifest.json").read_text())
    splits_to_read = ("train", "validation") if args.validation_only else ("train", "validation", "test")
    for split in splits_to_read:
        name = split + ".jsonl"
        expected = manifest["output_files"][name]
        if digest(LITERATURE/name) != expected:
            raise ValueError("Literature changed: " + name)
    if digest(MODEL/"pytorch_model.bin") != "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4":
        raise ValueError("Base checkpoint hash mismatch")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    log = ProgressLog(args.output/"progress.log")
    begin = time.monotonic()
    tok = BertTokenizerFast.from_pretrained(MODEL, local_files_only=True)
    model, info = BertForMaskedLM.from_pretrained(MODEL,local_files_only=True,output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Incomplete English MLM checkpoint")
    model.to(args.device)
    splits, inventory = {}, {}
    for split in splits_to_read:
        groups, tokens = packed_chunks(LITERATURE/(split+".jsonl"),tok,args.length)
        inventory[split] = {"content_wordpieces":tokens, "chunks":{g:len(s) for g,s in groups.items()}}
        if split=="train":
            splits[split] = [row for group in groups.values() for row in group]
        else:
            splits[split] = evaluation_sets(groups, args.seed + (71 if split=="validation" else 83), args.eval_chunks_per_type)
    train = splits["train"]
    steps_per_epoch = math.ceil(len(train)/args.batch_size)
    schedule_steps = steps_per_epoch*(args.schedule_epochs or args.epochs)
    warmup = max(1,round(.05*schedule_steps))
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    fingerprint = {k:v for k,v in vars(args).items() if k not in ("output","resume")}
    fingerprint.update(literature_hash=digest(LITERATURE/"manifest.json"), base_revision=REVISION,
                       trainer_sha256=digest(Path(__file__)), masking_code_sha256=digest(Path(__file__).with_name("train_style_encoder.py")))
    ck = args.output/"checkpoint"
    statefile = args.output/"last-epoch.pt"
    histfile = args.output/"metrics.json"
    report = {"started":datetime.now().astimezone().isoformat(),"hyperparameters":fingerprint,
              "input":inventory,"epochs":[],"selected_epoch":0,"best_validation":None,
              "objective":"Dynamic MLM, 15% content tokens, 80/10/10 corruption, 5% linear warmup then linear decay.",
              "selection":"Choose lowest equal-weight mean of validation loss over source types, including epoch zero. "
                          f"Stop after {args.patience} consecutive epochs without 0.002 meaningful improvement, minimum {args.min_epochs} epochs.",
              "trainable_parameters":model.num_parameters(only_trainable=True),"script_sha256":digest(Path(__file__))}
    start_epoch = 0
    patience = 0
    best_net = None
    if args.resume and histfile.exists():
        recorded = json.loads(histfile.read_text())
        if recorded["hyperparameters"] != fingerprint:
            raise ValueError("Previous encoder run has different inputs, code or settings")
        if recorded.get("finished"):
            for name, checksum in recorded["checkpoint_files"].items():
                if digest(ck/name) != checksum:
                    raise ValueError(f"Completed encoder checkpoint changed: {name}")
            log.write("Verified already-completed encoder")
            return
    if args.resume and statefile.exists():
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        if state["config"] != fingerprint:
            raise ValueError("Resume configuration differs")
        model.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"]
        report, patience = state["report"], state["patience"]
        best_net = state.get("best_net")
        log.write(f"Resuming at epoch {start_epoch+1}")
        del state
    else:
        report["base_validation"] = evaluate(model,splits["validation"],tok,args,100)
        report["best_validation"] = report["base_validation"]["macro_loss"]
        if args.validation_only:
            best_net = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            model.save_pretrained(ck,safe_serialization=True)
            tok.save_pretrained(ck)
        write_metrics(histfile,report)
    log.write(f"{len(train):,} train chunks, {sum(inventory['train']['content_wordpieces'].values()):,} content WordPieces/pass, "
              f"{steps_per_epoch:,} updates per epoch, max {args.epochs} epochs.")
    for epoch in range(start_epoch+1,args.epochs+1):
        if epoch-1 >= args.min_epochs and patience >= args.patience:
            break
        model.train()
        torch.manual_seed(args.seed+epoch)
        order = list(range(len(train)))
        random.Random(args.seed+epoch).shuffle(order)
        elapsed = time.monotonic()
        correct = total = 0
        loss_sum = 0.
        for local_step, batch in enumerate(batches(train,order,tok,args.batch_size,args.seed+epoch),1):
            step = (epoch-1)*steps_per_epoch + local_step
            ratio = min(step/warmup, max(0.,(schedule_steps-step+1)/max(1,schedule_steps-warmup)))
            for group in opt.param_groups:
                group["lr"] = args.lr*ratio
            ids, mask, (rows, cols), labels = batch
            y = labels.to(args.device)
            opt.zero_grad(set_to_none=True)
            hidden = model.bert(input_ids=ids.to(args.device),attention_mask=mask.to(args.device)).last_hidden_state
            scores = model.cls(hidden[rows.to(args.device), cols.to(args.device)])
            loss = F.cross_entropy(scores,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += len(y)
            loss_sum += loss.item()*len(y)
            correct += (scores.detach().argmax(-1)==y).sum().item()
            if local_step % 150 == 0 or local_step == steps_per_epoch:
                log.write(f"Epoch {epoch}/{args.epochs} step {local_step}/{steps_per_epoch} "
                          f"running MLM loss {loss_sum/total:.4f}, {local_step/(time.monotonic()-elapsed):.1f} steps/s")
        validation = evaluate(model,splits["validation"],tok,args,100)
        score = validation["macro_loss"]
        best = report["best_validation"]
        patience = 0 if best is None or score < best-.002 else patience+1
        previous = (report["epochs"][-1]["validation"] if report["epochs"] else report["base_validation"])
        report["epochs"].append({"epoch":epoch,"updates":local_step,"cumulative_updates":epoch*local_step,
                                 "validation_loss_reduction":previous["macro_loss"]-score,"train_loss":loss_sum/total,
                                 "masked_tokens":total,"accuracy":correct/total,"validation":validation,
                                 "elapsed_seconds":time.monotonic()-elapsed})
        if best is None or score < best:
            if args.validation_only:
                best_net = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                model.save_pretrained(ck,safe_serialization=True)
                tok.save_pretrained(ck)
            report["best_validation"], report["selected_epoch"] = score,epoch
        temp = statefile.with_suffix(".part")
        torch.save({"config":fingerprint,"epoch":epoch,"net":model.state_dict(),"optimizer":opt.state_dict(),
                    "report":report,"patience":patience,"best_net":best_net},temp)
        temp.replace(statefile)
        write_metrics(histfile,report)
        log.write(f"Epoch {epoch} complete. Train MLM loss {loss_sum/total:.4f}, validation macro loss {score:.4f}, best epoch {report['selected_epoch']}.")
    if args.validation_only:
        model.load_state_dict(best_net)
        model.save_pretrained(ck,safe_serialization=True)
        tok.save_pretrained(ck)
    del model,opt
    selected = BertForMaskedLM.from_pretrained(ck,local_files_only=True).to(args.device)
    report["selected_validation"] = evaluate(selected,splits["validation"],tok,args,100)
    if abs(report["best_validation"]-report["selected_validation"]["macro_loss"]) > .0002:
        raise ValueError("Saved checkpoint failed validation reload")
    if not args.validation_only:
        report["selected_test"] = evaluate(selected,splits["test"],tok,args,200)
        del selected
        base = BertForMaskedLM.from_pretrained(MODEL,local_files_only=True).to(args.device)
        report["base_test"] = evaluate(base,splits["test"],tok,args,200)
    report["stop_reason"] = "epoch_cap" if len(report["epochs"]) == args.epochs else "validation_plateau"
    report["best_at_cap"] = report["selected_epoch"] == args.epochs
    report["checkpoint_files"] = {p.name:digest(p) for p in sorted(ck.iterdir()) if p.is_file()}
    report["finished"] = datetime.now().astimezone().isoformat()
    report["wall_seconds_this_invocation"] = time.monotonic()-begin
    write_metrics(histfile,report)
    log.write(f"Verified selected epoch {report['selected_epoch']} on saved weights. Validation macro loss "
              f"{report['base_validation']['macro_loss']:.4f} -> {report['selected_validation']['macro_loss']:.4f}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("mps","cpu"),default="mps")
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--schedule-epochs",type=int,help="Fixed total LR schedule horizon, including when fitting fewer epochs")
    p.add_argument("--min-epochs",type=int,default=3)
    p.add_argument("--patience",type=int,default=2)
    p.add_argument("--validation-only",action="store_true",help="Fit and select without opening the literature test split")
    p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--eval-chunks-per-type",type=int,default=1400)
    p.add_argument("--seed",type=int,default=7411)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    if min(args.epochs,args.min_epochs,args.patience) <= 0 or (args.schedule_epochs is not None and args.schedule_epochs < args.epochs):
        p.error("Positive epoch counts and a schedule horizon at least as long as the fit are required")
    fit(args)


if __name__ == "__main__":
    main()
