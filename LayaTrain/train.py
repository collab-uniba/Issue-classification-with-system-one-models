# Laya issue classifier: independent model exports at every completed epoch.
# --save-every-epoch also saves a single latest resumable training state.
# --eval-every-epoch evaluates all exports AFTER training, using one GPU model at a time.
import argparse, json, math, os, random, time, gc, shutil, tempfile
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import torch

DESCRIPTIONS = {
    "bug": "This is used to identify an issue report that describes a problem or error within the software or codebase. It indicates that something is not functioning as intended or producing unexpected results. This reports help developers identify and fix issues to improve the overall quality and reliability of the software.",
    "feature": "This label is applied to an issue report that suggests the addition or enhancement of a new capability or functionality within the software. It indicates a request for the implementation of a specific feature that does not currently exist. Feature requests help the development team understand the needs and requirements of the users and can influence the future development roadmap.",
    "question": "This label is used when a user or contributor has a query or needs clarification regarding the software or codebase. It indicates that the issue report is seeking information, guidance, or assistance. Questions can be related to functionality, usage, best practices, or any other topic that requires clarification.",
    "documentation": "This label is applied to an issue report that suggests improvements, updates, or corrections to the software's documentation. It indicates that the issue is focused on the written instructions, guides, or explanations provided alongside the codebase. Documentation issues help ensure that the information available to users and contributors is accurate, comprehensive, and up-to-date, thus facilitating better understanding and adoption of the software."
}
DESCRIPTIONS["enhancement"] = DESCRIPTIONS["feature"]
INSTRUCTIONS = "Which type of GitHub issue report is this?"

def make_question(labels):
    return {"issue_type": {
        "type": "choice",
        "instructions": INSTRUCTIONS,
        "criteria": {l: DESCRIPTIONS[l] for l in labels},
    }}

def make_state(row, title_col, body_col):
    title = "" if pd.isna(row[title_col]) else str(row[title_col])
    body = "" if pd.isna(row[body_col]) else str(row[body_col])
    return {"title": title, "body": body}

def make_rows(df, labels, args, with_gold=True):
    q = make_question(labels)
    rows = []
    for _, r in df.iterrows():
        row = {"state": make_state(r, args.title_col, args.body_col), "questions": q}
        if with_gold:
            g = str(r[args.label_col])
            row["gold"] = {"issue_type": {"label": g, "probabilities": {l: float(l == g) for l in labels}}}
        rows.append(row)
    return rows

def load_df(path, labels, args):
    df = pd.read_csv(path)
    df = df[df[args.label_col].isin(labels)].reset_index(drop=True)  # drops 'discard' rows etc.
    if args.id_col and args.id_col in df.columns:
        df["_id"] = df[args.id_col]
    else:
        df["_id"] = np.arange(len(df))
    return df

def ece_score(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def evaluate(agent_dir, test_df, labels, args, out_dir, tag):
    import laya
    from sklearn.metrics import f1_score, classification_report
    if test_df.empty:
        raise ValueError("Evaluation dataset has no rows matching --labels")
    agent = laya.Agent(agent_dir, device="cuda")
    q = make_question(labels)
    recs, lat = [], []
    for _, r in tqdm(test_df.iterrows(), total=len(test_df), desc=f"Evaluate {tag}"):
        state = make_state(r, args.title_col, args.body_col)
        t0 = time.perf_counter()
        res = agent.predict(state, q)
        lat.append((time.perf_counter() - t0) * 1000)
        ans = res["answers"]["issue_type"]
        probs = ans["probabilities"]
        pred = ans["choice"]
        recs.append({"id": r["_id"], "reference": r[args.label_col], "prediction": pred,
                     "confidence": float(probs[pred]), "latency_ms": lat[-1],
                     "probabilities": json.dumps(probs)})
    out = pd.DataFrame(recs)  # same order as the test file -> usable for McNemar
    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(os.path.join(out_dir, f"predictions_{tag}.csv"), index=False)
    correct = (out.reference == out.prediction).values
    metrics = {
        "tag": tag, "n": len(out),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(out.reference, out.prediction, average="macro", labels=labels)),
        "per_class_f1": dict(zip(labels, map(float, f1_score(out.reference, out.prediction, average=None, labels=labels)))),
        "ece": ece_score(out.confidence, correct),
        "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
    }
    json.dump(metrics, open(os.path.join(out_dir, f"metrics_{tag}.json"), "w"), indent=2)
    report = classification_report(out.reference, out.prediction, labels=labels, output_dict=True, zero_division=0)
    with open(os.path.join(out_dir, f"classification_report_{tag}.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(classification_report(out.reference, out.prediction, labels=labels, digits=4, zero_division=0))
    print(json.dumps(metrics, indent=2))
    del agent
    torch.cuda.empty_cache()
    return metrics


def train(items, model_dir, output_dir, args, seed):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from laya.common import build_model, collate_items
    from laya.calibrate import fit_temperature_map
    from laya.train import (calibration_records, encode_item, rlcd_loss,
                            save_checkpoint, sigma_at, split_calibration)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    with open(os.path.join(model_dir, "rl_agent_config.json")) as f:
        cfg = json.load(f)
    cfg["gradient_checkpointing"] = not args.no_checkpointing
    cfg["max_tokens_per_batch"] = args.max_tokens_per_batch
    cfg["max_len"] = args.max_len
    cfg["head_max_len"] = args.head_max_len
    max_len, head_max_len = cfg["max_len"], cfg["head_max_len"]

    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    model = build_model(cfg, encoder_dir=os.path.join(model_dir, "encoder"))
    model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")), strict=True)
    if not args.no_checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = not args.no_checkpointing
    model.to(device).train()

    train_items, calib_items = split_calibration(items, calib_max=400, calib_frac=args.calib_frac, seed=seed)
    my_items = train_items
    del items
    gc.collect()

    mb, ga, epochs = args.micro_batch, args.grad_accum, args.epochs
    enc_params = [p for n, p in model.named_parameters() if "encoder." in n]
    head_params = [p for n, p in model.named_parameters() if "encoder." not in n]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr_encoder},
                             {"params": head_params, "lr": args.lr_head}], weight_decay=0.01)
    micro_per_epoch = math.ceil(len(my_items) / mb)
    updates_per_epoch = math.ceil(micro_per_epoch / ga)          # ceil: the final partial window also updates
    total_updates = updates_per_epoch * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_updates), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    print(f"[seed {seed}] train={len(my_items)} calib={len(calib_items)} micro/epoch={micro_per_epoch} "
          f"updates/epoch={updates_per_epoch} total_updates={total_updates}")

    if not my_items:
        raise ValueError("No training examples remain after preprocessing/calibration split")
    os.makedirs(output_dir, exist_ok=True)
    state_path = os.path.join(output_dir, "training_state.pt")
    start_epoch = 0
    if args.resume and os.path.exists(state_path):
        print(f"Loading training state from {state_path}", flush=True)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        if state.get("planned_epochs", epochs) != epochs:
            raise ValueError("Resume with the original --epochs value to preserve the schedule")
        if start_epoch > epochs:
            raise ValueError("Checkpoint epoch is greater than --epochs")
        if "rng_cpu" in state:
            torch.set_rng_state(state["rng_cpu"])
            torch.cuda.set_rng_state_all(state["rng_cuda"])
            random.setstate(state["rng_python"])
            np.random.set_state(state["rng_numpy"])
        del state
        gc.collect()
        print(f"Resuming at epoch {start_epoch+1}", flush=True)
    elif args.resume:
        raise FileNotFoundError(f"Cannot resume: {state_path} does not exist")

    if start_epoch and not os.path.isfile(os.path.join(output_dir, f"checkpoint_epoch_{start_epoch:02d}", "model.safetensors")):
        raise FileNotFoundError("The resumed state has no matching exported epoch model. "
                                "Use a fresh run for complete epoch baselines.")
    # Never overwrite a previously exported baseline.
    for e in range(start_epoch + 1, epochs + 1):
        if os.path.exists(os.path.join(output_dir, f"checkpoint_epoch_{e:02d}")):
            raise FileExistsError("An epoch checkpoint already exists. Use a new --out directory; "
                                  "do not overwrite your existing baselines.")
    t0 = time.time()
    for epoch in range(start_epoch, epochs):
        order = list(range(len(my_items)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        sigma = sigma_at(epoch, epochs, args.sigma_start, args.sigma_end)
        opt.zero_grad(set_to_none=True)
        tot, nb, accum = torch.zeros((), device=device), 0, 0
        epoch_start = time.perf_counter()
        progress = tqdm(range(0, len(my_items), mb), desc=f"Epoch {epoch+1}/{epochs}", mininterval=5)
        for b in progress:
            chunk = [my_items[i] for i in order[b:b + mb]]
            encoded = [encode_item(tok, it, max_len, head_max_len) for it in chunk]
            batch = collate_items([encoded], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                                  batch["marker_pos"].to(device), batch["marker_mask"].to(device),
                                  batch["qtype"].to(device))
            loss = rlcd_loss(logits.float(), batch["target"].to(device), batch["marker_mask"].to(device),
                             batch["qtype"].to(device), sigma, samples=args.group_size, w_sph=0.75, w_rps=1.0)
            window_start = (accum // ga) * ga
            window = min(ga, micro_per_epoch - window_start)
            scaler.scale(loss / window).backward()
            accum += 1
            if accum % ga == 0 or (b + mb) >= len(my_items):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            tot += loss.detach()
            nb += 1
            if nb % args.log_every == 0:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - epoch_start
                speed = nb / max(elapsed, 1e-9)
                eta_h = (micro_per_epoch - nb) / max(speed, 1e-9) / 3600
                progress.set_postfix(loss=f"{(tot/nb).item():.4f}",
                                     batches_s=f"{speed:.2f}", eta_h=f"{eta_h:.1f}",
                                     vram_gb=f"{torch.cuda.max_memory_allocated()/1e9:.1f}")
            if args.max_batches and nb >= args.max_batches:
                break
        epoch_loss = float((tot / max(1, nb)).item())
        epoch_seconds = time.perf_counter() - epoch_start
        print(f"=== epoch {epoch + 1}/{epochs} | loss {epoch_loss:.4f} | {time.time() - t0:.0f}s", flush=True)
        if args.max_batches:
            print("Diagnostic batch limit active; no checkpoint saved.", flush=True)
            return []

        # Export one complete, independently loadable Laya model per epoch.
        epoch_dir = os.path.join(output_dir, f"checkpoint_epoch_{epoch + 1:02d}")
        out_cfg = dict(cfg, max_len=max_len, head_max_len=head_max_len,
                       fine_tuned=True, model_name=f"laya-issue-classifier-epoch-{epoch + 1:02d}")
        calibration_status = "skipped" if args.skip_calibration else "pending"
        model.eval()
        # Restore RNG after calibration/export so they don't alter the next epoch's RNG stream.
        rng_python, rng_numpy = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[device.index if device.index is not None else torch.cuda.current_device()]):
                if not args.skip_calibration:
                    try:
                        fitted = fit_temperature_map(calibration_records(
                            model, tok, calib_items, device, max_len, head_max_len, batch_size=16))
                        out_cfg["temperature"] = fitted["temperature"]
                        out_cfg.pop("temperature_by_options", None)
                        if fitted["temperature_by_options"]:
                            out_cfg["temperature_by_options"] = fitted["temperature_by_options"]
                        calibration_status = "fitted"
                    except Exception as exc:
                        calibration_status = "failed_inherited_config"
                        out_cfg = dict(cfg, max_len=max_len, head_max_len=head_max_len,
                                       fine_tuned=True, model_name=f"laya-issue-classifier-epoch-{epoch + 1:02d}")
                        print(f"WARNING: epoch {epoch + 1} calibration failed: {exc}", flush=True)
                # Save in a staging directory so a failed write is not a complete baseline.
                tmp_dir = tempfile.mkdtemp(prefix=f".epoch_{epoch + 1:02d}_", dir=output_dir)
                try:
                    save_checkpoint(model, tok, out_cfg, tmp_dir)
                    with open(os.path.join(tmp_dir, "epoch_info.json"), "w") as f:
                        json.dump({"epoch": epoch + 1, "seed": seed, "training_loss": epoch_loss,
                                   "sigma": float(sigma), "training_seconds": epoch_seconds,
                                   "learning_rates": [g["lr"] for g in opt.param_groups],
                                   "calibration_status": calibration_status,
                                   "calibration_samples": len(calib_items),
                                   "temperature": out_cfg.get("temperature"),
                                   "temperature_by_options": out_cfg.get("temperature_by_options")}, f, indent=2)
                    if os.path.exists(epoch_dir):
                        raise FileExistsError(epoch_dir)
                    os.rename(tmp_dir, epoch_dir)
                finally:
                    if os.path.exists(tmp_dir):
                        shutil.rmtree(tmp_dir)
        finally:
            random.setstate(rng_python)
            np.random.set_state(rng_numpy)
            model.to(device).train()
        print(f"Saved epoch {epoch + 1} model: {epoch_dir} ({calibration_status})", flush=True)

        if args.save_every_epoch:
            # One latest resumable state; independent model exports above are never overwritten.
            tmp = state_path + ".tmp"
            torch.save({"epoch": epoch+1, "planned_epochs": epochs, "model": model.state_dict(),
                        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng_cpu": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all(), "rng_python": random.getstate(),
                        "rng_numpy": np.random.get_state()}, tmp)
            os.replace(tmp, state_path)
            print(f"Saved latest resumable state: epoch {epoch+1}", flush=True)

    # Return exported directories. Evaluation happens after training releases GPU memory.
    checkpoints = [os.path.join(output_dir, f"checkpoint_epoch_{e:02d}")
                   for e in range(1, epochs + 1)]
    checkpoints = [p for p in checkpoints if os.path.isfile(os.path.join(p, "model.safetensors"))]
    if not checkpoints:
        raise RuntimeError("No exported epoch models found")
    if os.path.exists(state_path) and not args.keep_training_state:
        os.remove(state_path)
    del opt, scaler, sched, model
    gc.collect()
    torch.cuda.empty_cache()
    return checkpoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--test", required=False)
    ap.add_argument("--labels", nargs="+", default=["bug", "enhancement", "question"], choices=list(DESCRIPTIONS))
    ap.add_argument("--out", default="runs/laya_issues_checkpoints")
    ap.add_argument("--model-id", default="convaiinnovations/laya")
    ap.add_argument("--title-col", default="title"); ap.add_argument("--body-col", default="body")
    ap.add_argument("--label-col", default="label"); ap.add_argument("--id-col", default="id")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--preprocess-chunk", type=int, default=500)
    ap.add_argument("--max-batches", type=int, default=0, help="diagnostic: stop after N batches")
    ap.add_argument("--resume", action="store_true", help="resume completed epoch from training_state.pt")
    ap.add_argument("--save-every-epoch", action="store_true", help="also save latest resumable optimizer state; model exports are automatic")
    ap.add_argument("--keep-training-state", action="store_true")
    ap.add_argument("--no-checkpointing", action="store_true", help="only if VRAM permits")
    ap.add_argument("--skip-eval", action="store_true", help="avoid expensive per-example test inference")
    ap.add_argument("--eval-every-epoch", action="store_true", help="evaluate all saved epoch models after training")
    ap.add_argument("--skip-calibration", action="store_true", help="skip per-epoch temperature fitting (inherits base config)")
    ap.add_argument("--eval-limit", type=int, default=0, help="evaluate first N test rows; 0=all")
    ap.add_argument("--micro-batch", type=int, default=8); ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--lr-encoder", type=float, default=2.5e-5); ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--sigma-start", type=float, default=0.4); ap.add_argument("--sigma-end", type=float, default=0.1)
    ap.add_argument("--calib-frac", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=1024); ap.add_argument("--head-max-len", type=int, default=256)
    ap.add_argument("--max-tokens-per-batch", type=int, default=4096)
    ap.add_argument("--smoke", action="store_true", help="check the row schema on 20 rows and stop")
    ap.add_argument("--zero-shot", action="store_true", help="evaluate the original checkpoint, no training")
    args = ap.parse_args()
    if args.resume:
        args.save_every_epoch = True
    if args.epochs < 1 or args.micro_batch < 1 or args.grad_accum < 1 or args.log_every < 1 or args.preprocess_chunk < 1:
        ap.error("epochs, micro-batch, grad-accum, log-every and preprocess-chunk must be positive")
    if "feature" in args.labels and "enhancement" in args.labels:
        ap.error("Use either feature or enhancement, not both identical criteria")
    if (args.zero_shot or not args.skip_eval) and not args.test:
        ap.error("--test is required unless --skip-eval is set")
    if not args.zero_shot and not args.train:
        ap.error("--train is required for training")

    if not args.zero_shot and not args.smoke and not args.resume:
        for seed in args.seeds:
            seed_dir = os.path.join(args.out, f"model_seed{seed}")
            if os.path.isdir(seed_dir) and os.listdir(seed_dir):
                ap.error(f"{seed_dir} is not empty; use a new --out to protect earlier baselines")

    from huggingface_hub import snapshot_download
    from laya.agent import _fix_tokenizer_config
    from transformers import AutoTokenizer
    if os.path.isdir(args.model_id):
     model_dir = os.path.abspath(args.model_id)
     print(f"Loading local model: {model_dir}", flush=True)
    else:
     model_dir = snapshot_download(args.model_id)
     print(f"Loading Hugging Face model: {model_dir}", flush=True)
    _fix_tokenizer_config(model_dir)
    os.makedirs(args.out, exist_ok=True)
    test_df = None
    if args.zero_shot or not args.skip_eval:
        test_df = load_df(args.test, args.labels, args)
        if args.eval_limit:
            test_df = test_df.head(args.eval_limit).copy()

    if args.zero_shot:
        evaluate(model_dir, test_df, args.labels, args, args.out, "zeroshot")
        return

    from laya.train import items_from_rows
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    cfg = json.load(open(os.path.join(model_dir, "rl_agent_config.json")))
    train_df = load_df(args.train, args.labels, args)
    print("train class counts:", train_df[args.label_col].value_counts().to_dict(), "| test:", len(test_df) if test_df is not None else "skipped", flush=True)

    # Build rows in small chunks so a second 80k-element list of dictionaries is never held.
    items, skipped = [], 0
    source_df = train_df.head(20) if args.smoke else train_df
    start = time.perf_counter()
    for offset in tqdm(range(0, len(source_df), args.preprocess_chunk), desc="Preprocessing"):
        rows = make_rows(source_df.iloc[offset:offset+args.preprocess_chunk], args.labels, args)
        part, bad = items_from_rows(tok, rows, args.max_len, args.head_max_len)
        items.extend(part)
        # Laya versions may return a diagnostics dictionary instead of a count.
        # Count omitted examples from input/output cardinality, and show diagnostics.
        skipped += max(0, len(rows) - len(part))
        if bad and isinstance(bad, dict) and offset == 0:
            print(f"Laya preprocessing diagnostics (first chunk): {str(bad)[:1000]}", flush=True)
        elif bad and not isinstance(bad, dict) and offset == 0:
            print(f"Laya preprocessing result (first chunk): {str(bad)[:1000]}", flush=True)
        del rows, part
    del train_df, source_df
    gc.collect()
    print(f"items_from_rows: {len(items)} items, skipped={skipped}, seconds={time.perf_counter()-start:.1f}", flush=True)
    if args.smoke:
        assert len(items) > 0 and not skipped, "Row schema rejected by laya."
        print("Smoke test OK: the row schema is accepted.")
        return
    if skipped:
        print(f"WARNING: {skipped} issues skipped by items_from_rows.")

    all_metrics = []
    for seed in args.seeds:
        ckpt = os.path.join(args.out, f"model_seed{seed}")
        checkpoints = train(items, model_dir, ckpt, args, seed)
        if not args.skip_eval and not args.max_batches:
            if args.eval_every_epoch:
                epoch_metrics = []
                for path in checkpoints:
                    epoch_num = int(os.path.basename(path).rsplit("_", 1)[1])
                    metrics = evaluate(path, test_df, args.labels, args, args.out,
                                       f"seed{seed}_epoch_{epoch_num:02d}")
                    with open(os.path.join(path, "epoch_info.json")) as f:
                        info = json.load(f)
                    epoch_metrics.append({"epoch": epoch_num, "training_loss": info["training_loss"],
                                          "sigma": info["sigma"], "calibration_status": info["calibration_status"],
                                          "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                                          "ece": metrics["ece"]})
                pd.DataFrame(epoch_metrics).to_csv(os.path.join(args.out, f"epoch_metrics_seed{seed}.csv"), index=False)
                all_metrics.append(metrics)  # final epoch only, for the across-seed summary
            else:
                all_metrics.append(evaluate(checkpoints[-1], test_df, args.labels, args, args.out, f"seed{seed}"))
    if all_metrics:
        f1 = [m["macro_f1"] for m in all_metrics]
        print(f"macro F1 over seeds {args.seeds}: mean={np.mean(f1):.4f} std={np.std(f1):.4f}")
    try:
        import transformers, laya
        json.dump({"laya": laya.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
                   "args": vars(args)}, open(os.path.join(args.out, "run_info.json"), "w"), indent=2)
    except Exception:
        pass


if __name__ == "__main__":
    main()

