"""Run one model over the manifest and write per-file results.

    python -m bench.run --engine faster-whisper --model small --out results/fw-small.jsonl

Each run writes two files:

    <out>.jsonl       one row per utterance: reference, hypothesis, errors
    <out>.meta.json   model identity, versions, environment, timings

Nothing is averaged here. Per-file rows are the record; bench.summarize turns
them into corpus-level numbers, so the aggregate can be recomputed without
re-running the model.
"""

import argparse
import csv
import json
import os
import sys
import time

from . import engines
from .metrics import cer, wer
from .normalize import normalize

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit("empty manifest: %s" % path)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "manifest.tsv"))
    ap.add_argument("--engine", required=True, help="faster-whisper | vosk")
    ap.add_argument("--model", required=True, help="model size, HF repo id, or local model dir")
    ap.add_argument("--out", required=True, help="output prefix, e.g. results/fw-small")
    ap.add_argument("--norm", default="ar", choices=["ar", "identity"])
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--cpu-threads", type=int, default=1)
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="first N utterances only (debug)")
    ap.add_argument("--label", default=None, help="short name for the results table")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already in <out>.jsonl and continue from there")
    args = ap.parse_args(argv)

    rows = read_manifest(args.manifest)
    if args.limit:
        rows = rows[: args.limit]

    out_jsonl = args.out + ".jsonl"
    done = set()
    if args.resume and os.path.exists(out_jsonl):
        with open(out_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["id"])
        rows = [r for r in rows if r["id"] not in done]
        if not rows:
            print("nothing to do: %s already complete" % out_jsonl, file=sys.stderr)
            return

    engine = engines.build(
        args.engine,
        args.model,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
        beam_size=args.beam_size,
    )
    t_load = time.time()
    identity = engine.load()
    load_seconds = time.time() - t_load

    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)

    # Resume-aware accumulation: a long run can be interrupted and continued.
    audio_seconds = 0.0
    infer_seconds = 0.0
    n = len(done)
    if args.resume and done:
        with open(out_jsonl, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    prev = json.loads(line)
                    audio_seconds += prev.get("duration_s") or 0.0
                    infer_seconds += prev.get("latency_s") or 0.0

    mode = "a" if (args.resume and done) else "w"
    with open(out_jsonl, mode, encoding="utf-8") as fh:
        for i, row in enumerate(rows, 1):
            wav = row["wav"]
            if not os.path.isabs(wav):
                wav = os.path.join(REPO_ROOT, wav)
            ref_raw = row["text"].strip()
            dur = float(row["duration_s"]) if row.get("duration_s") else None

            t0 = time.time()
            hyp_raw = engine.transcribe(wav)
            latency = time.time() - t0

            ref_n = normalize(ref_raw, args.norm)
            hyp_n = normalize(hyp_raw, args.norm)
            w = wer(ref_n.split(), hyp_n.split())
            c = cer(ref_n, hyp_n)

            audio_seconds += dur or 0.0
            infer_seconds += latency
            n += 1
            fh.write(json.dumps({
                "id": row["id"],
                "wav": os.path.relpath(wav, REPO_ROOT),
                "duration_s": dur,
                "ref_raw": ref_raw,
                "hyp_raw": hyp_raw,
                "ref": ref_n,
                "hyp": hyp_n,
                "wer": w["wer"], "cer": c["cer"],
                "S": w["S"], "D": w["D"], "I": w["I"],
                "ref_words": w["ref_len"], "ref_chars": c["ref_len"],
                "latency_s": round(latency, 3),
            }, ensure_ascii=False) + "\n")
            fh.flush()
            print("[%d/%d] %s wer=%.3f %.1fs" % (i, len(rows), row["id"], w["wer"], latency),
                  file=sys.stderr)

    meta = {
        "label": args.label or args.out,
        "identity": identity,
        "norm_profile": args.norm,
        "manifest": os.path.relpath(args.manifest, REPO_ROOT),
        "utterances": n,
        "audio_seconds": round(audio_seconds, 2),
        "inference_seconds": round(infer_seconds, 2),
        "load_seconds": round(load_seconds, 2),
        "realtime_factor": round(audio_seconds / infer_seconds, 2) if infer_seconds else None,
        "env": engines.env_fingerprint(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("wrote %s (%d utterances)" % (out_jsonl, n), file=sys.stderr)


if __name__ == "__main__":
    main()
