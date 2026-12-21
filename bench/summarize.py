"""Turn per-file result rows into the corpus-level table.

    python -m bench.summarize results/*.jsonl

Reads every `<run>.jsonl` (and the `<run>.meta.json` beside it) and prints a
markdown table, also writing results/summary.csv. Corpus-level means the
errors are summed and divided by the summed reference length, so a 3-word
utterance cannot outvote a 40-word one.
"""

import argparse
import csv
import glob
import json
import os

from .metrics import corpus_cer, corpus_wer
from .normalize import normalize


def load_run(jsonl_path):
    rows = []
    with open(jsonl_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    meta_path = jsonl_path[: -len(".jsonl")] + ".meta.json"
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
    return rows, meta


def score(rows, profile):
    """Re-score a run under a normalisation profile from the stored raw text."""
    word_pairs, char_pairs = [], []
    for r in rows:
        ref = normalize(r["ref_raw"], profile)
        hyp = normalize(r["hyp_raw"], profile)
        word_pairs.append((ref.split(), hyp.split()))
        char_pairs.append((ref, hyp))
    w = corpus_wer(word_pairs)
    c = corpus_cer(char_pairs)
    out = dict(w)
    out["cer"] = c["cer"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args(argv)

    paths = []
    for p in args.jsonl:
        paths.extend(sorted(glob.glob(p)))
    if not paths:
        raise SystemExit("no result files matched")

    records = []
    for p in paths:
        rows, meta = load_run(p)
        ident = meta.get("identity", {})
        ar = score(rows, "ar")
        raw = score(rows, "identity")
        records.append({
            "run": os.path.basename(p)[: -len(".jsonl")],
            "label": meta.get("label", os.path.basename(p)),
            "engine": ident.get("engine"),
            "engine_version": ident.get("engine_version"),
            "runtime": ident.get("runtime"),
            "model": ident.get("model_id"),
            "model_sha_head16": ident.get("model_sha256_head16"),
            "compute_type": ident.get("compute_type"),
            "beam_size": ident.get("beam_size"),
            "n": len(rows),
            "audio_s": meta.get("audio_seconds"),
            "rtf": meta.get("realtime_factor"),
            "wer_ar": ar["wer"], "cer_ar": ar["cer"],
            "S": ar["S"], "D": ar["D"], "I": ar["I"], "ref_words": ar["ref_len"],
            "wer_raw": raw["wer"], "cer_raw": raw["cer"],
        })

    records.sort(key=lambda r: r["wer_ar"])
    fields = list(records[0].keys())
    csv_path = args.csv or "results/summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    print("| model | engine | WER (ar) | CER (ar) | WER (raw) | S/D/I | n | xRT |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in records:
        print("| `%s` | %s %s | **%.1f%%** | %.1f%% | %.1f%% | %d/%d/%d | %d | %.1fx |" % (
            r["model"], r["engine"], r["engine_version"] or "",
            100 * r["wer_ar"], 100 * r["cer_ar"], 100 * r["wer_raw"],
            r["S"], r["D"], r["I"], r["n"], r["rtf"] or 0))
    print()
    print("wrote %s" % csv_path)


if __name__ == "__main__":
    main()
