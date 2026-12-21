#!/usr/bin/env python3
"""Carve the committed evaluation subset out of the full FLEURS test split.

    python scripts/make_subset.py --full data/manifest_full_test.tsv --n 120

Takes a seeded, duration-stratified sample so the subset is short enough to
commit (a few tens of MB) while keeping the long-utterance tail that makes WER
interesting. Audio is re-encoded to 16 kHz mono signed 16-bit PCM: the FLEURS
originals are IEEE float, twice the size, and no ASR model here wants float.

Deterministic: same seed, same subset, same order.
"""

import argparse
import csv
import os
import random
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261221


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default=os.path.join(REPO_ROOT, "data", "manifest_full_test.tsv"))
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out-manifest", default=os.path.join(REPO_ROOT, "data", "manifest.tsv"))
    ap.add_argument("--audio-dir", default=os.path.join(REPO_ROOT, "data", "audio"))
    args = ap.parse_args()

    with open(args.full, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit("empty full manifest")

    # Stratify by duration quartile so the sample is not all one length.
    rows.sort(key=lambda r: float(r["duration_s"]))
    k = len(rows)
    quartiles = [rows[i * k // 4:(i + 1) * k // 4] for i in range(4)]
    rng = random.Random(SEED)
    picked = []
    for q in quartiles:
        q = list(q)
        rng.shuffle(q)
        picked.extend(q[: args.n // 4])
    remainder = [r for r in rows if r not in picked]
    rng.shuffle(remainder)
    picked.extend(remainder[: args.n - len(picked)])
    picked.sort(key=lambda r: r["id"])

    os.makedirs(args.audio_dir, exist_ok=True)
    out_rows = []
    for r in picked:
        src = r["wav"] if os.path.isabs(r["wav"]) else os.path.join(REPO_ROOT, r["wav"])
        dst = os.path.join(args.audio_dir, r["id"] + ".wav")
        if not os.path.exists(dst):
            subprocess.run(
                ["ffmpeg", "-v", "quiet", "-y", "-i", src, "-ac", "1", "-ar", "16000",
                 "-sample_fmt", "s16", dst], check=True)
        dur = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", dst], capture_output=True, text=True).stdout.strip()
        out_rows.append({
            "id": r["id"],
            "wav": os.path.relpath(dst, REPO_ROOT),
            "text": r["text"],
            "duration_s": "%.2f" % float(dur),
        })

    with open(args.out_manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "wav", "text", "duration_s"], delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)

    total = sum(float(r["duration_s"]) for r in out_rows)
    size = sum(os.path.getsize(os.path.join(REPO_ROOT, r["wav"])) for r in out_rows)
    print("wrote %s: %d utterances, %.1f min audio, %.1f MB" % (
        args.out_manifest, len(out_rows), total / 60, size / 1e6), file=sys.stderr)


if __name__ == "__main__":
    main()
