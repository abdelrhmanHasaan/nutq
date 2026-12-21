#!/usr/bin/env python3
"""Fetch FLEURS ar_eg (Egyptian Arabic) and build a full-test manifest.

    python scripts/fetch_fleurs.py --split test

Downloads from the Hugging Face mirror of google/fleurs, extracts, deletes the
archive, and writes data/manifest_full_<split>.tsv. The shipped, committed
subset in data/ was carved out of this by scripts/make_subset.py.

Licence: FLEURS is released under CC-BY-4.0. Attribution text is in
data/ATTRIBUTION.md and is reproduced in the README.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tarfile

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/{cfg}"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, **kw):
    print("+", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="ar_eg")
    ap.add_argument("--split", default="test", choices=["test", "dev", "train"])
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data", "raw"))
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, "%s.tsv" % args.split)
    tar_path = os.path.join(out_dir, "audio_%s.tar.gz" % args.split)
    audio_dir = os.path.join(out_dir, args.split)

    if not os.path.exists(tsv_path):
        sh(["curl", "-sL", "-o", tsv_path, BASE.format(cfg=args.config) + "/%s.tsv" % args.split])
    if not os.path.isdir(audio_dir):
        if not os.path.exists(tar_path):
            sh(["curl", "-sL", "-o", tar_path,
                BASE.format(cfg=args.config) + "/audio/%s.tar.gz" % args.split])
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(out_dir)
        if not args.keep_archive:
            os.remove(tar_path)          # the archive is ~3x the extracted size

    manifest = os.path.join(REPO_ROOT, "data", "manifest_full_%s.tsv" % args.split)
    rows = list(csv.reader(open(tsv_path, encoding="utf-8"), delimiter="\t"))
    n = 0
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "wav", "text", "duration_s"])
        for r in rows:
            fid, text = r[1].strip(), r[2].strip()
            wav = os.path.join(audio_dir, fid)
            if not os.path.exists(wav):
                print("missing audio for %s" % fid, file=sys.stderr)
                continue
            dur = subprocess.run(
                ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                 "-of", "csv=p=0", wav],
                capture_output=True, text=True).stdout.strip()
            w.writerow([fid.replace(".wav", ""), os.path.relpath(wav, REPO_ROOT), text, dur])
            n += 1
    print("wrote %s (%d utterances)" % (manifest, n))


if __name__ == "__main__":
    main()
