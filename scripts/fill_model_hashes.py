"""One-off: fill the model weight hashes into the committed .meta.json files.

The three faster-whisper runs were written before bench/engines.py resolved the
Hugging Face hub cache layout, so their model_sha256_head16 came out null. This
rewrites that field (and adds the snapshot revision) from the weights that are
still on disk, and re-hashes the Vosk acoustic model the same way so all four
rows use one definition.

Definition, now stated in engines.py and in the README: the first 16 hex
characters of the SHA-256 of the whole weights file.
"""

import hashlib
import json
import os

SNAPS = {
    "fw-tiny": ("Systran/faster-whisper-tiny",
                "/tmp/models/models--Systran--faster-whisper-tiny/snapshots/"
                "d90ca5fe260221311c53c58e660288d3deb8d356"),
    "fw-base": ("Systran/faster-whisper-base",
                "/tmp/models/models--Systran--faster-whisper-base/snapshots/"
                "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"),
    "fw-small": ("Systran/faster-whisper-small",
                 "/tmp/models/models--Systran--faster-whisper-small/snapshots/"
                 "536b0662742c02347bc0e980a01041f333bce120"),
}
VOSK_MDL = "/tmp/models/vosk-model-small-ar-0.3/am/final.mdl"


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    for run, (repo, snap) in SNAPS.items():
        path = os.path.join(snap, "model.bin")
        if not os.path.exists(path):
            raise SystemExit("missing weights for %s at %s" % (run, path))
        meta_path = "results/%s.meta.json" % run
        meta = json.load(open(meta_path, encoding="utf-8"))
        meta["identity"]["model_id"] = repo
        meta["identity"]["model_sha256_head16"] = sha16(path)
        meta["identity"]["model_revision"] = os.path.basename(snap)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        print("%-9s %s %s" % (run, meta["identity"]["model_sha256_head16"],
                              meta["identity"]["model_revision"]))

    meta_path = "results/vosk-small-ar.meta.json"
    meta = json.load(open(meta_path, encoding="utf-8"))
    meta["identity"]["model_sha256_head16"] = sha16(VOSK_MDL)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("%-9s %s" % ("vosk", meta["identity"]["model_sha256_head16"]))


if __name__ == "__main__":
    main()
