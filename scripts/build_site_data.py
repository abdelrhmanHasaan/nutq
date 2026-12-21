#!/usr/bin/env python3
"""Build docs/data.js for the static page from the committed result rows.

    python scripts/build_site_data.py

Reads results/*.jsonl and the per-run .meta.json, and writes one JSON blob the
page loads with a <script> tag, so the page works from disk and from GitHub
Pages with no server and no build step.

Each hypothesis token gets a flag from the same Levenshtein backtrace the
scorer uses (bench/metrics.py): 0 matched, 1 substitution, 2 insertion. The
number of flagged tokens therefore equals S + I for that clip, which is what
the page shows next to it.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.metrics import _edit_ops  # noqa: E402  (same alignment the scorer uses)

MODELS = [("fw-small", "whisper-small", "faster-whisper 1.2.1"),
          ("fw-base", "whisper-base", "faster-whisper 1.2.1"),
          ("fw-tiny", "whisper-tiny", "faster-whisper 1.2.1"),
          ("vosk-small-ar", "vosk-small-ar", "vosk 0.3.45")]


def flags(ref, hyp):
    """Per-hypothesis-token flags, using the scorer's own backtrace order."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = dp[i-1][j-1] if ref[i-1] == hyp[j-1] else 1 + min(dp[i-1][j-1], dp[i-1][j], dp[i][j-1])
    out = [0] * m
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1] and dp[i][j] == dp[i-1][j-1]:
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            out[j-1] = 1; i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            i -= 1
        else:
            out[j-1] = 2; j -= 1
    return "".join(str(f) for f in out)


def main():
    runs = {}
    for key, _, _ in MODELS:
        rows = [json.loads(l) for l in open(ROOT/"results"/("%s.jsonl" % key), encoding="utf-8") if l.strip()]
        runs[key] = {r["id"]: r for r in rows}
        meta = json.load(open(ROOT/"results"/("%s.meta.json" % key), encoding="utf-8"))
        s = sum(r["S"] for r in rows); d = sum(r["D"] for r in rows); i = sum(r["I"] for r in rows)
        w = sum(r["ref_words"] for r in rows)
        print("%-14s WER %5.1f%%  S %4d D %4d I %4d  xRT %5.2f" % (key, 100*(s+d+i)/w, s, d, i, meta["realtime_factor"]))

    clips, checked = [], 0
    for cid in sorted(runs["fw-small"]):
        base = runs["fw-small"][cid]
        entry = {"id": cid, "dur": base["duration_s"], "ref": base["ref"], "m": {}}
        for key, _, _ in MODELS:
            r = runs[key][cid]
            hyp = r["hyp"].split()
            f = flags(r["ref"].split(), hyp)
            if sum(1 for c in f if c != "0") != r["S"] + r["I"]:
                raise SystemExit("flag count disagrees with S+I on %s/%s" % (key, cid))
            checked += 1
            entry["m"][key] = {"hyp": r["hyp"], "f": f, "wer": round(r["wer"], 3),
                               "S": r["S"], "D": r["D"], "I": r["I"], "w": r["ref_words"]}
        clips.append(entry)

    out = {"models": [{"key": k, "label": l, "engine": e} for k, l, e in MODELS], "clips": clips}
    (ROOT/"docs"/"data.js").write_text("window.NUTQ = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("checked %d rows, wrote docs/data.js (%d clips)" % (checked, len(clips)))


if __name__ == "__main__":
    main()
