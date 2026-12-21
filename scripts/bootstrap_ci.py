#!/usr/bin/env python3
"""Bootstrap confidence intervals for WER, and a paired test between two runs.

    python scripts/bootstrap_ci.py results/fw-small.jsonl results/fw-base.jsonl ...

Resamples utterances with replacement (2000 draws, seed 7) and reports the
2.5th/97.5th percentile of corpus-level WER. With two or more runs it also
reports the paired WER difference between the first run and each other one:
paired, because the same utterances are scored, so the per-utterance difference
is the right unit to resample. A CI on the difference that includes 0 means the
two models are not distinguishable on this many utterances.

This is the analysis the README quotes; it is deliberately separate from
summarize.py so the headline table stays a plain measurement.
"""

import json
import random
import sys

B = 2000
SEED = 7


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def wer_of(rows):
    err = sum(r["S"] + r["D"] + r["I"] for r in rows)
    ref = sum(r["ref_words"] for r in rows)
    return err / ref


def per_utt(rows):
    return [(r["S"] + r["D"] + r["I"]) / r["ref_words"] for r in rows]


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def main(paths):
    runs = {p: load(p) for p in paths}
    rng = random.Random(SEED)
    for p, rows in runs.items():
        draws = sorted(wer_of([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(B))
        print("%-32s WER %.3f  95%% CI [%.3f, %.3f]  n=%d"
              % (p, wer_of(rows), pct(draws, .025), pct(draws, .975), len(rows)))

    base_path = paths[0]
    base = per_utt(runs[base_path])
    for other in paths[1:]:
        other_vals = per_utt(runs[other])
        diffs = [a - b for a, b in zip(other_vals, base)]
        draws = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs)
                       for _ in range(B))
        lo, hi = pct(draws, .025), pct(draws, .975)
        verdict = "excludes 0" if lo > 0 or hi < 0 else "INCLUDES 0 (not separable)"
        print("%s - %s = %+.3f  95%% CI [%+.3f, %+.3f]  %s"
              % (other, base_path, sum(diffs) / len(diffs), lo, hi, verdict))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
