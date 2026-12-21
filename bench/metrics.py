"""WER / CER with an explicit substitution-deletion-insertion breakdown.

Word error rate is (S + D + I) / N where N is the number of reference tokens.
CER is the same edit distance computed over characters of the normalised
strings with whitespace removed. Both are corpus-level (sum of errors over sum
of reference units), not an average of per-file rates: averaging per-file rates
lets three-word utterances dominate the mean.
"""


def _edit_ops(ref, hyp):
    """Levenshtein with backtrace. Returns (S, D, I, distance)."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = cost of aligning ref[:i] with hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])

    s = d = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            s += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, d, ins, s + d + ins


def wer(ref_tokens, hyp_tokens):
    s, d, i, dist = _edit_ops(list(ref_tokens), list(hyp_tokens))
    n = len(ref_tokens)
    return {
        "S": s, "D": d, "I": i, "errors": dist, "ref_len": n,
        "wer": (dist / n) if n else float("nan"),
    }


def cer(ref_text, hyp_text):
    ref = "".join(ref_text.split())
    hyp = "".join(hyp_text.split())
    s, d, i, dist = _edit_ops(list(ref), list(hyp))
    n = len(ref)
    return {
        "S": s, "D": d, "I": i, "errors": dist, "ref_len": n,
        "cer": (dist / n) if n else float("nan"),
    }


def corpus_wer(pairs):
    """pairs: iterable of (ref_tokens, hyp_tokens). Corpus-level WER."""
    err = tot = 0
    S = D = I = 0
    for ref, hyp in pairs:
        r = wer(ref, hyp)
        err += r["errors"]
        tot += r["ref_len"]
        S += r["S"]; D += r["D"]; I += r["I"]
    return {"wer": err / tot if tot else float("nan"), "errors": err,
            "ref_len": tot, "S": S, "D": D, "I": I}


def corpus_cer(pairs):
    err = tot = 0
    S = D = I = 0
    for ref, hyp in pairs:
        r = cer(ref, hyp)
        err += r["errors"]
        tot += r["ref_len"]
        S += r["S"]; D += r["D"]; I += r["I"]
    return {"cer": err / tot if tot else float("nan"), "errors": err,
            "ref_len": tot, "S": S, "D": D, "I": I}
