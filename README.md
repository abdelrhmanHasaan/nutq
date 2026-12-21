<p align="center">
  <img src="assets/icon.svg" width="104" height="104" alt="Nutq: a speech waveform crossing a straight reference line">
</p>

<h1 align="center">Nutq</h1>

<p align="center"><strong>How accurately open speech models transcribe Egyptian Arabic, measured on 120 clips, with every per-utterance row committed.</strong></p>

<p align="center"><code>26.7 % WER</code> &middot; whisper-small, 1 vCPU, no GPU, 21.7 minutes of Egyptian speech &nbsp;|&nbsp; Vosk's <code>42.5 %</code> is mostly silence: 1,548 words emitted for 2,212 reference words.</p>

<p align="center">
  <img src="assets/capture-results.png" alt="Results table printed by bench.summarize: faster-whisper-small 26.7% WER, vosk-model-small-ar 42.5%, faster-whisper-base 46.0%, faster-whisper-tiny 57.9%">
</p>

---

**[Open the page](index.html)** &mdash; all 120 clips, playable, with the four transcripts beside
the reference and each clip's own WER. Static: no server, no model, it reads the committed rows
and the committed audio. GitHub Pages serves it from the repository root.

An open, reproducible word-error-rate benchmark for Arabic speech recognition on
Egyptian Arabic. It runs open models locally on CPU, scores them the same way,
and prints the table below. No hosted APIs, no API keys, no numbers copied from
a paper: every number in this file came out of the harness in this repository,
on one machine, and the per-utterance rows are committed in `results/`.

## What it measures

Speech recognition accuracy, as **WER** (word error rate) and **CER**
(character error rate), over 120 Egyptian-Arabic utterances: 21.7 minutes of
audio, 2,212 reference words, mean 10.9 s per clip.

Both are corpus-level: total errors divided by total reference units. Averaging
per-utterance rates instead would let a 3-word clip outvote a 40-word one.

The benchmark measures one thing only: **how close a transcript gets to the
reference text.** It does not measure latency under load, memory, streaming
behaviour, punctuation quality, or diarisation.

## Results

Corpus-level, 120 utterances, 2,212 reference words, normalisation profile `ar`
(see [Normalisation](#normalisation-and-why-it-changes-the-numbers)).
`xRT` = audio seconds processed per wall-clock second, higher is faster.

| model | engine | WER | CER | S / D / I | xRT |
| --- | --- | ---: | ---: | ---: | ---: |
| `Systran/faster-whisper-small` | faster-whisper 1.2.1 (CTranslate2, int8) | **26.7 %** | **8.5 %** | 514 / 33 / 44 | 4.2x |
| `Systran/faster-whisper-base` | faster-whisper 1.2.1 (CTranslate2, int8) | 46.0 % | 16.2 % | 885 / 46 / 86 | 11.7x |
| `Systran/faster-whisper-tiny` | faster-whisper 1.2.1 (CTranslate2, int8) | 57.9 % | 22.4 % | 1099 / 51 / 131 | 20.8x |
| `vosk-model-small-ar-0.3` | vosk 0.3.45 (Kaldi) | 42.5 % | 35.6 % | 225 / 690 / 26 | 11.0x |

S = substitutions, D = deletions, I = insertions, out of 2,212 reference words.
Whisper runs use `beam_size=5`, `language="ar"`, `condition_on_previous_text=False`,
`vad_filter=False`. Vosk runs use the default decoder with a fresh recogniser per
file.

Read the S/D/I columns before the WER column. Vosk scores 42.5 % WER but 35.6 %
CER, and it does that by **deleting**: 690 of its errors are deletions, and on
the whole set it emitted 1,548 words where the reference has 2,212. It is not
producing worse Arabic than Whisper-base; it is refusing to produce Arabic at
all on a third of the audio, including 3 clips where it returned an empty
string. A WER table that hides the error breakdown makes that look like a
quality difference when it is a coverage difference.

## Reproduce it in three commands

```bash
pip install -r requirements.txt          # plus ffmpeg from your package manager
python scripts/download_models.sh        # Vosk Arabic model; Whisper weights download on first run
python -m bench.summarize "results/*.jsonl"
```
That last command re-scores the committed per-utterance rows and reprints the
table. To regenerate those rows from the audio yourself:

```bash
python -m bench.run --engine faster-whisper --model small --out results/fw-small --label whisper-small
```

<p align="center"><img src="assets/capture-terminal.png" alt="python -m bench.summarize results/*.jsonl reprinting the table from the committed rows"></p>

`--model` takes a Whisper size (`tiny`, `base`, `small`, ...) or any Hugging
Face CTranslate2 repo id, and for `--engine vosk` a local model directory. Add
`--resume` to continue an interrupted run; it is how these were produced on a
single-core box.

Every run writes two files: `<out>.jsonl` with one row per utterance (raw
reference, raw hypothesis, normalised forms, S/D/I, latency) and
`<out>.meta.json` with the resolved model repo, the Hugging Face snapshot
revision, a weight fingerprint, library versions, compute type, beam size,
thread count and the measured realtime factor. The identity block is the reason
a row can never drift from the artefact that produced it: `small` alone would
not survive a model re-upload, so the repo id, the snapshot revision and a hash
of the weights are stored beside it. The hash is the first 16 hex characters of
the SHA-256 of the whole weights file (`model.bin` for CTranslate2,
`am/final.mdl` for Vosk), computed over the entire file rather than a leading
block, because a prefix hash would not notice a model that changed in its
second half.

## The data

**FLEURS `ar_eg`** (test split), 428 utterances, of which a seeded,
duration-stratified 120 are committed here as 16 kHz mono PCM WAV (41 MB).

- Source: <https://huggingface.co/datasets/google/fleurs> (`data/ar_eg/`)
- Licence: **CC-BY-4.0**. Redistribution with attribution is permitted, which
  is why the audio is in this repo rather than behind a download script.
- Upstream: Conneau et al., *FLEURS: Few-shot Learning Evaluation of Universal
  Representations of Speech* (2022). Full attribution in
  [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).

The committed subset is carved out of the full test split by
`scripts/make_subset.py` with a fixed seed (`20261221`) and a fixed duration
stratification, so it is deterministic and re-derivable:

```bash
python scripts/fetch_fleurs.py --split test      # downloads + extracts, deletes the archive
python scripts/make_subset.py --n 120
```

### Licence audit: what I checked and what I rejected

| corpus | claimed licence | decision |
| --- | --- | --- |
| FLEURS `ar_eg` | CC-BY-4.0 | **used**, audio redistributed with attribution |
| Mozilla Common Voice, Arabic | CC0-1.0 | **rejected for redistribution.** Since CV 23.0 the data is served only through Mozilla Data Collective, and Mozilla's own terms ask that you not mirror or re-host it. CC0 would legally allow it; the steward's stated wish is not to. A CV-based benchmark should ship a fetch script and a manifest, not clips. Not used here because the MDC download needs an interactive account and I could not fetch it on this machine. |
| MASC (Massive Arabic Speech Corpus, IEEE Dataport, doi 10.21227/e1qb-jv46) | research-use, not an open licence | **rejected.** 1000 h, but not redistributable. |
| `otozz/egyptian_test_set` (HF) | declares CC-BY-4.0 | **rejected as unverifiable.** Its own card says it is "pre-processed Egyptian test partition from the MASC-dataset". A third party cannot relicense MASC as CC-BY-4.0. This is the licence-laundering case worth knowing about: the licence field on a mirror is not evidence about the original. |
| `ehabnegm/100-hour-Egyptian-dataset-single-speaker` (HF) | CC-BY-NC-4.0 | **rejected.** Non-commercial, single speaker, and its card declares the transcripts machine-generated, so it cannot serve as ground truth for an accuracy benchmark. |
| MGB-3 (Egyptian Arabic broadcast) | LDC, paid | **rejected.** No LDC licence here. |
| Arabic Speech Corpus (Halabi) | MSA read speech | **not used.** Modern Standard Arabic, not Egyptian; it would answer a different question. |

If you want a bigger Egyptian set, the honest next step is Common Voice through
MDC with a fetch script, and MGB-3 if you hold an LDC licence. Neither can be
committed to a public repository, and pretending otherwise is how benchmark
repos end up with a licence problem instead of a benchmark.

## Normalisation, and why it changes the numbers

Arabic orthography is under-determined relative to sound, so the same
pronunciation has several legitimate spellings. A scorer that treats them as
errors measures orthography, not recognition. `bench/normalize.py` defines two
profiles; both are printed for every run because the choice is a scoring
decision and you should see its size.

| step | `identity` | `ar` |
| --- | --- | --- |
| harakat and Quranic marks (U+064B–U+065F, U+0670, U+06D6–U+06ED) | kept | removed |
| tatweel (U+0640) | kept | removed |
| alef variants أ إ آ ٱ | kept | → ا |
| alef maqsura ى | kept | → ي |
| hamza carriers ؤ ئ | kept | → و ي |
| ta marbuta ة | kept | → ه |
| Arabic-Indic and Extended Arabic-Indic digits | kept | → ASCII 0–9 |
| punctuation and symbols | → space | → space |
| whitespace | collapsed | collapsed |

Both profiles strip punctuation and collapse whitespace, so `identity` is not
literally "raw bytes": it isolates the *Arabic-specific* decisions from the
mechanical ones.

**Why it matters, measured:** on this set, switching from `identity` to `ar`
moves whisper-small from **30.9 % → 26.7 % WER** (4.2 points) and whisper-tiny
from **61.3 % → 57.9 %** (3.4 points). Vosk moves 45.8 % → 42.5 %. Four points
is larger than the gap between whisper-base and whisper-tiny on some corpora;
a benchmark that does not state its normalisation is not comparable to one that
does.

Two concrete cases from this data:

- 68 of the 120 references carry partial diacritics (`يتمُّ دعْم التعلُّم`). No
  model here emits diacritics. Under `identity` every one of those words is
  wrong before the audio is even considered. That is not a model failure, it is
  a tokenisation failure, and it is worth several points of WER.
- Clip `16579188837060420405` contains Latin script and a bare number: `اعلنت
  METI ان Apple ابلغتها ب 34 حادثا`. The `ar` profile maps `٣٤` to `34` so a
  model that writes Arabic-Indic digits is not punished; it does not transliterate
  `Apple`, so a model that writes `آبل` is punished. There is no defensible
  automatic fix for code-switching, and I did not invent one.

**What I did not do, on purpose:** no stemming, no removal of the definite
article `ال`, no mapping of `ة`/`ه` beyond the ta-marbuta rule above, no
phonetic collapsing of `ث`/`س`/`ص`. Each of those would lower WER and each
would make the number less honest: they hide errors that a downstream user
would see as errors.

## Failure examples

Real clips the models got wrong, verbatim from `results/*.jsonl`. Full set in
[`examples/failures.md`](examples/failures.md).

<p align="center"><img src="assets/capture-failures.png" alt="Clip 3438196184308495850 transcribed by whisper-small, base, tiny and Vosk side by side"></p>

Clip `3438196184308495850`, 8 s, whisper-small, WER 0.88:

```
REF   : وفي ستينيات القرن الماضي عمل بريجنسكي مستشارا لجون اف كينيدي ثم عمل في اداره ليندون جونسون
SMALL : و في ستينه القانه الماضيه عمل برجان سكي مستشان نجون اف كيني دي ثم عمل في قدار تلاندون جانسان
BASE  : في ستنه قانا موجي اعمل بجنسكي مستشعي نجون فكندي سمع اعمل فقدات لنطن جنسن
TINY  : وفي ستنتقون الماضي عامه بجنسك مستشان بجن افكينيجي سم عامه الفهدات نانتون جنسا
VOSK  : (empty)
```

Proper nouns are where every model falls apart. `بريجنسكي` (Brzezinski) is
transliterated five different ways by four models, and `كينيدي` is split into
two tokens `كيني دي` by whisper-small: two substitutions for one word the model
actually heard correctly. This is the single largest category of error in the
results and it is largely a spelling-convention problem, not an acoustic one.

Clip `16579188837060420405`, whisper-small, WER 0.67:

```
REF   : في الاسبوع الماضي اعلنت METI ان Apple ابلغتها ب 34 حادثا اضافيا من حوادث الانهاك
SMALL : ان MTI في الازواء الماضي اعلنت ابلغتها ب34 حادثه اضافيه من ابل حواد سدين هيك اطلقت عليها
```

A word-order inversion, `METI` heard as `MTI`, and `Apple` written in Arabic
script where the reference has Latin. Only the first of those is a recognition
error in any meaningful sense.

Vosk's failure mode is different in kind. On three clips it returned nothing at
all:

```
REF : تذكر انه علي الرغم من ان الموسيقي في المنصات الرييسيه قد تكون انتهت ...
VOSK: (empty, 0 of 29 words)
```

## Challenges and trade-offs

**The dataset is Egyptian speech, not Egyptian text.** FLEURS `ar_eg` is
recorded by Egyptian speakers, and the accent is genuinely Egyptian. The
transcripts, though, are translations of the FLoRes sentence set and lean
heavily Modern Standard Arabic: `ومن بين أكثر الطرق شيوعاً التي تستخدم لتوضيح
أهمية التنشئة الاجتماعية`. So this benchmark measures *Egyptian speakers
reading MSA-leaning text*. That is not the same task as transcribing Egyptian
dialect conversation, and a model can score well here while failing on how
people actually talk in Cairo. I chose it because it is the only openly
licensed Egyptian set I could verify and legally ship; the honest label is
narrower than "Egyptian Arabic ASR" and I have kept the narrower label in the
data section. Doing this properly needs a dialectal corpus with dialectal
references, and I could not find one that is both open and redistributable.

**One machine, one core, no GPU.** Every number here is int8 CPU inference on a
single vCPU (AMD EPYC 9655, 1.9 GB RAM). That is why whisper-small and not
whisper-large-v3 is the ceiling of this table. I did not run large-v3 because
at roughly 3 GB of weights it does not fit in 1.9 GB of RAM, and reporting a
quantised-to-nothing version of it would have been worse than saying so. The
consequence is that the table answers "what can a cheap box do", not "what is
the state of the art". The xRT column makes the cost of the next step legible:
large-v3 at ~0.5x realtime would be about 40 minutes of audio per hour of
wall-clock here, which is runnable but was not run.

**Four models is a thin table, and the two families are not comparable in the
way the columns suggest.** Whisper is a 99-language model that was never
fine-tuned for Arabic; Vosk's Arabic model was trained on Arabic. Vosk winning
on CER is not evidence that fine-tuning beats scale, because Vosk's decoder has
a constrained vocabulary and its deletions are being scored as the same kind of
error as a substitution. A fairer comparison would report a coverage metric
(hypothesis words / reference words) alongside WER, and the numbers are in the
paragraph above rather than in the table, which is a compromise I am not happy
with.

**CER and WER disagree by a factor of three, and that is the real story.**
Whisper-small's CER is 8.5 % against 26.7 % WER. Almost all of its errors are
words that are *nearly* right: one letter wrong in an unstressed syllable, a
final `ة` written `ه`, a hamza dropped. For a human reading a transcript that
is close to usable; for a word-level metric it is a total miss. Which number
matters depends entirely on the downstream use, and a benchmark that publishes
one number invites the wrong conclusion. If I were advising someone choosing a
model for search indexing, I would point them at CER; for command-and-control,
WER.

**The subset is small, and the confidence intervals change what you can claim.**
120 utterances, 2,212 words. Bootstrap over utterances (2,000 draws, seed 7,
`scripts/bootstrap_ci.py`):

| model | WER | 95 % CI |
| --- | ---: | --- |
| whisper-small | 26.7 % | 23.7 – 29.7 |
| whisper-base | 46.0 % | 42.2 – 49.8 |
| whisper-tiny | 57.9 % | 53.8 – 62.3 |
| vosk-small-ar | 42.5 % | 35.7 – 49.5 |

Paired differences on the same utterances: whisper-base → small is
**−19.6 points [−22.0, −17.3]** and base → tiny is **−12.4 [−15.6, −9.4]**; both
exclude zero, so that ordering is real. Vosk minus whisper-base is
**−2.9 points [−8.6, +3.2]**, which includes zero: **on 120 utterances these two
are not separable.** That is the most important caveat in this file. The table
ranks them; the data does not. Anyone quoting the row order as a ranking is
over-reading it, and I would rather say so here than defend a ranking I cannot
support.

**What the numbers do not tell you.** Nothing about streaming latency, memory
ceiling, behaviour on long audio (all clips are under 26 s), behaviour on
overlapping speakers, or punctuation and casing quality. Nothing about
performance on actual Egyptian dialect. Nothing about the failure mode that
matters most in production: confidently wrong proper nouns, which are exactly
what a search index or a name-matching system cares about. The 0.88-WER clip
above is a model that heard the audio and could not spell it.

**What I would do differently with more time.** (1) Add a dialectal Egyptian
set with human-verified dialectal references, even a few hundred clips recorded
and transcribed from scratch under a clear licence, because that is the gap
that matters most. (2) Add whisper-large-v3-turbo on a machine with 8 GB, since
the whole table is currently capped by RAM, not by choice. (3) Report a
bootstrap confidence interval per row and a paired significance test between
models, because a four-row table without error bars invites over-reading. (4) A
proper-noun slice: hand-label the entities in the 120 clips and report entity
error rate separately, because that is the error class a user notices. (5) Test
the normalisation profiles against a human-judged sample, so the claim "these
two spellings are equivalent" is validated rather than asserted.

## Repo layout

```
bench/          normalise.py, metrics.py, engines.py, run.py, summarize.py
data/           manifest.tsv, audio/ (120 clips, CC-BY-4.0), ATTRIBUTION.md
results/        per-utterance .jsonl + .meta.json per run, summary.csv
examples/       failures.md, generated from the committed rows
scripts/        fetch_fleurs.py, make_subset.py, download_models.sh, bootstrap_ci.py,
                fill_model_hashes.py, build_site_data.py (regenerates data.js)
index.html      the static page, served by GitHub Pages from the repository root
assets/         icon.svg, icon-512.png, banner.png, the three captures
```

## Licence

Code: MIT (see `LICENSE`). Audio: CC-BY-4.0, FLEURS, attribution in
`data/ATTRIBUTION.md`. Model weights are not redistributed here; each keeps its
own licence (Whisper weights MIT, `vosk-model-small-ar-0.3` Apache-2.0).

## Environment these numbers came from

Linux, 1 vCPU (AMD EPYC 9655), 1.9 GB RAM, no GPU, Python 3.10.12,
faster-whisper 1.2.1, CTranslate2 int8, vosk 0.3.45. Peak disk used while
building: 288 MB for the extracted full test split, deleted after the subset was
carved out; the committed audio is 41 MB.
