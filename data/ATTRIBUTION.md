# Data attribution

This file is the licence for the **audio**, not for the code. The code is MIT;
see [`../LICENSE`](../LICENSE). Everything below covers `data/audio/` only.

## Audio in `data/audio/` — FLEURS `ar_eg`

120 utterances sampled from the FLEURS `ar_eg` test split (itself 428
utterances), re-encoded to 16 kHz mono signed 16-bit PCM.

- Corpus: **FLEURS** (Few-shot Learning Evaluation of Universal Representations
  of Speech), `ar_eg` configuration, `test` split.
- Original download: <https://huggingface.co/datasets/google/fleurs>
  (path `data/ar_eg/`), which mirrors the release from
  <https://www.tensorflow.org/datasets/catalog/fleurs>.
- Licence: **Creative Commons Attribution 4.0 International (CC-BY-4.0)**,
  <https://creativecommons.org/licenses/by/4.0/>.
- Citation:

  > Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth
  > Dalmia, Jason Riesa, Clara Rivera, Ankur Bapna. *FLEURS: Few-shot Learning
  > Evaluation of Universal Representations of Speech.* 2022.
  > arXiv:2205.12446.

FLEURS is derived from the FLoRes-200 machine-translation benchmark's dev and
devtest sentences; the `ar_eg` recordings are read by Egyptian-Arabic speakers.

Redistribution here is permitted by CC-BY-4.0 with the attribution above kept
intact. If you reuse `data/audio/`, keep this file with it.

## Subset selection

Produced by `scripts/make_subset.py --n 120` from the full test split, seed
`20261221`, stratified into duration quartiles. Deterministic: the same script
and seed reproduce the same 120 clip ids in the same order.

## Model weights

Not redistributed in this repository.

- `Systran/faster-whisper-*` — CTranslate2 conversions of OpenAI Whisper
  weights (MIT). <https://huggingface.co/Systran>
- `vosk-model-small-ar-0.3` — Apache-2.0, downloaded by
  `scripts/download_models.sh` from <https://alphacephei.com/vosk/models>.
