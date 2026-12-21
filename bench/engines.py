"""Engine adapters. Every adapter exposes the same two methods.

    Engine.load()                -> prepares the model, returns model identity dict
    Engine.transcribe(path)      -> hypothesis string for one audio file

The identity dict is what lands in the results file, so a row can always be
traced back to an exact artefact. Nothing here calls a hosted API: every
engine runs the model weights on the local CPU.
"""

import hashlib
import os
import platform
import subprocess


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def _sha256_16(path):
    """First 16 hex chars of the SHA-256 of the whole weights file.

    Hashing the entire file, not just a leading block: a prefix hash would not
    notice a model that changed in its second half, which is exactly the drift
    this field exists to catch. 500 MB of weights hashes in a couple of seconds.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read_wav_16k_mono(path):
    """Decode any audio to 16 kHz mono signed 16-bit bytes for Kaldi-style engines.

    ffmpeg is used rather than python's wave module because the FLEURS files are
    IEEE-float WAV (format tag 3), which wave refuses to open.
    """
    return subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=True,
    ).stdout


class FasterWhisper:
    """CTranslate2 build of OpenAI Whisper. CPU, int8."""

    name = "faster-whisper"

    def __init__(self, model="small", compute_type="int8", cpu_threads=0, beam_size=5,
                 download_root=None):
        self.model_arg = model
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.download_root = download_root or os.environ.get("MODEL_DIR", "models")
        self.model = None

    def load(self):
        import ctranslate2
        import faster_whisper
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            self.model_arg,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            download_root=self.download_root,
        )
        # Record the concrete repo the weights came from, so "small" is never
        # the only thing on the row. faster-whisper stores weights in the HF hub
        # cache layout (models--<org>--<name>/snapshots/<rev>/model.bin), so the
        # snapshot is resolved rather than assumed.
        repo = self.model_arg if "/" in self.model_arg else "Systran/faster-whisper-%s" % self.model_arg
        slug = "models--" + repo.replace("/", "--")
        snap_root = os.path.join(self.download_root, slug, "snapshots")
        binpath, revision = None, None
        if os.path.isdir(snap_root):
            for rev in sorted(os.listdir(snap_root)):
                cand = os.path.join(snap_root, rev, "model.bin")
                if os.path.exists(cand):
                    binpath, revision = cand, rev
        return {
            "engine": self.name,
            "engine_version": faster_whisper.__version__,
            "runtime": "ctranslate2 %s" % ctranslate2.__version__,
            "model_id": repo,
            "model_revision": revision,
            "model_sha256_head16": _sha256_16(binpath) if binpath else None,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "cpu_threads": self.cpu_threads,
        }

    def transcribe(self, path):
        segments, _info = self.model.transcribe(
            path,
            language="ar",
            beam_size=self.beam_size,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return " ".join(s.text for s in segments).strip()


class Vosk:
    """Kaldi-based Vosk recogniser: a different toolkit and a different model family."""

    name = "vosk"

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.model = None

    def load(self):
        import vosk

        vosk.SetLogLevel(-1)
        self.model = vosk.Model(self.model_dir)
        return {
            "engine": self.name,
            "engine_version": _pkg_version("vosk"),
            "runtime": "kaldi",
            "model_id": os.path.basename(self.model_dir.rstrip("/")),
            "model_sha256_head16": _sha256_16(os.path.join(self.model_dir, "am", "final.mdl"))
            if os.path.exists(os.path.join(self.model_dir, "am", "final.mdl")) else None,
            "compute_type": "int16",
            "beam_size": None,
            "cpu_threads": 1,
        }

    def transcribe(self, path):
        import json as _json

        import vosk

        raw = _read_wav_16k_mono(path)
        # A fresh recogniser per file: Kaldi streaming state must not leak across
        # utterances or the previous hypothesis biases the next one.
        rec = vosk.KaldiRecognizer(self.model, 16000)
        rec.AcceptWaveform(raw)
        return _json.loads(rec.FinalResult()).get("text", "").strip()


def build(engine, model, **kw):
    if engine == "faster-whisper":
        return FasterWhisper(model=model, **kw)
    if engine == "vosk":
        return Vosk(model_dir=model)
    raise ValueError("unknown engine: %r" % (engine,))


def env_fingerprint():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
