from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import librosa
import numpy as np

MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)
KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def analyze_audio(path: Path) -> tuple[float, str, str]:
    y, sr = librosa.load(path, sr=None, mono=True)
    sr = int(sr)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo_value = _as_scalar(tempo, default=0.0)
    key_scale = detect_key_scale(y, sr)
    time_signature = detect_time_signature(onset_env, beats)
    return float(tempo_value), key_scale, time_signature


def detect_key_scale(y: np.ndarray, sr: int) -> str:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    if chroma.size == 0:
        return "Unknown"

    chroma_mean = np.asarray(chroma.mean(axis=1)).reshape(-1)
    if chroma_mean.size != 12:
        return "Unknown"
    norm = np.linalg.norm(chroma_mean)
    if norm == 0:
        return "Unknown"

    chroma_norm = chroma_mean / norm

    major_scores = [
        float(np.dot(chroma_norm, np.roll(MAJOR_PROFILE, i)).item()) for i in range(12)
    ]
    minor_scores = [
        float(np.dot(chroma_norm, np.roll(MINOR_PROFILE, i)).item()) for i in range(12)
    ]

    best_major = int(np.argmax(major_scores))
    best_minor = int(np.argmax(minor_scores))

    if major_scores[best_major] >= minor_scores[best_minor]:
        return f"{KEY_NAMES[best_major]} major"
    return f"{KEY_NAMES[best_minor]} minor"


def detect_time_signature(onset_env: np.ndarray, beats: np.ndarray | None) -> str:
    if beats is None:
        return "Unknown"

    beat_frames = np.asarray(beats).reshape(-1).astype(int)
    if beat_frames.size < 4:
        return "Unknown"

    beat_env = librosa.util.sync(onset_env, beat_frames, aggregate=np.mean)
    if beat_env.size < 4:
        return "Unknown"

    max_size = min(16, int(beat_env.size))
    autocorr = librosa.autocorrelate(beat_env, max_size=max_size)
    if autocorr.size < 2:
        return "Unknown"

    candidates = [2, 3, 4, 5, 6, 7]
    best = None
    best_score = float("-inf")
    for beats_per_bar in candidates:
        if beats_per_bar < autocorr.size:
            score = float(autocorr[beats_per_bar])
            if score > best_score:
                best_score = score
                best = beats_per_bar

    if best is None:
        return "Unknown"

    return f"{best}/4"


def _as_scalar(value: float | int | np.ndarray, default: float) -> float:
    array = np.asarray(value)
    if array.size == 0:
        return default
    if array.size == 1:
        return float(array.item())
    return float(np.median(array))


def iter_audio_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".mp3", ".flac"}:
            files.append(path)
    return files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze BPM, key scale, and time signature for .mp3/.flac files."
    )
    parser.add_argument("input_dir", help="Directory containing audio files")
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: dataset/labeling.csv)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.input_dir)
    if not root.is_dir():
        print(f"[Error] '{root}' is not a valid directory.", file=sys.stderr)
        return 1

    project_root = Path(__file__).resolve().parents[1]
    output_path = (
        Path(args.output)
        if args.output
        else project_root / "dataset" / "labeling_results.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, float, str, str]] = []
    for path in iter_audio_files(root):
        try:
            tempo, key_scale, time_signature = analyze_audio(path)
            rows.append((path.name, round(tempo, 2), key_scale, time_signature))
        except Exception as exc:
            print(f"[Warn] failed to process '{path}': {exc}", file=sys.stderr)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "bpm", "keyscale", "timesignature"])
        for row in rows:
            writer.writerow(row)

    print(f"[Done] wrote {len(rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
