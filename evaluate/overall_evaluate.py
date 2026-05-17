import os
import json
import torch
import librosa
import numpy as np
import laion_clap
from scipy.stats import entropy

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# ==================== 请在这里填写路径 ====================
INPUT_AUDIO_DIR = "/root/jazzic/generated_audio/original_audio" # .mp3
CAPTION_JSON_PATH = "/root/jazzic/assets/caption.json"
OUTPUT_JSON_PATH = "/root/jazzic/evaluate/results/overall_evaluation.json"
# ==========================================================

def calculate_chroma_entropy(y, sr):
    chromagram = librosa.feature.chroma_cqt(y=y, sr=sr) # CQT比STFT对音高更准确
    chroma_mean = np.mean(chromagram, axis=1)
    chroma_prob = chroma_mean / np.sum(chroma_mean)
    return float(entropy(chroma_prob))

def _as_scalar(value, default):
    array = np.asarray(value)
    if array.size == 0:
        return default
    if array.size == 1:
        return float(array.item())
    return float(np.median(array))

def detect_key_scale(y, sr):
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

    major_scores = [float(np.dot(chroma_norm, np.roll(MAJOR_PROFILE, i)).item()) for i in range(12)]
    minor_scores = [float(np.dot(chroma_norm, np.roll(MINOR_PROFILE, i)).item()) for i in range(12)]

    best_major = int(np.argmax(major_scores))
    best_minor = int(np.argmax(minor_scores))

    if major_scores[best_major] >= minor_scores[best_minor]:
        return f"{KEY_NAMES[best_major]} Major"
    return f"{KEY_NAMES[best_minor]} Minor"

def detect_time_signature(onset_env, beats):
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

def analyze_music_metrics(y, sr):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo_value = _as_scalar(tempo, default=0.0)
    key_scale = detect_key_scale(y, sr)
    time_signature = detect_time_signature(onset_env, beats)
    return float(tempo_value), key_scale, time_signature

def main():
    model = laion_clap.CLAP_Module(enable_fusion=False, device=torch.device('cuda'))
    model.load_ckpt(ckpt='/root/jazzic/630k-audioset-best.pt')

    labels = {}
    if os.path.exists(CAPTION_JSON_PATH):
        with open(CAPTION_JSON_PATH, 'r', encoding='utf-8') as f:
            labels = json.load(f)
    else:
        raise FileNotFoundError(f"{CAPTION_JSON_PATH} not found.")

    results = {}
    files = [f for f in os.listdir(INPUT_AUDIO_DIR) if f.endswith(".mp3")]

    for file in files:
        audio_path = os.path.join(INPUT_AUDIO_DIR, file)
        file_info = labels.get(file, {})
        caption = file_info.get("caption", "A jazz song.")
        target_bpm = file_info.get("target_bpm", None)
        target_key = file_info.get("target_key", "None")
        target_timesignature = file_info.get("target_timesignature", "None")
        
        print(f"\nEvaluating: {file} ...")

        try:
            audio_emb = model.get_audio_embedding_from_filelist(x=[audio_path], use_tensor=True)
            text_emb = model.get_text_embedding([caption], use_tensor=True)
            clap_score = torch.nn.functional.cosine_similarity(audio_emb, text_emb).item()

            y, sr = librosa.load(audio_path, sr=22050) 

            chroma_ent = calculate_chroma_entropy(y, sr)

            estimated_bpm, estimated_key, estimated_time_signature = analyze_music_metrics(y, sr)
            bpm_error = abs(estimated_bpm - target_bpm) if target_bpm else None

            results[file] = {
                "caption": caption,
                "CLAP_Score": round(clap_score, 4),
                "Chroma_Entropy": round(chroma_ent, 4),
                "Estimated_BPM": round(estimated_bpm, 2),
                "Target_BPM": target_bpm,
                "BPM_Absolute_Error": round(bpm_error, 2) if bpm_error is not None else "N/A",
                "Estimated_Key": estimated_key,
                "Target_Key": target_key,
                "Estimated_Time_Signature": estimated_time_signature,
                "Target_Timesignature": target_timesignature
            }
            
        except Exception as e:
            print(f"Fail to process {file}: {e}")
            
    
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\nOverall evaluation finished. Check {OUTPUT_JSON_PATH}.")

if __name__ == "__main__":
    main()