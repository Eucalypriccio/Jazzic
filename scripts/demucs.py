# script1_demucs_separation.py
import os
import subprocess
import shutil

# ==================== 请在这里填写路径 ====================
INPUT_AUDIO_DIR = "/root/jazzic/generated_audio/original_audio" # .mp3
OUTPUT_VOCALS_DIR = "/root/jazzic/generated_audio/vocal_audio" # .wav
# ==========================================================

def separate_vocals():
    os.makedirs(OUTPUT_VOCALS_DIR, exist_ok=True)
    
    files = [f for f in os.listdir(INPUT_AUDIO_DIR) if f.startswith("jazzic") or f.startswith("lyria")]
    print(f"Found {len(files)} mp3 files")

    for file in files:
        input_path = os.path.join(INPUT_AUDIO_DIR, file)
        base_name = os.path.splitext(file)[0]
        
        # 构建Demucs命令：使用最高精度模型 htdemucs，指定输出为2个轨道(vocals和其他)以节省时间
        # -d cuda: 强制使用GPU
        cmd = [
            "demucs", "-n", "htdemucs", "--two-stems", "vocals", 
            "-d", "cuda", "-o", OUTPUT_VOCALS_DIR, input_path
        ]
        
        print(f"Processing {file}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("Demucs failed with error:")
            if result.stderr:
                print(result.stderr)
            if result.stdout:
                print(result.stdout)
        
        demucs_out_path = os.path.join(OUTPUT_VOCALS_DIR, "htdemucs", base_name, "vocals.wav")
        final_vocal_path = os.path.join(OUTPUT_VOCALS_DIR, f"{base_name}_vocal.wav") # 注意：Demucs输出为wav格式
        
        if os.path.exists(demucs_out_path):
            shutil.move(demucs_out_path, final_vocal_path)
            
    htdemucs_dir = os.path.join(OUTPUT_VOCALS_DIR, "htdemucs")
    if os.path.exists(htdemucs_dir):
        shutil.rmtree(htdemucs_dir)
        
    print(f"Finished, all vocal audios in {OUTPUT_VOCALS_DIR}")

if __name__ == "__main__":
    separate_vocals()