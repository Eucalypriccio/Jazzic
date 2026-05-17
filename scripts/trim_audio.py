# trim_audio.py
import os
import librosa
import soundfile as sf

# ==================== 路径配置 ====================
INPUT_DIR = "/root/jazzic/generated_audio/vocal_audio"           # 原来的完整人声文件夹
OUTPUT_DIR = "/root/jazzic/generated_audio/vocal_audio_30s"      # 裁剪后保存的新文件夹
DURATION = 30.0                                                  # 截取前 30 秒
# ==================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith((".wav", ".mp3"))]
    
    print(f"开始裁剪 {len(files)} 个音频，仅保留前 {DURATION} 秒...")
    
    for file in files:
        in_path = os.path.join(INPUT_DIR, file)
        out_path = os.path.join(OUTPUT_DIR, file)
        
        try:
            # librosa 的 duration 参数极其高效，它只会读取前30秒的数据到内存，不浪费资源
            y, sr = librosa.load(in_path, sr=None, duration=DURATION)
            
            # 使用 soundfile 导出无损 wav
            sf.write(out_path, y, sr)
            print(f"[✓] 已裁剪: {file}")
            
        except Exception as e:
            print(f"[x] 裁剪 {file} 失败: {e}")
            
    print(f"\n裁剪完成！30秒版本已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()