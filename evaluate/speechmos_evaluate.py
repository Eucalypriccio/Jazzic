# dnsmos_evaluate.py
import os
import json
import librosa
# 直接从你 pip install speechmos 安装的包中导入 dnsmos
from speechmos import dnsmos 

# ==================== 请在这里填写路径 ====================
INPUT_VOCALS_DIR = "/root/jazzic/generated_audio/vocal_audio_30s"
OUTPUT_JSON_PATH = "/root/jazzic/evaluate/results/dnsmos.json"
# ==========================================================

def main():
    results = {}
    
    files = [f for f in os.listdir(INPUT_VOCALS_DIR) if f.endswith((".mp3", ".wav"))]
    print(f"共找到 {len(files)} 个人声文件，开始使用微软 DNSMOS 评测信号纯净度...")
    
    for file in files:
        audio_path = os.path.join(INPUT_VOCALS_DIR, file)
        try:
            # DNSMOS 官方要求采样率必须是 16000
            wave, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            # 运行 DNSMOS，移除被废弃的参数，仅传入音频和采样率
            score_dict = dnsmos.run(wave, sr)
            
            # 使用 .get() 方法安全提取关键指标，防止返回的字典键名不一致
            sig_score = float(score_dict.get('sig_mos', 0))
            bak_score = float(score_dict.get('bak_mos', 0))
            ovrl_score = float(score_dict.get('ovrl_mos', 0))
            
            # 提取我们需要的三大关键指标，并保留 4 位小数
            results[file] = {
                "DNSMOS_SIG": round(sig_score, 4),   # 信号质量
                "DNSMOS_BAK": round(bak_score, 4),   # 背景干净度
                "DNSMOS_OVRL": round(ovrl_score, 4)  # 整体音质
            }
            print(f"[{file}] SIG(信号): {sig_score:.2f} | BAK(背景): {bak_score:.2f} | OVRL(整体): {ovrl_score:.2f}")
            
        except Exception as e:
            print(f"评测 {file} 失败: {e}")

    # 确保输出目录的文件夹存在
    os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
    
    with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"\nDNSMOS 评测完成！结果已保存至: {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    main()