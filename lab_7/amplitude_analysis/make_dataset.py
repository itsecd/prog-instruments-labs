import os, csv, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "dataset")
N_FILES, SECONDS, SR = 60, 6, 22050

def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for i in range(N_FILES):
        t = np.arange(SECONDS * SR) / SR
        freq = 100 + (i * 37) % 900
        amp = 0.05 + 0.9 * ((i * 13) % 100) / 100.0
        sig = amp * np.sin(2 * np.pi * freq * t)
        sig += 0.01 * rng.standard_normal(sig.shape)
        sig[:SR // 2] *= 0.001  # почти-тишина в начале
        pcm = (np.clip(sig, -1, 1) * 32767).astype("<i2")
        name = f"sample_{i:03d}.wav"
        path = os.path.join(OUT, name)
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        rows.append([name, os.path.abspath(path), name])
    ann = os.path.join(HERE, "annotation.csv")
    with open(ann, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "absolute_path", "relative_path"])
        w.writerows(rows)
    print(f"Создано {N_FILES} WAV в {OUT}")
    print(f"Аннотация: {ann}")

if __name__ == "__main__":
    main()