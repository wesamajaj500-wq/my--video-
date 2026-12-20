import json
import subprocess

import numpy as np
import soundfile as sf
from kokoro import KPipeline

SR = 24000
cfg = json.load(open("script.json", encoding="utf-8"))
pipe = KPipeline(lang_code="a")  # American English


def tts(text):
    for voice in cfg.get("voices", ["af_heart"]):
        try:
            parts = []
            for _, _, audio in pipe(text, voice=voice, speed=cfg.get("speed", 1.0)):
                parts.append(audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio))
            return np.concatenate(parts).astype("float32")
        except Exception as e:  # try the next voice name
            print("voice failed:", voice, e)
    raise SystemExit("no voice worked")


cursor = 0.0
scenes, chunks = [], []
for k, sc in enumerate(cfg["scenes"]):
    T = cursor
    cursor += 1.0 if k == 0 else 0.6
    sents = []
    for i, s in enumerate(sc["sents"]):
        a = tts(s["en"])
        d = len(a) / SR
        sents.append({"s": round(cursor, 2), "e": round(cursor + d, 2), "ar": s["ar"]})
        chunks.append((cursor, a))
        print(f"scene {k + 1} sentence {i + 1}: {d:.1f}s")
        cursor += d + (0.45 if i < len(sc["sents"]) - 1 else 0)
    cursor += 0.5
    scenes.append({"T": round(T, 2), "D": round(cursor - T, 2), "sents": sents})

total = round(cursor, 2)
buf = np.zeros(int(total * SR) + SR, dtype="float32")
for t, a in chunks:
    i = int(t * SR)
    buf[i:i + len(a)] += a[: len(buf) - i]
peak = float(np.abs(buf).max()) or 1.0
buf *= 0.9 / peak
sf.write("voice.wav", buf, SR)
subprocess.run(["ffmpeg", "-y", "-i", "voice.wav", "-b:a", "160k", "voice.mp3"], check=True)

html = open("template.html", encoding="utf-8").read()
html = html.replace("__TM__", json.dumps({"scenes": scenes, "total": total}, ensure_ascii=False))
html = html.replace("__TOTAL__", str(total))
for k, s in enumerate(scenes, 1):
    html = html.replace(f"__T{k}__", str(s["T"])).replace(f"__D{k}__", str(s["D"]))
open("index.html", "w", encoding="utf-8").write(html)
print("done, total", total, "seconds")
