import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro import KPipeline

BASE = Path(__file__).parent
SCRIPT_PATH = BASE / "script.json"
OUT_AUDIO = BASE / "dist_audio"
SFX_DIR = BASE / "sfx"


def load_sfx(name: str, target_sr: int):
    if not name or not SFX_DIR.exists():
        return None
    for ext in (".wav", ".mp3", ".ogg"):
        p = SFX_DIR / f"{name}{ext}"
        if p.exists():
            data, sr = sf.read(p, always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != target_sr and len(data) > 0:
                ratio = target_sr / sr
                idx = np.linspace(0, len(data) - 1, int(len(data) * ratio))
                data = np.interp(idx, np.arange(len(data)), data)
            return data.astype(np.float32) * 0.22
    return None


def main():
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    data = json.loads(SCRIPT_PATH.read_text(encoding="utf-8"))
    voice = data.get("voice", "am_adam")
    speed = float(data.get("speed", 1.12))

    pipeline = KPipeline(lang_code="a")
    timeline = []
    cursor_ms = 0

    for scene in data["scenes"]:
        chunks = []
        sr = 24000
        for _, _, audio in pipeline(scene["narration"], voice=voice, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))

        voice_wav = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)

        # Padding قصير للتنفس بين المشاهد
        pad = np.zeros(int(sr * 0.35), dtype=np.float32)
        scene_wav = np.concatenate([voice_wav, pad])

        sfx = load_sfx(scene.get("sfx", ""), sr)
        if sfx is not None and len(sfx) > 0:
            n = min(len(sfx), len(scene_wav))
            scene_wav[:n] = np.clip(scene_wav[:n] + sfx[:n], -0.98, 0.98)

        out_file = OUT_AUDIO / f"{scene['id']}.wav"
        sf.write(out_file, scene_wav, sr)

        duration_ms = int(math.ceil((len(scene_wav) / sr) * 1000))
        words = scene["narration"].split()
        word_ms = max(120, int((len(voice_wav) / sr * 1000) / max(1, len(words))))

        timeline.append({
            **scene,
            "audio": f"dist_audio/{scene['id']}.wav",
            "start_ms": cursor_ms,
            "duration_ms": duration_ms,
            "word_ms": word_ms,
            "words": words,
        })
        cursor_ms += duration_ms

    # دمج الصوت الكامل لملف واحد يسهل ربطه في Hyperframes
    full_chunks = []
    for item in timeline:
        w, sr = sf.read(BASE / item["audio"], always_2d=False)
        full_chunks.append(w)
    full_wav = np.concatenate(full_chunks) if full_chunks else np.zeros(24000, dtype=np.float32)
    sf.write(BASE / "narration_full.wav", full_wav, 24000)

    manifest = {
        "title": data["title"],
        "total_ms": cursor_ms,
        "theme": data["theme"],
        "scenes": timeline,
    }
    (BASE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {len(timeline)} scenes, total={cursor_ms/1000:.2f}s")


if __name__ == "__main__":
    main()
