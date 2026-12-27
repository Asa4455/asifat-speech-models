#!/usr/bin/env python3
"""Build the fixed voice-command audio set: normal, noisy, quiet variants.

Voices are Microsoft Edge neural Arabic voices (free, no key), used only to
produce test speech; the models under test run fully offline.
"""
import json, os, subprocess, sys, asyncio

BASE = "/tmp/bench"
TTS = os.path.join(BASE, "tts")
OUT = os.path.join(BASE, "audio")
VOICES = {
    "hamed": "ar-SA-HamedNeural",     # male, MSA
    "salma": "ar-EG-SalmaNeural",     # female, Egyptian MSA
    "shakir": "ar-EG-ShakirNeural",   # male, Egyptian
}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


async def synth(text, voice, path):
    import edge_tts
    comm = edge_tts.Communicate(text, voice)
    await comm.save(path)


def main():
    os.makedirs(TTS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    cmds = json.load(open(os.path.join(BASE, "commands.json")))["commands"]
    for i, text in enumerate(cmds):
        for vname, vvoice in VOICES.items():
            mp3 = os.path.join(TTS, f"{i:02d}_{vname}.mp3")
            if not os.path.exists(mp3) or os.path.getsize(mp3) == 0:
                try:
                    asyncio.run(synth(text, vvoice, mp3))
                except Exception as e:
                    print("TTS FAIL", i, vname, e, file=sys.stderr)
                    continue
            wav = os.path.join(OUT, f"{i:02d}_{vname}_normal.wav")
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3,
                 "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", wav])
            # noisy: white noise mixed at roughly 10 dB SNR
            noisy = os.path.join(OUT, f"{i:02d}_{vname}_noisy.wav")
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                 "-f", "lavfi", "-i", "anoisesrc=color=white:amplitude=0.12:sample_rate=16000",
                 "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0",
                 "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", noisy])
            # quiet: 18 dB down, as if spoken far from the mic
            quiet = os.path.join(OUT, f"{i:02d}_{vname}_quiet.wav")
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav,
                 "-af", "volume=-18dB", "-ar", "16000", "-ac", "1",
                 "-sample_fmt", "s16", quiet])
        print("done", i, text)
    print("clips:", len([f for f in os.listdir(OUT) if f.endswith(".wav")]))


if __name__ == "__main__":
    main()
