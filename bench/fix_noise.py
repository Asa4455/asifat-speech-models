#!/usr/bin/env python3
"""Regenerate the noisy condition at a realistic ~10 dB SNR.

The first pass mixed white noise at a fixed amplitude, which landed near 3 dB
SNR and drove every model to the floor. This measures each clip's speech level
and mixes noise 10 dB below it, which is the noisy-but-usable case the game
actually has (engines and gunfire behind the player's voice).
"""
import os, re, subprocess

AUDIO = "/tmp/bench/audio"


def rms_db(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
    return float(m.group(1)) if m else None


def main():
    for name in sorted(os.listdir(AUDIO)):
        if not name.endswith("_normal.wav"):
            continue
        base = name.replace("_normal.wav", "")
        normal = os.path.join(AUDIO, name)
        noisy = os.path.join(AUDIO, base + "_noisy.wav")
        lvl = rms_db(normal)
        if lvl is None:
            print("skip", name)
            continue
        # noise RMS = speech RMS - 10 dB
        noise_amp = 10 ** ((lvl - 10) / 20.0)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", normal,
                        "-f", "lavfi", "-i",
                        f"anoisesrc=color=pink:amplitude={noise_amp:.6f}:sample_rate=16000",
                        "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:normalize=0",
                        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", noisy], check=True)
    print("done")


if __name__ == "__main__":
    main()
