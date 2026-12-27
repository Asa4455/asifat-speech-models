#!/usr/bin/env python3
"""Score one Vosk Arabic model on the fixed command set.

Usage: bench.py <model_dir> <label> [out.json]
"""
import json, os, re, sys, time, wave

BASE = "/tmp/bench"
AUDIO = os.path.join(BASE, "audio")

DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
NORM = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
}


def norm(s):
    s = DIACRITICS.sub("", s)
    s = "".join(NORM.get(c, c) for c in s)
    s = re.sub(r"[^\u0600-\u06FF\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / len(r)


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        return w.readframes(w.getnframes()), w.getnframes() / 16000.0


def main():
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
    model_dir, label = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(BASE, f"result_{label}.json")

    t0 = time.time()
    model = Model(model_dir)
    load_s = time.time() - t0

    cmds = json.load(open(os.path.join(BASE, "commands.json")))["commands"]
    rec = KaldiRecognizer(model, 16000)
    rec.SetWords(True)

    partial_path = os.path.join(BASE, f"rows_{label}.jsonl")
    done = set()
    rows = []
    if os.path.exists(partial_path):
        for line in open(partial_path):
            r = json.loads(line)
            done.add(r["clip"])
            rows.append(r)
    pf = open(partial_path, "a")
    for name in sorted(os.listdir(AUDIO)):
        if not name.endswith(".wav") or name in done:
            continue
        idx = int(name[:2])
        cond = name.split("_")[-1].replace(".wav", "")
        pcm, dur = read_wav(os.path.join(AUDIO, name))
        rec.Reset()
        first_partial = None
        t_start = time.time()
        step = 4000  # 0.125 s frames
        final = None
        for off in range(0, len(pcm), step):
            chunk = pcm[off:off + step]
            if rec.AcceptWaveform(chunk):
                final = json.loads(rec.Result()).get("text", "")
            if first_partial is None:
                p = json.loads(rec.PartialResult()).get("partial", "")
                if p.strip():
                    first_partial = time.time() - t_start
        if final is None:
            final = json.loads(rec.FinalResult()).get("text", "")
        decode_s = time.time() - t_start
        ref = norm(cmds[idx])
        hyp = norm(final)
        row = {
            "clip": name, "index": idx, "condition": cond, "ref": ref, "hyp": hyp,
            "exact": hyp == ref, "wer": wer(ref, hyp),
            "first_partial_s": first_partial, "decode_s": decode_s,
            "audio_s": dur, "rtf": decode_s / dur if dur else None,
        }
        rows.append(row)
        pf.write(json.dumps(row, ensure_ascii=False) + "\n")
        pf.flush()

    def agg(sel):
        n = len(sel)
        if not n:
            return {}
        fps = [r["first_partial_s"] for r in sel if r["first_partial_s"] is not None]
        return {
            "clips": n,
            "exact_rate": round(sum(r["exact"] for r in sel) / n, 4),
            "wer": round(sum(r["wer"] for r in sel) / n, 4),
            "mean_first_partial_s": round(sum(fps) / len(fps), 3) if fps else None,
            "mean_rtf": round(sum(r["rtf"] for r in sel) / n, 3),
        }

    summary = {
        "label": label,
        "model_dir": model_dir,
        "model_load_s": round(load_s, 2),
        "overall": agg(rows),
        "by_condition": {c: agg([r for r in rows if r["condition"] == c])
                         for c in ("normal", "noisy", "quiet")},
        "rows": rows,
    }
    json.dump(summary, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
