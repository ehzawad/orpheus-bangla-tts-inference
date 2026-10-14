#!/usr/bin/env python
"""Bangla text-to-speech with ehzawad/orpheus-bangla-emotional-tts on a CUDA GPU.

    python inference.py "আজকের আবহাওয়াটা খুব সুন্দর।" -o out.wav
    python inference.py --file story.txt -o story.wav --seed 0

The model takes about 7 GB of GPU memory in bf16.
"""
import argparse
import sys
import time
from pathlib import Path

import soundfile as sf

import orpheus_bn


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("text", nargs="?", help="Bangla text to speak")
    ap.add_argument("--file", help="read the text from this UTF-8 file instead")
    ap.add_argument("-o", "--out", default="out.wav", help="output WAV (24 kHz)")
    ap.add_argument("--seed", type=int, help="fix sampling for repeatable output")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    a = ap.parse_args()
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    if not text or not text.strip():
        sys.exit("give some text, or --file")

    t0 = time.perf_counter()
    tokenizer, model, snac = orpheus_bn.load()
    t1 = time.perf_counter()
    audio = orpheus_bn.synthesize(tokenizer, model, snac, text, temperature=a.temperature, top_p=a.top_p,
                                  repetition_penalty=a.repetition_penalty, seed=a.seed)
    if not len(audio):
        sys.exit("the model produced no audio; try again or rephrase the text")
    sf.write(a.out, audio, orpheus_bn.SR)
    print(f"wrote {a.out}: {len(audio) / orpheus_bn.SR:.1f} s of audio "
          f"(load {t1 - t0:.0f} s, synthesis {time.perf_counter() - t1:.1f} s)")


if __name__ == "__main__":
    main()
