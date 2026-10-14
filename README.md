# Orpheus Bangla TTS: inference

Inference code for [`ehzawad/orpheus-bangla-emotional-tts`](https://huggingface.co/ehzawad/orpheus-bangla-emotional-tts), a Bangla text-to-speech model fine-tuned from Orpheus TTS (a Llama model that writes SNAC audio codes).

**Live demo:** <https://huggingface.co/spaces/ehzawad/orpheus-bangla-emotional-tts-demo>, on ZeroGPU.

| File | What it is |
|---|---|
| `orpheus_bn.py` | The inference: prompt format, generation, SNAC decoding, sentence splitting for long text. |
| `inference.py` | Command-line tool: Bangla text in, 24 kHz WAV out. |
| `space/` | The Hugging Face Space demo (Gradio on ZeroGPU), built on `orpheus_bn.py`. |

## Run it

On a CUDA GPU with at least 8 GB of memory (the model takes about 7 GB in bf16):

```bash
pip install -r requirements.txt
python inference.py "আজকের আবহাওয়াটা খুব সুন্দর, চলো একটু বাইরে ঘুরে আসি।" -o out.wav
python inference.py --file story.txt -o story.wav --seed 0
```

On an NVIDIA L4, the model loads in about 45 s and speaks 6.5 s of audio in about 18 s. Sampling is random, so each run sounds a little different; `--seed` makes a run repeatable.

From Python:

```python
import soundfile as sf
import orpheus_bn

tokenizer, model, snac = orpheus_bn.load()
audio = orpheus_bn.synthesize(tokenizer, model, snac, "তুমি কি জানো, ঢাকা শহরে প্রতিদিন কত মানুষ কাজের খোঁজে আসে?")
sf.write("out.wav", audio, orpheus_bn.SR)
```

## How it works

1. **Prompt:** `[start of human]` + the text's tokens + `[end of text, end of human]` (token ids 128259, 128009, 128260).
2. **Generation:** the model answers with `[start of speech]` (128257), audio tokens, and `[end of speech]` (128258). Sampling uses temperature 0.6, top-p 0.95 and repetition penalty 1.1.
3. **Decoding:** audio tokens start at id 128266. Every frame is 7 tokens; they are regrouped into SNAC's three code layers (1, 2 and 4 codes per frame) and decoded by [`hubertsiuzdak/snac_24khz`](https://huggingface.co/hubertsiuzdak/snac_24khz) to 24 kHz audio. Malformed frames are skipped.
4. **Long text:** split at sentence ends (`।`, `!`, `?`, `.`) into pieces of about 180 characters, which keeps the model on track; the pieces are joined with a 0.25 s pause.

## Checked

Each test text was spoken and then transcribed back with [Voxtral-Mini-3B-2507-bn-BD](https://huggingface.co/ehzawad/Voxtral-Mini-3B-2507-bn-BD):
- **Single sentences:** they came back word for word.
- **A five-sentence, 20 s paragraph:** it came back with a few word errors.

**Emotion tags:** writing an emotion as `<happy>text</happy>` or `happy: text` makes the model say the word aloud ("হ্যাপি") instead of changing its style, so this code takes plain text only.

## Deploy the demo

```bash
hf upload ehzawad/orpheus-bangla-emotional-tts-demo space . --repo-type space
hf upload ehzawad/orpheus-bangla-emotional-tts-demo orpheus_bn.py orpheus_bn.py --repo-type space
```

The Space runs on ZeroGPU. Each visitor's GPU time comes from their own Hugging Face quota. The model repo is gated,
so the Space needs a read-only token as its `HF_TOKEN` secret.

## License

The model is licensed under the [ehzawad Research-Only Non-Commercial Model License 1.0](https://huggingface.co/ehzawad/orpheus-bangla-emotional-tts#license): non-commercial research and R&D only, with credit
to Emrul Hasan Zawad (ehzawad) and a citation of the model. Downloading it requires accepting that license on its page.
