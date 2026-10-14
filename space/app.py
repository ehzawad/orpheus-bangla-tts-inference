"""Bangla text-to-speech demo for ehzawad/orpheus-bangla-emotional-tts, on ZeroGPU. The inference itself is
orpheus_bn.py."""
import time

import gradio as gr
import spaces

import orpheus_bn

MAX_CHARS = 600
tokenizer, model, snac = orpheus_bn.load()  # on CUDA at startup, as ZeroGPU expects


def gpu_seconds(text):
    return min(240, 20 + 35 * len(orpheus_bn.split_text(text)))


@spaces.GPU(duration=gpu_seconds)
def synthesize(text):
    return orpheus_bn.synthesize(tokenizer, model, snac, text)


def speak(text, accepted):
    if not accepted:  # checked here, so it holds for API calls too
        raise gr.Error("Please accept the terms first.")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type some Bangla text first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"Up to {MAX_CHARS} characters, please.")
    t0 = time.perf_counter()
    audio = synthesize(text)
    if not len(audio):
        raise gr.Error("The model produced no audio for this text. Please try again or rephrase it.")
    seconds = len(audio) / orpheus_bn.SR
    return (orpheus_bn.SR, audio), f"{seconds:.1f} s of audio · {time.perf_counter() - t0:.1f} s, including the GPU queue"


INTRO = f"""
# বাংলা কথা · Bangla text-to-speech

[**{orpheus_bn.MODEL_ID}**](https://huggingface.co/{orpheus_bn.MODEL_ID}) by **Emrul Hasan Zawad (ehzawad)**: an
Orpheus TTS model fine-tuned for Bangla. Type Bangla text (up to {MAX_CHARS} characters) and press **Speak**.
Long text is spoken sentence by sentence, and every run sounds a little different.
"""
FOOTER = f"""
**Research-only, non-commercial.** This is the author's official demonstration of a model licensed under the
[ehzawad Research-Only Non-Commercial Model License 1.0](https://huggingface.co/{orpheus_bn.MODEL_ID}#license). Use it
only for non-commercial research or to evaluate the model, not at scale or inside another product or service. Audio you
get here falls under the same license, so credit Emrul Hasan Zawad (ehzawad) and cite the model wherever you use it.
Never use it to impersonate anyone, to deceive or to defraud. Commercial or production use needs written permission
(ehzawad@gmail.com). The GPU time comes from your own Hugging Face ZeroGPU quota. Text you enter is only used to make
the audio.
"""
ACCEPT = ("I will use this demo and its audio only for non-commercial research or to evaluate the model, never to "
          "impersonate, deceive or defraud anyone, and I accept the ehzawad Research-Only Non-Commercial Model License 1.0")
EXAMPLES = [
    ["আজকের আবহাওয়াটা খুব সুন্দর, চলো একটু বাইরে ঘুরে আসি।"],
    ["আমাদের দেশের নদীগুলো এখন অনেক শুকিয়ে গেছে। তবুও বর্ষাকালে সব আবার ভরে ওঠে।"],
    ["তুমি কি জানো, ঢাকা শহরে প্রতিদিন কত মানুষ কাজের খোঁজে আসে?"],
]

with gr.Blocks(title="Bangla TTS · Orpheus bn", delete_cache=(600, 600)) as demo:
    gr.Markdown(INTRO)
    text_in = gr.Textbox(label="Bangla text", lines=4, max_length=MAX_CHARS)
    accept = gr.Checkbox(label=ACCEPT, value=False)
    button = gr.Button("Speak", variant="primary")
    audio_out = gr.Audio(label="Speech", type="numpy")
    meta_out = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=[text_in])
    gr.Markdown(FOOTER)
    button.click(speak, inputs=[text_in, accept], outputs=[audio_out, meta_out], concurrency_limit=2)

demo.queue(max_size=32).launch()
