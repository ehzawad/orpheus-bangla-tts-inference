"""Inference for ehzawad/orpheus-bangla-emotional-tts: Bangla text in, 24 kHz speech out.

Orpheus is a Llama model that writes SNAC audio codes as ordinary tokens:
  - the prompt is [start of human] + the text's tokens + [end of text, end of human];
  - the model answers [start of AI] [start of speech] <audio tokens> [end of speech];
  - every audio frame is 7 tokens, which are regrouped into SNAC's three code layers (1 + 2 + 4 codes per
    frame) and decoded by hubertsiuzdak/snac_24khz.
Long text is split at sentence ends into pieces of about PIECE_CHARS characters, which keeps the model on
track, and the pieces are joined with a short pause.

Plain text is the input. Writing an emotion as "<happy>text</happy>" or "happy: text" makes this model say the
word "happy" aloud (checked with an ASR round trip), so neither form is used here.
"""
import re

import numpy as np
import torch

MODEL_ID = "ehzawad/orpheus-bangla-emotional-tts"
SNAC_ID = "hubertsiuzdak/snac_24khz"
SR = 24000
START_OF_HUMAN, END_OF_TEXT, END_OF_HUMAN = 128259, 128009, 128260
START_OF_SPEECH, END_OF_SPEECH, PAD = 128257, 128258, 128004
AUDIO_TOKEN_OFFSET = 128266
CODEBOOK = 4096
PIECE_CHARS = 180
MAX_NEW_TOKENS = 2000  # about 24 s of audio per piece


def load(device="cuda", dtype=torch.bfloat16):
    """The tokenizer, the Orpheus model and the SNAC decoder, on `device`."""
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    snac = SNAC.from_pretrained(SNAC_ID).eval().to(device)
    return tokenizer, model, snac


def split_text(text: str, piece_chars: int = PIECE_CHARS) -> list[str]:
    """Sentence-sized pieces of at most about `piece_chars` characters."""
    sentences = [s.strip() for s in re.split(r"(?<=[।!?.])\s+", text.strip()) if s.strip()]
    pieces, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > piece_chars:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def prompt_ids(tokenizer, text: str) -> torch.Tensor:
    ids = tokenizer(text, return_tensors="pt").input_ids  # starts with <|begin_of_text|>
    return torch.cat([torch.tensor([[START_OF_HUMAN]]), ids, torch.tensor([[END_OF_TEXT, END_OF_HUMAN]])], dim=1)


def codes_to_audio(snac, tokens: list[int]) -> np.ndarray:
    """The SNAC codes after the last [start of speech], decoded to float32 audio at SR."""
    if START_OF_SPEECH in tokens:
        tokens = tokens[len(tokens) - tokens[::-1].index(START_OF_SPEECH):]
    if END_OF_SPEECH in tokens:
        tokens = tokens[:tokens.index(END_OF_SPEECH)]
    codes = [t - AUDIO_TOKEN_OFFSET for t in tokens if t >= AUDIO_TOKEN_OFFSET]
    l1, l2, l3 = [], [], []
    for i in range(len(codes) // 7):
        frame = [c - k * CODEBOOK for k, c in enumerate(codes[7 * i:7 * i + 7])]
        if not all(0 <= c < CODEBOOK for c in frame):
            continue  # a malformed frame: skip it rather than decode noise
        l1.append(frame[0])
        l2 += [frame[1], frame[4]]
        l3 += [frame[2], frame[3], frame[5], frame[6]]
    if not l1:
        return np.zeros(0, dtype=np.float32)
    device = next(snac.parameters()).device
    with torch.inference_mode():
        audio = snac.decode([torch.tensor(x, device=device).unsqueeze(0) for x in (l1, l2, l3)])
    return audio.squeeze().float().cpu().numpy()


def synthesize(tokenizer, model, snac, text: str, *, temperature=0.6, top_p=0.95, repetition_penalty=1.1,
               seed=None, pause_s=0.25, max_new_tokens=MAX_NEW_TOKENS) -> np.ndarray:
    """Speech for `text` as float32 audio at SR; empty if the model produced no audio."""
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    out = []
    for piece in split_text(text):
        ids = prompt_ids(tokenizer, piece).to(device)
        with torch.inference_mode():
            gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                 do_sample=True, temperature=temperature, top_p=top_p,
                                 repetition_penalty=repetition_penalty, eos_token_id=END_OF_SPEECH, pad_token_id=PAD)
        audio = codes_to_audio(snac, gen[0, ids.shape[1]:].tolist())
        if len(audio):
            out += [audio, np.zeros(int(pause_s * SR), dtype=np.float32)]
    return np.concatenate(out[:-1]) if out else np.zeros(0, dtype=np.float32)
