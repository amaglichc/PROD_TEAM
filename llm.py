"""llm_local.py — генерация «About Me» текстов через локальную LLM."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3-8B")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "./models/qwen"))
MAX_NEW_TOKENS_DEFAULT = int(os.getenv("MAX_NEW_TOKENS", "120"))
TEMPERATURE_DEFAULT = float(os.getenv("TEMPERATURE", "0.3"))

LLM_PROMPT = ("""
              You are a dating profile copywriter. Your task is to write a short, engaging "About Me" section based on a list of personality tags.

    ## Context about the tags:
    Tags come in two types — treat both as lifestyle signals:

    1. **Spending tags** — categories the person spends money on in real life. They reveal genuine interests and habits:
    - restaurant → appreciates good food; books → is a reader; sport_fitness → takes care of their body; aviation → travels often, etc.

    2. **Lifestyle tags** — when and how actively the person lives:
    - Time-of-day tags (time_morning, time_evening, time_night, etc.) → their natural rhythm, when they're most alive
    - Activity level tags (activity_low, activity_high, activity_new, etc.) → their pace and energy in life

    Weave both types naturally into one coherent portrait.

    ## Instructions:
    - Write 2–3 sentences maximum
    - Tone: warm, confident, natural — like a real person, not a resume
    - **Bold** the key words and phrases that best capture the lifestyle
    - Do not list the tags directly — weave them into flowing, human text
    - Avoid openers like "Someone who...", "A person who...", "This is someone..." — start with the essence directly
    - Write in a gender-neutral way: no gendered pronouns or verb/adjective endings
    - Avoid clichés
    - Output only the final text, no explanations

    ## Input:
    Tags: {tags}

    ## Output:
    Write the "About Me" section now.
    Write in Russian. Use gender-neutral Russian: avoid gendered verb endings (-ла/-ло/-ел), adjectives and pronouns. Prefer noun phrases, infinitives, and impersonal constructions.""")


class _ModelState:
    tokenizer: Any = None
    model: Any = None
    device: str = "cpu"
    loaded: bool = False


_state = _ModelState()


def load_model() -> None:
    if _state.loaded:
        return

    _state.device = "cpu"
    dtype = torch.float16 if _state.device == "cuda" else torch.float32

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if (MODEL_DIR / "config.json").exists():
        print(f"[LLM] Loading model from {MODEL_DIR} ...")
        _state.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        _state.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
    else:
        print(f"[LLM] Downloading model {MODEL_ID} from HuggingFace ...")
        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        _state.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        _state.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            config=config,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        print(f"[LLM] Saving model to {MODEL_DIR} ...")
        _state.tokenizer.save_pretrained(MODEL_DIR)
        _state.model.save_pretrained(MODEL_DIR)

    if _state.tokenizer.pad_token_id is None and _state.tokenizer.eos_token_id is not None:
        _state.model.config.pad_token_id = _state.tokenizer.eos_token_id

    _state.model.to(_state.device)
    _state.model.eval()
    _state.loaded = True
    print(f"[LLM] Model ready on {_state.device}")


def call_llm(
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS_DEFAULT,
    temperature: float = TEMPERATURE_DEFAULT,
    repetition_penalty: float = 1.1,
) -> str:
    load_model()

    if hasattr(_state.tokenizer, "apply_chat_template"):
        formatted = _state.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        formatted = prompt


    inputs = _state.tokenizer(formatted, return_tensors="pt")
    inputs = {k: v.to(_state.device) for k, v in inputs.items()}

    with torch.no_grad():
            output_ids = _state.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                repetition_penalty=repetition_penalty,
            )

    prompt_len = inputs["input_ids"].shape[-1]
    gen_ids = output_ids[0][prompt_len:]
    return _state.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def build_llm_prompt(tags: list[str]) -> str:
    tag_str = ", ".join(tags) if tags else "нет тегов"
    return LLM_PROMPT.format(tags=tag_str)


def generate_about_me(tags: list[str], **kwargs: Any) -> str:
    prompt = build_llm_prompt(tags)
    return call_llm(prompt, **kwargs)


def generate_llm_texts(
    tag_lists: list[list[str]],
    user_ids: list[str],
    log_every: int = 100,
    log_samples: int = 3,
    **kwargs: Any,
) -> list[str]:
    texts: list[str] = []
    for i, tags in enumerate(tag_lists):
        text = generate_about_me(tags, **kwargs)
        texts.append(text)

        if log_samples > 0 and i < log_samples:
            print(f"[LLM sample] user={user_ids[i]} tags={tags} → {text}", flush=True)
        elif log_every > 0 and (i + 1) % log_every == 0:
            print(f"[LLM] processed {i + 1}/{len(tag_lists)}", flush=True)

    return texts