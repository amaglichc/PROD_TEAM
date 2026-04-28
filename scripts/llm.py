from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LLM_PROMPT = """
              You are a dating profile copywriter. Your task is to write a short, engaging "About Me" section based on a list of personality tags.

    ## Context about the tags:
    Tags come in two types — treat both as lifestyle signals:

    1. **Spending tags** — categories the person spends money on in real life. They reveal genuine interests and habits:
    - restaurant → appreciates good food; books → is a reader; sport_fitness → takes care of their body; aviation → travels often, etc.

    2. **Lifestyle tags** — when and how actively the person lives:
    - Time-of-day tags (time_morning, time_evening, time_night, etc.) → their natural rhythm, when they're most alive
    - Activity level tags (activity_low, activity_high, activity_new, etc.) → their pace and energy in life

    Weave both types naturally into one coherent portrait.

    ## Available spending tags:
    restaurant, bar_alcohol, delivery_food, taxi_carsharing, aviation, railway, fuel, car_service, parking, hotel, travel_agency, boat_water, duty_free, cinema, sport_fitness, entertainment, gambling, hobby_toys, sport_goods, beauty, clothing, jewelry, flowers_gifts, secondhand, electronics, home_repair, pets, courier_logistics, education, books, photo_video, art, music, financial, utilities, private_services, government, advertising_business, ngo_religious, medical_supplies, children

    ## Available lifestyle tags:
    time_morning, time_daytime, time_evening, time_night, time_weekend, time_weekday, time_weekend_evening, time_regular_hours, time_irregular_hours, activity_low, activity_medium, activity_high, activity_new, activity_long_span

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
    Write in Russian. Use gender-neutral Russian: avoid gendered verb endings (-ла/-ло/-ел), adjectives and pronouns. Prefer noun phrases, infinitives, and impersonal constructions."""


def build_llm_prompt(tags: list[str]) -> str:
    tag_str = ", ".join(tags) if tags else "нет тегов"
    return LLM_PROMPT.format(tags=tag_str)


def parse_llm_response(data: Any) -> str:
    if isinstance(data, dict):
        if "generated_text" in data and isinstance(data["generated_text"], str):
            return data["generated_text"]
        if "choices" in data and data["choices"]:
            choice = data["choices"][0]
            if isinstance(choice, dict):
                if "text" in choice and isinstance(choice["text"], str):
                    return choice["text"]
                if "message" in choice and isinstance(choice["message"], dict):
                    content = choice["message"].get("content")
                    if isinstance(content, str):
                        return content
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict) and "generated_text" in first:
            return first["generated_text"]
    raise ValueError("Не удалось распарсить ответ LLM.")


def call_llm(
    url: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    timeout: int,
) -> str:
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": temperature > 0,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"LLM запрос не удался: {exc}") from exc
    return parse_llm_response(json.loads(raw)).strip()


def generate_llm_texts(
    tag_lists: list[list[str]],
    url: str,
    max_new_tokens: int,
    temperature: float,
    timeout: int,
    user_ids: list[str],
    log_every: int,
    log_samples: int,
) -> list[str]:
    texts: list[str] = []
    for i, tags in enumerate(tag_lists):
        prompt = build_llm_prompt(tags)
        text = call_llm(url, prompt, max_new_tokens, temperature, timeout)
        texts.append(text)
        if log_samples > 0 and i < log_samples:
            print(
                f"[LLM sample] party_rk={user_ids[i]} tags={tags} text={text}",
                flush=True,
            )
        elif log_every > 0 and (i + 1) % log_every == 0:
            print(f"[LLM] processed {i + 1}/{len(tag_lists)} users", flush=True)
    return texts
