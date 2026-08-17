"""Run the QLoRA intent-router demo on local CPU, or replay its frozen cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter


HERE = Path(__file__).resolve().parent
CACHE_PATH = HERE / "demo_cache.json"
ADAPTER_PATH = HERE / "model" / "adapter"
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
INTENTS = {
    "answer_question",
    "create_task",
    "out_of_scope",
    "place_call",
    "save_memory",
    "set_timer",
}
SYSTEM_PROMPT = """You are an intent router. Classify the user's text into exactly one label.
Allowed labels: answer_question, create_task, out_of_scope, place_call, save_memory, set_timer.
Reply with only the label and no explanation."""


def normalise(text: str) -> str:
    return " ".join(text.casefold().strip().split())


def load_cache() -> tuple[dict[str, str], float, str]:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    predictions = {normalise(row["text"]): row["intent"] for row in cache["predictions"]}
    return predictions, float(cache["latency_ms"]), cache["latency_note"]


def format_line(intent: str, latency_ms: float) -> str:
    """Return the demo's locked output contract."""
    return f"{intent} · {latency_ms:.0f}ms"


def run_cached() -> None:
    predictions, latency_ms, latency_note = load_cache()
    print("Mode: cached QLoRA frozen-golden predictions (not live inference).")
    print(latency_note)
    print("Enter a recorded golden sentence, or press Enter to exit.")

    while True:
        try:
            text = input("> ")
        except EOFError:
            print()
            break
        if not text.strip():
            break

        intent = predictions.get(normalise(text))
        if intent is None:
            print("No cached result for that sentence; no prediction or latency invented.")
            continue
        print(format_line(intent, latency_ms))


def prompt_for(tokenizer, text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_label(raw_output: str) -> str:
    cleaned = raw_output.casefold().strip().replace(" ", "_")
    return next((intent for intent in INTENTS if intent in cleaned), "invalid_output")


def load_local_model():
    if not (ADAPTER_PATH / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Adapter configuration not found: {ADAPTER_PATH}")
    if not any(ADAPTER_PATH.glob("adapter_model.*")):
        raise FileNotFoundError(f"Adapter weights not found: {ADAPTER_PATH}")
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Missing CPU dependencies. Run: pip install -r requirements-cpu.txt"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, use_fast=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer, torch


def run_local() -> None:
    print("Mode: local CPU inference with Qwen2.5-1.5B-Instruct + QLoRA adapter.")
    print("Loading the base model may download several GB the first time.")
    model, tokenizer, torch = load_local_model()
    print("Ready. CPU latency is local demo evidence, not the Colab scorecard latency.")
    print("Enter a sentence, or press Enter to exit.")

    while True:
        try:
            text = input("> ")
        except EOFError:
            print()
            break
        if not text.strip():
            break

        encoded = tokenizer(
            prompt_for(tokenizer, text),
            return_tensors="pt",
            add_special_tokens=False,
        )
        started = perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        elapsed_ms = (perf_counter() - started) * 1000
        new_tokens = generated[0, encoded["input_ids"].shape[1] :]
        raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
        intent = parse_label(raw_output)
        if intent == "invalid_output":
            print(f"Model returned an unrecognised label: {raw_output!r}")
            continue
        print(format_line(intent, elapsed_ms))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Replay frozen cached predictions instead of running local inference.",
    )
    args = parser.parse_args()
    if args.cached:
        run_cached()
    else:
        run_local()


if __name__ == "__main__":
    main()
