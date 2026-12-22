"""
Caption the MS-COCO val2017 images with a selectable VLM and save the result in BEIR format.

Besides the BEIR files (corpus.jsonl, queries.jsonl, qrels/test.tsv, prompt.txt), every run writes:
  - captions_log.jsonl : one line per image with the caption, raw token usage, latency and attempts.
                         Raw token counts are kept so costs can be recomputed if prices change.
  - cost_summary.json  : token totals, per-image averages, USD cost (standard pricing), the price
                         table used and its date, run settings, and an extrapolation to the full dataset.

Examples
--------
  # Cost test on 20 randomly sampled images (writes to <name>_test20, no BEIR files)
  python VLM_caption_COCO.py --model gpt-6.1-sol --test 20

  # Full run (default output: DATASETS/COCO_captions_<model>_promptv2_r2)
  python VLM_caption_COCO.py --model gpt-6.1-sol

  # Interrupted? Run the same command again: finished images are skipped, failed ones retried.

  # Local Qwen with GPU cost estimate
  python VLM_caption_COCO.py --model qwen2.5-vl-7b-4bit --gpu_hourly_usd 1.20

  # Local model served by Ollama (start the server and `ollama pull qwen2.5vl:7b` first)
  python VLM_caption_COCO.py --model ollama-qwen2.5vl-7b --test 20 --gpu_hourly_usd 1.20
  # Ollama on another machine
  python VLM_caption_COCO.py --model ollama-gemma3-12b --ollama_host http://gpu-box:11434
"""

from benchmark_app.dataset_loaders import *
from benchmark_app.retriever import Retriever
from common.paths import DATASETS

import os
import sys
import argparse
import json
import base64
import time
import random
import shutil
import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


# Kept byte-identical to the prompt used for the existing promptv2 datasets.
PROMPT = (
"""
Write exactly one sentence describing this image in the style of the examples below.
Use natural English with articles. Focus on the main subject, their action or state, and the setting in the style of COCO captions.
Do not interpret, add mood, or speculate about anything not clearly visible.

Examples:
- A man with a red helmet on a small moped on a dirt road.
- A young boy with an umbrella who is touching the horn of a cow.
- An odd looking clock on the side of a building above a large group of people.
- Lounge chairs with umbrellas are lined up on a sandy beach.

Now write one sentence for the image provided.
"""
)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# Prices: USD per 1M tokens, STANDARD (non-batch) tier, as checked on PRICES_CHECKED.
# Thinking / reasoning tokens are billed as output tokens by both providers.
# Defaults for reasoning use the lowest level each model supports; None = provider default
# (kept for the models already captioned, so new runs reproduce the old settings).
PRICES_CHECKED = "2026-10-22"

MODELS = {
    # --- local (transformers) ---
    "qwen2.5-vl-7b-4bit": dict(
        provider="local",
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
    ),
    # --- local (Ollama server) ---
    # model_id is the Ollama tag; add any other vision model you have pulled the same way.
    "ollama-qwen2.5vl-7b": dict(
        provider="ollama", model_id="qwen2.5vl:7b",
    ),
    "ollama-gemma3-12b": dict(
        provider="ollama", model_id="gemma3:12b",
    ),
    "ollama-mistral-small3.2-24b": dict(
        provider="ollama", model_id="mistral-small3.2:24b",
    ),
    "ollama-qwen3.5-9b": dict(
        provider="ollama", model_id="qwen3.5:9b",
    ),
    # --- Google ---
    "gemini-2.5-flash": dict(
        provider="google", model_id="gemini-2.5-flash",
        price_in=0.30, price_out=2.50,
        thinking_level=None,          # original run used the default (dynamic thinking)
    ),
    "gemini-2.5-flash-lite": dict(
        provider="google", model_id="gemini-2.5-flash-lite",
        price_in=0.10, price_out=0.40,
        thinking_level=None,          # thinking is off by default on Flash-Lite
    ),
    "gemini-4-argon": dict(
        provider="google", model_id="gemini-4-argon",
        price_in=2.00, price_out=10.00,
        thinking_level="low",
        price_note="Standard price doubles to $4/$20 on 2026-12-01.",
    ),
    # --- OpenAI ---
    "gpt-4.1-mini": dict(
        provider="openai", model_id="gpt-4.1-mini",
        price_in=0.40, price_out=1.60, price_cached_in=0.10,
        reasoning_effort=None,        # not a reasoning model
        price_note="Retired from the API on 2027-01-14.",
    ),
    "gpt-6-luna": dict(
        provider="openai", model_id="gpt-6-luna",
        price_in=0.10, price_out=0.50, price_cached_in=0.01,
        reasoning_effort="none",
    ),
    "gpt-6.1-sol": dict(
        provider="openai", model_id="gpt-6.1-sol",
        price_in=2.00, price_out=10.00, price_cached_in=0.10,
        reasoning_effort="low",       # lowest level Sol supports (no "none")
    ),
}

LOCAL_PROVIDERS = ("local", "ollama")   # costed by GPU time instead of token prices

DATASET_SUFFIX = "cost_computed"   # existing datasets end in "_promptv2"; this avoids overwriting them
LOG_FILE = "captions_log.jsonl"
SUMMARY_FILE = "cost_summary.json"

MAX_WORKERS = 8
OLLAMA_MAX_WORKERS = 1   # sequential by default so per-image GPU time is not double counted
OLLAMA_MAX_NEW_TOKENS = 64   # same cap as the transformers Qwen run
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0


def image_path_for(image_dir, img_id):
    return f"{image_dir}/{img_id.replace('img_', '')}.jpg"


def empty_usage():
    return dict(input_tokens=0, cached_input_tokens=0, image_tokens=None,
                output_tokens=0, reasoning_tokens=0)


def with_retries(fn, image_path):
    """Run fn() with exponential backoff. Returns (result, attempts)."""
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            return fn(), attempt + 1
        except Exception as e:
            last_err = e
            sleep_time = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{MAX_RETRIES}] {image_path}: {e} (sleeping {sleep_time:.1f}s)")
            time.sleep(sleep_time)
    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Google (Gemini)
# ---------------------------------------------------------------------------
class GeminiCaptioner:
    def __init__(self, spec, thinking_level=None, media_resolution=None):
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model_id = spec["model_id"]

        cfg = {}
        if thinking_level:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        if media_resolution:
            cfg["media_resolution"] = getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{media_resolution.upper()}")
        self.config = types.GenerateContentConfig(**cfg) if cfg else None

    def caption(self, image_path):
        from PIL import Image

        def call():
            img = Image.open(image_path)
            t0 = time.time()
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=[img, PROMPT],      # same order as the original script
                config=self.config,
            )
            latency = time.time() - t0
            if not response.text:
                raise ValueError("empty response text")
            return response, latency

        (response, latency), attempts = with_retries(call, image_path)
        return response.text.strip(), self._usage(response.usage_metadata), latency, attempts

    @staticmethod
    def _usage(um):
        u = empty_usage()
        if um is None:
            return u
        thoughts = um.thoughts_token_count or 0
        u["input_tokens"] = um.prompt_token_count or 0
        u["cached_input_tokens"] = um.cached_content_token_count or 0
        u["reasoning_tokens"] = thoughts
        u["output_tokens"] = (um.candidates_token_count or 0) + thoughts   # billed output
        details = um.prompt_tokens_details or []
        img = [d.token_count or 0 for d in details if "IMAGE" in str(d.modality)]
        u["image_tokens"] = sum(img) if img else None
        return u


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
class OpenAICaptioner:
    def __init__(self, spec, reasoning_effort=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_id = spec["model_id"]
        self.reasoning_effort = reasoning_effort

    def caption(self, image_path):
        suffix = os.path.splitext(image_path)[1].lstrip(".").lower()
        suffix = "jpeg" if suffix == "jpg" else suffix
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        kwargs = dict(
            model=self.model_id,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": PROMPT},
                    {"type": "input_image", "image_url": f"data:image/{suffix};base64,{image_b64}"},
                ],
            }],
        )
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        def call():
            t0 = time.time()
            response = self.client.responses.create(**kwargs)
            latency = time.time() - t0
            if not response.output_text:
                raise ValueError(f"empty response text (status={getattr(response, 'status', '?')})")
            return response, latency

        (response, latency), attempts = with_retries(call, image_path)
        return response.output_text.strip(), self._usage(response.usage), latency, attempts

    @staticmethod
    def _usage(usage):
        u = empty_usage()
        if usage is None:
            return u
        u["input_tokens"] = usage.input_tokens or 0
        u["output_tokens"] = usage.output_tokens or 0          # already includes reasoning tokens
        in_det = getattr(usage, "input_tokens_details", None)
        out_det = getattr(usage, "output_tokens_details", None)
        u["cached_input_tokens"] = (getattr(in_det, "cached_tokens", 0) or 0) if in_det else 0
        u["reasoning_tokens"] = (getattr(out_det, "reasoning_tokens", 0) or 0) if out_det else 0
        return u


# ---------------------------------------------------------------------------
# Ollama (local server, REST API)
# ---------------------------------------------------------------------------
class OllamaCaptioner:
    """
    Calls a running Ollama server via /api/chat (only needs `requests`).

    Decoding mirrors the transformers Qwen run: greedy (temperature 0) and at most 64 new tokens.
    Returned latency is Ollama's own compute time (prompt eval + generation, model loading and
    queueing excluded), so it can be used for the GPU-hours cost like the local Qwen path.
    """

    def __init__(self, spec, host="http://localhost:11434", max_new_tokens=OLLAMA_MAX_NEW_TOKENS,
                 think=None, num_ctx=None):
        import requests
        self.requests = requests
        self.host = host.rstrip("/")
        self.model_id = spec["model_id"]
        self.think = think
        self.options = {"temperature": 0, "seed": 0, "num_predict": max_new_tokens}
        if num_ctx:
            self.options["num_ctx"] = num_ctx

        # Fail fast (instead of retrying every image) if the server is down or the model isn't pulled.
        try:
            r = requests.post(f"{self.host}/api/show", json={"model": self.model_id}, timeout=30)
        except requests.ConnectionError as e:
            sys.exit(f"Cannot reach Ollama at {self.host} ({e}). Is `ollama serve` running?")
        if r.status_code != 200:
            sys.exit(f"Model '{self.model_id}' not available on {self.host} "
                     f"({r.status_code}: {r.text[:200]}). Run: ollama pull {self.model_id}")
        caps = r.json().get("capabilities")
        if caps is not None and "vision" not in caps:
            sys.exit(f"Model '{self.model_id}' does not report vision capability: {caps}")

    def caption(self, image_path):
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        payload = dict(
            model=self.model_id,
            stream=False,
            keep_alive="30m",                 # keep the model in VRAM between requests
            options=self.options,
            messages=[{"role": "user", "content": PROMPT, "images": [image_b64]}],
        )
        if self.think is not None:            # only sent when set: some models reject the field
            payload["think"] = self.think

        def call():
            r = self.requests.post(f"{self.host}/api/chat", json=payload, timeout=600)
            r.raise_for_status()
            data = r.json()
            text = ((data.get("message") or {}).get("content") or "").strip()
            if not text:
                raise ValueError(f"empty response text (done_reason={data.get('done_reason')})")
            return data, text

        (data, text), attempts = with_retries(call, image_path)
        compute_s = ((data.get("prompt_eval_duration") or 0) + (data.get("eval_duration") or 0)) / 1e9
        return text, self._usage(data), compute_s, attempts

    @staticmethod
    def _usage(data):
        # Ollama reports no image/reasoning split. eval_count includes any thinking tokens.
        # prompt_eval_count can be smaller than the full prompt when Ollama reuses its KV cache.
        u = empty_usage()
        u["input_tokens"] = data.get("prompt_eval_count") or 0
        u["output_tokens"] = data.get("eval_count") or 0
        return u


# ---------------------------------------------------------------------------
# Local Qwen2.5-VL (4-bit)
# ---------------------------------------------------------------------------
class QwenCaptioner:
    def __init__(self, spec, batch_size=16, max_new_tokens=64):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        self.torch = torch
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

        quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            spec["model_id"], device_map="auto", torch_dtype=torch.float16,
            quantization_config=quantization_config,
        )
        self.processor = AutoProcessor.from_pretrained(spec["model_id"])
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
        message = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
        self.base_text = self.processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    def caption_batch(self, image_paths):
        """Returns a list of (caption, usage, per_image_seconds)."""
        from PIL import Image
        torch = self.torch
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(
            text=[self.base_text] * len(images), images=images, padding=True, return_tensors="pt",
        ).to(self.model.device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            generated_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_image = (time.time() - t0) / len(images)

        generated_only = generated_ids[:, inputs.input_ids.shape[1]:]
        captions = self.processor.batch_decode(generated_only, skip_special_tokens=True)

        pad_id = self.processor.tokenizer.pad_token_id
        in_counts = inputs.attention_mask.sum(dim=1).tolist()
        out_counts = (generated_only != pad_id).sum(dim=1).tolist()

        results = []
        for cap, n_in, n_out in zip(captions, in_counts, out_counts):
            u = empty_usage()
            u["input_tokens"], u["output_tokens"] = int(n_in), int(n_out)
            results.append((cap.strip(), u, per_image))
        return results


# ---------------------------------------------------------------------------
# Logging, cost and BEIR output
# ---------------------------------------------------------------------------
def load_log(log_path):
    """Returns {img_id: record} for successfully captioned images (last entry wins)."""
    done = {}
    if not log_path.exists():
        return done
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") is None and rec.get("caption"):
                done[rec["_id"]] = rec
            else:
                done.pop(rec["_id"], None)
    return done


def record_cost(usage, spec):
    if spec["provider"] in LOCAL_PROVIDERS:
        return None
    cached = usage["cached_input_tokens"]
    uncached = usage["input_tokens"] - cached
    price_cached = spec.get("price_cached_in", spec["price_in"])
    return (uncached * spec["price_in"] + cached * price_cached + usage["output_tokens"] * spec["price_out"]) / 1e6


def build_summary(records, spec, model_key, settings, n_total, n_failed, gpu_hourly_usd, gpu_name):
    n = len(records)
    keys = ["input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"]
    totals = {k: sum(r["usage"][k] for r in records) for k in keys}
    img_known = [r["usage"]["image_tokens"] for r in records if r["usage"]["image_tokens"] is not None]
    totals["image_tokens"] = sum(img_known) if img_known else None
    caption_tokens = totals["output_tokens"] - totals["reasoning_tokens"]

    summary = dict(
        model=model_key,
        model_id=spec["model_id"],
        provider=spec["provider"],
        settings=settings,
        timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
        n_images_captioned=n,
        n_images_failed=n_failed,
        n_images_full_dataset=n_total,
        token_totals=totals,
        token_means_per_image={k: (v / n if (n and v is not None) else None) for k, v in totals.items()},
        caption_tokens_mean=caption_tokens / n if n else None,
        mean_latency_s=sum(r["latency_s"] for r in records) / n if n else None,
        total_retries=sum(r["attempts"] - 1 for r in records),
    )

    if spec["provider"] in LOCAL_PROVIDERS:
        compute_s = sum(r["latency_s"] for r in records)
        summary["gpu"] = gpu_name
        summary["gpu_compute_hours"] = compute_s / 3600
        summary["gpu_hourly_usd"] = gpu_hourly_usd
        cost = compute_s / 3600 * gpu_hourly_usd if gpu_hourly_usd is not None else None
        summary["cost_note"] = ("Generation time only (model loading excluded). Cost = GPU hours x gpu_hourly_usd."
                                if gpu_hourly_usd is not None else "Pass --gpu_hourly_usd to get a USD estimate.")
        if spec["provider"] == "ollama":
            summary["cost_note"] += (" Ollama: time = prompt_eval_duration + eval_duration per request."
                                     " With max_workers > 1 and OLLAMA_NUM_PARALLEL > 1 requests overlap on the"
                                     " GPU, so the summed time overestimates GPU hours.")
    else:
        cost = sum(r["cost_usd"] for r in records)
        summary["pricing_usd_per_1M_tokens"] = dict(
            tier="standard",
            input=spec["price_in"],
            cached_input=spec.get("price_cached_in", spec["price_in"]),
            output_including_reasoning=spec["price_out"],
            checked_on=PRICES_CHECKED,
            note=spec.get("price_note"),
        )

    summary["cost_usd_total"] = cost
    summary["cost_usd_per_image"] = cost / n if (cost is not None and n) else None
    summary["cost_usd_per_1k_images"] = cost / n * 1000 if (cost is not None and n) else None
    summary["cost_usd_extrapolated_full_dataset"] = cost / n * n_total if (cost is not None and n) else None
    return summary


def save_beir_format(ret: Retriever, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "qrels"), exist_ok=True)

    with open(os.path.join(output_dir, "prompt.txt"), "w", encoding="utf-8") as f:
        f.write(PROMPT)

    with open(os.path.join(output_dir, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for img_id, info in ret.corpus.items():
            f.write(json.dumps({"_id": img_id, "title": info.get("title", ""), "text": info.get("text", "")}) + "\n")

    with open(os.path.join(output_dir, "queries.jsonl"), "w", encoding="utf-8") as f:
        for query_id, text in ret.queries.items():
            f.write(json.dumps({"_id": query_id, "text": text}) + "\n")

    with open(os.path.join(output_dir, "qrels", "test.tsv"), "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for query_id, docs in ret.qrels.items():
            for doc_id, score in docs.items():
                f.write(f"{query_id}\t{doc_id}\t{score}\n")

    print(f"saved BEIR formatted dataset to '{output_dir}/'")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Caption COCO val2017 with a VLM, log token usage/cost, save in BEIR format")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--output_dir", type=str, default=None,
                   help=f"Default: DATASETS/COCO_captions_<model>_{DATASET_SUFFIX} (+ _test<N> in test mode)")
    p.add_argument("--test", type=int, default=None, metavar="N",
                   help="Caption only N randomly sampled images to measure cost; no BEIR files are written")
    p.add_argument("--seed", type=int, default=0, help="Sampling seed for --test")
    p.add_argument("--max_workers", type=int, default=None,
                   help=f"Concurrent requests (default {MAX_WORKERS} for APIs, {OLLAMA_MAX_WORKERS} for Ollama)")
    p.add_argument("--overwrite", action="store_true", help="Delete existing output/logs in output_dir and start over")
    p.add_argument("--allow_failures", action="store_true",
                   help="Write BEIR files even if some images failed (their caption is empty)")
    # Model settings (override the registry defaults)
    p.add_argument("--reasoning_effort", type=str, default=None, help="OpenAI reasoning effort (e.g. none, low)")
    p.add_argument("--thinking_level", type=str, default=None, help="Gemini 3+/4 thinking level (low, medium, high)")
    p.add_argument("--media_resolution", type=str, default=None, choices=["low", "medium", "high"],
                   help="Gemini image resolution (provider default if unset)")
    # Local model
    p.add_argument("--gpu_hourly_usd", type=float, default=None, help="GPU price per hour, for local-model cost")
    p.add_argument("--qwen_batch_size", type=int, default=16)
    # Ollama
    p.add_argument("--ollama_host", type=str, default="http://localhost:11434", help="Ollama server URL")
    p.add_argument("--ollama_think", type=str, default=None, choices=["true", "false"],
                   help="Set 'false' for thinking-capable models (otherwise thinking eats the 64-token budget); "
                        "leave unset for models without a thinking mode")
    p.add_argument("--ollama_num_ctx", type=int, default=None, help="Ollama context size (server default if unset)")
    p.add_argument("--gpu_name", type=str, default=None, help="GPU label for the Ollama cost summary")
    return p.parse_args()


def main():
    args = parse_args()
    spec = MODELS[args.model]
    test_mode = args.test is not None
    max_workers = args.max_workers or (OLLAMA_MAX_WORKERS if spec["provider"] == "ollama" else MAX_WORKERS)
    ollama_think = None if args.ollama_think is None else args.ollama_think == "true"

    # NOTE: Maybe change if multiple datasets are used
    IMAGE_DIR = DATASETS / "coco_val_images/val2017/"

    name = f"COCO_captions_{args.model}_{DATASET_SUFFIX}"
    if test_mode:
        name += f"_test{args.test}"
    output_dir = Path(args.output_dir) if args.output_dir else Path(DATASETS) / name
    if test_mode and args.output_dir:
        output_dir = output_dir.with_name(output_dir.name + f"_test{args.test}")
    log_path = output_dir / LOG_FILE

    # --- overwrite protection ---
    if output_dir.exists():
        if args.overwrite or test_mode:
            for fname in [LOG_FILE, SUMMARY_FILE, "corpus.jsonl", "queries.jsonl", "prompt.txt"]:
                (output_dir / fname).unlink(missing_ok=True)
            shutil.rmtree(output_dir / "qrels", ignore_errors=True)
        elif (output_dir / "corpus.jsonl").exists():
            sys.exit(f"'{output_dir}' already contains a finished dataset. Use --overwrite or choose another --output_dir.")
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- settings ---
    settings = {"prompt_chars": len(PROMPT)}
    if spec["provider"] == "openai":
        settings["reasoning_effort"] = args.reasoning_effort or spec.get("reasoning_effort")
    elif spec["provider"] == "google":
        settings["thinking_level"] = args.thinking_level or spec.get("thinking_level")
        settings["media_resolution"] = args.media_resolution
    elif spec["provider"] == "ollama":
        settings.update(host=args.ollama_host, temperature=0, seed=0, num_predict=OLLAMA_MAX_NEW_TOKENS,
                        think=ollama_think, num_ctx=args.ollama_num_ctx, max_workers=max_workers)
    else:
        settings.update(quantization="4bit-bnb", batch_size=args.qwen_batch_size, max_new_tokens=64, do_sample=False)

    # --- data ---
    ret = Retriever(None, None, None, None)
    load_coco_dataset(ret, IMAGE_DIR, MediaType.IMAGE, MediaType.TEXT)
    all_ids = list(ret.corpus.keys())
    n_total = len(all_ids)

    if test_mode:
        target_ids = sorted(random.Random(args.seed).sample(all_ids, min(args.test, n_total)))
        settings["test_sample_seed"] = args.seed
    else:
        target_ids = all_ids

    done = load_log(log_path)
    todo = [i for i in target_ids if i not in done]
    print(f"Model: {args.model} | output: {output_dir}")
    print(f"Settings: {settings}")
    if done:
        print(f"Resuming: {len(done)} images already captioned, {len(todo)} to go")

    # --- captioning ---
    failed = {}
    gpu_name = None
    with open(log_path, "a", encoding="utf-8") as log:

        def write(img_id, caption, usage, latency, attempts, error=None):
            rec = dict(_id=img_id, caption=caption, usage=usage, latency_s=latency, attempts=attempts,
                       cost_usd=record_cost(usage, spec), error=error)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if error is None:
                done[img_id] = rec
            else:
                failed[img_id] = error

        if spec["provider"] == "local":
            captioner = QwenCaptioner(spec, batch_size=args.qwen_batch_size)
            gpu_name = captioner.gpu_name
            for i in range(0, len(todo), captioner.batch_size):
                batch_ids = todo[i:i + captioner.batch_size]
                outs = captioner.caption_batch([image_path_for(IMAGE_DIR, x) for x in batch_ids])
                for img_id, (cap, usage, sec) in zip(batch_ids, outs):
                    if cap:
                        write(img_id, cap, usage, sec, 1)
                    else:
                        write(img_id, "", usage, sec, 1, error="empty caption")
                print(f"{i + len(batch_ids)} / {len(todo)}")
        else:
            if spec["provider"] == "google":
                captioner = GeminiCaptioner(spec, settings["thinking_level"], settings["media_resolution"])
            elif spec["provider"] == "ollama":
                captioner = OllamaCaptioner(spec, args.ollama_host, think=ollama_think,
                                            num_ctx=args.ollama_num_ctx)
                gpu_name = args.gpu_name
            else:
                captioner = OpenAICaptioner(spec, settings["reasoning_effort"])

            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = {ex.submit(captioner.caption, image_path_for(IMAGE_DIR, x)): x for x in todo}
                for k, fut in enumerate(as_completed(futures), 1):
                    img_id = futures[fut]
                    try:
                        cap, usage, latency, attempts = fut.result()
                        write(img_id, cap, usage, latency, attempts)
                    except Exception as e:
                        print(f"  [FAILED] {img_id}: {e}")
                        write(img_id, "", empty_usage(), 0.0, MAX_RETRIES, error=str(e))
                    if k % 50 == 0 or k == len(todo):
                        print(f"{k} / {len(todo)}")

    # --- cost summary ---
    records = [done[i] for i in target_ids if i in done]
    summary = build_summary(records, spec, args.model, settings, n_total, len(failed),
                            args.gpu_hourly_usd, gpu_name)
    with open(output_dir / SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Cost summary ===")
    print(f"Captioned: {len(records)}  Failed: {len(failed)}")
    m = summary["token_means_per_image"]
    if m["input_tokens"] is not None:
        print(f"Mean tokens/image: input {m['input_tokens']:.0f} (image {m['image_tokens'] or 'n/a'}), "
              f"output {m['output_tokens']:.0f} (reasoning {m['reasoning_tokens']:.0f})")
    if summary["cost_usd_per_image"] is not None:
        print(f"Cost: ${summary['cost_usd_total']:.4f} total, ${summary['cost_usd_per_1k_images']:.3f} per 1k images")
        print(f"Extrapolated to all {n_total} images: ${summary['cost_usd_extrapolated_full_dataset']:.2f} (standard pricing)")
    print(f"Summary written to {output_dir / SUMMARY_FILE}")

    if test_mode:
        print("\nSample captions:")
        for r in records[:5]:
            print(f"  {r['_id']}: {r['caption']}")
        return

    # --- BEIR output ---
    if failed and not args.allow_failures:
        print(f"\n{len(failed)} images failed, BEIR files NOT written. "
              f"Run the same command again to retry them, or pass --allow_failures.")
        return

    ret.corpus = {i: {"text": done[i]["caption"] if i in done else ""} for i in all_ids}
    save_beir_format(ret, str(output_dir))


if __name__ == "__main__":
    main()
