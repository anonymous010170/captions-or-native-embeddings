from benchmark_app.dataset_loaders import *
from benchmark_app.retriever import Retriever
from common.paths import DATASETS

import os
import argparse
import json
import base64
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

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

MODEL_NAME = "gpt-4.1-mini"
MAX_WORKERS = 8          # concurrent requests; tune based on your rate limits
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0   # seconds, exponential backoff


def encode_image_b64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def generate_caption_openai(client, image_path, prompt=PROMPT, model=MODEL_NAME):
    """Call the OpenAI Responses API for a single image, with retry/backoff."""
    suffix = os.path.splitext(image_path)[1].lstrip(".").lower()
    if suffix == "jpg":
        suffix = "jpeg"

    image_b64 = encode_image_b64(image_path)

    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/{suffix};base64,{image_b64}",
                            },
                        ],
                    }
                ],
            )
            return response.output_text.strip()
        except Exception as e:
            last_err = e
            sleep_time = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{MAX_RETRIES}] {image_path}: {e} "
                  f"(sleeping {sleep_time:.1f}s)")
            time.sleep(sleep_time)

    raise RuntimeError(f"Failed to caption {image_path} after {MAX_RETRIES} attempts: {last_err}")


def generate_captions_concurrent(client, img_id_to_path, max_workers=MAX_WORKERS):
    """
    img_id_to_path: dict {img_id: image_path}
    returns: dict {img_id: caption}
    """
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_id = {
            executor.submit(generate_caption_openai, client, path): img_id
            for img_id, path in img_id_to_path.items()
        }
        for future in as_completed(future_to_id):
            img_id = future_to_id[future]
            try:
                results[img_id] = future.result()
            except Exception as e:
                print(f"  [FAILED] {img_id}: {e}")
                results[img_id] = ""
    return results


def save_beir_format(ret: Retriever, output_dir):

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "qrels"), exist_ok=True)

    corpus_data = ret.corpus
    queries_data = ret.queries
    qrels_data = ret.qrels

    prompt_file = os.path.join(output_dir, "prompt.txt")
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(PROMPT)

    # corpus.jsonl
    corpus_file = os.path.join(output_dir, "corpus.jsonl")
    with open(corpus_file, "w", encoding="utf-8") as f:
        for img_id, info in corpus_data.items():
            line = {
                "_id": img_id,
                "title": info.get("title", ""),
                "text": info.get("text", "")
            }
            f.write(json.dumps(line) + "\n")

    # queries.jsonl
    queries_file = os.path.join(output_dir, "queries.jsonl")
    with open(queries_file, "w", encoding="utf-8") as f:
        for query_id, text in queries_data.items():
            line = {
                "_id": query_id,
                "text": text
            }
            f.write(json.dumps(line) + "\n")

    # qrels/test.tsv
    qrels_file = os.path.join(output_dir, "qrels", "test.tsv")
    with open(qrels_file, "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for query_id, docs in qrels_data.items():
            for doc_id, score in docs.items():
                f.write(f"{query_id}\t{doc_id}\t{score}\n")

    print(f"saved BEIR formatted dataset to '{output_dir}/'")


def main():

    # NOTE: Maybe change if multiple datasets are used
    IMAGE_DIR = DATASETS / "coco_val_images/val2017/"

    parser = argparse.ArgumentParser(description="Caption dataset with GPT-4.1-mini and convert to BEIR format")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS,
                         help="Number of concurrent OpenAI API requests")
    args = parser.parse_args()

    ret = Retriever(None, None, None, None)
    load_coco_dataset(ret, IMAGE_DIR, MediaType.IMAGE, MediaType.TEXT)

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    batch_size = 16
    corpus = {}

    items = list(ret.corpus.keys())

    for i in range(0, len(items), batch_size):
        batch_ids = items[i:i + batch_size]

        img_id_to_path = {
            img_id: f"{IMAGE_DIR}/{img_id.replace('img_', '')}.jpg"
            for img_id in batch_ids
        }

        captions = generate_captions_concurrent(client, img_id_to_path, max_workers=args.max_workers)

        for img_id, caption in captions.items():
            corpus[img_id] = {
                "text": caption.strip()
            }

        print(f"{i + len(batch_ids)} / {len(items)}")

    ret.corpus = corpus

    output_dir = args.output_dir  # e.g. "datasets/COCO_captions_gpt-4.1-mini_promptv2/"

    save_beir_format(ret, output_dir)


if __name__ == "__main__":
    main()
