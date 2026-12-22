"""Embed images + VLM captions with a given embedder config, rank captions by
image-caption similarity, and insert the ranking into Supabase.

Usable both as an import (from the notebook) and as a CLI, so models that need
a different transformers version can run in an isolated `uv run --with ...`:

    uv run --with 'transformers>=4.52.0,<5.0.0' python -u populate_vlm_ranking.py \
        --config ../configs/img_text/jinav4_4bit.yaml
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from supabase import create_client

from benchmark_app.embedder import Embedder
from common.types import DenseEmbeddingInput, MediaType, PromptType
from common.utils import load_yaml_config

IMAGE_DIR = "../../annotation_app/images/VLM_CAPTION_RANKING/"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def get_supabase():
    load_dotenv()
    return create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))


def populate_supabase_with_model(config, supabase=None):
    supabase = supabase or get_supabase()
    cfg = load_yaml_config(config)
    embedder = Embedder(
        backend=cfg["embedder"]["backend"],
        dense_name=cfg["embedder"]["dense"],
        vector_size=cfg["embedder"]["dense_vector_size"],
        sparse_name=cfg["embedder"]["sparse"],
    )
    with open(Path(IMAGE_DIR) / "all_captions_merged.json", "r") as f:
        vlm_captions = json.load(f)

    for image_path in Path(IMAGE_DIR).iterdir():
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        img_input = DenseEmbeddingInput(str(image_path), MediaType.IMAGE, prompt_type=PromptType.PASSAGE)
        img_embedding = embedder.embed_batch([img_input])[0]["dense"]

        scored_caps = []
        for model, caption in vlm_captions[image_path.name].items():
            cap_input = DenseEmbeddingInput(caption, MediaType.TEXT, prompt_type=PromptType.QUERY)
            cap_embedding = embedder.embed_batch([cap_input])[0]["dense"]
            scored_caps.append({
                "score": np.dot(cap_embedding, img_embedding).item(),
                "content": caption,
                "data_id": model,
            })

        scored_caps.sort(key=lambda x: x["score"], reverse=True)
        for rank, item in enumerate(scored_caps, start=1):
            item["rank"] = rank

        supabase.table("vlm_ranking_responses").insert({
            "username": cfg["embedder"]["dense"],
            "anchor_id": image_path.name,
            "user_order": scored_caps,
            "task_type": "VLM_CAPTION_RANKING",
        }).execute()
        print(f"inserted {image_path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    populate_supabase_with_model(parser.parse_args().config)
