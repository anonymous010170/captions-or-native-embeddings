from benchmark_app.dataset_loaders import *
from benchmark_app.retriever import Retriever
from common.paths import DATASETS

import os
import argparse
import json
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from PIL import Image
import torch

def VLM_setup(model_name = "Qwen/Qwen2.5-VL-7B-Instruct"):
    

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
    )

    processor = AutoProcessor.from_pretrained(model_name)

    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    return model, processor

def generate_captions_batch(model, processor, base_text, image_paths,  max_new_tokens=64):
    images = [Image.open(p).convert("RGB") for p in image_paths]

    texts = [base_text] * len(images)

    inputs = processor(
        text=texts,
        images=images,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # Remove prompt tokens keep only the captions 
    input_lens = inputs.input_ids.shape[1]

    generated_only = generated_ids[:, input_lens:]

    captions = processor.batch_decode(
        generated_only,
        skip_special_tokens=True,
    )

    return captions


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
BASE_MESSAGE = {
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": PROMPT},
    ],
}

def save_beir_format(ret:Retriever,output_dir):

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "qrels"), exist_ok=True)

    corpus_data = ret.corpus
    queries_data = ret.queries
    qrels_data= ret.qrels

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
    IMAGE_DIR = DATASETS /"coco_val_images/val2017/"

    parser = argparse.ArgumentParser(description="Caption dataset and convert to BEIR format")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    ret = Retriever(None,None,None,None)
    load_coco_dataset(ret,IMAGE_DIR,MediaType.IMAGE,MediaType.TEXT)


    model,processor = VLM_setup()
    base_text = processor.apply_chat_template(
        [BASE_MESSAGE],
        tokenize=False,
        add_generation_prompt=True,
    )


    batch_size = 16
    corpus = {}

    items = list(ret.corpus.keys())

    for i in range(0, len(items), batch_size):
        batch_ids = items[i:i + batch_size]

        batch_paths = [
            f"{IMAGE_DIR}/{img_id.replace('img_', '')}.jpg"
            for img_id in batch_ids
        ]

        captions = generate_captions_batch(model,processor,base_text,batch_paths)

        for img_id, caption in zip(batch_ids, captions):
            corpus[img_id] = {
                "text": caption.strip()
            }

        print(f"{i + len(batch_ids)} / {len(items)}")

    ret.corpus = corpus



    output_dir = args.output_dir#"datasets/COCO_captions_Qwen2.5-VL-7B-Instruct_promptv2/"

    save_beir_format(ret,output_dir)




if __name__ == "__main__":
    main()
