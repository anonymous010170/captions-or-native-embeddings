"""Caption the stimuli images with the same VLM, prompt and settings used for COCO.

Run from human_data_analysis/ with GEMINI_API_KEY set. Writes
data/stimuli_captions_<model>.json, read by StimuliDataset(text_source="caption").
Progress is saved after every image, so an interrupted run can be restarted.
"""
import json
from pathlib import Path

from image_retrieval.VLM_caption_COCO_cost import GeminiCaptioner, MODELS
from stimuli_utils import StimuliDataset

MODEL = "gemini-4-argon"
OUT = Path(f"data/stimuli_captions_{MODEL}.json")
SUBSETS = [
    ("Animate", "Object"),
    ("Inanimate", "Object"),
    ("Indoor", "Scene"),
    ("Outdoor", "Scene"),
]


def main():
    spec = MODELS[MODEL]
    captioner = GeminiCaptioner(spec, spec["thinking_level"])
    captions = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    for subset1, subset2 in SUBSETS:
        sd = StimuliDataset(subset1, subset2)
        done = captions.setdefault(subset1, {})
        for idx, path in sd.images_paths.items():
            if str(idx) in done:
                continue
            done[str(idx)] = captioner.caption(str(path))[0]
            OUT.write_text(json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{subset1}: {len(done)} captions")


if __name__ == "__main__":
    main()
