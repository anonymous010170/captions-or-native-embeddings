from common.paths import *
from .image_effects import *
from pathlib import Path
import argparse
from PIL import Image
import cv2

import logging

from human_machine_retrieval_app.image_effects import apply_transforms, horizontal_flip, perspective_warp
logger = logging.getLogger(__name__)



def main():

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    parser = argparse.ArgumentParser(description="Apply a series of opencv transforms to a dataset")

    parser.add_argument("--input_dataset", type=str,default=str("coco_val_images/val2017"))
    parser.add_argument("--output_dataset", type=str, required=True)
    args = parser.parse_args()

    input_path = DATASETS/ args.input_dataset
    output_path = TRANSFORMED_DATASETS/ args.output_dataset

    output_path.mkdir(parents=True, exist_ok=True)
    transforms = [horizontal_flip,affine_transform,perspective_warp]


    input_path = DATASETS / args.input_dataset


    for img_path in input_path.iterdir():
        if img_path.is_file() and img_path.suffix.lower() in image_extensions:

            in_img = cv2.imread(str(img_path))
            if in_img is None:
                print(f"Failed to read {img_path}")
                continue
            out_img = apply_transforms(in_img,transforms)
            print(output_path / img_path.name)
            success = cv2.imwrite(str(output_path / img_path.name), out_img)







if __name__ == "__main__":
    main()
