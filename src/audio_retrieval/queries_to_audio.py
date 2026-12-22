from common.paths import *

import argparse
from pathlib import Path

from beir.datasets.data_loader import GenericDataLoader
from kokoro import KPipeline
import soundfile as sf
import spacy

#spacy.load('en_core_web_sm')

def text_to_speech(text: str, pipeline:KPipeline,output_path: str = "output.wav", voice: str = "af_bella"):
    """
    Convert text to speech and save to a WAV file.
    """

    generator = pipeline(text, voice=voice)

    audio_chunks = []

    for _, _, audio in generator:
        audio_chunks.append(audio)

    # concatenate all chunks
    import numpy as np
    final_audio = np.concatenate(audio_chunks)

    # Kokoro uses 24kHz
    sf.write(output_path, final_audio, 24000)
    return output_path

def main():

    parser = argparse.ArgumentParser(description="Preprocess queries and get the respective audio files using a TTS model")

    parser.add_argument("--dataset", type=str,default='scifact')
    parser.add_argument("--voice", type=str,default='af_bella')
    parser.add_argument("--lang_code", type=str,default='a')
    parser.add_argument("--audio_format", type=str,default='wav')
    args = parser.parse_args()

    pipeline = KPipeline(lang_code=args.lang_code)

    dataset_name = args.dataset

    corpus, queries, qrels = GenericDataLoader(f'{DATASETS}/{dataset_name}/').load(split='test')



    
    Path(DATASETS/dataset_name/"audios").mkdir(parents=True, exist_ok=True)
    from tqdm import tqdm
    for idx,query_text in tqdm(queries.items(),desc="Converting queries to audio"):
        text_to_speech(text=query_text,
                       pipeline=pipeline,
                       output_path=DATASETS/dataset_name/"audios"/f"{idx}.{args.audio_format}",
                       voice=args.voice
                       )
    print("Saved all audio files at "+str(DATASETS/dataset_name/"audios"))





if __name__ == "__main__":
    main()
