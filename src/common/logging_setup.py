from .paths import *
import logging
from datetime import datetime
def setup_logging():
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Log to console
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    # Log to file

    date = datetime.now().strftime("%Y-%m-%d")
    log_file = LOGS / f"text_retrieval_{date}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)

    root.addHandler(ch)
    root.addHandler(fh)
    logging.getLogger("text_retrieval").setLevel(logging.DEBUG)

    noisy = [
            "httpx",
            "httpcore",
            "urllib3",
            "sentence_transformers",
            "beir",
            "huggingface_hub",
        ]

    for lib in noisy:
        logging.getLogger(lib).setLevel(logging.ERROR)

