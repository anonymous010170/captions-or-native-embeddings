import random
import time
import yaml
import json
import hashlib
import torch
import logging

from common.types import MediaType

logger = logging.getLogger(__name__)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_collection_name(dataset_name,
                        dense_emb_name,
                        sparse_emb_name,
                        corpus_media_type,
                        queries_media_type)->str:
    dense_namespace = "_"+dense_emb_name.replace("/", "-") if dense_emb_name is not None else ""
    sparse_namespace = "_"+sparse_emb_name.replace("/", "-") if sparse_emb_name is not None else ""
    corpus_namespace = "" if corpus_media_type == MediaType.TEXT else f"_{corpus_media_type.name}corpus"
    queries_namespace = "" if queries_media_type == MediaType.TEXT else f"_{queries_media_type.name}queries"
    collection_name = f"{dataset_name}{dense_namespace}{sparse_namespace}{corpus_namespace}{queries_namespace}"
    return collection_name

###################### RATE LIMIT HELPERS #############################################################

from google.api_core import exceptions as google_exceptions
from google.genai import errors as genai_errors  
from openai import RateLimitError, APIError, APIConnectionError
RETRY_EXCEPTIONS = (
    # OpenAI Exceptions
    RateLimitError, 
    APIError, 
    APIConnectionError,
    # Google Exceptions
    google_exceptions.ResourceExhausted, 
    google_exceptions.ServiceUnavailable, 
    google_exceptions.InternalServerError,
    google_exceptions.DeadlineExceeded,  
    # Gemini SDK Exceptions to catch rate limiit 429
    genai_errors.ClientError,
)

def _gemini_retry_error_delay(e):
    details = getattr(e, "details", {})

    error = details.get("error", {})

    retry_delay_str = next(
        (
            d.get("retryDelay")
            for d in error.get("details", [])
            if d.get("@type", "").endswith("RetryInfo")
        ),
        None,
    )

    if retry_delay_str is not None:
        return float(retry_delay_str.rstrip("s"))

    return None

    # logger.warning("Failed to extract retry delay from google retry error, trying with regex")
    # error_str = str(e)
    #
    # json_match = re.search(r"'retryDelay':\s*'([\d.]+)s'", error_str)
    # if json_match:
    #     return float(json_match.group(1))
    #
    # text_match = re.search(r"Please retry in ([\d.]+)s", error_str)
    # if text_match:
    #     return float(text_match.group(1))
    #
    # return None
def _call_exponential_backoff(api_call, max_retries=5, initial_delay=1.):
    curr_attempt = 0
    while True:
        try:
            return api_call()
        except Exception as e:
            if isinstance(e, genai_errors.ClientError) and e.code != 429:
                raise
            if not isinstance(e, RETRY_EXCEPTIONS):
                raise
            curr_attempt += 1
            if curr_attempt > max_retries:
                logger.error("Exceeded number of retries in API call, stopping")
                raise

            server_delay = None
            if isinstance(e, genai_errors.ClientError):
                server_delay = _gemini_retry_error_delay(e)
            if server_delay is not None:
                sleep_time = server_delay + 0.1
                logger.warning(f"gemini API says wait: {server_delay}s. Sleeping {sleep_time:.2f}s")
            else:
                sleep_time = random.uniform(0, min(initial_delay * (2 ** curr_attempt), 60.0))
                logger.warning(f"Retry {curr_attempt}: No API communicated delay found. Fallback to exponential backoff, sleeping {sleep_time:.2f}s")

            time.sleep(sleep_time)
#######################################################################################################################################


###################### YAML CONFIG HELPERS #############################################################
DEFAULT_CONFIG = {
    "retriever": {
        "batch_size": 100,
    },
    "embedder": {
        "backend": "google",
        "dense": None,
        "sparse": None,
        "dense_vector_size": None,
        "batch_size": 100,
    },
    "corpus_media_type": "text",
    "queries_media_type": "text",
    "reranker": {
        "model_name": None,
        "pre_rerank_top_k": None,
    },
}

def load_yaml_config(path):
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return _deep_merge(DEFAULT_CONFIG, raw)

def _deep_merge(defaults: dict, overrides: dict, _parent_key: str = "") -> dict:
    """
    Merges two configs ovverriding fields in the `defaults` config with fields specified in the `ovverrides` config
    """
    result = dict(defaults)
    for k, default_val in defaults.items():
        full_key = f"{_parent_key}.{k}" if _parent_key else k
        if k not in overrides:
            if default_val is not None:
                logger.info(f"Config field '{full_key}' not specified, using the default value: {repr(default_val)}")
        elif isinstance(default_val, dict) and isinstance(overrides[k], dict):
            result[k] = _deep_merge(default_val, overrides[k], full_key)
        else:
            result[k] = overrides[k]
    return result

def _normalize(obj):
    """
    Recursively normalize config so equivalent configs hash identically.
    """
    if isinstance(obj, dict):
        return {k: _normalize(obj[k]) for k in sorted(obj)}
    elif isinstance(obj, list):
        return sorted(_normalize(x) for x in obj)
    else:
        return obj


def make_run_id(
    config_path,
    dataset_name,
    search_type,
    schema_version=3,
):

    """
    Returns a unique deterministic run_id given:
    - yaml config (in v2 use_sound_queries was added)
    - schema_version (used to add new parameters if yaml changes)
    - dataset_name 
    - search_type
    If all this parameters are kept constant it always produces same run_id

    """

    config = load_yaml_config(config_path)
    config = _normalize(config)

    payload = {
        "schema_version": schema_version,
        "dataset_name": dataset_name,
        "search_type": search_type,
        "config": config,
    }
    key = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:16]
