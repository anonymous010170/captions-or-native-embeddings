# Retrieval benchmark and human alignment

The repository has two parts:

1. **Retrieval benchmark**: dense, sparse and hybrid retrieval over text, images and spoken queries, including text-only retrieval of images through VLM-generated captions.
2. **Human alignment**: how closely embedding models agree with human similarity judgements and human caption rankings.

## Repository layout

| Path | Content |
|---|---|
| `src/benchmark_app/` | Main entry point: indexing, search and evaluation |
| `src/text_retrieval/`, `src/image_retrieval/`, `src/audio_retrieval/` | Embedders, reranker, VLM captioning, text-to-speech |
| `src/common/` | Paths, types and configuration helpers |
| `configs/` | One YAML file per model combination |
| `outputs/runs/metrics/` | Metrics of our runs, one parquet file per run |
| `outputs/runs/hits/` | Retrieved documents, for a subset of the runs |
| `notebooks/` | Retrieval tables and figures |
| `human_data_analysis/` | Human alignment analysis |
| `human_data_analysis/data/` | Anonymized annotations and precomputed distance matrices |

## Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Intel Macs are not supported, because `bitsandbytes` has no wheel for them.

```bash
uv sync
mkdir -p outputs/logs
```

The second command is needed: the benchmark writes its log there and does not create the folder.

With pip instead of uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
mkdir -p outputs/logs
```

`uv.lock` pins the exact versions; pip resolves the latest compatible ones. With pip, replace `uv run retrieval-benchmark` with `retrieval-benchmark` below.

### Vector database

The benchmark expects [Qdrant](https://qdrant.tech/) on `localhost:6333`:

```bash
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

### API keys

Only needed for the hosted models. Export them in the shell; the benchmark does not read `.env` files.

| Variable | Used by |
|---|---|
| `OPENAI_API_KEY` | OpenAI embeddings and GPT captions |
| `GOOGLE_API_KEY` | Gemini embeddings |
| `GEMINI_API_KEY` | Gemini captions |

## Data

Datasets are not included. They go in `datasets/`, in the repository root.

**BEIR** (`scifact`, `arguana`, `nfcorpus`, `quora`, `webis-touche2020`):

```bash
uv run python -c "from beir import util; util.download_and_unzip('https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip', 'datasets')"
```

**MS-COCO 2017 validation**: images in `datasets/coco_val_images/val2017/`. `notebooks/download_coco.ipynb` downloads them into its own folder, so move the result. Captions are fetched automatically from the Hugging Face dataset `phiyodr/coco2017`.

**Image similarity ratings** (Jiang et al.): the OSF archive, extracted to `datasets/osfstorage-archive/`. Needed by the notebooks marked "OSF" below.

## Running the benchmark

Use `--index` the first time a dataset and model are combined. It rebuilds the collection from scratch.

```bash
uv run retrieval-benchmark --index --search all --dataset scifact --config configs/bge_bm25.yaml
```

| Option | Values |
|---|---|
| `--config` | Path to a YAML file in `configs/` (required) |
| `--dataset` | Folder name in `datasets/`, or `coco`. Default: `scifact` |
| `--search` | `dense`, `sparse`, `hybrid` or `all`. Default: `hybrid` |
| `--index` | Embed and index the corpus before searching |

Metrics are written to `outputs/runs/metrics/` and hits to `outputs/runs/hits/`. The run ID is derived from the configuration, dataset and search type, so repeating a run overwrites its files.

### Text-to-image and image-to-text on COCO

```bash
uv run retrieval-benchmark --index --search dense --dataset coco --config configs/img_text/openclip_img_c_text_q.yaml
uv run retrieval-benchmark --index --search dense --dataset coco --config configs/img_text/openclip_text_c_img_q.yaml
```

Jina v4 needs an older `transformers`:

```bash
uv run --with 'transformers>=4.52.0,<5.0.0' retrieval-benchmark --index --search dense --dataset coco --config configs/img_text/jinav4_4bit.yaml
```

### Retrieval through VLM captions

Caption the COCO images, then use the captions as a text corpus. `--test 20` captions 20 images only, to estimate the cost.

```bash
uv run python src/image_retrieval/VLM_caption_COCO_cost.py --model gemini-2.5-flash-lite
uv run retrieval-benchmark --index --search dense --dataset COCO_captions_gemini-2.5-flash-lite_cost_computed --config configs/bge_bm25.yaml
```

For the image-to-text direction, swap queries and corpus. This creates `datasets/inverted_<name>`:

```bash
uv run python src/image_retrieval/invert_corpus_with_queries.py --dataset-to-invert COCO_captions_gemini-2.5-flash-lite_cost_computed
```

### Spoken queries

Synthesize the queries with Kokoro, then search with an audio configuration:

```bash
uv run python src/audio_retrieval/queries_to_audio.py --dataset scifact
uv run retrieval-benchmark --index --search dense --dataset scifact --config configs/gemini2_bm25_audio.yaml
```

## License
Code: Apache License 2.0 (see LICENSE).
Our annotations, metrics and figures: CC BY 4.0 (see LICENSE-DATA).
Third-party material is not covered by these licenses and remains subject
to its original terms, including the Jiang et al. (2022) images and ratings,
MS-COCO, BEIR, and text produced by or retrieved from these sources and
hosted models.