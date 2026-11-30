from pathlib import Path


# --------------------------------------------------
# Project directories
# --------------------------------------------------

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


DATA_DIRECTORY = (
    PROJECT_ROOT /
    "data" /
    "myntradataset"
)


IMAGE_DIRECTORY = (
    DATA_DIRECTORY /
    "images"
)


STYLES_PATH = (
    DATA_DIRECTORY /
    "styles.csv"
)


MODEL_DIRECTORY = (
    PROJECT_ROOT /
    "models"
)


OUTPUT_DIRECTORY = (
    PROJECT_ROOT /
    "outputs" /
    "day17"
)


SEARCH_OUTPUT_DIRECTORY = (
    OUTPUT_DIRECTORY /
    "search_results"
)


VOICE_OUTPUT_DIRECTORY = (
    OUTPUT_DIRECTORY /
    "voice"
)


# --------------------------------------------------
# Generated files
# --------------------------------------------------

EMBEDDINGS_PATH = (
    MODEL_DIRECTORY /
    "day17_clip_embeddings.pt"
)


CATALOG_PATH = (
    MODEL_DIRECTORY /
    "day17_clip_catalog.csv"
)


# --------------------------------------------------
# Hugging Face models
# --------------------------------------------------

CLIP_MODEL = (
    "openai/clip-vit-base-patch32"
)


TTS_MODEL = (
    "suno/bark-small"
)


# --------------------------------------------------
# Search configuration
# --------------------------------------------------

# Keep this limited for laptop performance.
MAX_CATALOG_IMAGES = 500

CLIP_BATCH_SIZE = 16

TOP_K_RESULTS = 5


# --------------------------------------------------
# Create output directories
# --------------------------------------------------

MODEL_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


SEARCH_OUTPUT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)


VOICE_OUTPUT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True
)