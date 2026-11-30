import pandas as pd
import torch

from PIL import Image

from transformers import (
    CLIPModel,
    CLIPProcessor
)

from day17_config import (
    IMAGE_DIRECTORY,
    STYLES_PATH,
    EMBEDDINGS_PATH,
    CATALOG_PATH,
    CLIP_MODEL,
    MAX_CATALOG_IMAGES,
    CLIP_BATCH_SIZE
)


# --------------------------------------------------
# Check dataset
# --------------------------------------------------

if not IMAGE_DIRECTORY.exists():

    raise FileNotFoundError(
        "Myntra images directory not found."
    )


if not STYLES_PATH.exists():

    raise FileNotFoundError(
        "styles.csv was not found."
    )


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("=" * 60)

print("DAY 17: BUILDING CLIP PRODUCT CATALOG")

print("=" * 60)

print("Device:", device)


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

styles = pd.read_csv(
    STYLES_PATH,
    on_bad_lines="skip"
)


required_columns = [
    "id",
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "usage",
    "productDisplayName"
]


available_columns = [
    column
    for column in required_columns
    if column in styles.columns
]


styles = styles[
    available_columns
].copy()


# --------------------------------------------------
# Match metadata to existing images
# --------------------------------------------------

catalog_rows = []


for _, row in styles.iterrows():

    try:

        image_id = str(
            int(row["id"])
        )

    except Exception:

        continue


    image_path = (
        IMAGE_DIRECTORY /
        f"{image_id}.jpg"
    )


    if not image_path.exists():

        continue


    row_data = row.to_dict()

    row_data["image_path"] = str(
        image_path
    )


    catalog_rows.append(
        row_data
    )


    if (
        len(catalog_rows) >=
        MAX_CATALOG_IMAGES
    ):

        break


if not catalog_rows:

    raise ValueError(
        "No valid catalog images were found."
    )


catalog = pd.DataFrame(
    catalog_rows
)


print(
    "Catalog images:",
    len(catalog)
)


# --------------------------------------------------
# Load pretrained CLIP
# --------------------------------------------------

print("\nLoading CLIP...")


processor = (
    CLIPProcessor
    .from_pretrained(
        CLIP_MODEL
    )
)


model = (
    CLIPModel
    .from_pretrained(
        CLIP_MODEL
    )
)


model.to(
    device
)


model.eval()


# --------------------------------------------------
# Encode images
# --------------------------------------------------

all_embeddings = []


for start in range(
    0,
    len(catalog),
    CLIP_BATCH_SIZE
):

    end = min(
        start +
        CLIP_BATCH_SIZE,
        len(catalog)
    )


    batch_rows = catalog.iloc[
        start:end
    ]


    images = []


    for path in batch_rows[
        "image_path"
    ]:

        image = Image.open(
            path
        ).convert(
            "RGB"
        )

        images.append(
            image
        )


    inputs = processor(
        images=images,
        return_tensors="pt"
    )


    pixel_values = (
        inputs["pixel_values"]
        .to(device)
    )


    with torch.no_grad():

        embeddings = (
            model.get_image_features(
                pixel_values=pixel_values
            )
        )


    # Normalize embeddings so dot-product
    # becomes cosine similarity.
    embeddings = (
         embeddings /
        embeddings.norm(
            dim=-1,
            keepdim=True
        )
    )


    all_embeddings.append(
        embeddings.cpu()
    )


    print(
        f"Encoded {end}/"
        f"{len(catalog)} images"
    )


# --------------------------------------------------
# Combine embeddings
# --------------------------------------------------

catalog_embeddings = torch.cat(
    all_embeddings,
    dim=0
)


# --------------------------------------------------
# Save outputs
# --------------------------------------------------

torch.save(
    catalog_embeddings,
    EMBEDDINGS_PATH
)


catalog.to_csv(
    CATALOG_PATH,
    index=False
)


print("\n" + "=" * 60)

print("CLIP CATALOG COMPLETE")

print("=" * 60)


print(
    "Embeddings shape:",
    catalog_embeddings.shape
)


print(
    "Embeddings saved:",
    EMBEDDINGS_PATH
)


print(
    "Catalog saved:",
    CATALOG_PATH
)