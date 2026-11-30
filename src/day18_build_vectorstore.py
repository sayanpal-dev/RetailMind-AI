from pathlib import Path
import pandas as pd

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# -----------------------------
# Paths
# -----------------------------

ROOT = Path(__file__).resolve().parent.parent

STYLES = ROOT / "data/myntradataset/styles.csv"
PRODUCT_INFO = ROOT / "data/day14/product_information.txt"
POLICY = ROOT / "data/day14/support_policy.txt"

VECTORSTORE = ROOT / "models/day18_faiss"


# -----------------------------
# Load product metadata
# -----------------------------

df = pd.read_csv(
    STYLES,
    on_bad_lines="skip"
)

# Limit size for faster execution
df = df.head(1000)

documents = []


for _, row in df.iterrows():

    text = (
        f"Product: {row.get('productDisplayName', '')}. "
        f"Category: {row.get('masterCategory', '')}. "
        f"Subcategory: {row.get('subCategory', '')}. "
        f"Type: {row.get('articleType', '')}. "
        f"Colour: {row.get('baseColour', '')}. "
        f"Gender: {row.get('gender', '')}. "
        f"Season: {row.get('season', '')}. "
        f"Usage: {row.get('usage', '')}."
    )

    documents.append(
        Document(
            page_content=text,
            metadata={
                "source": "product_catalog",
                "product_id": str(
                    row.get("id", "")
                )
            }
        )
    )


# -----------------------------
# Add policy documents
# -----------------------------

for path, source in [
    (PRODUCT_INFO, "product_information"),
    (POLICY, "support_policy")
]:

    if path.exists():

        documents.append(
            Document(
                page_content=path.read_text(
                    encoding="utf-8"
                ),
                metadata={
                    "source": source
                }
            )
        )


# -----------------------------
# Chunk documents
# -----------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=75
)

chunks = splitter.split_documents(
    documents
)

print("Documents:", len(documents))
print("Chunks:", len(chunks))


# -----------------------------
# Embeddings
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=(
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    )
)


# -----------------------------
# Build FAISS vector store
# -----------------------------

vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)


VECTORSTORE.parent.mkdir(
    parents=True,
    exist_ok=True
)


vectorstore.save_local(
    str(VECTORSTORE)
)


print(
    "\nDay 18 vector store saved:"
)

print(VECTORSTORE)