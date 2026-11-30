from pathlib import Path
import sys

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# -----------------------------
# Paths
# -----------------------------

ROOT = Path(__file__).resolve().parent.parent

VECTORSTORE = ROOT / "models/day18_faiss"


# -----------------------------
# Load embeddings
# -----------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=(
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    )
)


# -----------------------------
# Load FAISS database
# -----------------------------

if not VECTORSTORE.exists():

    raise FileNotFoundError(
        "Day 18 vector store not found. "
        "Run day18_build_vectorstore.py first."
    )


vectorstore = FAISS.load_local(
    str(VECTORSTORE),
    embeddings,
    allow_dangerous_deserialization=True
)


# -----------------------------
# Search function
# -----------------------------

def search(
    query,
    k=5
):

    results = (
        vectorstore
        .similarity_search_with_score(
            query,
            k=k
        )
    )

    print("\n" + "=" * 60)
    print("DAY 18 SEMANTIC SEARCH")
    print("=" * 60)

    print("\nQuery:", query)


    for number, (
        document,
        score
    ) in enumerate(
        results,
        start=1
    ):

        print(
            f"\nResult {number}"
        )

        print(
            "Source:",
            document.metadata.get(
                "source"
            )
        )

        print(
            "Score:",
            round(
                float(score),
                4
            )
        )

        print(
            "Content:",
            document.page_content
        )


# -----------------------------
# Terminal execution
# -----------------------------

if __name__ == "__main__":

    if len(sys.argv) > 1:

        query = " ".join(
            sys.argv[1:]
        )

    else:

        query = input(
            "Enter search query: "
        )


    search(
        query
    )