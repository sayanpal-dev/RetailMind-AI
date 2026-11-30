from pathlib import Path
import os

from dotenv import load_dotenv

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import (
    FAISS
)

from langchain_google_genai import (
    ChatGoogleGenerativeAI
)


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

VECTORSTORE_PATH = (
    ROOT /
    "models" /
    "day18_faiss"
)

load_dotenv(
    ROOT / ".env"
)


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

TOP_K = 4


if not VECTORSTORE_PATH.exists():

    raise FileNotFoundError(
        "Day 18 FAISS store not found. "
        "Run day18_build_vectorstore.py first."
    )


if not os.getenv(
    "GEMINI_API_KEY"
):

    raise ValueError(
        "GEMINI_API_KEY is missing from .env"
    )


# --------------------------------------------------
# 3. Load same embeddings as Day 18
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=(
        "sentence-transformers/"
        "all-MiniLM-L6-v2"
    )
)


# --------------------------------------------------
# 4. Load Day 18 FAISS store
# --------------------------------------------------

vectorstore = FAISS.load_local(
    str(VECTORSTORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)


# --------------------------------------------------
# 5. Load Gemini
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0
)


# --------------------------------------------------
# 6. RAG function
# --------------------------------------------------

def ask_retailmind(
    question
):

    question = str(
        question
    ).strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )


    # ----------------------------------------------
    # Retrieve relevant Day 18 documents
    # ----------------------------------------------

    documents = (
        vectorstore
        .similarity_search(
            question,
            k=TOP_K
        )
    )


    if not documents:

        return {
            "answer": (
                "I couldn't find relevant "
                "information in the RetailMind "
                "knowledge base."
            ),
            "sources": []
        }


    # ----------------------------------------------
    # Build retrieved context
    # ----------------------------------------------

    context_parts = []


    for number, document in enumerate(
        documents,
        start=1
    ):

        source = (
            document.metadata.get(
                "source",
                "unknown"
            )
        )

        context_parts.append(
            f"[Source {number}: {source}]\n"
            f"{document.page_content}"
        )


    context = "\n\n".join(
        context_parts
    )


    # ----------------------------------------------
    # Grounded prompt
    # ----------------------------------------------

    prompt = f"""
You are the RetailMind grounded support assistant.

Answer the question using ONLY the retrieved context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent product or policy information.
3. If the context does not contain the answer,
   say: "I don't know based on the available
   RetailMind knowledge base."
4. Cite supporting passages as [Source 1],
   [Source 2], etc.
5. Keep the answer concise and useful.

RETRIEVED CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""


    # ----------------------------------------------
    # Generate grounded answer
    # ----------------------------------------------

    response = llm.invoke(
        prompt
    )


    # ----------------------------------------------
    # Return sources for verification
    # ----------------------------------------------

    sources = []


    for number, document in enumerate(
        documents,
        start=1
    ):

        sources.append({
            "source_number":
                number,

            "source":
                document.metadata.get(
                    "source",
                    "unknown"
                ),

            "passage":
                document.page_content
        })


    return {
        "answer":
            response.content,

        "sources":
            sources
    }


# --------------------------------------------------
# 7. Terminal assistant
# --------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print("RETAILMIND DAY 19 RAG ASSISTANT")

    print("=" * 60)

    print(
        "Ask about products or Store policies."
    )

    print(
        "Type 'exit' to stop."
    )


    while True:

        question = input(
            "\nQuestion: "
        ).strip()


        if question.lower() in {
            "exit",
            "quit"
        }:

            break


        try:

            result = ask_retailmind(
                question
            )


            print("\nAnswer:")

            print(
                result["answer"]
            )


            print(
                "\nSupporting passages:"
            )


            for source in result[
                "sources"
            ]:

                print(
                    f"\n"
                    f"[Source "
                    f"{source['source_number']}]"
                )

                print(
                    "Source:",
                    source["source"]
                )

                print(
                    source["passage"][
                        :400
                    ]
                )


        except Exception as error:

            print(
                "\nError:",
                error
            )