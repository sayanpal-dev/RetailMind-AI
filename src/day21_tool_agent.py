from pathlib import Path
import json
import os

import pandas as pd
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
from langchain_google_genai import ChatGoogleGenerativeAI


# ----------------------------------------
# 1. Configuration
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data/day21"

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)


# ----------------------------------------
# 2. Load transaction data
# ----------------------------------------

def load_transactions():

    csv_path = DATA_DIR / "online_retail_II.csv"
    excel_path = DATA_DIR / "online_retail_II.xlsx"

    if csv_path.exists():
        df = pd.read_csv(csv_path)

    elif excel_path.exists():
        df = pd.read_excel(
            excel_path,
            sheet_name=None,
            engine="openpyxl"
        )
        df = pd.concat(
            df.values(),
            ignore_index=True
        )

    else:
        raise FileNotFoundError(
            "Place online_retail_II.xlsx or "
            "online_retail_II.csv in data/day21/"
        )

    # Support common UCI column variations.
    df.columns = [
        str(col).strip().lower().replace(" ", "")
        for col in df.columns
    ]

    df = df.rename(columns={
        "invoiceno": "invoice",
        "stockcode": "stockcode",
        "unitprice": "price"
    })

    required = {
        "invoice",
        "stockcode",
        "description",
        "quantity"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stockcode"] = df["stockcode"].astype(str).str.strip()

    df["quantity"] = pd.to_numeric(
        df["quantity"],
        errors="coerce"
    ).fillna(0)

    return df


# Load data once.
transactions = load_transactions()


# ----------------------------------------
# 3. Order lookup tool
# ----------------------------------------

@tool
def check_order_status(invoice_number: str) -> str:
    """Look up an invoice number and report its recorded transaction
    status. Does not provide shipping or delivery tracking."""

    rows = transactions[
        transactions["invoice"].str.upper()
        == invoice_number.strip().upper()
    ]

    if rows.empty:
        return f"No invoice found for {invoice_number}."

    cancelled = invoice_number.upper().startswith("C")

    return json.dumps({
        "invoice": invoice_number,
        "status": (
            "Cancellation record"
            if cancelled
            else "Recorded transaction"
        ),
        "line_items": len(rows),
        "total_units": int(rows["quantity"].sum()),
        "note": (
            "Delivery and shipping status are "
            "not available in this dataset."
        )
    })


# ----------------------------------------
# 4. Inventory lookup tool
# ----------------------------------------

@tool
def check_inventory(stock_code: str) -> str:
    """Look up a product stock code and return historical sales
    quantities. Does not provide current warehouse stock."""

    rows = transactions[
        transactions["stockcode"].str.upper()
        == stock_code.strip().upper()
    ]

    if rows.empty:
        return f"No product found for stock code {stock_code}."

    valid_sales = rows[
        (~rows["invoice"].str.upper().str.startswith("C"))
        & (rows["quantity"] > 0)
    ]

    description = rows["description"].dropna()

    return json.dumps({
        "stock_code": stock_code,
        "description": (
            str(description.iloc[0])
            if not description.empty
            else "Unknown"
        ),
        "historical_units_sold": int(
            valid_sales["quantity"].sum()
        ),
        "transaction_lines": len(rows),
        "current_stock": "Not available",
        "note": (
            "Historical sales are not the same "
            "as current inventory."
        )
    })


# ----------------------------------------
# 5. Day 19 RAG lookup tool
# ----------------------------------------

@tool
def search_retailmind_knowledge(question: str) -> str:
    """Search RetailMind product and policy knowledge using the
    Day 19 RAG assistant."""

    try:
        from day19_rag_assistant import ask_retailmind

        result = ask_retailmind(question)

        return json.dumps(
            result,
            default=str
        )

    except Exception as error:
        return (
            "RetailMind knowledge lookup unavailable: "
            f"{error}"
        )


# ----------------------------------------
# 6. Build tool-calling agent
# ----------------------------------------

TOOLS = [
    check_order_status,
    check_inventory,
    search_retailmind_knowledge
]

TOOL_MAP = {
    item.name: item
    for item in TOOLS
}


def ask_day21_agent(question: str):

    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0
    ).bind_tools(TOOLS)

    messages = [
        SystemMessage(content=(
            "You are the RetailMind retail assistant. "
            "Use tools for order, product and policy questions. "
            "Use multiple tools when needed. "
            "Never invent order status, stock quantities, "
            "delivery information or policies. "
            "Clearly distinguish historical sales from "
            "current inventory. If a lookup returns nothing, "
            "say the information is unavailable. "
            "Do not modify orders or inventory."
        )),
        HumanMessage(content=question)
    ]

    used_tools = []

    for _ in range(5):

        response = llm.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return {
                "answer": response.content,
                "tools_used": used_tools
            }

        for call in response.tool_calls:

            name = call["name"]
            args = call["args"]

            if name not in TOOL_MAP:
                result = "Unknown tool requested."
            else:
                try:
                    result = TOOL_MAP[name].invoke(args)
                except Exception as error:
                    result = f"Tool error: {error}"

            used_tools.append({
                "tool": name,
                "arguments": args,
                "result": result
            })

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return {
        "answer": "Tool-call limit reached.",
        "tools_used": used_tools
    }


# ----------------------------------------
# 7. Interactive assistant
# ----------------------------------------

if __name__ == "__main__":

    print("\nDAY 21: RETAILMIND TOOL AGENT")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = ask_day21_agent(question)

            print("\nAnswer:")
            print(result["answer"])

            print("\nTools used:")
            for item in result["tools_used"]:
                print("-", item["tool"])

        except Exception as error:
            print("Error:", error)
