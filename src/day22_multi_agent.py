from typing import TypedDict
import re

from langgraph.graph import StateGraph, START, END

from day21_tool_agent import (
    check_order_status,
    check_inventory,
    search_retailmind_knowledge
)


# ----------------------------------------
# 1. Shared state
# ----------------------------------------

class RetailState(TypedDict):
    question: str
    tasks: list
    completed: list
    results: list
    next_agent: str
    answer: str


# ----------------------------------------
# 2. Supervisor: identify required tasks
# ----------------------------------------

def supervisor(state: RetailState):

    question = state["question"].lower()

    tasks = []

    if any(word in question for word in [
        "invoice", "order"
    ]):
        tasks.append("order")

    if any(word in question for word in [
        "stock", "inventory", "product code",
        "units sold"
    ]):
        tasks.append("inventory")

    if any(word in question for word in [
        "return", "refund", "policy",
        "delivery", "support"
    ]):
        tasks.append("support")

    if not tasks:
        tasks.append("support")

    pending = [
        task for task in tasks
        if task not in state["completed"]
    ]

    return {
        "tasks": tasks,
        "next_agent": (
            pending[0] if pending else "finish"
        )
    }


# ----------------------------------------
# 3. Order agent
# ----------------------------------------

def order_agent(state: RetailState):

    question = state["question"]

    match = re.search(
        r"(?:invoice|order)\s*(?:number|no\.?|#)?\s*:?\s*([A-Z]?\d{5,7})",
        question*
        re.IGNORECASE
    )

    *f match:
        result = check_or*er_status.invoke({
            "in*oice_number": match.group(1)
     *  })
    else:
        result = (
            "Please provide a valid invoice number."
        )

    return {
        "results": state["results"] + [
            f"ORDER: {result}"
        ],
        "completed": state["completed"] + ["order"]
    }


# ----------------------------------------
# 4. Inventory agent
# ----------------------------------------

def inventory_agent(state: RetailState):

    question = state["question"]

    match = re.search(
        r"(?:stock|inventory|product(?:\s+code)?)\s*(?:code|number|#)?\s*:?\s*([A-Z0-9]{4,12})",
        question,
        re.IGNORECASE
    )

    if match:
        result = check_inventory.invoke({
            "stock_code": match.group(1)
        })
    else:
        result = (
            "Please provide a product stock code."
        )

    return {
        "results": state["results"] + [
            f"INVENTORY: {result}"
        ],
        "completed": state["completed"] + ["inventory"]
    }


# ----------------------------------------
# 5. Support agent
# ----------------------------------------

def support_agent(state: RetailState):

    result = search_retailmind_knowledge.invoke({
        "question": state["question"]
    })

    return {
        "results": state["results"] + [
            f"SUPPORT: {result}"
        ],
        "completed": state["completed"] + ["support"]
    }


# ----------------------------------------
# 6. Supervisor routing
# ----------------------------------------

def route(state: RetailState):
    return state["next_agent"]


# ----------------------------------------
# 7. Final response
# ----------------------------------------

def finish(state: RetailState):

    return {
        "answer": "\n\n".join(state["results"])
    }


# ----------------------------------------
# 8. Build LangGraph
# ----------------------------------------

builder = StateGraph(RetailState)

builder.add_node("supervisor", supervisor)
builder.add_node("order", order_agent)
builder.add_node("inventory", inventory_agent)
builder.add_node("support", support_agent)
builder.add_node("finish", finish)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "order": "order",
        "inventory": "inventory",
        "support": "support",
        "finish": "finish"
    }
)

for agent in ["order", "inventory", "support"]:
    builder.add_edge(agent, "supervisor")

builder.add_edge("finish", END)

graph = builder.compile()


# ----------------------------------------
# 9. Run workflow
# ----------------------------------------

def run_workflow(question):

    initial_state = {
        "question": question,
        "tasks": [],
        "completed": [],
        "results": [],
        "next_agent": "",
        "answer": ""
    }

    return graph.invoke(initial_state)


# ----------------------------------------
# 10. Terminal interface
# ----------------------------------------

if __name__ == "__main__":

    print("\nDAY 22: MULTI-AGENT RETAILMIND")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = run_workflow(question)

            print("\nAgents used:")
            print(result["completed"])

            print("\nAnswer:")
            print(result["answer"])

        except Exception as error:
            print("Error:", error)
