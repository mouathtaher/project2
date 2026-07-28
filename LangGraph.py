"""
Day 2 - LangGraph Task: AI Task Manager & Planner Graph
-----------------------------------------------------------
A graph (not a straight-line chain) with four nodes:

  summarize_node    -> breaks raw task input into a list of subtasks
  classify_node     -> tags each subtask as Work / Study / Personal
  prioritize_node   -> an AGENT node that reasons about urgency/importance
  smart_plan_node   -> produces a suggested order to do the tasks in

State flows through all four nodes in order. The "agent" piece is the
prioritize_node: instead of a fixed rule, the LLM is prompted to reason
about urgency and importance and decide priorities itself.
"""

import os
import json
from typing import TypedDict, List, Dict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY in your .env file"

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.2)


# --- Shared state passed between every node ---------------------------------
class PlannerState(TypedDict):
    task_input: str            # raw text the user typed
    subtasks: List[str]        # broken-out list of individual tasks
    classifications: Dict[str, str]   # subtask -> Work/Study/Personal
    priorities: Dict[str, str]        # subtask -> High/Medium/Low
    smart_plan: List[str]      # subtasks in suggested order


# --- Node 1: Summarize / break raw input into subtasks ----------------------
def summarize_node(state: PlannerState) -> PlannerState:
    prompt = ChatPromptTemplate.from_template(
        "Break the following list of tasks into clear, separate subtask "
        "strings. Reply with ONLY a JSON array of strings, no extra text.\n\n"
        "Tasks:\n{task_input}"
    )
    response = llm.invoke(prompt.format(task_input=state["task_input"]))
    subtasks = json.loads(_strip_code_fence(response.content))
    return {**state, "subtasks": subtasks}


# --- Node 2: Classify each subtask -------------------------------------------
def classify_node(state: PlannerState) -> PlannerState:
    prompt = ChatPromptTemplate.from_template(
        "Classify each of the following subtasks into exactly one category: "
        "Work, Study, or Personal. Reply with ONLY a JSON object mapping "
        "each subtask string to its category, no extra text.\n\n"
        "Subtasks:\n{subtasks}"
    )
    response = llm.invoke(prompt.format(subtasks=json.dumps(state["subtasks"])))
    classifications = json.loads(_strip_code_fence(response.content))
    return {**state, "classifications": classifications}


# --- Node 3: Agent decides priority by urgency/importance -------------------
def prioritize_node(state: PlannerState) -> PlannerState:
    # This is the "agent" node: it reasons about urgency and importance
    # rather than following a fixed rule like "Work is always High".
    prompt = ChatPromptTemplate.from_template(
        "You are a task prioritization agent. For each subtask below, "
        "decide a priority of High, Medium, or Low based on urgency and "
        "importance (use your judgment about deadlines, dependencies, and "
        "consequences of delay). Reply with ONLY a JSON object mapping each "
        "subtask string to its priority, no extra text.\n\n"
        "Subtasks with categories:\n{data}"
    )
    combined = {t: state["classifications"].get(t, "Unclassified") for t in state["subtasks"]}
    response = llm.invoke(prompt.format(data=json.dumps(combined)))
    priorities = json.loads(_strip_code_fence(response.content))
    return {**state, "priorities": priorities}


# --- Node 4: Generate the smart plan (suggested order) -----------------------
def smart_plan_node(state: PlannerState) -> PlannerState:
    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    ordered = sorted(
        state["subtasks"],
        key=lambda t: priority_rank.get(state["priorities"].get(t, "Medium"), 1),
    )
    return {**state, "smart_plan": ordered}


def _strip_code_fence(text: str) -> str:
    """Small helper: strips ```json ... ``` fences if the model adds them."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.replace("json", "", 1).strip()
    return text


# --- Build the graph ----------------------------------------------------------
def build_planner_graph():
    graph = StateGraph(PlannerState)
    graph.add_node("summarize", summarize_node)
    graph.add_node("classify", classify_node)
    graph.add_node("prioritize", prioritize_node)
    graph.add_node("smart_plan", smart_plan_node)

    graph.set_entry_point("summarize")
    graph.add_edge("summarize", "classify")
    graph.add_edge("classify", "prioritize")
    graph.add_edge("prioritize", "smart_plan")
    graph.add_edge("smart_plan", END)

    return graph.compile()


planner_graph = build_planner_graph()


def run_planner(task_input: str) -> PlannerState:
    """Runs the full graph on raw task text and returns the final state."""
    initial_state: PlannerState = {
        "task_input": task_input,
        "subtasks": [],
        "classifications": {},
        "priorities": {},
        "smart_plan": [],
    }
    return planner_graph.invoke(initial_state)


if __name__ == "__main__":
    sample_input = (
        "Finish the quarterly report, reply to client emails, study for "
        "the statistics exam on Friday, pick up groceries, call the "
        "dentist to reschedule, and review the new hire's onboarding doc."
    )
    final_state = run_planner(sample_input)

    print("\n=== SUBTASKS ===")
    print(final_state["subtasks"])
    print("\n=== CLASSIFICATIONS ===")
    print(final_state["classifications"])
    print("\n=== PRIORITIES ===")
    print(final_state["priorities"])
    print("\n=== SMART PLAN (suggested order) ===")
    for i, t in enumerate(final_state["smart_plan"], 1):
        print(f"{i}. {t}")