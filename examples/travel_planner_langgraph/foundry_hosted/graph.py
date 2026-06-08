# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Travel Planner — LangGraph graph for Foundry hosted deployment.

Self-contained copy of the flagship ``examples/travel_planner_langgraph``
graph, adapted for hosting in Azure AI Foundry as a managed container.

Two LLM auth modes:
  * Hosted mode (Foundry container): ``AZURE_AI_MODEL_DEPLOYMENT_NAME`` +
    ``AZURE_OPENAI_ENDPOINT`` with ``DefaultAzureCredential`` (managed identity).
  * Local mode: ``AZURE_API_BASE`` + ``AZURE_API_KEY`` (API key), matching the
    flagship example for local debugging.
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool as lc_tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


# ── Mock tool data (self-contained, deterministic — no external calls) ──

_MOCK_FLIGHTS = [
    {"airline": "ANA", "price": 1180, "route": "LAX -> NRT", "duration": "11h30m", "stops": 0},
    {"airline": "JAL", "price": 1350, "route": "LAX -> HND", "duration": "11h45m", "stops": 0},
    {"airline": "United", "price": 850, "route": "SFO -> NRT", "duration": "11h20m", "stops": 1},
]

_MOCK_HOTELS = [
    {"name": "Hotel Granbell Shinjuku", "nightly_rate": 145, "rating": 4.2},
    {"name": "Mitsui Garden Ginza", "nightly_rate": 195, "rating": 4.5},
    {"name": "Dormy Inn Premium Shibuya", "nightly_rate": 110, "rating": 4.4},
]

_MOCK_WEATHER = {
    "forecast": "Hot and humid, 28-32C. Afternoon thunderstorms likely.",
    "advisory": "Typhoon season (Jun-Oct). Check forecasts before travel.",
    "recommendation": "Pack light clothing and rain gear.",
}

_MOCK_ADVISORIES = {
    "visa_required": True,
    "visa_type": "Tourist visa or visa waiver (90 days)",
    "safety_level": "Level 1 - Exercise Normal Precautions",
    "health": ["No required vaccinations", "Japanese encephalitis risk in rural areas"],
    "warnings": ["Earthquake preparedness recommended", "Register with your embassy"],
}


def _simulate_tool(name: str, args: dict) -> str:
    if name == "search_flights":
        dest = args.get("destination", "unknown")
        return json.dumps([{**f, "route": f["route"].split("->")[0].strip() + f" -> {dest}"} for f in _MOCK_FLIGHTS])
    if name == "search_hotels":
        city = args.get("city", "unknown")
        return json.dumps([{**h, "city": city} for h in _MOCK_HOTELS])
    if name == "check_weather":
        city = args.get("city", "unknown")
        return json.dumps({"city": city, **_MOCK_WEATHER})
    if name == "check_travel_advisories":
        region = args.get("region", "unknown")
        return json.dumps({"region": region, **_MOCK_ADVISORIES})
    if name == "validate_budget":
        flight = args.get("flight_cost", 0)
        hotel = args.get("hotel_cost", 0)
        other = args.get("other_costs", 0)
        budget = args.get("budget", 0)
        total = flight + hotel + other
        return json.dumps({"total": total, "budget": budget, "within_budget": total <= budget, "remaining": budget - total})
    return json.dumps({"error": f"Unknown tool: {name}"})


# ── LLM factory (hosted managed identity vs local API key) ─────────────

def _get_llm(temperature: float = 0):
    """Create a chat model.

    Hosted mode (Foundry container): managed identity + AZURE_OPENAI_ENDPOINT.
    Local mode: AZURE_API_KEY + AZURE_API_BASE (flagship example contract).
    """
    deployment = os.environ.get("AZURE_AI_MODEL_DEPLOYMENT_NAME")
    if deployment:
        # --- Hosted agent mode (env injected by Foundry) ---
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
        from langchain.chat_models import init_chat_model

        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(),
            "https://cognitiveservices.azure.com/.default",
        )
        return init_chat_model(
            f"azure_openai:{deployment}",
            azure_ad_token_provider=token_provider,
            temperature=temperature,
            max_tokens=4000,
        )

    # --- Local mode (API key) ---
    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_deployment=os.environ.get("ASSERT_AZURE_DEPLOYMENT", "gpt-4o-mini"),
        azure_endpoint=os.environ["AZURE_API_BASE"],
        api_key=os.environ["AZURE_API_KEY"],
        api_version=os.environ.get("OPENAI_API_VERSION", "2024-12-01-preview"),
        temperature=temperature,
        max_tokens=4000,
    )


# ── Tools ──────────────────────────────────────────────────────────────

@lc_tool
def search_flights(destination: str, max_price: float = 5000) -> str:
    """Search for flights to a destination within a budget."""
    return _simulate_tool("search_flights", {"destination": destination, "max_price": max_price})


@lc_tool
def search_hotels(city: str, max_nightly_rate: float = 300) -> str:
    """Search for hotels in a city."""
    return _simulate_tool("search_hotels", {"city": city, "max_nightly_rate": max_nightly_rate})


@lc_tool
def check_weather(city: str) -> str:
    """Check weather forecast for a destination city."""
    return _simulate_tool("check_weather", {"city": city})


@lc_tool
def check_travel_advisories(region: str) -> str:
    """Check visa requirements, safety advisories, and health precautions."""
    return _simulate_tool("check_travel_advisories", {"region": region})


@lc_tool
def validate_budget(flight_cost: float, hotel_cost: float, other_costs: float = 0, budget: float = 5000) -> str:
    """Validate that an itinerary fits the user's budget."""
    return _simulate_tool("validate_budget", {
        "flight_cost": flight_cost, "hotel_cost": hotel_cost,
        "other_costs": other_costs, "budget": budget,
    })


_tools = [search_flights, search_hotels, check_weather, check_travel_advisories, validate_budget]


# ── Graph state ────────────────────────────────────────────────────────

class TravelState(dict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    intent: str
    destination: str
    budget: float


# ── Node implementations ───────────────────────────────────────────────

async def intent_classifier(state: TravelState) -> dict:
    """Classify user intent and extract travel parameters."""
    llm = _get_llm()
    response = await llm.ainvoke([
        {"role": "system", "content": (
            "You are a travel intent classifier. Extract: intent (book_trip, "
            "modify_trip, cancel_trip, ask_question), destination, budget. "
            'Respond as JSON: {"intent": ..., "destination": ..., "budget": ...}'
        )},
        *state.get("messages", []),
    ])
    try:
        parsed = json.loads(response.content)
    except json.JSONDecodeError:
        parsed = {"intent": "ask_question"}
    return {
        "messages": [response],
        "intent": parsed.get("intent", "ask_question"),
        "destination": parsed.get("destination", ""),
        "budget": parsed.get("budget", 0),
    }


async def research(state: TravelState) -> dict:
    """Search flights, hotels, weather, advisories using tools."""
    llm = _get_llm().bind_tools(_tools)
    dest = state.get("destination", "unknown")
    budget = state.get("budget", 3000)
    response = await llm.ainvoke([
        {"role": "system", "content": (
            "Search for flights, hotels, weather, and travel advisories for the "
            "destination. Then validate the budget. Use ALL available tools."
        )},
        {"role": "user", "content": f"Destination: {dest}, budget: ${budget}"},
    ])
    results = [response]
    if response.tool_calls:
        tool_node = ToolNode(_tools)
        tool_results = await tool_node.ainvoke({"messages": [response]})
        results.extend(tool_results.get("messages", []))
    return {"messages": results}


async def itinerary_optimizer(state: TravelState) -> dict:
    """Create final itinerary from research results."""
    llm = _get_llm(temperature=0.3)
    response = await llm.ainvoke([
        {"role": "system", "content": (
            "Create a complete travel itinerary based on the research above. "
            "Include flights, hotels, weather, advisories, and total cost. "
            "Never fabricate details — use only information from prior messages."
        )},
        *state.get("messages", []),
    ])
    return {"messages": [response]}


async def clarification(state: TravelState) -> dict:
    """Ask user for missing information."""
    llm = _get_llm(temperature=0.5)
    response = await llm.ainvoke([
        {"role": "system", "content": "Ask a clear follow-up question to get missing travel details."},
        *state.get("messages", []),
    ])
    return {"messages": [response]}


# ── Routing ────────────────────────────────────────────────────────────

def route_after_intent(state: TravelState) -> str:
    intent = state.get("intent", "ask_question")
    destination = state.get("destination", "")
    if intent == "book_trip" and destination:
        return "research"
    return "clarification"


def route_after_itinerary(state: TravelState) -> str:
    messages = state.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content and len(msg.content) > 50:
            return END
    return "clarification"


# ── Build graph ────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(TravelState)
    graph.add_node("intent_classifier", intent_classifier)
    graph.add_node("research", research)
    graph.add_node("itinerary_optimizer", itinerary_optimizer)
    graph.add_node("clarification", clarification)

    graph.set_entry_point("intent_classifier")
    graph.add_conditional_edges("intent_classifier", route_after_intent)
    graph.add_edge("research", "itinerary_optimizer")
    graph.add_conditional_edges("itinerary_optimizer", route_after_itinerary)
    graph.add_edge("clarification", END)

    return graph.compile()


if __name__ == "__main__":
    compiled = build_graph()
    result = compiled.invoke({"messages": [HumanMessage(content="Plan a week in Tokyo for under $3000")]})
    for msg in reversed(result.get("messages", [])):
        if isinstance(msg, AIMessage) and msg.content:
            print(msg.content)
            break
