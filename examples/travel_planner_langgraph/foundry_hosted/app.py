# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Foundry hosted agent entry point.

Wraps the LangGraph travel planner graph with the
``azure-ai-agentserver-langgraph`` adapter and exposes it over the
Responses (v2) protocol on port 8088.
"""

import logging
import sys

from dotenv import load_dotenv

load_dotenv(override=False)

logger = logging.getLogger("app")
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler(stream=sys.stdout))

from azure.ai.agentserver.langgraph import from_langgraph

from graph import build_graph

if __name__ == "__main__":
    try:
        graph = build_graph()
        adapter = from_langgraph(graph)
        adapter.run()
    except Exception:
        logger.exception("Travel Planner hosted agent failed to start")
        raise
