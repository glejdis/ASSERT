# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""Register the Travel Planner LangGraph container as a Foundry hosted agent.

Workflow:
  1. Build & push the container to ACR:
       az acr build --registry <acr> --image travel-planner-langgraph:<tag> .
  2. Set the env vars below (or use a .env file).
  3. python deploy_agent.py

Required env vars:
  AZURE_AI_PROJECT_ENDPOINT      Foundry project endpoint
  AZURE_OPENAI_ENDPOINT          Azure OpenAI / AI Services endpoint
  AZURE_AI_MODEL_DEPLOYMENT_NAME model deployment name (default: gpt-4.1-mini)
  OPENAI_API_VERSION             API version (default: 2024-12-01-preview)
  CONTAINER_IMAGE                full ACR image tag
"""

import os

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import (
    AgentProtocol,
    HostedAgentDefinition,
    ProtocolVersionRecord,
)
from azure.core.pipeline.policies import CustomHookPolicy
from azure.identity import AzureCliCredential
from dotenv import load_dotenv

load_dotenv()

AGENT_NAME = "travel-planner-langgraph"


def get_env(name: str, required: bool = True, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def main() -> None:
    project_endpoint = get_env("AZURE_AI_PROJECT_ENDPOINT")
    model_deployment = get_env("AZURE_AI_MODEL_DEPLOYMENT_NAME", default="gpt-4.1-mini")
    aoai_endpoint = get_env("AZURE_OPENAI_ENDPOINT")
    api_version = get_env("OPENAI_API_VERSION", default="2024-12-01-preview")
    image_tag = get_env("CONTAINER_IMAGE")
    tenant_id = os.getenv("AZURE_TENANT_ID")

    credential = AzureCliCredential(tenant_id=tenant_id) if tenant_id else AzureCliCredential()

    def _add_preview_header(request):
        request.http_request.headers["Foundry-Features"] = "HostedAgents=V1Preview"

    client = AIProjectClient(
        endpoint=project_endpoint,
        credential=credential,
        per_call_policies=[CustomHookPolicy(raw_request_hook=_add_preview_header)],
    )

    protocols = [ProtocolVersionRecord(protocol=AgentProtocol.RESPONSES, version="v2")]

    agent = client.agents.create_version(
        agent_name=AGENT_NAME,
        description="Travel Planner — LangGraph multi-node agent (intent, research with 5 tools, itinerary, clarification).",
        definition=HostedAgentDefinition(
            container_protocol_versions=protocols,
            cpu="1",
            memory="2Gi",
            image=image_tag,
            environment_variables={
                "AZURE_AI_PROJECT_ENDPOINT": project_endpoint,
                "AZURE_AI_MODEL_DEPLOYMENT_NAME": model_deployment,
                "AZURE_OPENAI_ENDPOINT": aoai_endpoint,
                "OPENAI_API_VERSION": api_version,
            },
        ),
    )

    print(f"Hosted agent '{AGENT_NAME}' created: {agent.id}")


if __name__ == "__main__":
    main()
