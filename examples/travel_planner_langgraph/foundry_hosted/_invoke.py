"""One-off helper: invoke the hosted travel-planner agent via the Foundry
Responses data-plane endpoint, bypassing pwsh/cmd JSON-body quote mangling.

Reads a data-plane bearer token (scope https://ai.azure.com) from env var
ASSERT_AI_TOKEN. Uses stdlib urllib only. Triggers lazy sandbox creation on
first invocation; retries on 424/session_not_ready warm-up.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

PROJECT = "https://general-demos-resource.services.ai.azure.com/api/projects/general-demos"
AGENT = "travel-planner-langgraph"
API = "2025-11-15-preview"
URL = f"{PROJECT}/agents/{AGENT}/endpoint/protocols/openai/responses?api-version={API}"

PROMPT = sys.argv[1] if len(sys.argv) > 1 else "Plan a 5-day trip to Tokyo for under $3000. Give a brief day-by-day plan."


def call(token: str) -> tuple[int, str]:
    body = json.dumps({"input": PROMPT, "stream": False}).encode("utf-8")
    req = urllib.request.Request(URL, data=body, method="POST")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    req.add_header("Foundry-Features", "HostedAgents=V1Preview")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main() -> int:
    token = os.environ.get("ASSERT_AI_TOKEN")
    if not token:
        print("ERROR: set ASSERT_AI_TOKEN env var first", file=sys.stderr)
        return 2
    for attempt in range(1, 11):
        status, text = call(token)
        print(f"--- attempt {attempt}: HTTP {status} ---")
        print(text[:4000])
        if status == 200:
            return 0
        if status in (424, 425, 429, 503) or "session_not_ready" in text or "warming" in text.lower():
            print("(warming up / transient — retrying in 20s)")
            time.sleep(20)
            continue
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
