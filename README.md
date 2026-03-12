# ASI One uAgent (Chat + Search + Agentverse)

This project runs a `uAgents` chat agent implemented in `agent.py` with:

- `AgentChatProtocol` message handling
- automatic chat acknowledgements
- AI responses generated via ASI One API
- `/search <query>` handling via LangChain + Tavily
- optional Agentverse registration on startup

## Files

- `agent.py` - main agent implementation and startup flow
- `requirements.txt` - Python dependencies
- `env.example` - environment variable template

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create `.env` from `env.example`:

```bash
cp env.example .env
```

4. Fill environment variables.

Required for AI + search responses:

- `ASI_ONE_API_KEY`
- `TAVILY_API_KEY`

Required for Agentverse registration:

- `AGENTVERSE_KEY`
- `AGENT_SEED_PHRASE`

Optional:

- `AGENT_PORT` (default: `8006`)
- `HOSTING_ENDPOINT` (if you want to force a specific public endpoint)

## Run

```bash
python agent.py
```

By default, the agent starts on `http://0.0.0.0:8006`.

## Current Workflow (`agent.py`)

```mermaid
flowchart TD
    A[Agent startup] --> B{AGENTVERSE_KEY and AGENT_SEED_PHRASE set?}
    B -- Yes --> C[register_chat_agent with README + description]
    B -- No --> D[log warning and continue]
    C --> E[Include AgentChatProtocol and run server]
    D --> E
    E --> F[Receive ChatMessage]
    F --> G[Send ChatAcknowledgement]
    G --> H{Content type}
    H -- StartSessionContent --> I[Send welcome message]
    H -- TextContent --> J[Extract text and trim /search prefix]
    J --> K[Run custom_search_handler]
    K --> L[Send markdown/text response]
    H -- EndSessionContent --> M[Send goodbye + EndSessionContent]
```

## Chat Behavior

- Every incoming `ChatMessage` is acknowledged.
- On session start, the agent sends a welcome message.
- On text input, the agent runs `custom_search_handler(...)`.
- The response sent to chat is plain text/markdown (not a Python dict wrapper).
- On session end, the agent sends a goodbye with `EndSessionContent`.

## Example Prompts

```text
What is agentverse?
/search latest news in agentic AI
Explain machine learning in simple terms
```
