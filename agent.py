import os
import requests
import traceback
from typing import Optional, List
from datetime import datetime
from uuid import uuid4
from pydantic import Field
from langchain_core.language_models.llms import LLM
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_classic.agents import initialize_agent, AgentType
from dotenv import load_dotenv
from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import ChatMessage, ChatAcknowledgement, EndSessionContent, StartSessionContent, TextContent
from uagents_core.contrib.protocols.chat import chat_protocol_spec
from uagents_core.utils.registration import register_chat_agent, RegistrationRequestCredentials


load_dotenv()

UAGENT_NAME = "ASIOneAgent"
SEED_PHRASE = os.getenv("AGENT_SEED_PHRASE")
AGENTVERSE_KEY = os.getenv("AGENTVERSE_KEY")
ASI_ONE_API_KEY = os.getenv("ASI_ONE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
AGENT_PORT = int(os.getenv("AGENT_PORT", "8006"))
HOSTING_ENDPOINT = os.getenv("HOSTING_ENDPOINT")

agent = Agent(
    name=UAGENT_NAME,
    seed=SEED_PHRASE,
    port=AGENT_PORT,
    mailbox=True
)

chat_proto = Protocol(spec=chat_protocol_spec)

README = """# ASI One Agent 🤖

An ASI One agent that demonstrates Agentverse registration, chat protocol, and ASI One API integration.

## Features

- **Agentverse Registration**: Automatically registers with Agentverse for discoverability
- **Chat Protocol**: Full chat protocol implementation with session management
- **ASI One Integration**: Uses ASI One API for AI-powered responses (for now)
- **Multi-turn conversations**: Supports session-based chat interactions

## Prerequisites

- Python 3.10+
- ASI One API key (required for AI-powered responses)
- Agentverse API key (required for registration)

## Usage

### Run Locally

```bash
python agent.py
```

The agent will start on `http://0.0.0.0:8006`

### Example Queries

Once running, send messages to the agent via Agentverse or direct chat protocol:

```
"What is agentic AI?"
"Explain machine learning"
"Hello, how are you?"
```

## Technology Stack

- **uAgents**: Chat protocol communication and agent-to-agent messaging
- **ASI One API**: AI-powered responses
- **Agentverse**: Agent discovery and registration
"""

class CustomLLM(LLM):
    api_key: str = Field(...)
    api_url: str = Field(...)
    model: str = Field(default="asi1")
    temperature: float = Field(default=0.7)
    fun_mode: bool = Field(default=False)
    web_search: bool = Field(default=False)
    # Renamed to avoid shadowing parent attributes
    enable_stream: bool = Field(default=False)
    max_tokens: int = Field(default=1024)

    @property
    def _llm_type(self) -> str:
        return "custom_llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "fun_mode": self.fun_mode,
            "web_search": self.web_search,
            "stream": self.enable_stream,
            "max_tokens": self.max_tokens,
        }
        if stop:
            payload["stop"] = stop

        response = requests.post(self.api_url, headers=headers, json=payload)
        response.raise_for_status()
        response_data = response.json()
        print("API Response:", response_data)  # Debug: inspect the API response
        # Adjust the key ("response") as needed to match your API's actual response format.
        # return response_data.get("response", "")
        return (
            response_data.get("choices", [{}])[0].get("message", {}).get("content", "")
        )


def custom_search_handler(data):
    """
    Uses LangChain to process a search query with the custom LLM.
    Expects a JSON payload with the key "search_query" and returns the result.
    """
    if isinstance(data, str):
        search_query = data
    else:
        search_query = data.get("search_query")
    if not search_query:
        return "Missing search query"

    custom_api_key = os.getenv("ASI_ONE_API_KEY")
    custom_api_url = "https://api.asi1.ai/v1/chat/completions"
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    print("1: ", custom_api_key)
    print("2: ", custom_api_url)
    print("3: ", tavily_api_key)

    if not custom_api_key or not custom_api_url or not tavily_api_key:
        return "Missing API keys"

    try:
        # Initialize your custom LLM
        llm = CustomLLM(api_key=custom_api_key, api_url=custom_api_url, temperature=0.7)
        # Initialize the Tavily search tool
        search = TavilySearchAPIWrapper()
        tavily_tool = TavilySearchResults(
            api_wrapper=search, tavily_api_key=tavily_api_key
        )

        # Initialize the agent with your custom LLM and Tavily search tool
        agent_chain = initialize_agent(
            [tavily_tool],
            llm,
            agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
        )
        # Run the agent chain with the search query
        result = agent_chain.run({"input": search_query})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


def create_text_chat(text: str, end_session: bool = False) -> ChatMessage:
    content = [TextContent(type="text", text=str(text))]
    if end_session:
        content.append(EndSessionContent())

    return ChatMessage(
        timestamp=datetime.utcnow(),
        msg_id=uuid4(),
        content=content,
    )


@chat_proto.on_message(ChatAcknowledgement)
async def handle_acknowledgement(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.info(
        f"Received acknowledgement from {sender} for message {msg.acknowledged_msg_id}"
    )


@chat_proto.on_message(ChatMessage)
async def handle_message(ctx: Context, sender: str, msg: ChatMessage):
    ctx.logger.info(f"Received message from {sender}")

    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.utcnow(),
            acknowledged_msg_id=msg.msg_id,
        ),
    )

    for item in msg.content:
        if isinstance(item, StartSessionContent):
            ctx.logger.info(f"Session started with {sender}")
            welcome_message = create_text_chat(
                "Hello! Send any query and I will run LangChain + Tavily search for you.\n"
                "You can also use: /search <your query>"
            )
            await ctx.send(sender, welcome_message)

        elif isinstance(item, TextContent):
            ctx.logger.info(f"Text message from {sender}: {item.text}")
            query = item.text.strip()
            if query.lower().startswith("/search"):
                query = query[7:].strip()

            search_response = custom_search_handler(query)
            response_message = create_text_chat(search_response)
            await ctx.send(sender, response_message)

        elif isinstance(item, EndSessionContent):
            ctx.logger.info(f"Session ended with {sender}")
            goodbye_message = create_text_chat(
                "Goodbye! Thanks for chatting.", end_session=True
            )
            await ctx.send(sender, goodbye_message)
        else:
            ctx.logger.info(f"Received unexpected content type from {sender}")


@agent.on_event("startup")
async def startup_handler(ctx: Context):
    ctx.logger.info(f"Agent starting: {ctx.agent.name} at {ctx.agent.address}")

    if AGENTVERSE_KEY and SEED_PHRASE:
        try:
            endpoint_url = HOSTING_ENDPOINT
            if not endpoint_url and hasattr(agent, "_endpoints") and agent._endpoints:
                endpoint_url = agent._endpoints[0].url
            elif not endpoint_url:
                endpoint_url = f"http://localhost:{AGENT_PORT}"

            ctx.logger.info(f"Registering with Agentverse using endpoint: {endpoint_url}")

            register_chat_agent(
                "ASI One Agent",
                endpoint_url,
                active=True,
                credentials=RegistrationRequestCredentials(
                    agentverse_api_key=AGENTVERSE_KEY,
                    agent_seed_phrase=SEED_PHRASE,
                ),
                readme=README,
                description="An ASI One agent demonstrating Agentverse registration, chat protocol, and ASI One API integration."
            )
            ctx.logger.info("Registered with Agentverse")
        except Exception as e:
            ctx.logger.error(f"Failed to register with Agentverse: {e}")
            ctx.logger.error(f"Traceback: {traceback.format_exc()}")
    else:
        missing = []
        if not AGENTVERSE_KEY:
            missing.append("AGENTVERSE_KEY")
        if not SEED_PHRASE:
            missing.append("AGENT_SEED_PHRASE")
        ctx.logger.warning(f"{', '.join(missing)} not set, skipping Agentverse registration")


if __name__ == "__main__":
    agent.include(chat_proto, publish_manifest=True)
    agent.run()


