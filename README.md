# LangChain Agent

A Python example that uses LangChain agents and Ollama to search the web with Tavily and summarize relevant LinkedIn job openings for full-stack engineers.

The repository includes two implementations:

- `main.py`: runs a Tavily search directly, passes the results to a structured LangChain agent, and returns a typed answer with source URLs.
- `custom-tool.py`: exposes Tavily search as a LangChain tool and lets the agent decide when to use it.

Both examples look for React and FastAPI roles that are remote, available worldwide, and paid in USD. Results are based only on search output and include source links.

## Requirements

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- A Tavily API key
- The `qwen3:4b` Ollama model

## Setup

Clone the repository and install the project dependencies:

```bash
uv sync
```

Install and run the Ollama model:

```bash
ollama pull qwen3:4b
ollama serve
```

Create a `.env` file in the project root:

```dotenv
TAVILY_API_KEY=your-tavily-api-key

# Optional: enable LangSmith tracing
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=Search Agent
```

You can copy the provided `.env.example` file as a starting point.

## Usage

Run the structured-response example:

```bash
uv run python main.py
```

Run the custom-tool example:

```bash
uv run python custom-tool.py
```

The application prints a summary followed by the corresponding job URLs.

## How It Works

1. Loads configuration from `.env`.
2. Sends a query to Tavily, restricted to LinkedIn results.
3. Uses a local Ollama model through LangChain.
4. Produces a concise summary or agent response without inventing URLs.
5. Prints up to three relevant source links.

## Security

Never commit API keys or `.env` files. The repository's `.gitignore` already excludes local environment files. If an API key has been exposed, revoke it and create a replacement.