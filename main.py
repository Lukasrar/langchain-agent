import json

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field


class Source(BaseModel):
    """Scheme for a source used by the agent"""

    url: str = Field(description="The url of the source")


class AgentResponse(BaseModel):
    """Scheme for agent response with answer and sources"""

    answer: str = Field(description="THe agents answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )


llm = ChatOllama(temperature=0, model="qwen3:4b")
search_tool = TavilySearch(
    max_results=3,
    include_domains=["linkedin.com"],
    search_depth="advanced",
)

agent = create_agent(
    model=llm,
    response_format=ProviderStrategy(AgentResponse),
)


def add_sources(
    response: AgentResponse, search_results: list[dict[str, object]]
) -> AgentResponse:
    sources: dict[str, Source] = {}
    for result in search_results:
        url = result.get("url")
        if not isinstance(url, str):
            raise ValueError("Tavily returned a result without a valid URL")
        sources.setdefault(url, Source(url=url))
    return AgentResponse(answer=response.answer, sources=list(sources.values()))


def main():
    query = "full-stack engineer jobs React FastAPI remote anywhere paid in USD"
    search_response = search_tool.invoke({"query": query})
    if "error" in search_response:
        raise RuntimeError(f"Tavily search failed: {search_response['error']}")

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Summarize up to 3 relevant LinkedIn job openings for "
                        "full-stack engineers using React and FastAPI, remote from "
                        "anywhere and paid in USD. Use only facts in these search "
                        "results; do not invent or alter URLs. If fewer than 3 "
                        "relevant openings are found, say so. Search results:\n"
                        f"{json.dumps(search_response['results'], ensure_ascii=False)}"
                    )
                )
            ]
        }
    )
    result["structured_response"] = add_sources(
        result["structured_response"], search_response["results"]
    )

    response = result["structured_response"]
    print(response.answer)

    for source in response.sources:
        print(source.url)


if __name__ == "__main__":
    main()
