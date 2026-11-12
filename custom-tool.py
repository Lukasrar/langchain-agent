from typing import Any

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tavily import TavilyClient

tavily = TavilyClient()
search_results: list[dict[str, Any]] = []


@tool
def search(query: str) -> dict[str, Any]:
    """
    Tool that searches over the internet
    Args:
        query: the query to search for
    Returns:
        the search result
    """

    print(f"Searching for {query}")
    response = tavily.search(
        query=query,
        max_results=3,
        include_domains=["linkedin.com"],
    )
    results = response.get("results", [])
    search_results.extend(
        result
        for result in results
        if result.get("url")
        and all(existing.get("url") != result["url"] for existing in search_results)
    )
    return {"results": results}


llm = ChatOllama(temperature=0, model="qwen3:4b")
tools = [search]

agent = create_agent(model=llm, tools=tools)


def main():
    search_results.clear()
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Find up to 3 LinkedIn job openings for full-stack engineers "
                        "using React and FastAPI, remote from anywhere, paid in USD. "
                        "Summarize each opening using only information from the search "
                        "results. Do not invent or alter URLs. If fewer than 3 relevant "
                        "openings are found, say so."
                    )
                )
            ]
        }
    )
    print(result["messages"][-1].content)

    if search_results:
        print("\nJob links returned directly by the search:")
        for result in search_results:
            print(f"- {result.get('title', 'Job opening')}: {result['url']}")
    else:
        print("\nThe search returned no job links.")


if __name__ == "__main__":
    main()
