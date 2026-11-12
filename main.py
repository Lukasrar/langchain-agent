from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

llm = ChatOllama(temperature=0, model="qwen3:4b")
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Find up to 3 LinkedIn job openings for full-stack engineers "
                    "using React and FastAPI, remote from anywhere, paid in USD. "
                    "Summarize each opening using only information from the search "
                    "results. Do not invent or alter URLs. If fewer than 3 relevant "
                    "openings are found, say so."
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
