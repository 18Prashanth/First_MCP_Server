import asyncio
import os
from dotenv import load_dotenv

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq


async def main():
    # Load variables from .env
    load_dotenv()

    # Ensure the API key is set
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("❌ GROQ_API_KEY not found. Please set it in your .env file.")

    # Define MCP servers (math, weather, etc.)
    client = MultiServerMCPClient({
        "math": {
            "command": "python",
            "args": ["mathserver.py"],
            "transport": "stdio",
        },
        "weather": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http",
        }
    })

    tools = await client.get_tools()

    # Pass the API key explicitly to ChatGroq
    model = ChatGroq(model="llama3-8b-8192", api_key=api_key)

    agent = create_react_agent(model, tools)

    # Run a test query
    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What's (3.0+5.0) * 12.0?"}]}
    )
    print("Math response:", math_response['messages'][-1].content)


    Weather_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What's the weather in New York?"}]}
    )
    print("weather response:", Weather_response['messages'][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
