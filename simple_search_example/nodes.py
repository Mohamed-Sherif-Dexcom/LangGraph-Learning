from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode

from simple_search_example.react import llm, tools

SYSTEM_MESSAGE = """
You are a helpful assistant that can use tools to answer questions.
Please check the available tools and use them as needed to answer the user's questions.
"""


def run_agen_reasoning(messages_state: MessagesState) -> MessagesState:
    """
    Run the agent reasoning node
    """
    response = llm.invoke(
        [
            {"role": "system", "content": SYSTEM_MESSAGE},
            *messages_state["messages"],
        ]
    )
    return {"messages": [response]}


tool_node = ToolNode(tools)
