from langchain_core.messages import HumanMessage
from langgraph.graph import END, MessagesState, StateGraph

from simple_search_example.nodes import run_agen_reasoning, tool_node

AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1


def should_continue(state: MessagesState) -> str:
    """Decide whether to continue or end based on tool calls."""
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT


flow = StateGraph(MessagesState)

flow.add_node(AGENT_REASON, run_agen_reasoning)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)

flow.add_conditional_edges(AGENT_REASON, should_continue, {END: END, ACT: ACT})
flow.add_edge(ACT, AGENT_REASON)

app = flow.compile()
app.get_graph().draw_mermaid_png(output_file_path="flow.png")


if __name__ == "__main__":
    print("Hello ReAct LangGraph with Function Calling")
    res = app.invoke(
        {
            "messages": [
                HumanMessage(
                    content="What is the temperature in Tokyo? List it, triple it and then check if it matches sherif preferences."
                )
            ]
        }
    )
    # res = app.invoke(HumanMessage(content="What is the temperature in Tokyo? List it, triple it and then check if it matches sherif preferences."))
    print(res["messages"][LAST].content)
