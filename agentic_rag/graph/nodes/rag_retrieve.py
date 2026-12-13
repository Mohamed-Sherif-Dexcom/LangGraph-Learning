from typing import Any, Dict

from agentic_rag.graph.graph_state import GraphState
from agentic_rag.ingestion import rag_retriever


def rag_retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RAG RETRIEVE---")
    question = state["question"]

    documents = rag_retriever.invoke(question)
    return {"documents": documents, "question": question}