from dotenv import load_dotenv

from agentic_rag.graph.chains.generation import generation_chain
from agentic_rag.graph.chains.hallucination_grader import GradeHallucinations, hallucination_grader
from agentic_rag.graph.chains.retrieval_grader import retrieval_grader, GradeDocuments
from agentic_rag.graph.chains.router import RouteQuery, question_router
from agentic_rag.ingestion import rag_retriever

load_dotenv()

def test_retrival_grader_answer_yes() -> None:
    question = "agent memory"
    docs = rag_retriever.invoke(question)
    doc_txt = docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_txt}
    )

    assert res.binary_score == "yes"


def test_retrival_grader_answer_no() -> None:
    question = "agent memory"
    docs = rag_retriever.invoke(question)
    doc_txt = docs[1].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": "how to make pizaa", "document": doc_txt}
    )

    assert res.binary_score == "no"


def test_generation_chain() -> None:
    question = "agent memory"
    docs = rag_retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    print(generation)


def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = rag_retriever.invoke(question)

    generation = generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )
    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = rag_retriever.invoke(question)

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": docs,
            "generation": "In order to make pizza we need to first start with the dough",
        }
    )
    assert not res.binary_score


def test_router_to_vectorstore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "vectorstore"


def test_router_to_websearch() -> None:
    question = "how to make pizza"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "websearch"