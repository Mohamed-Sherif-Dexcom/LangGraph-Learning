from langchain_classic import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from constants import OLLAMA_MODEL

llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
# prompt = hub.pull("rlm/rag-prompt")
system_message = """
    You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
    Question: {question} 
    Context: {context} 
    Answer:
    """
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_message),
    ]
)

generation_chain = prompt | llm | StrOutputParser()