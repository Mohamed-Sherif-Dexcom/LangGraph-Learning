from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

load_dotenv()


@tool
def triple(float_number: float) -> float:
    """
    param num: a number to triple
    returns: the triple of the input number
    """
    print(f"sherif: triple called with {float_number=}")
    return float_number * 3


@tool
def check_sherif_preferences(float_number: float) -> bool:
    """
    param num: a number to triple
    returns: true if the number is greater than 27.0 else false
    """
    print(f"sherif: sherif preferences called with {float_number=}")
    return float_number > 27.0


tools = [TavilySearch(max_results=1), triple, check_sherif_preferences]
llm = ChatOllama(model="gpt-oss", temperature=0, verbose=True).bind_tools(tools)
