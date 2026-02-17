import re
from typing import Annotated, TypedDict, List, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun # New free tool

# 1. STATE DEFINITION
class AgentState(TypedDict):
    messages: Annotated[List[dict], add_messages]
    retrieved_docs: List[str]
    is_answer_satisfactory: bool

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Relevant: 'yes' or 'no'")

# 2. INITIALIZE TOOLS
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
llm = ChatOllama(model="deepseek-r1:8b", temperature=0)
search_tool = DuckDuckGoSearchRun()

vectorstore = Chroma(
    collection_name="medical_docs",
    embedding_function=embeddings,
    persist_directory="./medical_db"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# 3. NODES
def retrieve(state: AgentState):
    print("---NODE: RETRIEVING FROM LOCAL DB---")
    user_query = state["messages"][-1].content
    docs = retriever.invoke(user_query)
    return {"retrieved_docs": [d.page_content for d in docs]}

def grade_documents(state: AgentState):
    print("---NODE: GRADING DOCUMENTS---")
    question = state["messages"][-1].content
    docs = state["retrieved_docs"]
    
    if not docs:
        return {"is_answer_satisfactory": False}

    for d in docs:
        score = structured_llm_grader.invoke(f"Is this doc relevant to '{question}'? Doc: {d}")
        if score.binary_score == "yes":
            print("---RESULT: RELEVANT DATA FOUND---")
            return {"is_answer_satisfactory": True}
    
    print("---RESULT: NO RELEVANT DATA---")
    return {"is_answer_satisfactory": False}

def web_search(state: AgentState):
    print("---NODE: SEARCHING THE WEB---")
    question = state["messages"][-1].content
    # Use the search tool to find medical info online
    web_results = search_tool.run(f"medical info: {question}")
    return {"retrieved_docs": [web_results], "is_answer_satisfactory": True}

def generate_answer(state: AgentState):
    print("---NODE: GENERATING FINAL ANSWER---")
    docs = "\n\n".join(state["retrieved_docs"])
    prompt = f"Using this context: {docs}\n\nAnswer the question: {state['messages'][-1].content}"
    response = llm.invoke(prompt)
    return {"messages": [response]}

# 4. GRAPH CONSTRUCTION
def decide_route(state: AgentState) -> Literal["generate", "web_search"]:
    # If the librarian found nothing, go to the web instead of looping
    if state["is_answer_satisfactory"]:
        return "generate"
    else:
        return "web_search"

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate_answer)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents", 
    decide_route, 
    {"generate": "generate", "web_search": "web_search"}
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()