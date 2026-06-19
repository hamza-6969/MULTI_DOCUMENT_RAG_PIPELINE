import os

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, TextLoader, CSVLoader
from langchain_cohere import CohereEmbeddings, CohereRerank
from langchain_community.vectorstores import Chroma
from langchain_core.load import dumps, loads
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from typing import Literal
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document
from langgraph.graph import START,END,StateGraph
import pprint
from dotenv import load_dotenv

# Load API keys and environment variables from the local .env file.
load_dotenv()

# Fast model for routing, grading, and query generation.
fast_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

# Stronger model for final document-grounded answers.
answer_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Document loading function 

def load_docs(source,source_type) :
    if source_type == "web" :
        loader = WebBaseLoader(source)
        return loader.load()
    elif source_type == "pdf" :
        loader = PyPDFLoader(source)
        return loader.load()
    elif source_type == "txt"  :
        loader = TextLoader(source)
        return loader.load()
    elif source_type == "csv" :
        loader = CSVLoader(source)
        return loader.load()
    else :
        raise ValueError(f"Unsupported source type: {repr(source_type)}")
    
def build_vectorstore(uploaded_files = None , urls = None) :
    os.makedirs("./uploaded_files", exist_ok=True)

    all_docs = []
    
    if urls :
        urls = urls.split("\n") if urls else []
        urls = [url.strip() for url in urls if url.strip()]
        for url in urls :
            doc = load_docs(url,"web")
            all_docs.extend(doc)
    
    if uploaded_files :
        for uploaded_file in uploaded_files :
            file_name = uploaded_file.name 
            file_type = file_name.split(".")[-1].lower().strip()
            file_path = f"./uploaded_files/{file_name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            doc = load_docs(file_path,file_type)
            all_docs.extend(doc)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    split_docs = splitter.split_documents(all_docs)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="rag_docs"
    )

    retriever = vectorstore.as_retriever()

    return retriever



# Source documents used to build the local RAG knowledge base.
# urls = [
#     "https://lilianweng.github.io/posts/2023-06-23-agent/",
#     "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
#     "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"
# ]

# # Load each web page, flatten the loader output, and split it into chunks.
# docs = [WebBaseLoader(url).load() for url in urls]
# docs_list = [item for sublist in docs for item in sublist]
# splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
# split_docs = splitter.split_documents(docs_list)

# Embed chunks into Chroma and expose the vector store through a retriever.
# embd = CohereEmbeddings(model="embed-english-v3.0")
# vectorstore = Chroma.from_documents(split_docs, embd, persist_directory="./chroma_db", collection_name = "rag_docs")
# retriever = vectorstore.as_retriever()

##LLM 

# Tool schemas used by the router LLM.
class web_search(BaseModel):
    """The internet.Use web_search for any query other than RAG-related."""
    query: str = Field(..., description="The query to search the web for.")

class vectorstoresearch(BaseModel):
    """The vector store. Use vectorstore for RAG-related queries."""
    query: str = Field(..., description="The query to search the vectorstore for.")

# Router instructions: choose between vector search, web search, or no tool.
preamble = """
You are a routing assistant.

Rules:
- Use vectorstore ONLY for RAG/Retrieval-Augmented Generation and AI-documentation related questions.
- Use web_search ONLY for weather, news, current events, and internet knowledge.
- If no tool is needed, answer normally without calling any tool call.

DONOT GIVE REASONING FOR YOUR APPROACH TO THE USER. ALWAYS ANSWER IN A CONCISE STRING MANNER.
"""

# Bind the tool schemas so the model can return a tool call as its routing decision.
structured_llm_output = fast_llm.bind_tools(tools=[web_search, vectorstoresearch])

prompt = ChatPromptTemplate.from_messages([
    ("system", preamble),
    ("human","{query}")
])

question_router = prompt | structured_llm_output

# Quick manual router checks.
# response = question_router.invoke({"query":"What is Retrieval-Augmented Generation?"})
# print(response.tool_calls)
# response = question_router.invoke({"query":"What is the weather today?"})
# print(response.tool_calls)
# response = question_router.invoke({"query":"How are you?"})
# print("tool_calls" in response.response_metadata)


#Multi-Query Generation

## GRADING 

# Structured output schema for document relevance grading.
class grading(BaseModel):
    """The grading tool.It gives a score based on the relevance of the retrieved documents to the query."""
    score : Literal["yes", "no"] = Field(...,
                        description = 'Documents are relevant to the query. "Yes" or "No"')
    
# Relevance grader instructions.
preamble = """You are a grading assistant. You will be given a query and a set of retrieved documents. Your \n
if the retrieved document contains any keyword(s) or any semantic meaning related to the query, then return \n 
'yes' otherwise return 'no'. Always answer in yes or no only. Do not give any explanation."""

# Chain that grades whether a retrieved document should be kept.
structured_grading_output = fast_llm.with_structured_output(grading)

grading_prompt = ChatPromptTemplate.from_messages([
    ("system", preamble),
    ("human","query : {query} \n retrieved_docs : {retrieved_docs}")])

# question = "HI how are you?"
# docs = retriever.invoke(question)
retrieval_grader = grading_prompt | structured_grading_output
#response = grading_chain.invoke({"query": question, "retrieved_docs":docs[0].page_content})

#context = ["\n\n".join(doc.page_content for doc in docs)]
prompt = ChatPromptTemplate.from_messages([
 ("system", """
You are a helpful assistant.

Rules:
- Answer ONLY using the retrieved documents.
- If answer is unknown, just say you don't know.
- NEVER provide thoughts, reasoning, plans, or JSON.
- NEVER explain your reasoning.
- Respond in ONE concise sentence only.
"""),

    ("human", """
Query: {query}

Retrieved Documents:
{retrieved_docs}
""")])

rag_chain = prompt | answer_llm | StrOutputParser()
# generation = rag_chain.invoke({"query": question, "retrieved_docs":context[0]})
# print(generation)

# Structured output schema for checking whether the answer is grounded.
class GradeHallucination(BaseModel):
    """The hallucination grader. It checks if the answer generated by the LLM is present in the retrieved documents."""
    hall_score : Literal["yes", "no"] = Field(...,
                        description = 'Answer is grounded to the retrieved documents. "Yes" or "No"')
    
# Chain that verifies the generated answer is supported by retrieved context.
structured_llm = fast_llm.with_structured_output(GradeHallucination)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a hallucination grading assistant. your job is to check whether the answer is grounded/supported with the retrieved documents.\n
     "yes" if the answer is grounded/supported and "no" if the answer is not grounded/supported. Always answer in yes or no only. Do not give any explanation."""),
     ("human","query : {query} \n retrieved_docs : {retrieved_docs} \n answer : {answer}")
])

hallucination_grader = prompt | structured_llm 
#print(hallucination_grader.invoke({"query": question, "retrieved_docs": context[0], "answer": generation}))

# Structured output schema for checking whether the answer resolves the question.
class grader(BaseModel):
    """it checks whether the answer reolves the query or not. It gives a score of "yes" if the answer resolves the query and "no" if it does not resolve the query."""
    score : Literal["yes", "no"] = Field(description = 'Answer resolves the query. "Yes" or "No"')

# Chain that checks whether the answer is useful for the original question.
structured_llm = fast_llm.with_structured_output(grader)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a grading assistant. Your job is to check whether the answer resolves the query or not. "Yes" if the answer resolves the query and "No" if it does not resolve the query. Always answer in yes or no only. Do not give any explanation."""),
    ("human","query : {query} \n answer : {answer}")
])

answer_grader = prompt | structured_llm
#print(answer_grader.invoke({"query": question, "answer": generation}))

##SEARCH ENGINE
# Tavily is used when routing chooses web search or local retrieval is insufficient.
web_search_tool = TavilySearchResults()

# Shared graph state passed between LangGraph nodes.
class GraphState(TypedDict):
    """Represents the state of the graph 
    question : question 
    generation : llm output 
    documents : list of retrieved documents """

    question : str
    questions : List[str]
    generation : str
    documents : List[str]

##Graph Flow

def build_app(retriever):
    # Generate multiple alternate versions of the question for broader retrieval.
    def query_indexer(state: GraphState) -> GraphState:
            
        template = """You are an AI assistant.Your job is to generate 5 differenet questions of the given user question  to retrieve relevant information 
        from the vectorstore.By generating multiple versions of the user question your goal is to overcome the limitation of distance-based 
        similarity search and retrieve more relevant documents.PROVIDE THESE ALTERNATE QUESTIONS SEPERATED BY NEWLINE  . """

        prompt = ChatPromptTemplate.from_messages([("system", template), ("human", "The user question is : {question}")])
        llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)

        generate_queries = prompt | llm | StrOutputParser() | (lambda x :[q.strip()for q in x.split("\n") if q.strip()])

        # # Utility for deduplicating documents after multi-query retrieval.
        # def get_unique_union(Document : list[list]) :
        #     flattened_docs = [dumps(doc) for sublist in Document for doc in sublist]
        #     unique_docs = list(set(flattened_docs)) #set to get unique docs and then back to list
        #     return [loads(doc) for doc in unique_docs]

        return{"questions" : generate_queries.invoke({"question" : state["question"]}) }


    def retrieve(state: GraphState) -> GraphState:
        """retrieves the docs from vector db based on the question 
        """
        # def get_unique_union(Document : list[list]) :
        #     flattened_docs = [dumps(doc) for sublist in Document for doc in sublist]
        #     unique_docs = list(set(flattened_docs)) #set to get unique docs and then back to list
        #     return [loads(doc) for doc in unique_docs]

        # Reciprocal Rank Fusion combines multiple ranked result lists into one ranking.
        def RRF(scores : List[List] , k = 60) :
            fused_scores ={}
            for docs in scores :
                for index,d in enumerate(docs) :
                    doc_str = dumps(d)
                    if doc_str not in fused_scores :
                        fused_scores[doc_str] = 0
                    fused_scores[doc_str] += 1/(index+k) #k is a hyperparameter that can be tuned. It controls the influence of the rank on the final score. A higher k value gives more weight to higher-ranked documents.

            reranked_docs = [loads(doc) for doc,score in sorted(fused_scores.items(), key = lambda x : x[1], reverse=True)]
            
            return reranked_docs 
            
        retrieved_docs = retriever.map().invoke(state["questions"])
        rrf_doc = RRF(retrieved_docs)

        #reranking docs using Cohere Reranker
        compressor = CohereRerank(
        model="rerank-english-v3.0",
        top_n = 5)

        compressed_docs = compressor.compress_documents(rrf_doc,state["question"])

        return {"documents" : compressed_docs}
        



    def llm_fallback(state: GraphState):
        """the llm answers on its own without retrieval and without using any tool"""
        question = state["question"]
        answer = rag_chain.invoke({"query": question, "retrieved_docs": ""})
        return {"generation" : answer}

    def generate(state: GraphState) :
        """Generates an answer based on the retrieved documents and the question"""
        print("----GENERATE----")
        question = state["question"]
        if not isinstance(state["documents"],list) :
            state["documents"] = [state["documents"]]
        context = "\n\n".join(doc.page_content for doc in state["documents"])
        answer = rag_chain.invoke({"query": question, "retrieved_docs": context})
        return {"generation" : answer}

    def grade_documents(state:GraphState) :
        """goes throught all the retrieved documents and checks their relevance to the question.
        If the documents are not relevant, it returns "no" and if they are relevant, it returns "yes" """
        
        f_docs = [] 
        for doc in state["documents"] :
            result = retrieval_grader.invoke({"query": state["question"], "retrieved_docs": doc.page_content})
            if result.score == "yes" :
                print("GRADING RESULT : YES")
                f_docs.append(doc)
            else :
                print("GRADING RESULT : NO")
        return({"documents" : f_docs})

    def web_search(state: GraphState) :
        """calls the web search tool to get more information about the question"""
        print("----WEB SEARCH----")
        question = state["question"]
        search_results = web_search_tool.invoke({"query" : question})
        res = [Document(page_content = result["content"], metadata = {"source" : result["url"]}) for result in search_results]
        return {"documents" : res}

    ## EDGES 

    def route_question(state: GraphState) -> str :
        """routes the question to either retrieval or web search based on the question type"""
        
        question = state["question"]
        source = question_router.invoke({"query": question})
        if not "tool_calls" in source.additional_kwargs:
            return "llm_fallback"
        elif len(source.additional_kwargs["tool_calls"]) == 0 :
            raise "Router cannot decide source"

        if source.additional_kwargs["tool_calls"][0]["function"]["name"] == "vectorstoresearch" :
            print("ROUTER RESULT : VECTORSTORESEARCH/RAG")
            return "vectorstoresearch"
        elif source.additional_kwargs["tool_calls"][0]["function"]["name"] == "web_search" :
            print("ROUTER RESULT : WEB_SEARCH")
            return "web_search"
        else :
            print("Routing question to LLM")
            return "vectorstoresearch"
        
    def decide_to_generate(state:GraphState) :
        print("----Access graded documents----")
        
        f_docs = state["documents"]
        if not f_docs :
            print("No relevant documents.Web Searching...")
            return "web_search"
        else :
            print("Relevant documents found. Generating answer...")
            return "generate"

    def grade_generation_w_question_answer(state:GraphState) :
        """Checks whether the generation is grounded to the retrieved documents or not."""
        question = state["question"]
        generation = state["generation"]
        docs = state["documents"]

        # Hallucination grading needs all document text as one context string.
        context = "\n\n".join([doc.page_content for doc in docs])

        score = hallucination_grader.invoke({"query": question, "retrieved_docs": context, "answer": generation})
        if score.hall_score == "yes" :
            print("Generation is grounded to the retrieved documents.")
            print("Checking if answer resolves the question...")
            score2 = answer_grader.invoke({"query": question, "answer": generation})
            if score2.score == "yes" :
                print("Answer resolves the question. Returning answer...")
                return "useful"
            else :
                print("Answer doesnt resolves the question.")
                return "not useful"
        else :
            print("Generation is not grounded to the retrieved documents.")
            return "not supported"

    ##making the graph
    # Build the graph nodes.
    workflow = StateGraph(GraphState)
    workflow.add_node("query_indexer", query_indexer)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("web_search", web_search) 
    workflow.add_node("generate", generate)
    workflow.add_node("llm_fallback", llm_fallback) 

    # First edge: route the user question to the right starting node.
    workflow.add_conditional_edges(
        START,
        route_question,{
            "vectorstoresearch" : "query_indexer",
            "web_search" : "web_search",
            "llm_fallback" : "llm_fallback"
        }
    )

    # Retrieval/web-search results are both passed into the generator.
    workflow.add_edge("query_indexer","retrieve")
    workflow.add_edge("retrieve","grade_documents")
    workflow.add_edge("web_search","generate")


    # If retrieved documents are relevant, generate. Otherwise, fall back to web search.
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,{
            "web_search" : "web_search",
            "generate" : "generate"
        }
    )

    # After generation, either finish, search the web, or retry generation.
    workflow.add_conditional_edges(
        "generate",
        grade_generation_w_question_answer,{
            "useful" : END  ,
            "not useful" : "web_search",
            "not supported" : "generate"
        }
    )

    workflow.add_edge("llm_fallback",END)

    # Compile the graph into a runnable RAG application.
    rag_app = workflow.compile()

    return rag_app

def ask_question(question: str, rag_app) -> str:
    """Run the RAG workflow and return the final generated answer."""
    inputs = {"question": question}
    final_value = None

    for output in rag_app.stream(inputs):
        for key, value in output.items():
            pprint.pprint(f"Node output - {key} ")
            final_value = value

    if not final_value or "generation" not in final_value:
        return "I could not generate an answer."

    return final_value["generation"]




