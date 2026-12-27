import os
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain.chat_models import init_chat_model
from .vectore_store import build_vector_store, load_vector_store, get_retriever

def get_llm():
    return init_chat_model(
        model="openai/gpt-oss-120b",
        model_provider='groq',
        temperature=0.3,
    )
    
def format_document(docs):
    return "\n---\n".join([doc.page_content for doc in docs])

def build_rag_chain(transcript:str):
    llm=get_llm()
    vector_store=build_vector_store(transcript)
    retriever=get_retriever(vector_store,k=4)
    
    prompt=ChatPromptTemplate.from_messages(
        [
            (
             "system",
            """You are an expert meeting assistant. Answer the user's question 
            based ONLY on the meeting transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the meeting transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Context from meeting transcript:
            {context}""",
            ),
            ("human", "{question}"),
        ]
    )
    
    question = RunnableLambda(lambda inputs: inputs["question"])
    rag_chain=(
        {
            "context": question | retriever | RunnableLambda(format_document),
            "question": question,
        }
        | prompt | llm | StrOutputParser()
    )
    return rag_chain

def load_rag_chain():
    vector_store=load_vector_store()
    retrievr=get_retriever()
    llm=get_llm()
    prompt=ChatPromptTemplate.from_messages(
        [
            (
             "system",
            """You are an expert meeting assistant. Answer the user's question 
            based ONLY on the meeting transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the meeting transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Context from meeting transcript:
            {context}""",
            ),
            ("human", "{question}"),
        ]
    )
    
    question = RunnableLambda(lambda inputs: inputs["question"])
    rag_chain=(
        {
            "context": question | retrievr | RunnableLambda(format_document),
            "question": question,
        }
        | prompt | llm | StrOutputParser()
    )
    return rag_chain

def ask_question(rag_chain, question:str)->str:
    print(f"\n🤖 Asking question: {question}")
    answer=rag_chain.invoke({"question":question})
    print(f"💬 Answer: {answer}\n")
    return answer
    