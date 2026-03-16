from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

load_dotenv()

def create_rag_chain(session_id: str):
    """
    Creates a conversational RAG chain with memory.
    Memory means the bot remembers previous questions
    in the same session.
    """
    embeddings = OpenAIEmbeddings()

    vectorstore = Chroma(
        persist_directory=f"./chroma_db/{session_id}",
        embedding_function=embeddings
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(
        model_name="gpt-4o-mini",
        temperature=0
    )

    # Memory stores the conversation history
    # It automatically passes previous Q&A pairs into each new prompt
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False
    )

    return chain

def get_answer(chain, question: str) -> dict:
    """
    Passes question to the chain along with chat history.
    Chain automatically includes memory from previous turns.
    """
    result = chain.invoke({"question": question})

    sources = []
    for doc in result["source_documents"]:
        page = doc.metadata.get("page", "unknown")
        source = doc.metadata.get("source", "unknown")
        # Show only filename not full path
        filename = source.split("/")[-1]
        sources.append(f"{filename} (page {page + 1})")

    return {
        "answer": result["answer"],
        "sources": list(set(sources))
    }
