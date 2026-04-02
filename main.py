from unittest import loader

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader

def llm(
    model: str = "phi3:mini",
    temperature: float = 0.5,
    max_tokens: int = 256,
):
    return ChatOllama(
        model=model,
        temperature=temperature,
        num_predict=max_tokens,
    )

def embedding(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    normalize_embeddings: bool = True,
):
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )

def text_splitter(
    data, 
    chunk_size, 
    chunk_overlap
):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = text_splitter.split_documents(data)
    return chunks


def simple_retriever():
    print("Hello from retrievers!")

    loader = TextLoader("companypolicies.txt")
    txt_data = loader.load()

    chunks_txt = text_splitter(txt_data, 200, 20)

    vectordb = Chroma.from_documents(chunks_txt, embedding())

    query = "email policy"
    retriever = vectordb.as_retriever(
        # search_kwargs={"k": 3}, search_type="mmr"
        search_type="similarity_score_threshold", search_kwargs={"score_threshold": 0.4}
    )

    docs = retriever.invoke(query)
    breakpoint()

def multi_query_retriever():
    loader = PyPDFLoader("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ioch1wsxkfqgfLLgmd-6Rw/langchain-paper.pdf")
    pdf_data = loader.load()

    # Split
    chunks_pdf = text_splitter(pdf_data, 500, 20)

    # VectorDB
    vectordb = Chroma.from_documents(documents=chunks_pdf, embedding=embedding())

    from langchain_classic.retrievers.multi_query import MultiQueryRetriever

    query = "What does the paper say about langchain?"

    retriever = MultiQueryRetriever.from_llm(
        retriever=vectordb.as_retriever(), llm=llm()
    )

    import logging

    logging.basicConfig()
    logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

    docs = retriever.invoke(query)
    breakpoint()


if __name__ == "__main__":
    multi_query_retriever()
