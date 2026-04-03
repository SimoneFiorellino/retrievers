from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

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