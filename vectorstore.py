import hashlib
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from loaders import load_document
from config import DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )


def get_vectorstore():

    return Chroma(
        collection_name="document_collection",
        embedding_function=get_embeddings(),
        persist_directory=DB_DIR
    )


def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_file(file_path):

    file_hash = get_file_hash(file_path)

    vectorstore = get_vectorstore()

    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        return "This document is already uploaded."

    documents = load_document(file_path)

    for document in documents:
        document.metadata["file_hash"] = file_hash

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    ids = [
        f"{file_hash}_{index}"
        for index in range(len(chunks))
    ]

    vectorstore.add_documents(
        documents=chunks,
        ids=ids
    )

    return f"Successfully processed {len(chunks)} chunks."


def search_documents(question, k=4):

    vectorstore = get_vectorstore()

    return vectorstore.similarity_search(
        question,
        k=k
    )


def list_documents():

    vectorstore = get_vectorstore()

    data = vectorstore.get(
        include=["metadatas"]
    )

    names = set()

    for metadata in data["metadatas"]:
        if metadata and metadata.get("source"):
            names.add(metadata["source"])

    return sorted(names)