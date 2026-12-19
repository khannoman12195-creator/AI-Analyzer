import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)


def load_document(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)

    elif extension == ".docx":
        loader = Docx2txtLoader(file_path)

    elif extension == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")

    else:
        raise ValueError("Unsupported file format")

    documents = loader.load()

    if not documents:
        raise ValueError("No text found in document")

    for document in documents:
        document.metadata["source"] = os.path.basename(file_path)

    return documents