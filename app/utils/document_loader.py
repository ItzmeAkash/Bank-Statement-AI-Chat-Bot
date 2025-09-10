import tempfile
from fastapi import UploadFile, HTTPException
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def load_documents(file: UploadFile):
    documents = []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as temp_file:
            temp_file.write(file.file.read())
            temp_file_path = temp_file.name

        if file.filename.endswith(".pdf"):
            loader = PyPDFLoader(temp_file_path)
        elif file.filename.endswith(".txt"):
            loader = TextLoader(temp_file_path)
        elif file.filename.endswith(".xlsx") or file.filename.endswith(".xls"):
            loader = UnstructuredExcelLoader(temp_file_path)
        else:
            raise ValueError(f"Unsupported file type: {file.filename}")

        docs = loader.load()
        documents.extend(docs)
        os.unlink(temp_file_path)
        return documents
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error loading {file.filename}: {str(e)}")

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    return text_splitter.split_documents(documents)