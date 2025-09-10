from json import load
import os
import getpass
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from pinecone import Pinecone, ServerlessSpec
from uuid import uuid4
from dotenv import load_dotenv

load_dotenv()

def setup_environment():
    if not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
    if not os.environ.get("PINECONE_API_KEY"):
        os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY")

def initialize_pinecone_index(index_name="rag-index"):
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
    cloud = os.environ.get("PINECONE_CLOUD", "aws")
    region = os.environ.get("PINECONE_REGION", "us-east-1")
    spec = ServerlessSpec(cloud=cloud, region=region)
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=768,
            metric="cosine",
            spec=spec,
        )
    return pc.Index(index_name)

def load_documents(file_paths):
    documents = []
    for file_path in file_paths:
        try:
            if file_path.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith(".txt"):
                loader = TextLoader(file_path)
            elif file_path.endswith(".xlsx") or file_path.endswith(".xls"):
                loader = UnstructuredExcelLoader(file_path)
            else:
                print(f"Unsupported file type: {file_path}")
                continue
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
    return documents

def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    return text_splitter.split_documents(documents)

def store_embeddings(documents, index_name="rag-index"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = PineconeVectorStore.from_documents(
        documents=documents, embedding=embeddings, index_name=index_name
    )
    return vectorstore

def initialize_rag_chain(vectorstore):
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    prompt_template = """
    You are a financial analyst assistant. List all transactions in the provided context that match the specified criteria, including dates and amounts. If no transactions match, state so.
    Context: {context}
    Question: {question}
    Answer the question concisely and accurately based only on the context. If the context doesn't contain enough information, say so.
    Answer:
    """
    prompt = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
        chain_type_kwargs={"prompt": prompt},
    )

def main():
    setup_environment()
    initialize_pinecone_index()
    file_paths = [
        "documents/China CITTIC Bank HKD.xlsx",
        "documents/credit_score_summary.xlsx",
        "documents/company_check.txt",
    ]
    documents = load_documents(file_paths)
    if not documents:
        print("No documents loaded. Exiting.")
        return
    splits = split_documents(documents)
    vectorstore = store_embeddings(splits)
    qa_chain = initialize_rag_chain(vectorstore)
    query = "what is the total deposit march 2024"
    try:
        response = qa_chain.invoke({"query": query})
        print(f"Question: {query}")
        print(f"Answer: {response['result']}")
    except Exception as e:
        print(f"Error processing query: {str(e)}")

if __name__ == "__main__":
    main()