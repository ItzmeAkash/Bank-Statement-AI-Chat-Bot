from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import os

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

def store_embeddings(documents, index_name="rag-index"):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = PineconeVectorStore.from_documents(
        documents=documents, embedding=embeddings, index_name=index_name
    ) if documents else PineconeVectorStore(
        index_name=index_name, embedding=embeddings
    )
    return vectorstore