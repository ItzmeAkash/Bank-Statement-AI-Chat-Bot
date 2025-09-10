# RAG FastAPI Project

A FastAPI application for uploading documents and querying them using a RAG system with Pinecone and LangChain.

## Setup

1. Clone the repository.
2. Create a `.env` file with the required API keys (see `.env` example above).
3. Install dependencies: `pip install -r requirements.txt`
4. Run the FastAPI app: `uvicorn app.api:app --host 0.0.0.0 --port 8000`

5. If you want to run it without the API Endpoints, just run python main.py (used for testing)

## Usage

- Upload a document: `curl -X POST -F "file=@path/to/file.pdf" http://localhost:8000/upload`
- Query the RAG system: `curl -X POST -H "Content-Type: application/json" -d '{"query":"your query here"}' http://localhost:8000/chat`
