from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from app.utils.document_loader import load_documents, split_documents
from app.utils.pinecone_setup import initialize_pinecone_index, store_embeddings
from app.utils.rag_chain import initialize_rag_chain
from dotenv import load_dotenv
from starlette.middleware.trustedhost import TrustedHostMiddleware
load_dotenv()

app = FastAPI(title="RAG Document Chat API")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

vectorstore = None
qa_chain = None

@app.on_event("startup")
async def startup_event():
    global vectorstore, qa_chain
    initialize_pinecone_index()
    vectorstore = store_embeddings([])  # Initialize empty vectorstore
    qa_chain = initialize_rag_chain(vectorstore)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        documents = load_documents(file)
        if not documents:
            raise HTTPException(status_code=400, detail="No documents loaded from the file.")
        splits = split_documents(documents)
        global vectorstore, qa_chain
        vectorstore = store_embeddings(splits)
        qa_chain = initialize_rag_chain(vectorstore)
        return JSONResponse(content={"message": f"Successfully uploaded and processed {file.filename}"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

class ChatRequest(BaseModel):
    query: str

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        if not qa_chain:
            raise HTTPException(status_code=500, detail="RAG chain not initialized. Please upload a document first.")
        response = qa_chain.invoke({"query": request.query})
        return JSONResponse(content={"question": request.query, "answer": response["result"]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)