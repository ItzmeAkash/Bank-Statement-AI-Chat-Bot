from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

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