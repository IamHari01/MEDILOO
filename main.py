import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import the retriever we built earlier
from retriever import retriever

# Load environment variables (e.g. GROQ_API_KEY)
load_dotenv()

app = FastAPI(title="Med RAG API")
templates = Jinja2Templates(directory="templates")

class ChatRequest(BaseModel):
    query: str

# 1. Initialize the Groq LLM
# llama-3.1-8b-instant is exceptionally fast and great for general QA
llm = ChatGroq(model="llama-3.1-8b-instant")

# 2. Build the Prompt Template
prompt = PromptTemplate.from_template("""
You are a helpful and knowledgeable medical assistant.
Answer the user's question using ONLY the context provided below. 
If the context does not contain the answer, say "I don't have enough medical context to answer that."

Context:
{context}

Question:
{question}

Answer:
""")

# 3. Create the LangChain LCEL chain
# This chains the Prompt -> LLM -> String Output Parser
rag_chain = prompt | llm | StrOutputParser()


@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    """Serves the modern Next.js-style chat UI."""
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """
    Receives the user's question, retrieves context, and uses Groq to generate a final answer.
    """
    print(f"Received query: {req.query}")
    
    # Retrieve documents
    docs = retriever.invoke(req.query)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate the answer using our LCEL chain
    if not docs:
        final_answer = "I'm sorry, I couldn't find any relevant medical information in the provided documents."
    else:
        # Pass the context and the original query into the chain
        final_answer = rag_chain.invoke({
            "context": context,
            "question": req.query
        })
    
    return {"answer": final_answer}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
