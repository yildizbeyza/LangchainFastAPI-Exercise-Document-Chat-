"""
Exercise: A Simple Document Q&A System
FastAPI + LangChain + OpenAI + ChromaDB
"""

import os
import tempfile
from typing import List, Optional
from contextlib import asynccontextmanager
from dotenv import load_dotenv

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

load_dotenv()
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.schema import Document
from langchain.prompts import PromptTemplate
import PyPDF2
import docx


class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: Optional[List[str]] = None


vectorstore = None
qa_chain = None
embeddings = None
llm = None


chroma_client = chromadb.Client(
    settings=chromadb.config.Settings(
        anonymized_telemetry=False,
        allow_reset=True,
        is_persistent=False  
    )
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup the application"""
    print("Starting DocuChat application...")
    
    global embeddings, llm
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Make sure you have a .env file with OPENAI_API_KEY=your-key")
        return

    try:
        os.environ["OPENAI_API_KEY"] = api_key
        embeddings = OpenAIEmbeddings()
        llm = ChatOpenAI(temperature=0.7, model="gpt-4o")

    except Exception as e:
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")

    try:
        collections = chroma_client.list_collections()
        print(f"ChromaDB connected successfully. Found {len(collections)} collections.")
    except Exception as e:
        print(f"ChromaDB connection issue: {e}")

    yield

app = FastAPI(
    title="DocuChat", 
    description="Simple Document Q&A System",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Serve the main page with file upload and chat interface"""
    try:
        html_file_path = os.path.join(os.path.dirname(__file__), "templates", "index.html")
        with open(html_file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        error_html = """
        <html>
            <body style="font-family: Arial; text-align: center; margin-top: 100px;">
                <h1> Template Error</h1>
                <p>The template file 'templates/index.html' was not found.</p>
                <p>Please make sure the templates directory exists and contains index.html.</p>
            </body>
        </html>
        """
        return HTMLResponse(content=error_html, status_code=500)

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document for Q&A"""
    
    print(f"Starting upload process for: {file.filename}")
    
    # check if OpenAI components are initialized
    if embeddings is None:
        print("OpenAI embeddings not initialized")
        raise HTTPException(status_code=500, detail="OpenAI embeddings not initialized. Check your API key.")
    
    supported_types = ['.pdf', '.txt', '.docx']
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in supported_types:
        print(f"Unsupported file type: {file_extension}")
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Supported: {supported_types}")
    
    print(f"File type {file_extension} is supported")
    
    tmp_file_path = None
    
    try:
        print("Saving uploaded file temporarily...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        print(f"File saved to: {tmp_file_path}")
        
        print("Extracting text from file...")
        documents = extract_text_from_file(tmp_file_path, file.filename, file_extension)
        print(f"Extracted {len(documents)} document(s)")
        
        if not documents or not any(doc.page_content.strip() for doc in documents):
            print("No text content found in document")
            raise Exception("No text content could be extracted from the file")
        
        print("✂Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise Exception("Could not create text chunks from the document")
        
        print("Adding chunks to vector store...")
        global vectorstore, qa_chain
        try:
            if vectorstore is None:
                print("Creating new vector store...")
                vectorstore = Chroma(
                    client=chroma_client,
                    collection_name="documents",
                    embedding_function=embeddings
                )
                
                vectorstore.add_documents(chunks)
                print(" Created new vector store with existing client")
            else:
                vectorstore.add_documents(chunks)
                print("Added documents to existing vector store")
        except Exception as ve:
            print(f" Vector store error: {ve}")
            print(" Trying to reset and recreate vector store...")
            try:
                chroma_client.reset()
                vectorstore = Chroma(
                    client=chroma_client,
                    collection_name="documents",
                    embedding_function=embeddings
                )
                vectorstore.add_documents(chunks)
                print("Created vector store after reset")
            except Exception as e2:
                print(f" Fallback also failed: {e2}")
                raise Exception(f"Vector store creation failed: {ve}. Fallback failed: {e2}")
        
        print("Creating Q&A chain with custom prompt...")
        
        
        prompt_template = """
        You are an expert document analysis assistant. Your job is to answer questions based ONLY on the provided context documents.

        Context Information:
        {context}

        Question: {question}

        Instructions:
        1. Answer the question using ONLY the information provided in the context above
        2. If the context doesn't contain enough information to answer the question, say "I cannot find enough information in the provided documents to answer this question"
        3. Be specific and cite relevant parts of the documents when possible
        4. If you're unsure about something, express that uncertainty
        5. Keep your answer concise but comprehensive
        6. Focus on facts and avoid speculation

        Answer:
        """
        
        # create the prompt template
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # create/update the Q&A chain with custom prompt
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}  # use custom prompt basic prompt engineering
        )
        print("Q&A chain with custom prompt created successfully")
        
        # clean up temporary file
        os.unlink(tmp_file_path)
        print("Cleanup completed")
        return {"message": f"Successfully processed {file.filename}", "chunks": len(chunks)}
        
    except Exception as e:
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        if tmp_file_path and os.path.exists(tmp_file_path):
            try:
                os.unlink(tmp_file_path)
                print("Cleaned up temporary file after error")
            except Exception as cleanup_error:
                print(f"Could not clean up temp file: {cleanup_error}")
        
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

def extract_text_from_file(file_path: str, filename: str, file_extension: str) -> List[Document]:
    """Extract text from different file types and return as LangChain documents"""
    
    print(f"Extracting text from {file_extension} file: {filename}")
    documents = []
    
    try:
        if file_extension == '.pdf':
            print("Processing PDF file...")
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                print(f"PDF has {len(pdf_reader.pages)} pages")
                text = ""
                for i, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    text += page_text + "\n"
                    print(f" Extracted text from page {i+1}: {len(page_text)} characters")
                
                if text.strip():
                    documents.append(Document(page_content=text, metadata={"source": filename}))
                    print(f"Created document with {len(text)} characters")
                else:
                    print(" No text extracted from PDF")
                
        elif file_extension == '.txt':
            print("Processing text file...")
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
                print(f" Read {len(text)} characters from text file")
                if text.strip():
                    documents.append(Document(page_content=text, metadata={"source": filename}))
                else:
                    print("Text file is empty")
                
        elif file_extension == '.docx':
            print("Processing Word document...")
            doc = docx.Document(file_path)
            print(f"Document has {len(doc.paragraphs)} paragraphs")
            text = ""
            for i, paragraph in enumerate(doc.paragraphs):
                para_text = paragraph.text
                text += para_text + "\n"
                if para_text.strip():
                    print(f" Paragraph {i+1}: {len(para_text)} characters")
            
            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": filename}))
                print(f" Created document with {len(text)} characters")
            else:
                print("No text extracted from Word document")
            
        print(f"Total documents created: {len(documents)}")
        return documents
            
    except Exception as e:
        import traceback
        raise Exception(f"Error reading {file_extension} file: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat_with_documents(request: ChatRequest):
    """Ask a question about the uploaded documents"""
    

    if llm is None or embeddings is None:
        raise HTTPException(status_code=500, detail="OpenAI components not initialized. Check your API key.")
    

    if qa_chain is None:
        raise HTTPException(status_code=400, detail="No documents uploaded yet. Please upload documents first.")
    
    try:
        result = qa_chain.invoke({"query": request.question})

        sources = []
        if "source_documents" in result:
            sources = [doc.metadata.get("source", "Unknown") for doc in result["source_documents"]]
            sources = list(dict.fromkeys(sources))
        
        return ChatResponse(
            answer=result["result"],
            sources=sources
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    template_exists = os.path.exists(os.path.join(os.path.dirname(__file__), "templates", "index.html"))
    
    return {
        "status": "healthy", 
        "message": "DocuChat is running!",
        "openai_embeddings_ready": embeddings is not None,
        "openai_llm_ready": llm is not None,
        "vectorstore_ready": vectorstore is not None,
        "qa_chain_ready": qa_chain is not None,
        "template_file_exists": template_exists
    }

if __name__ == "__main__":
    import uvicorn
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not found!")
    else:
        print(" OpenAI API key loaded successfully from .env file")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
