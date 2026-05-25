from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from google import genai
from google.genai import types
from pypdf import PdfReader, PdfWriter
import src.config
import glob
import os
import time
import asyncio
import io

async def transcribe_page_with_gemini(client, page_num, page_bytes, model, semaphore):
    async with semaphore:
        retries = 3
        delay = 2
        for attempt in range(retries):
            try:
                print(f"Attempting OCR transcription for page {page_num} with model '{model}' (Attempt {attempt + 1}/{retries})...")
                response = await client.aio.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(
                            data=page_bytes,
                            mime_type='application/pdf',
                        ),
                        "Please transcribe all text from this page. "
                        "Perform OCR and extract all readable text. "
                        "Do not summarize or explain, output only the exact transcribed text."
                    ]
                )
                print(f"OCR transcription successful for page {page_num} using model '{model}'.")
                return page_num, response.text
            except Exception as e:
                print(f"Attempt {attempt + 1} failed for page {page_num} using model '{model}': {e}")
                if attempt < retries - 1:
                    print(f"Page {page_num} retrying in {delay} seconds...")
                    await asyncio.sleep(delay)
                    delay *= 2
        raise Exception(f"Failed to transcribe page {page_num} using model '{model}' after {retries} attempts.")

async def transcribe_pdf_with_gemini_async(file_path):
    print(f"Using Gemini Multimodal OCR to transcribe scanned PDF: {file_path} page-by-page concurrently...")
    client = genai.Client(api_key=src.config.GEMINI_API_KEY)
    
    # Read and split PDF into pages
    reader = PdfReader(file_path)
    pages_data = []
    for i, page in enumerate(reader.pages):
        writer = PdfWriter()
        writer.add_page(page)
        out_io = io.BytesIO()
        writer.write(out_io)
        pages_data.append((i + 1, out_io.getvalue()))
        
    print(f"Split PDF into {len(pages_data)} pages for concurrent processing.")
    
    # Limit concurrency to 3 to be safe with rate limits (15 RPM on free tier)
    semaphore = asyncio.Semaphore(3)
    models = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    
    for model in models:
        try:
            tasks = [
                transcribe_page_with_gemini(client, page_num, page_bytes, model, semaphore)
                for page_num, page_bytes in pages_data
            ]
            results = await asyncio.gather(*tasks)
            # Sort results by page number to maintain order
            results.sort(key=lambda x: x[0])
            transcribed_text = "\n\n--- Page Break ---\n\n".join(text for _, text in results if text)
            return transcribed_text
        except Exception as e:
            print(f"OCR transcription failed for model '{model}' with error: {e}. Trying next model...")
            
    raise Exception("All models failed to transcribe the PDF page-by-page.")

async def ingest_documents():
    print("Loading documents...")
    # Directly load PDFs using PyPDFLoader to bypass slow DirectoryLoader overhead
    docs = []
    pdf_files = glob.glob(os.path.join(src.config.DATA_DIR, "**/*.pdf"), recursive=True)
    
    async def load_single_pdf(pdf_path):
        loader = PyPDFLoader(pdf_path)
        return await asyncio.to_thread(loader.load)
        
    tasks = [load_single_pdf(p) for p in pdf_files]
    loaded_lists = await asyncio.gather(*tasks)
    for loaded_docs in loaded_lists:
        docs.extend(loaded_docs)
 
    # Check if the extracted text is empty
    total_text_len = sum(len(doc.page_content.strip()) for doc in docs)
    
    if total_text_len == 0:
        print("Standard PDF loader extracted 0 characters. Scanning for PDF files to run Gemini OCR...")
        docs = []
        for pdf_path in pdf_files:
            try:
                transcription = await transcribe_pdf_with_gemini_async(pdf_path)
                if transcription and transcription.strip():
                    docs.append(Document(page_content=transcription, metadata={"source": pdf_path}))
            except Exception as e:
                print(f"Gemini OCR failed for {pdf_path}: {e}")
 
    # Advanced chunking: overlapping chunks to maintain context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(docs)
    
    print(f"Created {len(chunks)} chunks. Generating embeddings...")
    
    if len(chunks) == 0:
        raise ValueError("No readable text chunks could be extracted from the PDF. Please make sure the PDF has searchable/selectable text (not just scanned images).")
        
    # Store in ChromaDB using Google Gemini Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # Run Chroma.from_documents in a separate thread so it doesn't block the async event loop
    vectorstore = await asyncio.to_thread(
        Chroma.from_documents,
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=src.config.VECTOR_DB_DIR
    )
    
    print("Ingestion complete. Database persisted.")
    return vectorstore