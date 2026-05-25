import os
import sys
import shutil
import time
import asyncio
import gradio as gr

# Ensure local imports work
sys.path.append(os.path.abspath("."))

import src.config
from src.ingestion import ingest_documents
from src.pipeline import get_advanced_rag_chain

# Global state for RAG chain
rag_chain = None

async def process_pdf(file):
    global rag_chain
    if file is None:
        return "No file uploaded. Please upload a PDF.", []
        
    try:
        # 1. Clear DATA_DIR
        data_dir = src.config.DATA_DIR
        if os.path.exists(data_dir):
            await asyncio.to_thread(shutil.rmtree, data_dir)
        os.makedirs(data_dir, exist_ok=True)
        
        # 2. Save uploaded PDF to DATA_DIR
        file_name = os.path.basename(file.name)
        destination = os.path.join(data_dir, file_name)
        await asyncio.to_thread(shutil.copy, file.name, destination)
        
        # 3. Create a unique folder for Chroma to avoid file locks
        timestamp = int(time.time())
        new_db_dir = f"./chroma_db_{timestamp}"
        src.config.VECTOR_DB_DIR = new_db_dir
        
        # 4. Run ingestion
        print(f"Ingesting PDF: {file_name} into {new_db_dir}...")
        await ingest_documents()
        
        # 5. Initialize the RAG chain
        print("Re-initializing RAG chain...")
        rag_chain = await asyncio.to_thread(get_advanced_rag_chain)
        
        return f"Successfully processed '{file_name}'! You can now start asking questions.", []
    except Exception as e:
        import traceback
        error_msg = f"Error processing PDF: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        return f"Failed to process PDF: {str(e)}", []

async def predict(message, history):
    # Define the welcoming/greeting response
    welcome_message = (
        "Hello! I am your Support Assistant. How may I help you today?\n\n"
        "I can assist you with:\n"
        "• Reading and understanding your PDF documents\n"
        "• Summarizing long texts and key points\n"
        "• Extracting specific information or answering your queries\n\n"
        "Please upload a PDF document on the left to get started!"
    )

    # Check if the user message is a greeting (e.g., 'hi', 'hello')
    cleaned_msg = message.strip().lower().rstrip("?.! ")
    greetings = {"hi", "hello", "hey", "hola", "greetings", "hi there", "hello there", "hey there"}
    if cleaned_msg in greetings or cleaned_msg.startswith(("good morning", "good afternoon", "good evening")):
        return welcome_message

    global rag_chain
    if rag_chain is None:
        # Check if there is an existing database from a previous run
        try:
            if os.path.exists(src.config.VECTOR_DB_DIR):
                print("Found existing vector DB, loading chain...")
                rag_chain = await asyncio.to_thread(get_advanced_rag_chain)
        except Exception as e:
            print(f"Failed to load existing chain: {e}")
            
    if rag_chain is None:
        return welcome_message
        
    try:
        response = await rag_chain.ainvoke(message)
        # If the model cannot answer (returns "I don't know"), return the welcome message instead
        if response.strip().rstrip(".").lower() == "i don't know":
            return welcome_message
        return response
    except Exception as e:
        return f"Error querying Gemini API: {str(e)}"

# Custom CSS for modern theme styling
custom_css = """
footer {visibility: hidden}
.gradio-container {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.main-title {
    text-align: center;
    color: #1E3A8A;
    margin-bottom: 2rem;
}
.status-box {
    padding: 10px;
    border-radius: 8px;
    background-color: #F3F4F6;
    border: 1px solid #E5E7EB;
}
"""

with gr.Blocks() as demo:
    gr.HTML(
        """
        <div class="main-title">
            <h1 style="font-size: 2.5rem; font-weight: 800; margin-bottom: 0.5rem;">📚 Advanced PDF RAG Assistant</h1>
            <p style="font-size: 1.1rem; color: #4B5563;">Upload a PDF document to dynamically build a semantic search index and chat with your document using Gemini.</p>
        </div>
        """
    )
    
    with gr.Row():
        # Sidebar / Left Panel
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload PDF Document")
            pdf_input = gr.File(label="Select PDF File", file_types=[".pdf"])
            
            status_output = gr.Textbox(
                label="System Status",
                value="System ready. Please upload a PDF to start.",
                interactive=False,
                elem_classes=["status-box"]
            )
            
            gr.Markdown(
                """
                ### ⚙️ System Specifications
                - **LLM Model**: `gemini-2.5-flash`
                - **Embedding Model**: `models/gemini-embedding-001` (3072 dimensions)
                - **Retrieval Pipeline**: Multi-Query Expansion & Cross-Encoder Re-ranking
                """
            )
            
        # Chat / Right Panel
        with gr.Column(scale=2):
            gr.Markdown("### 2. Chat with Document")
            chatbot = gr.Chatbot(label="Q&A Chat History", height=450)
            msg_input = gr.Textbox(
                label="Ask a question about the PDF...",
                placeholder="e.g., What are the main key points of this document?",
                show_label=False
            )
            
            with gr.Row():
                submit_btn = gr.Button("Submit", variant="primary")
                clear_btn = gr.Button("Clear Chat")
                
    # Event wiring
    # When a file is uploaded, process it and clear chatbot history
    pdf_input.change(
        fn=process_pdf,
        inputs=[pdf_input],
        outputs=[status_output, chatbot]
    )
    
    # Text input submit event
    async def respond(message, chat_history):
        if chat_history is None:
            chat_history = []
        chat_history.append({"role": "user", "content": message})
        bot_message = await predict(message, chat_history)
        chat_history.append({"role": "assistant", "content": bot_message})
        return "", chat_history

    submit_btn.click(
        fn=respond,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    msg_input.submit(
        fn=respond,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot]
    )
    
    clear_btn.click(lambda: [], None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch(
        share=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css
    )
