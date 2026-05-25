from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import src.config
import asyncio

# Global cache for HuggingFaceCrossEncoder to avoid reloading it on every PDF upload
_cross_encoder_model = None

def get_cross_encoder():
    global _cross_encoder_model
    if _cross_encoder_model is None:
        print("Loading HuggingFaceCrossEncoder model (first time)...")
        _cross_encoder_model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder_model

def get_advanced_rag_chain():
    # 1. Initialize LLM and Vector Store with fallback
    # gemini-2.5-flash-lite is used as primary due to 1500 RPD limit (vs 20 RPD on gemini-2.5-flash) and lower latency.
    primary_llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash-lite", max_retries=1)
    fallback_llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash", max_retries=1)
    llm = primary_llm.with_fallbacks([fallback_llm])
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(persist_directory=src.config.VECTOR_DB_DIR, embedding_function=embeddings)
    
    # 2. Query Translation (Multi-Query Retriever)
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever, llm=llm
    )

    # 3. Re-ranking (Cross-Encoder)
    model = get_cross_encoder()
    compressor = CrossEncoderReranker(model=model, top_n=3)
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=multi_query_retriever
    )

    # 4. Generation Prompt
    template = """Answer the question based ONLY on the following context.
    If you cannot answer based on the context, say "I don't know".
    
    Context: {context}
    
    Question: {question}
    """
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Wrap the synchronous retrieval & reranking in a thread-pool to keep event loop responsive
    def retrieve_and_rerank(query):
        return compression_retriever.invoke(query)

    async def async_retrieve_and_rerank(query):
        return await asyncio.to_thread(retrieve_and_rerank, query)

    # 5. Build the final chain
    rag_chain = (
        {"context": RunnableLambda(async_retrieve_and_rerank) | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain