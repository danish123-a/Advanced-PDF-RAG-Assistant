import sys
import os
import asyncio
sys.path.append(os.path.abspath("."))

from src.ingestion import ingest_documents
from src.pipeline import get_advanced_rag_chain
from src.config import VECTOR_DB_DIR

async def main():
    # 1. Ingest documents
    print("Starting ingestion...")
    vectorstore = await ingest_documents()
    print("Ingestion complete.")

    # 2. Query RAG chain
    print("Loading RAG chain...")
    rag_chain = get_advanced_rag_chain()

    print("Querying: what is this document about?")
    res = await rag_chain.ainvoke("what is this document about?")
    print("\n--- Response ---")
    print(res)
    print("----------------")

if __name__ == "__main__":
    asyncio.run(main())
