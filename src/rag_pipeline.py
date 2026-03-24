"""
RAG Pipeline — Document Question & Answering System
Oracle Cloud Infrastructure Generative AI Professional Portfolio
Author: Vamshi Bhongiri
Certification: OCI Generative AI 2024 Professional
"""

from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
import os


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 4
VECTOR_STORE_PATH = "vector_store"


# ---------------------------------------------------------------------------
# Document Ingestion
# ---------------------------------------------------------------------------
def load_documents(source_path: str) -> list:
    """
    Load documents from a file or directory.
    Supports PDF files.

    Args:
        source_path: Path to a PDF file or directory of PDFs.

    Returns:
        List of LangChain Document objects.
    """
    if os.path.isdir(source_path):
        loader = DirectoryLoader(source_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    else:
        loader = PyPDFLoader(source_path)

    documents = loader.load()
    print(f"Loaded {len(documents)} page(s) from {source_path}")
    return documents


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_documents(documents: list) -> list:
    """
    Split documents into overlapping chunks for better retrieval.

    Args:
        documents: List of LangChain Document objects.

    Returns:
        List of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ---------------------------------------------------------------------------
# Embedding & Vector Store
# ---------------------------------------------------------------------------
def build_vector_store(chunks: list, persist: bool = True) -> FAISS:
    """
    Embed document chunks and index them in a FAISS vector store.

    Args:
        chunks: List of chunked Document objects.
        persist: Whether to save the index to disk.

    Returns:
        FAISS vector store.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)

    if persist:
        vector_store.save_local(VECTOR_STORE_PATH)
        print(f"Vector store saved to '{VECTOR_STORE_PATH}'")

    return vector_store


def load_vector_store() -> FAISS:
    """Load an existing FAISS vector store from disk."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.load_local(VECTOR_STORE_PATH, embeddings)
    print("Vector store loaded from disk")
    return vector_store


# ---------------------------------------------------------------------------
# RAG Chain
# ---------------------------------------------------------------------------
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use only the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""",
)


def build_rag_chain(vector_store: FAISS) -> RetrievalQA:
    """
    Build a RetrievalQA chain from a vector store.

    Args:
        vector_store: Indexed FAISS vector store.

    Returns:
        LangChain RetrievalQA chain.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )

    # Replace OpenAI with OCI GenAI endpoint in production:
    # from langchain.llms import OCIGenAI
    llm = OpenAI(temperature=0)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )
    return chain


# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------
class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Usage:
        pipeline = RAGPipeline("my_documents/")
        pipeline.ingest()
        answer = pipeline.query("What is the main topic of the document?")
        print(answer["result"])
        print(answer["source_documents"])
    """

    def __init__(self, source_path: str):
        self.source_path = source_path
        self.vector_store = None
        self.chain = None

    def ingest(self):
        """Load, chunk, embed, and index documents."""
        docs = load_documents(self.source_path)
        chunks = chunk_documents(docs)
        self.vector_store = build_vector_store(chunks)
        self.chain = build_rag_chain(self.vector_store)
        print("Pipeline ready.")

    def load(self):
        """Load an existing indexed pipeline from disk."""
        self.vector_store = load_vector_store()
        self.chain = build_rag_chain(self.vector_store)
        print("Pipeline loaded.")

    def query(self, question: str) -> dict:
        """
        Run a question through the RAG pipeline.

        Args:
            question: Natural language question string.

        Returns:
            Dict with 'result' (answer string) and 'source_documents'.
        """
        if not self.chain:
            raise RuntimeError("Pipeline not initialized. Call ingest() or load() first.")
        return self.chain({"query": question})


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python rag_pipeline.py <path_to_pdf_or_directory>")
        sys.exit(1)

    pipeline = RAGPipeline(sys.argv[1])
    pipeline.ingest()

    print("\nRAG Pipeline ready. Type your questions (Ctrl+C to exit).\n")
    while True:
        try:
            question = input("Q: ")
            if not question.strip():
                continue
            result = pipeline.query(question)
            print(f"\nA: {result['result']}\n")
            print("Sources:")
            for doc in result["source_documents"]:
                page = doc.metadata.get("page", "?")
                print(f"  - Page {page}: {doc.page_content[:120]}...")
            print()
        except KeyboardInterrupt:
            print("\nExiting.")
            break
