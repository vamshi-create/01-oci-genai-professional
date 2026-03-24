# OCI Generative AI Professional — Portfolio Projects

[![Oracle OCI GenAI Certified](https://img.shields.io/badge/Oracle-OCI_GenAI_Professional_2024-F80000?style=flat&logo=oracle)](https://tinyurl.com/yzkcj3rb)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-1C3C3C?style=flat)](https://langchain.com)

Projects built as part of the **Oracle Cloud Infrastructure 2024 Generative AI Certified Professional** certification journey.  
[View Credential ↗](https://tinyurl.com/yzkcj3rb)

---

## 📁 Project Structure

```
01-oci-genai-professional/
├── notebooks/
│   ├── 01_rag_pipeline_demo.ipynb       # Full RAG pipeline with document Q&A
│   └── 02_prompt_engineering.ipynb      # Prompt techniques: zero-shot, few-shot, CoT
├── src/
│   ├── rag_pipeline.py                  # Modular RAG pipeline class
│   └── prompt_templates.py              # Reusable prompt template library
└── requirements.txt
```

---

## 🔬 Projects

### 1. RAG Pipeline — Document Q&A System
**Notebook:** `notebooks/01_rag_pipeline_demo.ipynb`  
A Retrieval-Augmented Generation pipeline that loads PDF documents, chunks and embeds them, stores vectors in a FAISS index, and answers natural language questions using an LLM.

**Topics covered:**
- Document loading and chunking strategies
- Embedding generation and vector store indexing (FAISS)
- Similarity search and context retrieval
- LLM-based answer synthesis with source citations
- Evaluation of RAG responses

### 2. Prompt Engineering Techniques
**Notebook:** `notebooks/02_prompt_engineering.ipynb`  
Hands-on exploration of prompting strategies including zero-shot, few-shot, chain-of-thought, and self-consistency prompting.

**Topics covered:**
- Zero-shot vs few-shot prompting
- Chain-of-thought (CoT) reasoning
- Self-consistency sampling
- System prompt design for production use cases
- Prompt evaluation and iteration

---

## 🛠️ Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

### requirements.txt dependencies
- `langchain` — LLM orchestration
- `faiss-cpu` — vector similarity search
- `sentence-transformers` — text embeddings
- `pypdf` — PDF document loading
- `openai` — LLM API (compatible with OCI GenAI endpoint)

---

## 📚 Key Concepts from OCI GenAI Certification

| Concept | Description |
|---|---|
| Large Language Models | Transformer-based models for text generation |
| RAG | Retrieval-Augmented Generation for grounded responses |
| Prompt Engineering | Designing inputs to control LLM outputs |
| Embeddings | Dense vector representations of text |
| Fine-tuning | Adapting pre-trained models to specific domains |
| OCI Generative AI Service | Oracle's managed LLM inference platform |
