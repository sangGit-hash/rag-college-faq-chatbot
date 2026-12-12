\# RAG-Based Dataset Chatbot



A Retrieval-Augmented Generation (RAG) chatbot built with Python, Streamlit, Pandas, Sentence Transformers, FAISS, and Groq that answers user questions strictly from a supplied dataset and refuses unsupported questions.



\## Architecture

`User Question` -> `Sentence Transformer Embedding` -> `FAISS Vector Index` -> `Top-K Relevant Records` -> `Grounded LLM Prompt` -> `Streamlit UI`



\## Setup \& Run (Windows CMD)

1\. Create and activate a virtual environment:

&#x20;  ```cmd

&#x20;  python -m venv .venv

&#x20;  .venv\\Scripts\\activate

