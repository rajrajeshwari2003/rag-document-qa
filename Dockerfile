FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
# CPU-only torch keeps the image small (no CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
# Download the embedding + reranker models at build time so the first request is fast
RUN python -c "from src.rag.retriever import get_embedder, get_reranker; get_embedder(); get_reranker()"

EXPOSE 8501
# Pass your key at run time:  docker run -p 8501:8501 -e GROQ_API_KEY=... rag-qa
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
