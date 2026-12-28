FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY streamlit_app.py custom_func.py ./
COPY scripts/*.py scripts/
COPY vector_store vector_store
RUN useradd --uid 10001 --create-home app
USER app
ENV PYTHONUNBUFFERED=1
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.baseUrlPath=streamlit", "--server.headless=true", "--server.maxUploadSize=20", "--browser.gatherUsageStats=false"]
