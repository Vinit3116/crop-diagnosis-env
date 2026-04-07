# Dockerfile — Crop Diagnosis RL Environment
#
# RULES:
#   - Runs the SERVER (uvicorn), NOT inference.py
#   - Port MUST be 7860 for Hugging Face Spaces
#   - USER 1000 required — HF Spaces runs containers as non-root
#   - inference.py is run separately by the evaluator

FROM python:3.11-slim

# Create non-root user — required for Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 user

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy project files with correct ownership
COPY --chown=user . .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# HF Spaces requires port 7860
EXPOSE 7860

# Run the FastAPI server — NOT inference.py
# inference.py is run separately by the evaluator
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
