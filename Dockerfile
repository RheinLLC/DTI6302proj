# Use a lightweight Python base image
FROM python:3.11-slim

# Set working directory inside the container
WORKDIR /app

# Do not generate .pyc files and always flush stdout and stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files
COPY . .

# Cloud Run expects the service to listen on this port
ENV PORT=8080

# Start the FastAPI application with Uvicorn
# Make sure "app" is the FastAPI instance inside deploy/fastapi_app.py
CMD ["uvicorn", "deploy.fastapi_app:app", "--host", "0.0.0.0", "--port", "8080"]
