# Base Image
FROM python:3.14-slim
# WorkDir
WORKDIR / main
# Copy
COPY Backend ./Backend
COPY Frontend ./Frontend
# Run
COPY requirements.txt .
RUN pip install -r requirements.txt
# Port
EXPOSE 8000
# Command
CMD ["uvicorn", "Backend.main:app", "--host", "0.0.0.0", "--port", "8000"]3