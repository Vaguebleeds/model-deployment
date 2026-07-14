# Titanic Survival Prediction API
FROM python:3.11-slim

WORKDIR /srv

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and the trained model
COPY app/ ./app/
COPY model/model.pkl model/model_metadata.json ./model/

EXPOSE 5000

ENV FLASK_APP=app/app.py

CMD ["python", "app/app.py"]
