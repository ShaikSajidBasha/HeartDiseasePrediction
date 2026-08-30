# Use official Python 3.9 image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything else
COPY . .

# Expose port for Flask
EXPOSE 5000

# Command to run gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "src.app:app"]