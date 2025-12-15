FROM ultralytics/ultralytics:latest

WORKDIR /app

# Install system dependencies for face_recognition (dlib)
RUN apt-get update && apt-get install -y \
    cmake \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5467

CMD ["python", "main.py"]
