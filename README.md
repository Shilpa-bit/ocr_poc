# Text Extraction Service

A Python REST API service that extracts text from images (JPG, PNG, etc.) and PDF documents using the **Chandra GGUF Vision Model** for advanced OCR capabilities.

## Features

- **Advanced Vision OCR**: Uses Chandra GGUF model for superior text extraction from complex documents
- **Image Text Extraction**: Supports JPG, JPEG, PNG, BMP, GIF, TIFF, and WebP formats
- **PDF Text Extraction**: Processes PDF files by converting pages to images and extracting text
- **Batch Processing**: Extract text from multiple files in a single request
- **RESTful API**: Easy-to-use REST endpoints
- **Docker Support**: Ready for containerized deployment
- **Error Handling**: Comprehensive error messages and validation
- **Logging**: Built-in logging for monitoring and debugging

## Prerequisites

### Local Development
- Python 3.10+
- Chandra GGUF Model files
- Poppler utilities (for PDF processing)
- llama-cli installed (for running GGUF models)

### Required Model Files
You need the following model files in your models directory:
- `chandra-Q8_0.gguf` - Main language model
- `chandra-mmproj-q8_0.gguf` - Multimodal projector for vision capabilities

### Installing System Dependencies

#### macOS
```bash
# Install Poppler for PDF processing
brew install poppler

# Install llama-cpp-python or llama-cli (if using llama-cli)
brew install llama.cpp
```

#### Ubuntu/Debian
```bash
# Install Poppler for PDF processing
sudo apt-get update
sudo apt-get install poppler-utils

# Install llama-cli (for Debian/Ubuntu)
# Follow: https://github.com/ggerganov/llama.cpp
```

#### Windows
- Download Poppler from: http://blog.alivate.com.au/poppler-windows/
- Build or download llama-cli from: https://github.com/ggerganov/llama.cpp

## Local Development Setup

1. **Clone or navigate to the project**
```bash
cd extract_text
```

2. **Create a virtual environment** (optional but recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install Python dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure model paths** (Edit `app.py`)
Update the following paths to match your environment:
```python
MODEL_PATH = "/path/to/chandra-Q8_0.gguf"
MMPROJ_PATH = "/path/to/chandra-mmproj-q8_0.gguf"
LLAMA_CLI = "/path/to/llama-cli"
```

5. **Run the service**
```bash
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
```

The service will start on `http://localhost:8000`

## Startup Behavior, Queueing and Logs

- The app starts a persistent `llama-cli` process and an OCR worker thread on FastAPI startup. This keeps the model loaded in memory and greatly reduces per-request latency.
- OCR work is serialized through a single-worker queue to protect the model from concurrent access issues. The queue has a bounded size; when full the API returns HTTP 503 indicating the server is busy.
- The service logs detailed events to help trace flows and diagnose errors: job enqueue/dequeue, job start/end times, temporary file lifecycle, model process start/stop, and any exceptions. Use these logs to understand per-request behavior and bottlenecks.
- You can increase concurrency or change queue behaviour by modifying the worker implementation in `app.py`.


## Service Deployment & Testing Guide

### Starting the Service

**Using uvicorn (production-ready):**
```bash
cd /Users/shilpa/Code/GitHub/extract_text
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
```

**Output should show:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### Verifying Service is Running

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status":"ok"}
```

### Testing Guide

#### 1. Health Check
```bash
curl http://localhost:8000/health
```

#### 2. Get Service Information
```bash
curl http://localhost:8000/info
```

Response includes supported formats and configuration details.

#### 3. Extract Text from Single Image

**Using cURL:**
```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@/path/to/image.jpg"
```

**Example with test image:**
```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@/Users/shilpa/python/models/test/sample.jpg"
```

Expected response:
```json
{
  "status": "success",
  "filename": "sample.jpg",
  "file_type": "jpg",
  "text": "Extracted text from image...",
  "text_length": 250
}
```

#### 4. Extract Text from PDF

```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@/path/to/document.pdf"
```

PDF pages are processed individually with page markers in response.

#### 5. Batch Processing (Multiple Files)

```bash
curl -X POST "http://localhost:8000/extract-text-batch" \
  -F "files=@/path/to/image1.jpg" \
  -F "files=@/path/to/image2.png" \
  -F "files=@/path/to/document.pdf"
```

Response includes results for each file:
```json
{
  "status": "batch_complete",
  "total_files": 3,
  "successful": 3,
  "failed": 0,
  "results": [
    {
      "status": "success",
      "filename": "image1.jpg",
      "file_type": "jpg",
      "text": "...",
      "text_length": 256
    }
  ]
}
```

### Testing with Python

**Create `test_service.py`:**
```python
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000"

# Test 1: Health check
print("=== Health Check ===")
response = requests.get(f"{BASE_URL}/health")
print(response.json())

# Test 2: Service info
print("\n=== Service Info ===")
response = requests.get(f"{BASE_URL}/info")
print(response.json())

# Test 3: Single file extraction
print("\n=== Single File Extraction ===")
image_path = "/path/to/your/image.jpg"
with open(image_path, "rb") as f:
    files = {"file": f}
    response = requests.post(f"{BASE_URL}/extract-text", files=files)
    result = response.json()
    print(f"Status: {result['status']}")
    print(f"Text Length: {result['text_length']}")
    print(f"Extracted Text: {result['text'][:200]}...")

# Test 4: Batch processing
print("\n=== Batch Processing ===")
image_paths = [
    "/path/to/image1.jpg",
    "/path/to/image2.png"
]
files = [("files", open(p, "rb")) for p in image_paths]
response = requests.post(f"{BASE_URL}/extract-text-batch", files=files)
result = response.json()
print(f"Total Files: {result['total_files']}")
print(f"Successful: {result['successful']}")
print(f"Failed: {result['failed']}")
```

**Run the test:**
```bash
python3 test_service.py
```

### Testing with cURL - Complete Examples

**Test single image:**
```bash
# Create a test file or use existing one
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@test_image.jpg" \
  --output response.json
cat response.json | python3 -m json.tool
```

**Test PDF extraction:**
```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@test_document.pdf" \
  -H "Accept: application/json"
```

**Test batch with verbose output:**
```bash
curl -v -X POST "http://localhost:8000/extract-text-batch" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@document.pdf"
```

### Performance Notes

- **Model loading**: First request may take time as the Chandra model loads (typically 30-180 seconds)
- **Processing time**: Depends on image complexity and size
- **Memory**: Ensure sufficient RAM (8GB+ recommended)
- **Batch size**: Keep batch requests to 5-10 files for optimal performance

### Monitoring Service

**Check if service is running:**
```bash
ps aux | grep uvicorn
```

**View live logs:**
```bash
# Service should show processing logs in real-time
tail -f service.log
```

**Stop the service:**
```bash
pkill -f "uvicorn app:app"
# or press Ctrl+C in the terminal running the service
```

## Docker Deployment

### Build and Run with Docker

```bash
# Build the image
docker build -t extract-text-service .

# Run the container
docker run -p 8000:8000 extract-text-service
```

### Using Docker Compose (Recommended)

```bash
# Start the service
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the service
docker-compose down
```

## API Endpoints

### 1. Health Check
```
GET /
```
Returns service status.

**Response:**
```json
{
  "status": "healthy",
  "service": "Text Extraction Service",
  "version": "1.0.0"
}
```

### 2. Extract Text from Single File
```
POST /extract-text
```

**Parameters:**
- `file` (file): Image or PDF file to process

**Response:**
```json
{
  "status": "success",
  "filename": "document.pdf",
  "file_type": "pdf",
  "text": "Extracted text content...",
  "text_length": 1234
}
```

### 3. Extract Text from Multiple Files
```
POST /extract-text-batch
```

**Parameters:**
- `files` (file[]): Array of image or PDF files

**Response:**
```json
{
  "status": "batch_complete",
  "total_files": 3,
  "successful": 3,
  "failed": 0,
  "results": [
    {
      "status": "success",
      "filename": "image1.jpg",
      "file_type": "jpg",
      "text": "Extracted text...",
      "text_length": 256
    },
    ...
  ]
}
```

### 4. Get Service Information
```
GET /info
```

Returns supported file formats and service constraints.

**Response:**
```json
{
  "service": "Text Extraction Service",
  "version": "1.0.0",
  "supported_formats": {
    "images": [".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"],
    "documents": [".pdf"]
  },
  "constraints": {
    "max_file_size_mb": 10
  }
}
```

## Usage Examples

### Using cURL

**Single file extraction:**
```bash
curl -X POST http://localhost:8000/extract-text \
  -F "file=@/path/to/image.jpg"
```

**Batch extraction:**
```bash
curl -X POST http://localhost:8000/extract-text-batch \
  -F "files=@image1.jpg" \
  -F "files=@document.pdf" \
  -F "files=@image2.png"
```

### Using Python Requests

```python
import requests

# Single file
with open('document.pdf', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/extract-text', files=files)
    print(response.json())

# Batch processing
files = [
    ('files', open('image1.jpg', 'rb')),
    ('files', open('document.pdf', 'rb')),
]
response = requests.post('http://localhost:8000/extract-text-batch', files=files)
print(response.json())
```

### Using JavaScript/Fetch

```javascript
const formData = new FormData();
formData.append('file', document.querySelector('input[type=file]').files[0]);

fetch('http://localhost:8000/extract-text', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => console.log(data));
```

## Configuration

### Model Configuration (in `app.py`)

```python
# Chandra GGUF Model paths
MODEL_PATH = "/Users/shilpa/python/models/chandra-Q8_0.gguf"
MMPROJ_PATH = "/Users/shilpa/python/models/chandra-mmproj-q8_0.gguf"
LLAMA_CLI = "/opt/homebrew/bin/llama-cli"

# Generation timeout per image (seconds)
GENERATION_TIMEOUT = 800  # 13+ minutes

# OCR Prompt (customize if needed)
OCR_PROMPT = (
    "Extract all readable text from this image "
    "exactly as it appears. Include all handwritten "
    "and printed content. Preserve the layout."
)
```

### API Configuration

Edit `.env` file to configure:

```env
API_HOST=0.0.0.0        # API bind address
API_PORT=8000           # API port
LOG_LEVEL=INFO          # Logging level (DEBUG, INFO, WARNING, ERROR)
```

## Constraints

- **Max File Size**: 10 MB
- **Supported Image Formats**: JPG, JPEG, PNG, BMP, GIF, TIFF, WebP
- **Supported Document Formats**: PDF

## Error Handling

The API returns appropriate HTTP status codes:

- `200`: Successful extraction
- `400`: Bad request (invalid file format, missing file)
- `413`: File size exceeds limit
- `500`: Server error during processing

**Error Response:**
```json
{
  "detail": "Error message describing what went wrong"
}
```

## Performance Considerations

1. **OCR Processing**: Text extraction can be CPU-intensive. Adjust `API_WORKERS` based on your system resources.
2. **PDF Processing**: PDFs are converted to images first, which can be memory-intensive for large files.
3. **Batch Processing**: Recommended batch size is 5-10 files to avoid timeouts.

## Logging

Logs are printed to console with the following format:
```
2024-02-18 10:30:45,123 - app - INFO - Successfully extracted text from document.pdf
```

Change log level in `.env` if needed (DEBUG, INFO, WARNING, ERROR, CRITICAL).

## Deployment to Production

### Option 1: Docker Swarm
```bash
docker service create \
  --name extract-text \
  --publish 8000:8000 \
  --replicas 3 \
  extract-text-service
```

### Option 2: Kubernetes
Create a deployment using the Docker image:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: extract-text
spec:
  replicas: 3
  selector:
    matchLabels:
      app: extract-text
  template:
    metadata:
      labels:
        app: extract-text
    spec:
      containers:
      - name: extract-text
        image: extract-text-service:latest
        ports:
        - containerPort: 8000
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 10
```

### Option 3: Traditional Server (Ubuntu/Debian)

1. Install system dependencies:
```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3-pip tesseract-ocr poppler-utils
```

2. Clone and setup project:
```bash
git clone <repo-url> /opt/extract-text
cd /opt/extract-text
pip install -r requirements.txt
```

3. Create systemd service (`/etc/systemd/system/extract-text.service`):
```ini
[Unit]
Description=Text Extraction Service
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/extract-text
ExecStart=/usr/bin/python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

4. Enable and start service:
```bash
sudo systemctl daemon-reload
sudo systemctl enable extract-text
sudo systemctl start extract-text
```

## Troubleshooting

### Model Files Not Found

**Error**: `Model not found: /path/to/chandra-Q8_0.gguf`

**Solution**:
1. Verify model files exist in the specified path
2. Update `MODEL_PATH` and `MMPROJ_PATH` in `app.py` with correct paths
3. Check file permissions: `ls -la /path/to/models/`

### llama-cli Not Found

**Error**: `llama-cli: command not found`

**Solution**:
```bash
# On macOS
brew install llama.cpp

# Verify installation
which llama-cli
# Update LLAMA_CLI path in app.py with the output
```

### Poppler Not Found (PDF Processing)

**Error**: `FileNotFoundError: pdftoppm not found`

**Solution**:
```bash
# macOS
brew install poppler

# Ubuntu/Debian
sudo apt-get install poppler-utils

# Windows
# Download from: http://blog.alivate.com.au/poppler-windows/
```

### Model Takes Too Long to Load

**Issue**: First request takes 2+ minutes

**Note**: This is expected behavior. The Chandra GGUF model (~10GB) needs to be loaded into memory on first use.

**Optimization**:
- Increase `GENERATION_TIMEOUT` if responses are being cut off
- Ensure sufficient RAM available (16GB+ recommended for optimal performance)
- Use GPU acceleration if available (modify llama-cli parameters: `-ngl` value)

### Memory Issues

**Error**: `MemoryError` or service crashes

**Solutions**:
1. Reduce batch processing size
2. Increase system RAM
3. Reduce image resolution before processing
4. Process files one at a time instead of batch

### pexpect Module Not Found

**Error**: `ModuleNotFoundError: No module named 'pexpect'`

**Solution**:
```bash
pip install pexpect==4.9.0
# or
pip install -r requirements.txt
```

### Empty Response from Model

**Issue**: Model returns empty or very short text

**Possible causes**:
1. Image is unclear or contains no readable text
2. Model response parsing issue
3. GENERATION_TIMEOUT too low

**Solutions**:
1. Verify input image quality
2. Increase `GENERATION_TIMEOUT` in app.py
3. Check service logs for detailed error messages
4. Test with a different image

### Service Won't Start

**Error**: `Address already in use`

**Solution**:
```bash
# Find process using port 8000
lsof -i :8000

# Kill the process
kill -9 <PID>

# Or use different port
python3 -m uvicorn app:app --port 8001
```

### Port 8000 Already in Use

```bash
# Use different port
python3 -m uvicorn app:app --host 0.0.0.0 --port 8001
```

### Check Logs for Errors

```bash
# Enable debug logging
# Edit app.py and change to:
logging.basicConfig(level=logging.DEBUG)

# Then restart the service
```

## License

MIT

## Support

For issues and questions, please refer to the project documentation or contact the development team.
# ocr_poc
