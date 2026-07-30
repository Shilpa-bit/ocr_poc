# Quick Start Guide - Text Extraction Service with Chandra GGUF

⚡ **Get the service running in minutes!**

## Prerequisites

Before starting, ensure you have:
- ✅ Chandra GGUF model files (`chandra-Q8_0.gguf` and `chandra-mmproj-q8_0.gguf`)
- ✅ llama-cli installed
- ✅ Python 3.10+
- ✅ Poppler utilities (for PDF processing)

---

## Option 1: Run Locally (Recommended for Development)

### 1. Install System Dependencies

**macOS:**
```bash
brew install poppler
brew install llama.cpp  # For llama-cli
```

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install poppler-utils
# Then build llama-cli from: https://github.com/ggerganov/llama.cpp
```

### 2. Install Python Dependencies
```bash
cd /Users/shilpa/Code/GitHub/extract_text
pip install -r requirements.txt
```

### 3. Configure Model Paths

Edit `app.py` and update these paths to match your setup:
```python
MODEL_PATH = "/Users/shilpa/python/models/chandra-Q8_0.gguf"
MMPROJ_PATH = "/Users/shilpa/python/models/chandra-mmproj-q8_0.gguf"
LLAMA_CLI = "/opt/homebrew/bin/llama-cli"
```

### 4. Start the Service
```bash
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
```

**Expected output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
DEBUG:    Text Extraction Service Initialized
```

Service will be available at `http://localhost:8000`

### Notes about startup, queueing and logs

- On application startup the service will attempt to start a persistent `llama-cli` process and an OCR worker thread so the model is loaded once and reused across requests. This avoids re-loading the model for every request.
- Incoming OCR requests are enqueued and processed serially by the OCR worker (single-worker by default). The queue default size is limited; if the queue is full the API will return HTTP 503 (Server Busy).
- All important flow steps are logged (job enqueue, job start, job completion, temp-file cleanup, errors). Check the service logs to trace request lifecycle and troubleshoot issues.

### 5. Verify Service is Running

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status":"ok"}
```

### 6. Test the API

**Using cURL (Single Image):**
```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@/path/to/your/image.jpg"
```

**Using cURL (PDF):**
```bash
curl -X POST "http://localhost:8000/extract-text" \
  -F "file=@/path/to/document.pdf"
```

**Using Python:**
```python
import requests

# Single file extraction
with open('image.jpg', 'rb') as f:
    response = requests.post('http://localhost:8000/extract-text', files={'file': f})
    print(response.json())

# Get service info
response = requests.get('http://localhost:8000/info')
print(response.json())
```

**Using Python Test Script:**
```bash
python3 test_service.py
```
---

## Option 2: Run with Docker (Recommended for Deployment)

### ⚠️ Note: Docker Setup Requires Model Files

Docker containers need access to Chandra model files. You have two options:

**Option A: Mount model directory**
```bash
docker build -t extract-text-service .

docker run -p 8000:8000 \
  -v /path/to/models:/app/models \
  extract-text-service
```

**Option B: Build image with models (larger image)**

Modify Dockerfile to include models, then:
```bash
docker build -t extract-text-service .
docker run -p 8000:8000 extract-text-service
```
---

## Option 3: Use Docker Compose (Easiest Local Setup)

### ⚠️ Note: Update docker-compose.yml

Edit `docker-compose.yml` to mount your model directory:
```yaml
services:
  extract-text:
    volumes:
      - /path/to/models:/app/models
```

### 1. Start Service
```bash
docker-compose up -d
```

### 2. View Logs
```bash
docker-compose logs -f extract-text
```

### 3. Verify Service
```bash
curl http://localhost:8000/health
```

### 4. Stop Service
```bash
docker-compose down
```

---

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/` | Health check |
| GET | `/health` | Service status |
| GET | `/info` | Service info & supported formats |
| POST | `/extract-text` | Extract text from single file |
| POST | `/extract-text-batch` | Extract text from multiple files |

---

## Example Usage

### 1. Extract Text from Image
```bash
curl -X POST http://localhost:8000/extract-text \
  -F "file=@prescription.jpg"
```

**Response:**
```json
{
  "status": "success",
  "filename": "prescription.jpg",
  "file_type": "jpg",
  "text": "Patient Name: John Doe...",
  "text_length": 2456
}
```

### 2. Extract Text from PDF
```bash
curl -X POST http://localhost:8000/extract-text \
  -F "file=@document.pdf"
```

Each PDF page is processed separately and marked:
```
--- Page 1 ---
[extracted text from page 1]

--- Page 2 ---
[extracted text from page 2]
```

### 3. Batch Process Multiple Files
```bash
curl -X POST http://localhost:8000/extract-text-batch \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@document.pdf"
```

**Response includes results for each file:**
```json
{
  "status": "batch_complete",
  "total_files": 3,
  "successful": 3,
  "failed": 0,
  "results": [...]
}
```

### 4. Get Service Information
```bash
curl http://localhost:8000/info
```

Returns supported formats and configuration details.

---

## Interactive API Documentation

Once the service is running, visit:
- 🎯 **Swagger UI** (interactive): `http://localhost:8000/docs`
- 📖 **ReDoc** (static docs): `http://localhost:8000/redoc`

Type in your credentials and test endpoints directly from the browser!

---

## Troubleshooting

### ❌ "Model not found: chandra-Q8_0.gguf"
**Solution:**
1. Download Chandra GGUF model files
2. Update `MODEL_PATH` and `MMPROJ_PATH` in `app.py`
3. Verify paths are correct: `ls -la /path/to/models/`

### ❌ "llama-cli: command not found"
**Solution:**
```bash
# macOS
brew install llama.cpp

# Verify installation
which llama-cli

# Update LLAMA_CLI path in app.py with the output
```

### ❌ "Poppler not found"
**Solution:**
```bash
# macOS
brew install poppler

# Ubuntu/Debian
sudo apt-get install poppler-utils

# Verify
which pdftoppm
```

### ❌ "Model loading takes too long (2+ minutes)"
**Note:** This is normal! ✅
- First request loads the ~10GB model into memory
- Subsequent requests are much faster
- Increase `GENERATION_TIMEOUT` if responses are cut off:
  ```python
  GENERATION_TIMEOUT = 1200  # 20 minutes
  ```

### ❌ "Port 8000 already in use"
**Solution:**
```bash
# Kill existing process
lsof -i :8000
kill -9 <PID>

# Or use different port
python3 -m uvicorn app:app --port 8001
```

### ❌ "Memory issues / Out of memory"
**Solution:**
1. Ensure 16GB+ RAM available
2. Close other applications
3. Reduce batch size (process fewer files at once)
4. Process files individually instead of batch

### ❌ "Empty response from model"
**Solution:**
1. Check image quality and readability
2. Verify llama-cli is working: `llama-cli --version`
3. Check service logs for errors
4. Try with a different image

---

## Performance Tips

⚡ **Optimize your usage:**

1. **First Request**: Be patient! Model loads on first use (30-180s)
2. **Batch Processing**: Use `/extract-text-batch` for multiple files
3. **File Size**: Keep images under 10MB for best performance
4. **Resources**: Allocate 16GB+ RAM for optimal performance
5. **Monitoring**: Check service logs with `tail -f` or `docker logs`

**Enable debug logging:**
```bash
# Service logs will show detailed execution steps
# Watch for timestamps to identify bottlenecks
docker-compose logs -f extract-text
```

---

## Next Steps

1. ✅ **Verify Service** - Test the `/health` endpoint
2. 📝 **Test with Sample Files** - Use your own images/PDFs
3. 🔍 **Monitor Logs** - Watch debug output to understand flow
4. 📚 **Read Full Documentation** - Check `README.md` for advanced configuration
5. 🚀 **Deploy to Production** - Follow deployment guide in README.md
6. 📊 **Set Up Monitoring** - Use `/health` endpoint for health checks

---

## Key Files Reference

| File | Purpose |
|------|---------|
| `app.py` | Main FastAPI application with Chandra integration |
| `requirements.txt` | Python dependencies |
| `README.md` | Comprehensive documentation |
| `QUICKSTART.md` | This quick start guide |
| `Dockerfile` | Docker containerization |
| `docker-compose.yml` | Docker Compose configuration |
| `test_service.py` | Service testing script |

---

## Support & Documentation

- 📖 **Full Docs**: See `README.md`
- 🎯 **API Docs**: Visit `http://localhost:8000/docs`
- ⚙️ **Configuration**: Edit paths in `app.py`
- 🐛 **Debug**: Check logs with DEBUG-level output

**Happy extracting!** 🚀
