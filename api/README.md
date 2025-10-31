# Document Category Extraction API

FastAPI application for extracting category information from documents using Google's Gemini AI model.

## Features

- Upload documents (PDF, images, text, Word, Excel) for category extraction
- Extract document category, main topic, key entities, language, and confidence
- Batch processing support for multiple documents
- RESTful API with automatic documentation
- CORS enabled for cross-origin requests

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your Google API key:

```
GOOGLE_API_KEY=your_actual_api_key_here
```

Get your API key from: https://makersuite.google.com/app/apikey

### 3. Run the API

```bash
cd api
python run_api.py
```

The API will start on `http://localhost:8000`

## API Endpoints

### Root Endpoint
- **GET** `/`
- Returns API information and available endpoints

### Health Check
- **GET** `/health`
- Returns API health status and connection info

### Extract Category (Single File)
- **POST** `/extract-category`
- Upload a single document for category extraction

**Request:**
```bash
curl -X POST "http://localhost:8000/extract-category" \
  -F "file=@/path/to/document.pdf"
```

**Response:**
```json
{
  "status": "success",
  "file_metadata": {
    "filename": "document.pdf",
    "content_type": "application/pdf",
    "size_bytes": 12345
  },
  "extraction_result": {
    "status": "success",
    "result": "{category, main_topic, key_entities, language, confidence, summary}",
    "model": "gemini-2.0-flash-exp"
  }
}
```

### Extract Category (Batch)
- **POST** `/extract-category-batch`
- Upload multiple documents for batch processing

**Request:**
```bash
curl -X POST "http://localhost:8000/extract-category-batch" \
  -F "files=@/path/to/document1.pdf" \
  -F "files=@/path/to/document2.jpg"
```

## Supported File Types

- PDF: `application/pdf`
- Images: `image/jpeg`, `image/png`, `image/gif`, `image/webp`
- Text: `text/plain`
- Word: `application/msword`, `application/vnd.openxmlformats-officedocument.wordprocessingml.document`
- Excel: `application/vnd.ms-excel`, `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`

**Max file size:** 10 MB per file

## Interactive API Documentation

Once the server is running, visit:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Example Usage with Python

```python
import requests

# Single file upload
with open('document.pdf', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/extract-category', files=files)
    print(response.json())

# Batch upload
files = [
    ('files', open('doc1.pdf', 'rb')),
    ('files', open('doc2.jpg', 'rb'))
]
response = requests.post('http://localhost:8000/extract-category-batch', files=files)
print(response.json())
```

## Project Structure

```
api/
└── run_api.py          # Main FastAPI application

src/
├── gemini_client.py    # Gemini API client
└── file_handler.py     # File validation and handling
```

## Error Handling

The API returns appropriate HTTP status codes:

- `200`: Success
- `400`: Bad request (invalid file, unsupported type, etc.)
- `500`: Internal server error
- `503`: Service unhealthy (API key not configured, etc.)

## Development

To run with auto-reload for development:

```bash
cd api
uvicorn run_api:app --reload --host 0.0.0.0 --port 8000
```

## Notes

- The API uses the `gemini-2.0-flash-exp` model by default
- Uploaded files are temporarily stored and automatically cleaned up
- All file processing is done in memory for security
- CORS is enabled for all origins in development (configure for production)
