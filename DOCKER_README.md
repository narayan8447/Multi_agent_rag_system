# Docker Deployment Guide

Complete guide for running the Document Category Extraction API with local MongoDB using Docker.

## Prerequisites

- Docker (version 20.10 or higher)
- Docker Compose (version 2.0 or higher)
- **MongoDB running locally** on your machine (localhost:27017)
- Google Gemini API key

## MongoDB Setup

### Installing MongoDB Locally

**Windows:**
1. Download MongoDB Community Server from [mongodb.com/try/download/community](https://www.mongodb.com/try/download/community)
2. Install and run MongoDB as a Windows Service (default port: 27017)
3. Verify it's running: Open Command Prompt and run `mongosh`
git 
**macOS (using Homebrew):**
```bash
brew tap mongodb/brew
brew install mongodb-community
brew services start mongodb-community
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install -y mongodb-org
sudo systemctl start mongod
sudo systemctl enable mongod
```

### Verify MongoDB is Running

```bash
# Check if MongoDB is accessible
mongosh --eval "db.version()"
```

## Quick Start

### 1. Configure Environment Variables

Create a `.env` file from the example:

```bash
cp .env.example .env
```

Edit `.env` and add your Google API key:

```env
GOOGLE_API_KEY=your_actual_api_key_here
```

Configure MongoDB connection (to your local MongoDB):

```env
# For Windows/WSL Docker Desktop
MONGODB_URI=mongodb://host.docker.internal:27017/document_extraction

# For Linux Docker (use your actual host IP or host.docker.internal if supported)
# MONGODB_URI=mongodb://172.17.0.1:27017/document_extraction
```

**Important for Windows Users:** The connection string uses `host.docker.internal` instead of `localhost` to access MongoDB running on your Windows host machine from inside the Docker container.

### 2. Build and Start Services

```bash
docker-compose up -d --build
```

This will start the API service:
- **API Service**: FastAPI application on port 8000 (connects to your local MongoDB)

### 3. Verify Services

Check all services are running:

```bash
docker-compose ps
```

Check API health:

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "Document Category Extraction API",
  "gemini_client": "connected",
  "model": "gemini-2.0-flash-exp",
  "mongodb": "connected",
  "database": "document_extraction"
}
```

## Services Overview

### FastAPI Application (Port 8000)

Main API service for document processing.

**Endpoints:**
- `GET /` - API information
- `GET /health` - Health check
- `POST /extract-category` - Upload single document
- `POST /extract-category-batch` - Upload multiple documents
- `GET /documents` - List all documents
- `GET /documents/{id}` - Get specific document
- `GET /statistics` - Collection statistics

**Interactive Documentation:**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### MongoDB (Port 27017)

Database for storing extraction results (running locally on your machine).

**Database:** `document_extraction`
**Collection:** `documents`

**Connection String:**
```
mongodb://localhost:27017/document_extraction
```

**Note:** MongoDB is NOT running in Docker. It's running directly on your host machine.

## Usage Examples

### Upload a Document

```bash
curl -X POST "http://localhost:8000/extract-category" \
  -F "file=@/path/to/document.pdf"
```

### Upload Multiple Documents

```bash
curl -X POST "http://localhost:8000/extract-category-batch" \
  -F "files=@document1.pdf" \
  -F "files=@document2.jpg"
```

### List All Documents

```bash
curl "http://localhost:8000/documents?limit=10"
```

### Get Specific Document

```bash
curl "http://localhost:8000/documents/{document_id}"
```

### Get Statistics

```bash
curl "http://localhost:8000/statistics"
```

## Docker Commands

### View Logs

```bash
# API logs
docker-compose logs -f api
```

### Stop Services

```bash
docker-compose down
```

### Stop and Remove Volumes (Delete all data)

```bash
docker-compose down -v
```

### Restart Services

```bash
docker-compose restart
```

### Rebuild Services

```bash
docker-compose up -d --build
```

### Access Container Shell

```bash
# API container
docker-compose exec api bash
```

## Data Persistence

MongoDB data is stored on your local machine (not in Docker). The default data directory depends on your OS:
- **Windows:** `C:\Program Files\MongoDB\Server\{version}\data`
- **macOS:** `/usr/local/var/mongodb`
- **Linux:** `/var/lib/mongodb`

## Development Mode

The `docker-compose.yml` mounts source code as volumes for hot-reloading:

```yaml
volumes:
  - ./src:/app/src
  - ./api:/app/api
```

Changes to Python files will automatically reload the API (uvicorn's `--reload` flag).

For production, comment out these volume mounts.

## Production Considerations

### 1. Environment Variables

Use strong passwords and secure your `.env` file:

```env
MONGO_ROOT_PASSWORD=strong_random_password_here
MONGO_EXPRESS_PASSWORD=another_strong_password
```

### 2. Remove Mongo Express

For production, remove the `mongo-express` service from `docker-compose.yml`.

### 3. Enable Authentication

Update MongoDB connection to use authentication:

```yaml
environment:
  MONGODB_URI: mongodb://admin:${MONGO_ROOT_PASSWORD}@mongodb:27017/document_extraction?authSource=admin
```

### 4. Use Secrets

For production, use Docker secrets instead of environment variables:

```bash
echo "your_api_key" | docker secret create google_api_key -
```

### 5. Configure CORS

Update `api/run_api.py` to restrict CORS origins:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

### 6. Add Reverse Proxy

Use nginx or traefik as a reverse proxy:

```yaml
nginx:
  image: nginx:alpine
  ports:
    - "80:80"
    - "443:443"
  volumes:
    - ./nginx.conf:/etc/nginx/nginx.conf
  depends_on:
    - api
```

### 7. Enable HTTPS

Use Let's Encrypt with certbot or integrate with your reverse proxy.

## Monitoring

### Health Checks

Both services have health checks configured:

```bash
docker-compose ps
```

Healthy services show `(healthy)` status.

### Resource Usage

```bash
docker stats
```

## Troubleshooting

### API Can't Connect to MongoDB

1. Check MongoDB is running on your local machine:
   ```bash
   # Test MongoDB connection
   mongosh --eval "db.version()"
   ```

2. Verify MongoDB is accessible on localhost:27017:
   ```bash
   # Windows
   netstat -an | findstr "27017"

   # macOS/Linux
   netstat -an | grep 27017
   ```

3. Ensure correct connection string in `.env`:
   ```env
   MONGODB_URI=mongodb://localhost:27017/document_extraction
   ```

4. Check API logs for connection errors:
   ```bash
   docker-compose logs api
   ```

### API Returns 500 Error

1. Check API logs:
   ```bash
   docker-compose logs api
   ```

2. Verify Google API key is set:
   ```bash
   docker-compose exec api env | grep GOOGLE_API_KEY
   ```

### Out of Memory

Increase Docker memory limits:

```yaml
services:
  api:
    deploy:
      resources:
        limits:
          memory: 2G
```

### Permission Errors

The API runs as non-root user (uid 1000). Ensure mounted volumes have correct permissions.

## Backup and Restore

### Backup MongoDB

Since MongoDB is running locally, use standard MongoDB backup commands:

```bash
# Backup specific database
mongodump --db document_extraction --out ./mongodb_backup

# Backup all databases
mongodump --out ./mongodb_backup_all
```

### Restore MongoDB

```bash
# Restore specific database
mongorestore --db document_extraction ./mongodb_backup/document_extraction

# Restore all databases
mongorestore ./mongodb_backup_all
```

## Scaling

To run multiple API instances:

```bash
docker-compose up -d --scale api=3
```

Add a load balancer (nginx/traefik) to distribute requests.

## Network Architecture

```
┌─────────────────┐
│   Client        │
└────────┬────────┘
         │
         │ Port 8000
         │
┌────────▼────────┐
│   API Service   │
│   (Docker)      │
│   FastAPI       │
└────────┬────────┘
         │
         │ Port 27017
         │ (via host network)
         │
┌────────▼────────┐
│   MongoDB       │
│   (Local)       │
└─────────────────┘
```

The API container uses `host` network mode to access MongoDB running on your local machine.

## Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [MongoDB Documentation](https://docs.mongodb.com/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [Google Gemini API](https://ai.google.dev/)

## Support

For issues related to:
- **API functionality**: Check `api/README.md`
- **Docker setup**: Check this guide
- **MongoDB**: Check MongoDB logs and official docs
