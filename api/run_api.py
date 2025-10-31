"""
FastAPI application for document category extraction using Gemini
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from typing import Dict, Any
import logging

from gemini_client import GeminiClient
from file_handler import FileHandler
from mongodb_client import MongoDBClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Document Category Extraction API",
    description="API for extracting category information from documents using Gemini AI",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize clients (will be created on first request)
gemini_client: GeminiClient = None
mongodb_client: MongoDBClient = None


def get_gemini_client() -> GeminiClient:
    """Get or create Gemini client instance"""
    global gemini_client
    if gemini_client is None:
        try:
            gemini_client = GeminiClient()
            logger.info("Gemini client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail="Failed to initialize AI service. Please check API key configuration."
            )
    return gemini_client


def get_mongodb_client() -> MongoDBClient:
    """Get or create MongoDB client instance"""
    global mongodb_client
    if mongodb_client is None:
        try:
            mongodb_client = MongoDBClient()
            logger.info("MongoDB client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB client: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail="Failed to initialize database. Please check MongoDB configuration."
            )
    return mongodb_client


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Document Category Extraction API",
        "version": "1.0.0",
        "endpoints": {
            "/extract-category": "POST - Upload a document to extract category information",
            "/extract-category-batch": "POST - Upload multiple documents for batch processing",
            "/documents": "GET - List all documents",
            "/documents/{document_id}": "GET - Get a specific document",
            "/documents/search/category/{category}": "GET - Search documents by category",
            "/documents/search/language/{language}": "GET - Search documents by language",
            "/statistics": "GET - Get collection statistics",
            "/health": "GET - Check API health status"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        gemini = get_gemini_client()
        mongo = get_mongodb_client()

        # Test MongoDB connection
        mongo.client.server_info()

        return {
            "status": "healthy",
            "service": "Document Category Extraction API",
            "gemini_client": "connected",
            "model": gemini.model.model_name,
            "mongodb": "connected",
            "database": mongo.database_name
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "service": "Document Category Extraction API",
                "error": str(e)
            }
        )


@app.post("/extract-category")
async def extract_category(
    file: UploadFile = File(..., description="Document file to analyze")
) -> Dict[str, Any]:
    """
    Extract category information from an uploaded document

    Args:
        file: Uploaded document file (PDF, images, text, Word, Excel)

    Returns:
        JSON response containing:
        - category: Document type/category
        - main_topic: Primary subject
        - key_entities: Important entities found
        - language: Document language
        - confidence: Confidence level
        - summary: Brief summary
        - metadata: File metadata
    """
    logger.info(f"Received file upload: {file.filename} ({file.content_type})")

    try:
        # Validate file
        is_valid, error_message = await FileHandler.validate_file(file)
        if not is_valid:
            logger.warning(f"File validation failed: {error_message}")
            raise HTTPException(status_code=400, detail=error_message)

        # Read file content
        file_content = await FileHandler.read_file(file)
        logger.info(f"File read successfully: {len(file_content)} bytes")

        # Get Gemini client
        client = get_gemini_client()

        # Extract category information
        logger.info("Calling Gemini API for category extraction...")
        result = client.extract_category_from_bytes(
            file_bytes=file_content,
            filename=file.filename,
            mime_type=file.content_type
        )

        logger.info("Category extraction completed successfully")

        # Get MongoDB client and save to database
        mongo = get_mongodb_client()
        document_id = mongo.save_extraction_result(
            filename=file.filename,
            content_type=file.content_type,
            size_bytes=len(file_content),
            extraction_result=result
        )
        logger.info(f"Saved to MongoDB with ID: {document_id}")

        # Add metadata
        response = {
            "status": "success",
            "document_id": document_id,
            "file_metadata": {
                "filename": file.filename,
                "content_type": file.content_type,
                "size_bytes": len(file_content)
            },
            "extraction_result": result
        }

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing file: {str(e)}"
        )


@app.post("/extract-category-batch")
async def extract_category_batch(
    files: list[UploadFile] = File(..., description="Multiple document files to analyze")
) -> Dict[str, Any]:
    """
    Extract category information from multiple uploaded documents

    Args:
        files: List of uploaded document files

    Returns:
        JSON response containing results for each file
    """
    logger.info(f"Received batch upload: {len(files)} files")

    results = []
    errors = []

    # Get MongoDB client
    mongo = get_mongodb_client()

    for idx, file in enumerate(files):
        try:
            logger.info(f"Processing file {idx + 1}/{len(files)}: {file.filename}")

            # Validate file
            is_valid, error_message = await FileHandler.validate_file(file)
            if not is_valid:
                errors.append({
                    "filename": file.filename,
                    "error": error_message
                })
                continue

            # Read file content
            file_content = await FileHandler.read_file(file)

            # Get Gemini client
            client = get_gemini_client()

            # Extract category information
            result = client.extract_category_from_bytes(
                file_bytes=file_content,
                filename=file.filename,
                mime_type=file.content_type
            )

            # Save to MongoDB
            document_id = mongo.save_extraction_result(
                filename=file.filename,
                content_type=file.content_type,
                size_bytes=len(file_content),
                extraction_result=result
            )

            results.append({
                "document_id": document_id,
                "filename": file.filename,
                "content_type": file.content_type,
                "size_bytes": len(file_content),
                "extraction_result": result
            })

        except Exception as e:
            logger.error(f"Error processing file {file.filename}: {str(e)}")
            errors.append({
                "filename": file.filename,
                "error": str(e)
            })

    return {
        "status": "completed",
        "total_files": len(files),
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors if errors else None
    }


@app.get("/documents")
async def list_documents(
    skip: int = 0,
    limit: int = 100,
    sort_by: str = "created_at"
) -> Dict[str, Any]:
    """
    List all documents with pagination

    Args:
        skip: Number of documents to skip (default: 0)
        limit: Maximum number of documents to return (default: 100)
        sort_by: Field to sort by (default: created_at)

    Returns:
        List of documents
    """
    try:
        mongo = get_mongodb_client()
        documents = mongo.get_all_documents(skip=skip, limit=limit, sort_by=sort_by)

        return {
            "status": "success",
            "count": len(documents),
            "skip": skip,
            "limit": limit,
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )


@app.get("/documents/{document_id}")
async def get_document(document_id: str) -> Dict[str, Any]:
    """
    Get a specific document by ID

    Args:
        document_id: Document ID

    Returns:
        Document data
    """
    try:
        mongo = get_mongodb_client()
        document = mongo.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        return {
            "status": "success",
            "document": document
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting document: {str(e)}"
        )


@app.get("/documents/search/category/{category}")
async def search_by_category(
    category: str,
    skip: int = 0,
    limit: int = 100
) -> Dict[str, Any]:
    """
    Search documents by category using MongoEngine

    Args:
        category: Category to search for
        skip: Number of documents to skip (default: 0)
        limit: Maximum number of documents to return (default: 100)

    Returns:
        List of matching documents
    """
    try:
        mongo = get_mongodb_client()
        documents = mongo.search_by_category(category=category, skip=skip, limit=limit)

        return {
            "status": "success",
            "category": category,
            "count": len(documents),
            "skip": skip,
            "limit": limit,
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error searching by category: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error searching by category: {str(e)}"
        )


@app.get("/documents/search/language/{language}")
async def search_by_language(
    language: str,
    skip: int = 0,
    limit: int = 100
) -> Dict[str, Any]:
    """
    Search documents by language using MongoEngine

    Args:
        language: Language to search for
        skip: Number of documents to skip (default: 0)
        limit: Maximum number of documents to return (default: 100)

    Returns:
        List of matching documents
    """
    try:
        mongo = get_mongodb_client()
        documents = mongo.search_by_language(language=language, skip=skip, limit=limit)

        return {
            "status": "success",
            "language": language,
            "count": len(documents),
            "skip": skip,
            "limit": limit,
            "documents": documents
        }
    except Exception as e:
        logger.error(f"Error searching by language: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error searching by language: {str(e)}"
        )


@app.get("/statistics")
async def get_statistics() -> Dict[str, Any]:
    """
    Get collection statistics (enhanced with MongoEngine + PyMongo)

    Returns:
        Statistics about the documents collection including:
        - Total documents
        - Content type distribution
        - Average file size
        - Category distribution
        - Language distribution
    """
    try:
        mongo = get_mongodb_client()
        stats = mongo.get_statistics()

        return {
            "status": "success",
            "statistics": stats
        }
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting statistics: {str(e)}"
        )


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "run_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
