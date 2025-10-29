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

# Initialize Gemini client (will be created on first request)
gemini_client: GeminiClient = None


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


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Document Category Extraction API",
        "version": "1.0.0",
        "endpoints": {
            "/extract-category": "POST - Upload a document to extract category information",
            "/health": "GET - Check API health status"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        client = get_gemini_client()
        return {
            "status": "healthy",
            "service": "Document Category Extraction API",
            "gemini_client": "connected",
            "model": client.model.model_name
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

        # Add metadata
        response = {
            "status": "success",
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

            results.append({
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


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "run_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
