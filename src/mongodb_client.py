"""
MongoDB client for storing document extraction results
"""
import os
from typing import Dict, Any, Optional, List
from datetime import datetime
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
import logging

logger = logging.getLogger(__name__)


class MongoDBClient:
    """Client for interacting with MongoDB"""

    def __init__(
        self,
        connection_string: Optional[str] = None,
        database_name: str = "document_extraction",
        collection_name: str = "documents"
    ):
        """
        Initialize MongoDB client

        Args:
            connection_string: MongoDB connection string. If None, reads from MONGODB_URI env variable
            database_name: Name of the database to use
            collection_name: Name of the collection to use
        """
        self.connection_string = connection_string or os.getenv(
            "MONGODB_URI",
            "mongodb://localhost:27017/"
        )
        self.database_name = database_name
        self.collection_name = collection_name

        try:
            self.client: MongoClient = MongoClient(self.connection_string)
            self.db: Database = self.client[self.database_name]
            self.collection: Collection = self.db[self.collection_name]

            # Test connection
            self.client.server_info()
            logger.info(f"Connected to MongoDB: {self.database_name}.{self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {str(e)}")
            raise

    def save_extraction_result(
        self,
        filename: str,
        content_type: str,
        size_bytes: int,
        extraction_result: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save document extraction result to MongoDB

        Args:
            filename: Name of the uploaded file
            content_type: MIME type of the file
            size_bytes: Size of the file in bytes
            extraction_result: Result from Gemini extraction
            metadata: Additional metadata to store

        Returns:
            Document ID as string
        """
        try:
            document = {
                "filename": filename,
                "content_type": content_type,
                "size_bytes": size_bytes,
                "extraction_result": extraction_result,
                "metadata": metadata or {},
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow()
            }

            result = self.collection.insert_one(document)
            logger.info(f"Saved document to MongoDB: {result.inserted_id}")
            return str(result.inserted_id)

        except Exception as e:
            logger.error(f"Error saving to MongoDB: {str(e)}")
            raise

    def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a document by its ID

        Args:
            document_id: Document ID as string

        Returns:
            Document data or None if not found
        """
        from bson import ObjectId

        try:
            doc = self.collection.find_one({"_id": ObjectId(document_id)})
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as e:
            logger.error(f"Error retrieving document: {str(e)}")
            return None

    def get_all_documents(
        self,
        skip: int = 0,
        limit: int = 100,
        sort_by: str = "created_at",
        ascending: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all documents with pagination

        Args:
            skip: Number of documents to skip
            limit: Maximum number of documents to return
            sort_by: Field to sort by
            ascending: Sort in ascending order if True, descending if False

        Returns:
            List of documents
        """
        try:
            sort_order = 1 if ascending else -1
            cursor = self.collection.find().skip(skip).limit(limit).sort(sort_by, sort_order)

            documents = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                documents.append(doc)

            return documents
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []

    def search_documents(
        self,
        query: Dict[str, Any],
        skip: int = 0,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Search documents by query

        Args:
            query: MongoDB query dictionary
            skip: Number of documents to skip
            limit: Maximum number of documents to return

        Returns:
            List of matching documents
        """
        try:
            cursor = self.collection.find(query).skip(skip).limit(limit)

            documents = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                documents.append(doc)

            return documents
        except Exception as e:
            logger.error(f"Error searching documents: {str(e)}")
            return []

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get collection statistics

        Returns:
            Dictionary containing statistics
        """
        try:
            total_documents = self.collection.count_documents({})

            # Get content type distribution
            content_type_pipeline = [
                {"$group": {"_id": "$content_type", "count": {"$sum": 1}}}
            ]
            content_types = list(self.collection.aggregate(content_type_pipeline))

            # Get average file size
            avg_size_pipeline = [
                {"$group": {"_id": None, "avg_size": {"$avg": "$size_bytes"}}}
            ]
            avg_size_result = list(self.collection.aggregate(avg_size_pipeline))
            avg_size = avg_size_result[0]["avg_size"] if avg_size_result else 0

            return {
                "total_documents": total_documents,
                "content_type_distribution": {ct["_id"]: ct["count"] for ct in content_types},
                "average_file_size_bytes": avg_size
            }
        except Exception as e:
            logger.error(f"Error getting statistics: {str(e)}")
            return {}

    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document by ID

        Args:
            document_id: Document ID as string

        Returns:
            True if deleted, False otherwise
        """
        from bson import ObjectId

        try:
            result = self.collection.delete_one({"_id": ObjectId(document_id)})
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error deleting document: {str(e)}")
            return False

    def close(self):
        """Close MongoDB connection"""
        try:
            self.client.close()
            logger.info("MongoDB connection closed")
        except Exception as e:
            logger.error(f"Error closing MongoDB connection: {str(e)}")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()
