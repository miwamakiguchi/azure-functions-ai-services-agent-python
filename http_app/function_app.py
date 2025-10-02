import azure.functions as func
import json
import logging
import os
import time
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents.models import AzureFunctionStorageQueue, AzureFunctionTool
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from openai import AsyncAzureOpenAI

app = func.FunctionApp()


# Function for Qdrant vector search
@app.route(route="vector_search", auth_level=func.AuthLevel.FUNCTION, methods=["POST"])
async def vector_search(req: func.HttpRequest) -> func.HttpResponse:
    logging.info('Python HTTP trigger function processed a vector search request')

    try:
        # Get query parameters
        collection_name = req.params.get('collection')
        folder_id = req.params.get('folder_id')

        # Get query from request body
        req_body = req.get_json()
        if not req_body:
            return func.HttpResponse(
                json.dumps({"error": "Request body is required"}, ensure_ascii=False),
                status_code=400,
                mimetype="application/json"
            )

        query_text = req_body.get('query')

        if not collection_name:
            return func.HttpResponse(
                json.dumps({"error": "collection parameter is required"}, ensure_ascii=False),
                status_code=400,
                mimetype="application/json"
            )

        if not query_text:
            return func.HttpResponse(
                json.dumps({"error": "query field in request body is required"}, ensure_ascii=False),
                status_code=400,
                mimetype="application/json"
            )

        # Initialize Azure OpenAI client for embeddings
        azure_openai_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        azure_openai_key = os.environ.get("AZURE_OPENAI_KEY")
        azure_openai_api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")
        embedding_model = os.environ.get("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")

        if not azure_openai_endpoint or not azure_openai_key:
            return func.HttpResponse(
                json.dumps({"error": "Azure OpenAI configuration is missing. Please set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY"}, ensure_ascii=False),
                status_code=500,
                mimetype="application/json"
            )

        openai_client = AsyncAzureOpenAI(
            azure_endpoint=azure_openai_endpoint,
            api_key=azure_openai_key,
            api_version=azure_openai_api_version
        )

        # Initialize Qdrant client
        qdrant_url = os.environ.get("QDRANT_URL")
        qdrant_api_key = os.environ.get("QDRANT_API_KEY")

        logging.info(f"Connecting to Qdrant at: {qdrant_url}")

        qdrant_client = AsyncQdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key
        )

        # Check if collection exists
        try:
            collections = await qdrant_client.get_collections()
            collection_names = [col.name for col in collections.collections]
            logging.info(f"Available collections: {collection_names}")

            if collection_name not in collection_names:
                logging.warning(f"Collection '{collection_name}' not found!")
                return func.HttpResponse(
                    json.dumps({"error": f"Collection '{collection_name}' not found. Available: {collection_names}"}, ensure_ascii=False),
                    status_code=400,
                    mimetype="application/json"
                )

            # Get collection info
            collection_info = await qdrant_client.get_collection(collection_name)
            logging.info(f"Collection '{collection_name}' has {collection_info.points_count} points")

        except Exception as e:
            logging.error(f"Error checking Qdrant collections: {str(e)}")
            return func.HttpResponse(
                json.dumps({"error": f"Qdrant connection error: {str(e)}"}, ensure_ascii=False),
                status_code=500,
                mimetype="application/json"
            )

        # Prepare search filter for folder_id if provided
        search_filter = None
        if folder_id:
            logging.info(f"Applying folder_id filter: {folder_id}")
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="metadata.folder_id",
                        match=MatchValue(value=folder_id)
                    )
                ]
            )
        else:
            logging.info("No folder_id filter applied")

        # Generate embedding for the query text using Azure OpenAI
        try:
            logging.info(f"Generating embedding for query: {query_text}")
            logging.info(f"Using Azure OpenAI endpoint: {azure_openai_endpoint}")
            logging.info(f"Using embedding model: {embedding_model}")

            embedding_response = await openai_client.embeddings.create(
                input=query_text,
                model=embedding_model
            )
            query_vector = embedding_response.data[0].embedding
            logging.info(f"Generated embedding vector with {len(query_vector)} dimensions")
            logging.info(f"First 5 dimensions: {query_vector[:5]}")
        except Exception as e:
            logging.error(f"Failed to generate embedding: {str(e)}")
            return func.HttpResponse(
                json.dumps({"error": f"Failed to generate embedding: {str(e)}"}, ensure_ascii=False),
                status_code=500,
                mimetype="application/json"
            )

        # Perform vector search
        try:
            logging.info(f"Performing vector search in collection: {collection_name}")
            logging.info(f"Query vector length: {len(query_vector)}")
            logging.info(f"Filter: {search_filter}")

            search_results = await qdrant_client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                query_filter=search_filter,
                limit=10,
                with_payload=True
            )

            logging.info(f"Search completed. Found {len(search_results)} results")
            if search_results:
                logging.info(f"Top result score: {search_results[0].score}")
            else:
                logging.warning("No results found - this might indicate a problem with the query or data")

        except Exception as e:
            logging.error(f"Vector search failed: {str(e)}")
            return func.HttpResponse(
                json.dumps({"error": f"Vector search failed: {str(e)}"}, ensure_ascii=False),
                status_code=500,
                mimetype="application/json"
            )

        # Format results
        results = []
        for result in search_results:
            results.append({
                "id": result.id,
                "score": result.score,
                "payload": result.payload
            })

        response_data = {
            "collection": collection_name,
            "folder_id": folder_id,
            "query": query_text,
            "results": results
        }

        logging.info(f"Vector search completed. Found {len(results)} results")

        return func.HttpResponse(
            json.dumps(response_data, ensure_ascii=False),
            mimetype="application/json"
        )

    except Exception as e:
        logging.error(f"Error in vector search: {str(e)}")
        return func.HttpResponse(
            json.dumps({"error": f"Vector search failed: {str(e)}"}, ensure_ascii=False),
            status_code=500,
            mimetype="application/json"
        )
