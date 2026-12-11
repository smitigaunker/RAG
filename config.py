import os

from dotenv import load_dotenv
from google import genai
from unstructured_client import UnstructuredClient
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding


load_dotenv()


client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)


unstructured_client = UnstructuredClient(
    api_key_auth=os.getenv("UNSTRUCTURED_API_KEY")
)


QDRANT_URL = "http://localhost:6333"
QDRANT_COLLECTION_NAME = "chat_bot"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


qdrant_client = QdrantClient(
    url=QDRANT_URL
)


EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

EMBEDDING_DIM = embedding_model.get_sentence_embedding_dimension()


BM25_MODEL_NAME = "Qdrant/bm25"

sparse_model = SparseTextEmbedding(
    model_name=BM25_MODEL_NAME
)


RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

reranker_model = CrossEncoder(
    RERANKER_MODEL
)


def ensure_collection():

    if not qdrant_client.collection_exists(
        QDRANT_COLLECTION_NAME
    ):

        qdrant_client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams()
            }
        )

    else:

        existing_info = qdrant_client.get_collection(
            QDRANT_COLLECTION_NAME
        )

        existing_vectors = existing_info.config.params.vectors

        existing_dense = (
            existing_vectors.get(DENSE_VECTOR_NAME)
            if isinstance(existing_vectors, dict)
            else existing_vectors
        )

        if existing_dense is None:
            raise RuntimeError(
                f"Qdrant collection '{QDRANT_COLLECTION_NAME}' "
                f"does not have a '{DENSE_VECTOR_NAME}' named vector "
                f"configured. Delete the collection and restart "
                f"the application."
            )

        existing_size = existing_dense.size

        if existing_size != EMBEDDING_DIM:
            raise RuntimeError(
                f"Qdrant collection '{QDRANT_COLLECTION_NAME}' "
                f"has dimension {existing_size}, but "
                f"{EMBEDDING_MODEL} produces {EMBEDDING_DIM}. "
                f"Delete the collection and restart the application."
            )

        existing_sparse = existing_info.config.params.sparse_vectors

        if not existing_sparse or SPARSE_VECTOR_NAME not in existing_sparse:
            raise RuntimeError(
                f"Qdrant collection '{QDRANT_COLLECTION_NAME}' "
                f"does not have a '{SPARSE_VECTOR_NAME}' sparse vector "
                f"configured. Delete the collection and restart "
                f"the application."
            )

    qdrant_client.create_payload_index(
        collection_name=QDRANT_COLLECTION_NAME,
        field_name="document_id",
        field_schema=models.PayloadSchemaType.KEYWORD
    )