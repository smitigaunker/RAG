from qdrant_client import models

from config import (
    qdrant_client,
    QDRANT_COLLECTION_NAME,
    embedding_model,
    sparse_model,
    reranker_model,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME
)

from database import cursor


RRF_K = 60

RERANK_TOP_N = 10

DEBUG_HYBRID_RETRIEVAL = True


def get_thread_document_ids(thread_id):

    cursor.execute(
        "SELECT document_id "
        "FROM thread_documents "
        "WHERE thread_id = %s",
        (thread_id,)
    )

    rows = cursor.fetchall()

    return [
        row["document_id"]
        for row in rows
    ]


def build_document_filter(document_ids):

    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=document_ids
                )
            )
        ]
    )


def dense_search(
    query,
    document_ids,
    top_k
):

    query_vector = embedding_model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    results = qdrant_client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=query_vector,
        using=DENSE_VECTOR_NAME,
        query_filter=build_document_filter(
            document_ids
        ),
        limit=top_k,
        with_payload=True
    )

    return results.points


def sparse_search(
    query,
    document_ids,
    top_k
):

    sparse_query = list(
        sparse_model.query_embed(query)
    )[0]

    results = qdrant_client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=models.SparseVector(
            indices=sparse_query.indices.tolist(),
            values=sparse_query.values.tolist()
        ),
        using=SPARSE_VECTOR_NAME,
        query_filter=build_document_filter(
            document_ids
        ),
        limit=top_k,
        with_payload=True
    )

    return results.points


def reciprocal_rank_fusion(
    dense_points,
    sparse_points,
    k=RRF_K
):

    scores = {}
    payloads = {}

    for rank, point in enumerate(dense_points, start=1):

        scores[point.id] = (
            scores.get(point.id, 0.0) + 1.0 / (k + rank)
        )

        payloads[point.id] = point.payload

    for rank, point in enumerate(sparse_points, start=1):

        scores[point.id] = (
            scores.get(point.id, 0.0) + 1.0 / (k + rank)
        )

        payloads.setdefault(point.id, point.payload)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked, payloads


def rerank_with_cross_encoder(
    query,
    ranked,
    payloads,
    top_n=RERANK_TOP_N
):

    if not ranked:
        return []

    pairs = [
        [
            query,
            payloads[point_id].get("text", "")
        ]
        for point_id, _ in ranked
    ]

    scores = reranker_model.predict(pairs)

    reranked = sorted(
        zip(
            [point_id for point_id, _ in ranked],
            scores
        ),
        key=lambda item: item[1],
        reverse=True
    )

    top_reranked = reranked[:top_n]

    if DEBUG_HYBRID_RETRIEVAL:

        print("\n========== CROSS-ENCODER RESULTS ==========")

        for i, (point_id, score) in enumerate(top_reranked, start=1):
            print(f"{i}. point_id={point_id} score={score:.5f}")

    return top_reranked


def retrieve_context(
    query,
    thread_id,
    document_ids=None,
    top_k=80
):

    if not document_ids:

        document_ids = get_thread_document_ids(
            thread_id
        )

    if not document_ids:
        return ""

    dense_points = dense_search(
        query,
        document_ids,
        top_k
    )

    sparse_points = sparse_search(
        query,
        document_ids,
        top_k
    )

    if DEBUG_HYBRID_RETRIEVAL:

        print("\n========== DENSE RESULTS ==========")

        for i, point in enumerate(dense_points, start=1):
            print(f"{i}. point_id={point.id} score={point.score}")

        print("\n========== SPARSE RESULTS ==========")

        for i, point in enumerate(sparse_points, start=1):
            print(f"{i}. point_id={point.id} score={point.score}")

    ranked, payloads = reciprocal_rank_fusion(
        dense_points,
        sparse_points
    )

    top_ranked = ranked[:top_k]

    if DEBUG_HYBRID_RETRIEVAL:

        print("\n========== RRF RESULTS ==========")

        for i, (point_id, score) in enumerate(top_ranked, start=1):
            print(f"{i}. point_id={point_id} score={score:.5f}")

    if not top_ranked:
        return ""

    reranked = rerank_with_cross_encoder(
        query,
        top_ranked,
        payloads
    )

    if not reranked:
        return ""

    context = "\n\n".join(
        payloads[point_id].get("text", "")
        for point_id, _ in reranked
    )

    if DEBUG_HYBRID_RETRIEVAL:

        print("\n========== FINAL CONTEXT ==========")
        print(context)
        print()

    return context