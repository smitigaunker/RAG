import os
import time
import uuid
import asyncio
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset
from huggingface_hub import hf_hub_download, HfApi

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import ContextRecall, Faithfulness, AnswerCorrectness

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from database import cursor
from app import ensure_thread
from ingestion import process_and_ingest_document
from retrieval import (
    dense_search,
    sparse_search,
    reciprocal_rank_fusion,
    rerank_with_cross_encoder,
    DEBUG_HYBRID_RETRIEVAL
)
from llm import generate_answer


load_dotenv(".env")

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env")


HF_BENCHMARK_REPO = "pdfqa/pdfQA-Benchmark"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_CSV_PATH = os.path.join(
    SCRIPT_DIR,
    "dataset.csv"
)

RESULTS_CSV_PATH = os.path.join(
    SCRIPT_DIR,
    "evaluation_results.csv"
)


JUDGE_MODEL = "gemini-3.5-flash-lite"

JUDGE_SLEEP_SECONDS = 5

CONTEXT_RECALL_WEIGHT = 0.35
FAITHFULNESS_WEIGHT = 0.25
ANSWER_CORRECTNESS_WEIGHT = 0.40


class ThrottledChatGoogleGenerativeAI(
    ChatGoogleGenerativeAI
):

    def _generate(self, *args, **kwargs):

        result = super()._generate(
            *args,
            **kwargs
        )

        time.sleep(
            JUDGE_SLEEP_SECONDS
        )

        return result

    async def _agenerate(
        self,
        *args,
        **kwargs
    ):

        result = await super()._agenerate(
            *args,
            **kwargs
        )

        await asyncio.sleep(
            JUDGE_SLEEP_SECONDS
        )

        return result


def retrieve_context_chunks(
    query,
    document_ids,
    top_k=20
):

    if not document_ids:
        return []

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

    ranked, payloads = reciprocal_rank_fusion(
        dense_points,
        sparse_points
    )

    top_ranked = ranked[:top_k]

    if not top_ranked:
        return []

    reranked = rerank_with_cross_encoder(
        query,
        top_ranked,
        payloads
    )

    chunks = [
        payloads[point_id].get("text", "")
        for point_id, _ in reranked
    ]

    if DEBUG_HYBRID_RETRIEVAL:

        print("\n========== RETRIEVED CHUNKS (separate) ==========")

        for i, chunk in enumerate(chunks, start=1):
            print(f"--- chunk {i} ---")
            print(chunk)

    return chunks


def get_existing_user():

    cursor.execute(
        "SELECT id, identifier FROM users LIMIT 1"
    )

    row = cursor.fetchone()

    if not row:
        raise RuntimeError(
            "No existing user found."
        )

    return (
        row["id"],
        row["identifier"]
    )


def find_pdf_path(file_name):

    api = HfApi()

    files = api.list_repo_files(
        repo_id=HF_BENCHMARK_REPO,
        repo_type="dataset"
    )

    requested_name = os.path.splitext(
        str(file_name).strip()
    )[0]

    matches = []

    for path in files:

        if not path.lower().endswith(".pdf"):
            continue

        basename = os.path.basename(path)

        basename_without_extension = os.path.splitext(
            basename
        )[0]

        if basename_without_extension == requested_name:

            matches.append(path)

    if not matches:

        raise FileNotFoundError(
            f"Could not find PDF for file_name: {file_name}"
        )

    climate_matches = [
        path
        for path in matches
        if "ClimateFinanceBench" in path
    ]

    if len(climate_matches) == 1:
        return climate_matches[0]

    if len(climate_matches) > 1:
        raise RuntimeError(
            f"Multiple ClimateFinanceBench PDFs found "
            f"for {file_name}: {climate_matches}"
        )

    if len(matches) == 1:
        return matches[0]

    raise RuntimeError(
        f"Multiple PDFs found for {file_name}: {matches}"
    )


async def ingest_evaluation_document(
    user_id,
    thread_id,
    file_name
):

    pdf_filename = find_pdf_path(
        file_name
    )

    print(
        f"\nDownloading PDF for: {file_name}"
    )

    print(
        f"HF path: {pdf_filename}"
    )

    pdf_path = hf_hub_download(
        repo_id=HF_BENCHMARK_REPO,
        repo_type="dataset",
        filename=pdf_filename
    )

    with open(
        pdf_path,
        "rb"
    ) as f:

        file_data = f.read()

    filename = os.path.basename(
        pdf_filename
    )

    print(
        f"Ingesting: {filename}"
    )

    document_id = await process_and_ingest_document(
        file_data,
        filename,
        thread_id,
        user_id
    )

    if not document_id:

        raise RuntimeError(
            f"Document ingestion failed for {file_name}"
        )

    return document_id


def main():

    if not os.path.exists(
        DATASET_CSV_PATH
    ):

        raise FileNotFoundError(
            f"dataset.csv not found at "
            f"{DATASET_CSV_PATH}"
        )

    df = pd.read_csv(
        DATASET_CSV_PATH
    )

    required_columns = {
        "question",
        "ground_truth",
        "file_name"
    }

    missing_columns = (
        required_columns
        - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            "Missing columns in dataset.csv: "
            + ", ".join(missing_columns)
        )

    user_id, user_email = get_existing_user()

    thread_id = str(
        uuid.uuid4()
    )

    ensure_thread(
        thread_id,
        user_id,
        user_email,
        "Ragas Evaluation Thread"
    )

    unique_files = (
        df["file_name"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    document_ids = {}

    for file_name in unique_files:

        document_id = asyncio.run(
            ingest_evaluation_document(
                user_id,
                thread_id,
                file_name
            )
        )

        document_ids[file_name] = document_id

        print(
            f"Document ID for {file_name}: "
            f"{document_id}"
        )

    questions = df[
        "question"
    ].tolist()

    ground_truths = df[
        "ground_truth"
    ].tolist()

    file_names = df[
        "file_name"
    ].astype(str).str.strip().tolist()

    contexts = []
    answers = []

    for question, file_name in zip(
        questions,
        file_names
    ):

        document_id = document_ids[
            file_name
        ]

        print(
            f"\nEvaluating question:"
        )

        print(question)

        print(
            f"Using document: {file_name}"
        )

        chunks = retrieve_context_chunks(
            question,
            document_ids=[
                document_id
            ]
        )

        contexts.append(
            chunks
        )

        answer = generate_answer(
            "\n\n".join(chunks),
            question
        )

        answers.append(
            answer
        )

    data = {
        "user_input": questions,
        "retrieved_contexts": contexts,
        "response": answers,
        "reference": ground_truths
    }

    dataset = Dataset.from_dict(
        data
    )

    llm = LangchainLLMWrapper(
        ThrottledChatGoogleGenerativeAI(
            model=JUDGE_MODEL,
            google_api_key=google_api_key
        )
    )

    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=google_api_key
        )
    )

    metrics = [
        ContextRecall(),
        Faithfulness(),
        AnswerCorrectness()
    ]

    run_config = RunConfig(
        max_workers=1,
        timeout=180,
        max_retries=0
    )

    score = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=True
    )

    result = score.to_pandas()

    metric_columns = [
        "context_recall",
        "faithfulness",
        "answer_correctness"
    ]

    result[
        metric_columns
    ] = result[
        metric_columns
    ].fillna(0)

    result[
        "file_name"
    ] = file_names

    result[
        "num_retrieved_chunks"
    ] = [
        len(c)
        for c in contexts
    ]

    result[
        "score_percentage"
    ] = (
        result["context_recall"]
        * CONTEXT_RECALL_WEIGHT
        +
        result["faithfulness"]
        * FAITHFULNESS_WEIGHT
        +
        result["answer_correctness"]
        * ANSWER_CORRECTNESS_WEIGHT
    ) * 100

    result[
        "score_percentage"
    ] = result[
        "score_percentage"
    ].round(2)

    print(
        "\nRAG Evaluation Results "
        "(Context Recall + Faithfulness + Answer Correctness)"
    )

    print(
        "----------------------------------------------------"
        "-----------"
    )

    print(result)

    for metric_name in metric_columns:

        print(
            f"Average {metric_name}:",
            round(
                result[
                    metric_name
                ].mean(),
                2
            )
        )

    result.to_csv(
        RESULTS_CSV_PATH,
        index=False
    )

    print(
        f"\nResults saved to "
        f"{RESULTS_CSV_PATH}"
    )


if __name__ == "__main__":
    main()