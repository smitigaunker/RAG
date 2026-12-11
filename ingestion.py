import asyncio
import hashlib
import io
import re
import uuid
import os

from datetime import datetime, timezone

from chonkie import TokenChunker
from transformers import AutoTokenizer
from qdrant_client import models

from unstructured_client.models import operations, shared
from unstructured.staging.base import elements_from_dicts

import pytesseract
from PIL import Image
from pdf2image import convert_from_bytes

from config import (
    qdrant_client,
    unstructured_client,
    QDRANT_COLLECTION_NAME,
    embedding_model,
    EMBEDDING_MODEL,
    sparse_model,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME
)

from database import cursor


TABLE_START = "<!--TABLE_START-->"
TABLE_END = "<!--TABLE_END-->"

OCR_IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".bmp",
    ".gif"
}

_PAGE_MARKER_RE = re.compile(
    r"^<!--PAGE:(\d+)-->$"
)

_HEADING_RE = re.compile(
    r"^(#{1,3})\s+(.*)$"
)

_NUMBERED_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+){0,2})[\.\s]+(.+)$"
)

CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64


_chunk_tokenizer = AutoTokenizer.from_pretrained(
    EMBEDDING_MODEL
)

_token_chunker = TokenChunker(
    tokenizer=_chunk_tokenizer,
    chunk_size=CHUNK_SIZE_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS
)


def hash_file(file_data):

    return hashlib.sha256(
        file_data
    ).hexdigest()


def find_existing_document(
    filename,
    filehash,
    user_id
):

    cursor.execute(
        "SELECT document_id, chunk_count "
        "FROM ingestion_log "
        "WHERE filename = %s "
        "AND filehash = %s "
        "AND userId = %s",
        (
            filename,
            filehash,
            user_id
        )
    )

    return cursor.fetchone()


def qdrant_has_document(document_id):

    result = qdrant_client.count(
        collection_name=QDRANT_COLLECTION_NAME,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        ),
        exact=True
    )

    return result.count > 0


def delete_document_from_qdrant(document_id):

    qdrant_client.delete(
        collection_name=QDRANT_COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        )
                    )
                ]
            )
        )
    )

    cursor.execute(
        "DELETE FROM ingestion_log "
        "WHERE document_id = %s",
        (document_id,)
    )

    cursor.execute(
        "DELETE FROM thread_documents "
        "WHERE document_id = %s",
        (document_id,)
    )

    cursor.execute("COMMIT")


def link_thread_document(
    thread_id,
    document_id
):

    cursor.execute(
        "SELECT id "
        "FROM thread_documents "
        "WHERE thread_id = %s "
        "AND document_id = %s",
        (
            thread_id,
            document_id
        )
    )

    existing = cursor.fetchone()

    if not existing:

        cursor.execute(
            "INSERT INTO thread_documents "
            "(id, thread_id, document_id, createdAt) "
            "VALUES (%s, %s, %s, %s)",
            (
                str(uuid.uuid4()),
                thread_id,
                document_id,
                datetime.now(timezone.utc)
                .replace(tzinfo=None)
                .replace(microsecond=0)
            )
        )

        cursor.execute("COMMIT")


def save_ingestion_log(
    filename,
    filehash,
    document_id,
    chunk_count,
    user_id
):

    cursor.execute(
        "UPDATE ingestion_log "
        "SET chunk_count = %s "
        "WHERE document_id = %s "
        "AND userId = %s",
        (
            chunk_count,
            document_id,
            user_id
        )
    )

    if cursor.rowcount == 0:

        cursor.execute(
            "INSERT INTO ingestion_log "
            "(id, filename, filehash, document_id, "
            "chunk_count, userId, createdAt) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            (
                str(uuid.uuid4()),
                filename,
                filehash,
                document_id,
                chunk_count,
                user_id,
                datetime.now(timezone.utc)
                .replace(tzinfo=None)
                .replace(microsecond=0)
            )
        )

    cursor.execute("COMMIT")


def get_heading_level(text, category_depth=None):

    text = text.strip()

    numbered_match = _NUMBERED_HEADING_RE.match(
        text
    )

    if numbered_match:

        numbering = numbered_match.group(1)

        depth = numbering.count(".") + 1

        return min(depth, 3)

    if category_depth is not None:

        try:

            return min(
                int(category_depth) + 1,
                3
            )

        except (TypeError, ValueError):

            pass

    return 1


def partition_to_markdown(
    file_data,
    filename
):

    files = shared.Files(
        content=file_data,
        file_name=filename
    )

    request = operations.PartitionRequest(
        partition_parameters=shared.PartitionParameters(
            files=files,
            strategy=shared.Strategy.AUTO
        )
    )

    response = unstructured_client.general.partition(
        request=request
    )

    if not response.elements:
        return ""

    elements = elements_from_dicts(
        element_dicts=response.elements
    )

    markdown = ""

    last_page = None

    for element in elements:

        text = str(element)

        if not text:
            continue

        page_number = getattr(
            element.metadata,
            "page_number",
            None
        )

        if (
            page_number is not None
            and page_number != last_page
        ):

            markdown += (
                f"<!--PAGE:{page_number}-->\n"
            )

            last_page = page_number

        if element.category == "Title":

            depth = getattr(
                element.metadata,
                "category_depth",
                None
            )

            level = get_heading_level(
                text,
                depth
            )

            markdown += (
                f"{'#' * level} "
                f"{text}\n\n"
            )

        elif element.category == "ListItem":

            markdown += (
                f"- {text}\n"
            )

        elif element.category == "Table":

            html_table = getattr(
                element.metadata,
                "text_as_html",
                None
            )

            markdown += (
                f"\n\n{TABLE_START}\n"
                f"{html_table or text}\n"
                f"{TABLE_END}\n\n"
            )

        else:

            markdown += (
                f"{text}\n\n"
            )

    return markdown


def ocr_file(
    file_data,
    filename
):

    ext = os.path.splitext(
        filename
    )[1].lower()

    if ext in OCR_IMAGE_EXTENSIONS:

        image = Image.open(
            io.BytesIO(file_data)
        )

        text = pytesseract.image_to_string(
            image
        )

        return text.strip()

    if ext == ".pdf":

        pages = convert_from_bytes(
            file_data
        )

        page_texts = [
            pytesseract.image_to_string(
                page
            )
            for page in pages
        ]

        return "\n\n".join(
            page_text.strip()
            for page_text in page_texts
            if page_text.strip()
        )

    return ""


class TableChunk:

    def __init__(self, text):

        self.text = text


class StructuredChunk:

    def __init__(
        self,
        text,
        topic=None,
        section=None,
        subsection=None,
        page=None
    ):

        self.text = text
        self.topic = topic
        self.section = section
        self.subsection = subsection
        self.page = page


def extract_table_blocks(markdown):

    pattern = re.compile(
        re.escape(TABLE_START)
        + r"\n(.*?)\n"
        + re.escape(TABLE_END),
        re.DOTALL
    )

    tables = pattern.findall(
        markdown
    )

    remaining = pattern.sub(
        "",
        markdown
    )

    return tables, remaining


def _build_heading_prefix(
    topic,
    section,
    subsection
):

    lines = []

    if topic:

        lines.append(
            f"Topic: {topic}"
        )

    if section:

        lines.append(
            f"Section: {section}"
        )

    if subsection:

        lines.append(
            f"Subsection: {subsection}"
        )

    if not lines:

        return ""

    return (
        "\n".join(lines)
        + "\n\n"
    )


def _split_markdown_into_sections(
    markdown_text
):

    topic = None
    section = None
    subsection = None

    current_page = None
    pending_page = None
    locked = False

    buffer_lines = []
    sections = []

    def flush():

        content = (
            "\n".join(
                buffer_lines
            ).strip()
        )

        if content:

            sections.append({
                "topic": topic,
                "section": section,
                "subsection": subsection,
                "text": content,
                "page": pending_page
            })

        buffer_lines.clear()

    for raw_line in markdown_text.split(
        "\n"
    ):

        page_match = _PAGE_MARKER_RE.match(
            raw_line.strip()
        )

        if page_match:

            current_page = int(
                page_match.group(1)
            )

            if not locked:

                pending_page = current_page

            continue

        heading_match = _HEADING_RE.match(
            raw_line
        )

        if heading_match:

            flush()

            pending_page = current_page
            locked = False

            level = len(
                heading_match.group(1)
            )

            title = (
                heading_match
                .group(2)
                .strip()
            )

            if level == 1:

                topic = title
                section = None
                subsection = None

            elif level == 2:

                section = title
                subsection = None

            else:

                subsection = title

            continue

        if raw_line.strip():

            locked = True

        buffer_lines.append(
            raw_line
        )

    flush()

    return sections


def _structure_aware_chunk(
    markdown_text
):

    sections = (
        _split_markdown_into_sections(
            markdown_text
        )
    )

    structured_chunks = []

    for sec in sections:

        heading_prefix = (
            _build_heading_prefix(
                sec["topic"],
                sec["section"],
                sec["subsection"]
            )
        )

        token_count = len(
            _chunk_tokenizer.encode(
                sec["text"],
                add_special_tokens=False
            )
        )

        if token_count <= CHUNK_SIZE_TOKENS:

            structured_chunks.append(
                StructuredChunk(
                    text=(
                        heading_prefix
                        + sec["text"]
                    ),
                    topic=sec["topic"],
                    section=sec["section"],
                    subsection=sec["subsection"],
                    page=sec["page"]
                )
            )

        else:

            sub_chunks = (
                _token_chunker.chunk(
                    sec["text"]
                )
            )

            for sub_chunk in sub_chunks:

                sub_text = getattr(
                    sub_chunk,
                    "text",
                    str(sub_chunk)
                )

                if not sub_text.strip():

                    continue

                structured_chunks.append(
                    StructuredChunk(
                        text=(
                            heading_prefix
                            + sub_text
                        ),
                        topic=sec["topic"],
                        section=sec["section"],
                        subsection=sec["subsection"],
                        page=sec["page"]
                    )
                )

    return structured_chunks


async def chunk_markdown(
    md_path
):

    with open(
        md_path,
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    return await asyncio.to_thread(
        _structure_aware_chunk,
        text
    )


def upload_chunks_to_qdrant(
    chunks,
    source_file,
    document_id
):

    texts = []
    metadatas = []

    for chunk in chunks:

        text = getattr(
            chunk,
            "text",
            str(chunk)
        )

        if not text.strip():

            continue

        texts.append(
            text
        )

        metadatas.append({
            "topic": getattr(
                chunk,
                "topic",
                None
            ),
            "section": getattr(
                chunk,
                "section",
                None
            ),
            "subsection": getattr(
                chunk,
                "subsection",
                None
            ),
            "page": getattr(
                chunk,
                "page",
                None
            )
        })

    if not texts:

        return 0

    dense_vectors = (
        embedding_model.encode(
            texts,
            normalize_embeddings=True
        )
    )

    sparse_vectors = list(
        sparse_model.embed(
            texts
        )
    )

    points = []

    for (
        chunk_index,
        (
            text,
            metadata,
            dense_vector,
            sparse_vector
        )
    ) in enumerate(
        zip(
            texts,
            metadatas,
            dense_vectors,
            sparse_vectors
        )
    ):

        payload = {
            "text": text,
            "source": source_file,
            "document_id": document_id,
            "chunk_index": chunk_index
        }

        if metadata["topic"] is not None:

            payload["topic"] = (
                metadata["topic"]
            )

        if metadata["section"] is not None:

            payload["section"] = (
                metadata["section"]
            )

        if metadata["subsection"] is not None:

            payload["subsection"] = (
                metadata["subsection"]
            )

        if metadata["page"] is not None:

            payload["page"] = (
                metadata["page"]
            )

        points.append(
            models.PointStruct(
                id=str(
                    uuid.uuid4()
                ),
                vector={
                    DENSE_VECTOR_NAME:
                        dense_vector.tolist(),
                    SPARSE_VECTOR_NAME:
                        models.SparseVector(
                            indices=(
                                sparse_vector
                                .indices
                                .tolist()
                            ),
                            values=(
                                sparse_vector
                                .values
                                .tolist()
                            )
                        )
                },
                payload=payload
            )
        )

    if points:

        qdrant_client.upsert(
            collection_name=(
                QDRANT_COLLECTION_NAME
            ),
            points=points
        )

    return len(points)


async def process_and_ingest_document(
    file_data,
    filename,
    thread_id,
    user_id
):

    filehash = hash_file(
        file_data
    )

    existing = find_existing_document(
        filename,
        filehash,
        user_id
    )

    if existing:

        document_id = existing[
            "document_id"
        ]

        if qdrant_has_document(
            document_id
        ):

            link_thread_document(
                thread_id,
                document_id
            )

            return document_id

        print(
            "Document exists in MySQL "
            "but not in Qdrant."
        )

        print(
            "Re-ingesting document..."
        )

        delete_document_from_qdrant(
            document_id
        )

    else:

        document_id = str(
            uuid.uuid4()
        )

    markdown = await asyncio.to_thread(
        partition_to_markdown,
        file_data,
        filename
    )

    if not markdown:

        print(
            "Unstructured returned no content, "
            "falling back to Tesseract OCR."
        )

        markdown = await asyncio.to_thread(
            ocr_file,
            file_data,
            filename
        )

        if not markdown:

            print(
                "OCR returned no content."
            )

            return None

    os.makedirs(
        "documents",
        exist_ok=True
    )

    output_file = os.path.join(
        "documents",
        filename.rsplit(
            ".",
            1
        )[0] + ".md"
    )

    table_blocks, non_table_markdown = (
        extract_table_blocks(
            markdown
        )
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            non_table_markdown
        )

    chunks = await chunk_markdown(
        output_file
    )

    all_chunks = (
        list(chunks)
        + [
            TableChunk(table_text)
            for table_text in table_blocks
        ]
    )

    print(
        "Number of chunks:",
        len(all_chunks)
    )

    chunk_count = await asyncio.to_thread(
        upload_chunks_to_qdrant,
        all_chunks,
        output_file,
        document_id
    )

    print(
        "Uploaded vectors:",
        chunk_count
    )

    save_ingestion_log(
        filename,
        filehash,
        document_id,
        chunk_count,
        user_id
    )

    link_thread_document(
        thread_id,
        document_id
    )

    return document_id