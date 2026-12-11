import os
import uuid

import chainlit as cl

from datetime import datetime, timezone

from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

from database import cursor

from config import ensure_collection

import auth

from ingestion import ( process_and_ingest_document)

from retrieval import retrieve_context
from llm import generate_answer, generate_general_answer


ensure_collection()


@cl.set_starters
async def set_starters():

    return [
        cl.Starter(
            label="Brainstorm",
            message="I want to brainstorm some ideas."
        ),
        cl.Starter(
            label="Write something",
            message="I need help writing something."
        ),
        cl.Starter(
            label="Solve a problem",
            message="I need help solving a problem."
        )
    ]


@cl.data_layer
def get_data_layer():

    return SQLAlchemyDataLayer(
        conninfo=os.getenv(
            "DATABASE_URL"
        )
    )


@cl.on_chat_resume
async def on_chat_resume(thread):

    cursor.execute(
        "SELECT name "
        "FROM uploaded_files "
        "WHERE threadId = %s "
        "ORDER BY createdAt",
        (thread["id"],)
    )

    files = cursor.fetchall()

    for file in files:

        await cl.Message(
            content=f"Uploaded file: {file['name']}"
        ).send()


def ensure_thread(
    thread_id,
    user_id,
    user_identifier,
    name
):

    cursor.execute(
        "SELECT id "
        "FROM threads "
        "WHERE id = %s",
        (thread_id,)
    )

    thread = cursor.fetchone()

    if thread:
        return

    cursor.execute(
        "INSERT INTO threads "
        "(id, createdAt, name, userId, "
        "userIdentifier, metadata) "
        "VALUES (%s, %s, %s, %s, %s, %s)",
        (
            thread_id,
            datetime.now(timezone.utc)
            .replace(tzinfo=None),
            name,
            user_id,
            user_identifier,
            "{}"
        )
    )

    cursor.execute("COMMIT")


def save_uploaded_file(
    file_data,
    file,
    thread_id,
    user_id
):

    cursor.execute(
        "INSERT INTO uploaded_files "
        "(id, threadId, userId, name, mime, "
        "file_data, createdAt) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (
            str(uuid.uuid4()),
            thread_id,
            user_id,
            file.name,
            file.mime,
            file_data,
            datetime.now(timezone.utc)
            .replace(tzinfo=None)
            .replace(microsecond=0)
        )
    )

    cursor.execute("COMMIT")


async def process_uploaded_file(
    file,
    message,
    user_id,
    user_identifier
):

    thread_id = message.thread_id

    ensure_thread(
        thread_id,
        user_id,
        user_identifier,
        message.content
    )

    with open(
        file.path,
        "rb"
    ) as f:

        file_data = f.read()

    save_uploaded_file(
        file_data,
        file,
        thread_id,
        user_id
    )

    document_id = await process_and_ingest_document(
        file_data,
        file.name,
        thread_id,
        user_id
    )

    return document_id


@cl.on_message
async def main(message: cl.Message):

    document_ids = []

    if message.elements:

        user = cl.user_session.get(
            "user"
        )

        cursor.execute(
            "SELECT id "
            "FROM users "
            "WHERE identifier = %s",
            (user.identifier,)
        )

        user_row = cursor.fetchone()

        if not user_row:

            await cl.Message(
                content="User not found."
            ).send()

            return

        user_id = user_row["id"]

        await cl.Message(
            content=(
                f"Processing "
                f"{len(message.elements)} "
                f"file(s)..."
            )
        ).send()

        for file in message.elements:

            document_id = await process_uploaded_file(
                file,
                message,
                user_id,
                user.identifier
            )

            if document_id:

                document_ids.append(
                    document_id
                )

    if not message.content.strip():
        return

    if document_ids:

        context = retrieve_context(
            message.content,
            message.thread_id,
            document_ids
        )

        answer = generate_answer(
            context,
            message.content
        )

    else:

        answer = generate_general_answer(
            message.content
        )

    await cl.Message(
        content=answer
    ).send()