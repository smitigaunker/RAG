import json
from typing import Optional
import bcrypt
import chainlit as cl
from database import cursor

def create_user(email, password):
    password_hash = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    cursor.execute(
        "INSERT INTO users (identifier, password_hash, metadata) "
        "VALUES (%s, %s, %s)",
        (
            email,
            password_hash,
            '{"role":"admin","provider":"credentials"}'
        )
    )

    cursor.execute("COMMIT")

@cl.password_auth_callback
def auth_callback(
    email: str,
    password: str
) -> Optional[cl.User]:

    cursor.execute(
        "SELECT * FROM users WHERE identifier = %s",
        (email,)
    )

    user = cursor.fetchone()

    if not user:
        return None

    if not bcrypt.checkpw(
        password.encode("utf-8"),
        user["password_hash"].encode("utf-8")
    ):
        return None

    return cl.User(
        identifier=user["identifier"],
        metadata=json.loads(user["metadata"])
    )