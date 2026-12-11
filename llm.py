from config import client


def build_prompt(context, question):

    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the information provided in the context. "
        "Do not use outside knowledge or make assumptions. "
        "If the context does not contain enough information to answer the question, "
        "say that the information is not available in the provided context. "
        "Do not invent or add facts that are not explicitly supported by the context."
        "Answer in 1-3 concise plain-prose sentences, without bullet points or markdown. "
        "Do not add calculations or comparisons unless the question asks for them. "
        "Do not start with phrases like 'Based on the context'. "
        "For list questions, name every item found in the context."
    )


def generate_answer(context, question):

    prompt = build_prompt(
        context,
        question
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def generate_general_answer(question):

    prompt = (
        f"Question: {question}\n\n"
        "Answer the user's question naturally and helpfully. "
        "Provide a clear and relevant response."
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text