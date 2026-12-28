"""Structured output instructions shared by model adapters."""


def build_schema_prompt(schema_json: str) -> str:
    """Turn the output model's serialized JSON Schema into a system instruction."""
    return (
        "Respond with ONLY a single valid JSON object matching this JSON Schema. "
        "Do not wrap in prose or markdown unless unavoidable.\n"
        f"Schema: {schema_json}"
    )


def build_retry_prompt(error: str) -> str:
    """Append validation feedback to the conversation containing the rejected response."""
    return (
        f"Your previous JSON did not validate against the schema. Validation error: {error}\n"
        "Return ONLY corrected valid JSON matching the schema."
    )
