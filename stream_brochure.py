"""Generate a company brochure from a website using OpenRouter."""

import os
from collections.abc import Iterator
from functools import partial
from urllib.parse import urlsplit

import gradio as gr
import requests
from dotenv import load_dotenv
from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from scraper import fetch_website_contents

OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "openrouter/free"
SYSTEM_MESSAGE = """
You are an assistant that analyzes the contents of a company website landing page
and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
"""


def stream_ai(prompt: str, client: OpenAI) -> Iterator[str]:
    """Yield the complete brochure so far as OpenRouter sends text chunks."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": prompt},
    ]
    stream = client.chat.completions.create(
        model=OPENROUTER_MODEL,
        reasoning_effort="none",
        messages=messages,
        stream=True,
    )
    result: list[str] = []
    # Close the response even if the user cancels the stream.
    with stream:
        for chunk in stream:
            # Some stream events contain metadata rather than a choice.
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                result.append(content)
                # Gradio replaces the displayed Markdown with each yielded value.
                yield "".join(result)
    if not result:
        raise gr.Error("OpenRouter returned an empty response. Please try again.")


def stream_brochure(company_name: str, url: str, client: OpenAI) -> Iterator[str]:
    """Validate inputs, fetch the landing page, and stream a brochure to Gradio."""
    company_name = company_name.strip()
    url = url.strip()
    if not company_name:
        raise gr.Error("Enter a company name.")
    try:
        parsed_url = urlsplit(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            raise ValueError("Invalid website URL")
    except ValueError as exc:
        raise gr.Error("Enter a valid website URL starting with http:// or https://.") from exc

    # Clear the previous brochure before starting network requests.
    yield ""
    try:
        contents = fetch_website_contents(url)
    except requests.RequestException as exc:
        raise gr.Error("Could not fetch the website. Check the URL and try again.") from exc

    prompt = (
        f"Please generate a company brochure for {company_name}. "
        f"Here is their landing page:\n{contents}"
    )
    try:
        yield from stream_ai(prompt, client)
    except APIError as exc:
        raise gr.Error("OpenRouter could not generate the brochure. Please try again.") from exc


def main() -> None:
    """Load credentials, configure the UI, and launch the Gradio application."""
    # Match the existing behavior: values in .env override inherited variables.
    load_dotenv(override=True)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError("OPENROUTER_API_KEY must be set in the environment or .env file.")

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_URL)
    view = gr.Interface(
        # Bind the client here so Gradio only asks users for the two text inputs.
        fn=partial(stream_brochure, client=client),
        title="Brochure Generator",
        inputs=[
            gr.Textbox(label="Company name:"),
            gr.Textbox(label="Landing page URL including http:// or https://"),
        ],
        outputs=gr.Markdown(label="Response:"),
        examples=[["Hugging Face", "https://huggingface.co"]],
        flagging_mode="never",
    )
    # The share link is public and allows its users to make requests with this API key.
    view.launch(share=True, inbrowser=True)


if __name__ == "__main__":
    main()

