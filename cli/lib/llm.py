import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"


def get_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return api_key


def get_client() -> OpenAI:
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=get_api_key())


def chat(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
):
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    return get_client().chat.completions.create(**kwargs)


def complete(prompt: str, system: str | None = None, model: str = DEFAULT_MODEL) -> str:
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = chat(messages, model=model)
    content = response.choices[0].message.content
    return (content or "").strip()
