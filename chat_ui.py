import gradio as gr
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="x")
MODEL = "google/gemma-4-E4B-it"


def chat(message, history):
    messages = list(history) + [{"role": "user", "content": message}]
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        max_tokens=2048,
    )
    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ""
        yield response


gr.ChatInterface(
    fn=chat,
    title="Gemma 4 E4B — vLLM",
).launch()
