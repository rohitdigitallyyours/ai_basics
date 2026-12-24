import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
from scraper import fetch_website_contents

load_dotenv(override=True)
google_api_key = os.getenv('GEMINI_API_KEY')
open_reouter_api_key = os.getenv('OPENROUTER_API_KEY')
ollama_api_key = os.getenv('ollama_api_key')
aws_api_key = os.getenv('AWS_BEARER_TOKEN_BEDROCK')

# if open_reouter_api_key:
#     print(f"Open Reouter API Key exists and begins {open_reouter_api_key[:8]}")
# else:
#     print("Open Reouter API Key not set")

# if ollama_api_key:
#     print(f"Ollama API Key exists and begins {ollama_api_key[:8]}")
# else:
#     print("Ollama API Key not set")

# if google_api_key:
#     print(f"Google API Key exists and begins {google_api_key[:8]}")
# else:
#     print("Google API Key not set")

# if aws_api_key:
#     print(f"AWS API Key exists and begins {aws_api_key[:8]}")
# else:
#     print("AWS API Key not set")   

gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
openrouter_url = "https://openrouter.ai/api/v1"
ollama_url = "http://localhost:11434/v1"
aws_url = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"


gemini = OpenAI(api_key=google_api_key, base_url=gemini_url)
openrouter = OpenAI(base_url=openrouter_url, api_key=open_reouter_api_key)
ollama = OpenAI(api_key="ollama", base_url=ollama_url)
aws = OpenAI(api_key=aws_api_key, base_url=aws_url)



system_message = "You are a helpful assistant"

message_input = gr.Textbox(label="Your message:", info="Enter a message for AI", lines=7)
message_output = gr.Markdown(label="Response:")

# def message_ai(prompt):
#     messages = [{"role": "system", "content": system_message}, {"role": "user", "content": prompt}]
#     response = openrouter.chat.completions.create(model="openrouter/free", reasoning_effort="none", messages=messages)
#     print(f"Model: {response.model}")
#     return response.choices[0].message.content

def stream_ai(prompt):
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt}
      ]
    stream = openrouter.chat.completions.create(
        model="openrouter/free",
        reasoning_effort='none',
        messages=messages,
        stream=True
    )
    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result

view = gr.Interface(
    fn=stream_ai,
    title="AI ChatBot", 
    inputs=[message_input], 
    outputs=[message_output], 
    examples=["hello", "howdy"], 
    flagging_mode="never"
    )
view.launch(share=True, inbrowser=True)

# This can reveal the "training cut off", or the most recent date in the training data

# print(message_gpt("What is my training cut off?"))

# def shout(text):
#     print(f"Shout has been called with input {text}")
#     return text.upper()

# message_input = gr.Textbox(label="Your message:", info="Enter a message to be shouted", lines=7)
# message_output = gr.Textbox(label="Response:", lines=8)

# view = gr.Interface(
#     fn=shout,
#     title="Shout", 
#     inputs=[message_input], 
#     outputs=[message_output], 
#     examples=["hello", "howdy"], 
#     flagging_mode="never"
#     )
# view.launch(share=True, inbrowser=True, auth=("username", "password"))

