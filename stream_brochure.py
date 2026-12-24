import os
from xml.parsers.expat import model
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
from scraper import fetch_website_contents

load_dotenv(override=True)
google_api_key = os.getenv('GEMINI_API_KEY')
open_reouter_api_key = os.getenv('OPENROUTER_API_KEY')
ollama_api_key = os.getenv('ollama_api_key')
aws_api_key = os.getenv('AWS_BEARER_TOKEN_BEDROCK')  

gemini_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
openrouter_url = "https://openrouter.ai/api/v1"
ollama_url = "http://localhost:11434/v1"
aws_url = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"


gemini = OpenAI(api_key=google_api_key, base_url=gemini_url)
openrouter = OpenAI(base_url=openrouter_url, api_key=open_reouter_api_key)
ollama = OpenAI(api_key="ollama", base_url=ollama_url)
aws = OpenAI(api_key=aws_api_key, base_url=aws_url)



system_message = """
You are an assistant that analyzes the contents of a company website landing page
and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
"""


name_input = gr.Textbox(label="Company name:")
url_input = gr.Textbox(label="Landing page URL including http:// or https://")
message_output = gr.Markdown(label="Response:")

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

def stream_brochure(company_name, url):
    yield ""
    prompt = f"Please generate a company brochure for {company_name}. Here is their landing page:\n"
    prompt += fetch_website_contents(url)
    result = stream_ai(prompt)
    yield from result


view = gr.Interface(
    fn=stream_brochure,
    title="Brochure Generator", 
    inputs=[name_input, url_input],
    outputs=[message_output], 
    examples=[["Hugging Face", "https://huggingface.co"]],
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

