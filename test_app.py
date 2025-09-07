import os

from dotenv import load_dotenv
from openai import OpenAI

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

## openai
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

## nvidia
os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY")

client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = os.getenv("NVIDIA_API_KEY")
)

## nvidia
"""
NVIDIA's "GPT-OSS-20B" model is a large language model that was created by OpenAI launched at 2025
It was trained on a large dataset of text data, and it can be used to generate text, answer questions, 
and perform other language-related tasks.

The model is based on the GPT-3 architecture, and it was trained using a technique called "self-supervised learning". 
This means that the model was trained to predict the next word in a sequence of words, 
based on the previous words in the sequence.

The model is available through NVIDIA's API, and it can be used to generate text, answer questions, 
and perform other language-related tasks.

"""


completion = client.chat.completions.create(
  model="openai/gpt-oss-20b",
  messages=[{"role":"user","content":""}],
  temperature=1,
  top_p=1,
  max_tokens=4096,
  stream=True
)

for chunk in completion:
  reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
  if reasoning:
    print(reasoning, end="")
  if chunk.choices[0].delta.content is not None:
    print(chunk.choices[0].delta.content, end="")

