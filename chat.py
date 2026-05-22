import os
from pathlib import Path
from dotenv import load_dotenv
from anthropic import Anthropic
import json
from statistics import mean

# Load .env from the same folder as this script
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)
client = Anthropic()
model = "claude-haiku-4-5"

api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError(
        f"ANTHROPIC_API_KEY not found. Expected it in: {env_path}"
    )

client = Anthropic(api_key=api_key)

def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)

def add_assistant_message(messages, text):
    assistant_message = {"role": "assistant", "content": text}
    messages.append(assistant_message)    

def chat(messages, system=None, temperature=0.0, stop_sequences=[]):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature,
        "stop_sequences": stop_sequences,
    }

    if system:
        params["system"] = system

    message = client.messages.create(**params)
    return message.content[0].text

system="""You are a patient math tutor. Do not directly answer student's questions. Give them to a solution setp by step. """

messages = []

while True:
    user_input = input("> ")
    print(">", user_input)    
    add_user_message(messages, user_input)
    answer = chat(messages,system)
    add_assistant_message(messages, answer)
    
    print("****************")
    print(answer)
    print("****************")
