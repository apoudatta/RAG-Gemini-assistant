import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(api_version="v1"),
)

for m in client.models.list():
    acts = getattr(m, "supported_actions", None)
    if acts and "embedContent" in acts:
        print(m.name, acts)
