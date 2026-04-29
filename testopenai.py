from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()

OPENAPI_KEY = os.getenv('OPENAI_API_KEY')


client = OpenAI(
  api_key=OPENAPI_KEY
)

response = client.responses.create(
  model="gpt-5-nano",
  input="write a haiku about ai in one sentance",
  store=True,
)

print(response.output_text)
