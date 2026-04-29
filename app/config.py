"""
Central configuration file.

Keeping configs in one place makes the system easier to maintain.
"""

import os
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# Read OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Path where vector database will be stored
VECTOR_DB_PATH = "vector_db"