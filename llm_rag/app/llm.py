import os
from typing import Final

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

MODEL: Final[str] = os.getenv("OPENAI_API_MODEL", "gpt-5")
OPENAI_API_KEY: Final[str] = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model=MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0.9,
)
