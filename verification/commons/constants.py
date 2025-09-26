import os

from dotenv import load_dotenv

load_dotenv(dotenv_path="/Users/yeoshuheng/Documents/take-home-test/verification/.env")

OPEN_AI_API_KEY=os.getenv("OPENAI_API_KEY")