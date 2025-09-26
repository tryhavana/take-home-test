import asyncio
import os
from abc import abstractmethod
from typing import Dict, List

from openai import AsyncOpenAI
from typing_extensions import override

from .constants import OPEN_AI_API_KEY


class ILLMClient:
    @abstractmethod
    async def query(self, messages: List[Dict[str, str]], **kwargs) -> str:
        raise NotImplementedError


class OpenAIClient(ILLMClient):

    def __init__(self, model: str = "gpt-4o-mini"):
        self.api_key = OPEN_AI_API_KEY
        if not self.api_key:
            raise ValueError("OpenAI API key not provided or set in environment.")

        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = model

    @override
    async def query(self, messages: List[Dict[str, str]], **kwargs) -> str:
        response = await self.client.chat.completions.create(
            model=self.model, messages=messages, **kwargs
        )
        return response.choices[0].message.content.strip()
