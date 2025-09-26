import json
import re
from abc import abstractmethod
from typing import Any, Dict, List

from commons.llm import ILLMClient


class FilterException(Exception):
    def __init__(self, filter_name, msg):
        super().__init__(f"filter {filter_name} error: {msg}")


class IFilter:

    def __init__(
        self,
        system_prompt_template: List[Dict],
        base_prompt_template: List[Dict],
        llm_service: ILLMClient,
    ):
        self._llm_service = llm_service
        self._sys_prompt = system_prompt_template
        self._base_prompt = base_prompt_template

    @abstractmethod
    def _build_conversation(self, transcript: str, context: Dict[str, Any]):
        raise NotImplementedError

    @abstractmethod
    def _post_process(self, response: Dict[str, Any]):
        return

    @staticmethod
    def _parse_json_result(raw_response: str) -> Dict[str, Any]:
        try:
            cleaned = raw_response.strip()
            cleaned = re.sub(r"\s+", " ", cleaned)
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict) or parsed is None:
                print(f"Failed to parse result: {e}")
                return {}
            return parsed
        except Exception as e:
            print(f"Failed to parse result: {e}")
            return {}


    async def apply_filter(
        self, transcript: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        messages = self._build_conversation(transcript, context)
        response = await self._llm_service.query(messages)
        json_response = self._parse_json_result(response)
        return self._post_process(json_response)
