from typing import Dict

from typing_extensions import Any, Dict, override

from commons.llm import ILLMClient
from commons.prompts import (
    CONSISTENCY_CHECK_SYSTEM,
    CONSISTENCY_CHECK_TEMPLATE,
)
from filters.base import IFilter


class ConsistencyCheckFilter(IFilter):
    _filter_name = "consistency check"

    def __init__(self, llm_service: ILLMClient):
        super().__init__(
            system_prompt_template=[
                {"role": "system", "content": CONSISTENCY_CHECK_SYSTEM}
            ],
            base_prompt_template=[
                {"role": "user", "content": CONSISTENCY_CHECK_TEMPLATE}
            ],
            llm_service=llm_service,
        )

    @override
    def _build_conversation(self, transcript: str, context: Dict[str, str]):
        intent = context.get("intent", "")
        messages = [
            {
                "role": msg["role"],
                "content": msg["content"].format(
                    transcript=transcript, original_prediction=intent
                ),
            }
            for msg in self._base_prompt
        ]
        return self._sys_prompt + messages

    @override
    def _post_process(self, response: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "consistent": bool(response.get("consistent", False)),
            "summary": response.get("summary", ""),
        }
