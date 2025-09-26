from typing import Dict

from typing_extensions import Any, Dict, override

from commons.llm import ILLMClient
from commons.prompts import META_MODEL_SYSTEM, META_MODEL_TEMPLATE
from filters.base import IFilter


class MetaModelFilter(IFilter):
    _filter_name = "meta-model judge"

    def __init__(self, llm_service: ILLMClient):
        super().__init__(
            system_prompt_template=[{"role": "system", "content": META_MODEL_SYSTEM}],
            base_prompt_template=[{"role": "user", "content": META_MODEL_TEMPLATE}],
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
            "is_sound": bool(response.get("is_sound", False)),
            "reason": response.get("reason", ""),
        }
