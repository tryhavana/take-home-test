import asyncio

from typing_extensions import Any, Dict

from commons.models import FilterResults, VerificationResponse
from filters import (
    AdversarialPromptingFilter,
    ConsistencyCheckFilter,
    MetaModelFilter,
)

from .llm import ILLMClient


class VerificationService:
    _instance = None
    _llm_service = None
    _initialized = False

    _consistency_filter = None
    _adv_filter = None
    _meta_filter = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, llm_service: ILLMClient):
        if not self._initialized:
            self._llm_service = llm_service
            self._initialized = True

            self._consistency_filter = ConsistencyCheckFilter(self._llm_service)
            self._adv_filter = AdversarialPromptingFilter(self._llm_service)
            self._meta_filter = MetaModelFilter(self._llm_service)

    async def serve_request(
        self, request_id: int, transcript: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:

        # build coroutines
        consistency_task = self._consistency_filter.apply_filter(transcript, context)
        adv_task = self._adv_filter.apply_filter(transcript, context)
        meta_task = self._meta_filter.apply_filter(transcript, context)

        # execute coroutines
        consistency_result, adv_result, meta_result = await asyncio.gather(
            consistency_task, adv_task, meta_task
        )

        return self._process_results(
            request_id, consistency_result, adv_result, meta_result
        )

    def _process_results(
        self,
        request_id: int,
        consistency_result: Dict[str, Any],
        adv_result: Dict[str, Any],
        meta_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        reasons = []

        if not consistency_result.get("consistent", False):
            reasons.append(
                f"Consistency check failed: {consistency_result.get('summary', '')}"
            )

        if adv_result.get("is_wrong", False):
            reasons.append(
                f"Adversarial prompting flagged issue: {adv_result.get('reasoning', '')}"
            )

        if not meta_result.get("is_sound", False):
            reasons.append(f"Meta-model flagged issue: {meta_result.get('reason', '')}")

        accepted = len(reasons) == 0

        return VerificationResponse(
            id=request_id,
            accepted=accepted,
            reasons=reasons,
            filter_results=FilterResults(
                consistency=consistency_result, adversarial=adv_result, meta=meta_result
            ),
        )
