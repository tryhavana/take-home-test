from typing import Any, Dict, List

from pydantic import BaseModel


class VerificationContext(BaseModel):
    intent: str


class VerificationRequest(BaseModel):
    id: int
    transcript: str
    context: VerificationContext


class FilterResults(BaseModel):
    consistency: Dict[str, Any]
    adversarial: Dict[str, Any]
    meta: Dict[str, Any]


class VerificationResponse(BaseModel):
    id: int
    accepted: bool
    reasons: List[str]
    filter_results: FilterResults
