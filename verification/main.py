import asyncio

from fastapi import FastAPI

app = FastAPI()

from commons.llm import OpenAIClient
from commons.models import VerificationRequest, VerificationResponse
from commons.service import VerificationService

llm_client = OpenAIClient()
verification_service = VerificationService(llm_client)


@app.post("/verify", response_model=VerificationResponse)
async def verify_call(request: VerificationRequest):
    result: VerificationRequest = await verification_service.serve_request(
        request_id=request.id,
        transcript=request.transcript,
        context=request.context.dict(),
    )
    return result
