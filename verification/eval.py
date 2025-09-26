import asyncio
import os
import sys

import pandas as pd
from typing_extensions import Any, Dict, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verification.commons.llm import OpenAIClient
from verification.commons.models import VerificationContext, VerificationRequest
from verification.commons.service import VerificationService


async def process_request(
    service: VerificationService, semaphore: asyncio.Semaphore, request
) -> Dict[str, Any]:
    async with semaphore:
        return await service.serve_request(
            request_id=request.id,
            transcript=request.transcript,
            context=request.context.dict(),
        )


async def process_all_requests(
    service: VerificationService, requests: List, max_concurrent: int = 2
) -> List[Dict[str, Any]]:
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [process_request(service, semaphore, req) for req in requests]
    return await asyncio.gather(*tasks)


async def main():
    FILE_PATH = "../data/dataset.csv"

    n_test = 10

    llm_service = OpenAIClient()

    evaluator = VerificationService(llm_service)

    df = pd.read_csv(FILE_PATH)

    requests = []

    for _, row in df.iterrows():
        if n_test == 0:
            break
        context = VerificationContext(intent=row["predicted_intent"])
        request = VerificationRequest(
            id=row["id"], transcript=row["transcript"], context=context
        )
        requests.append(request)
        n_test -= 1

    print(f"evaluating {len(requests)} requests...")

    results = await process_all_requests(evaluator, requests)

    print(f"parsing {len(results)} results...")

    results_dict = {
        "id": [],
        "accepted": [],
        "reasons": [],
        "consistency": [],
        "adversarial": [],
        "meta": [],
    }

    for resp in results:
        results_dict["id"].append(resp.id)
        results_dict["accepted"].append(resp.accepted)
        results_dict["reasons"].append(resp.reasons)
        results_dict["consistency"].append(resp.filter_results.consistency)
        results_dict["adversarial"].append(resp.filter_results.adversarial)
        results_dict["meta"].append(resp.filter_results.meta)

    results_df = pd.DataFrame(results_dict)

    merged_df = df.merge(results_df, on="id", how="left")

    merged_df.to_csv("../data/eval_results.csv", index=False)

    print("saved results")


if __name__ == "__main__":
    asyncio.run(main())
