import asyncio
from concurrent.futures import ThreadPoolExecutor

from temporalio.worker import Worker

from app.core.config import settings
from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.temporal.activities import (
    extract_facts,
    generate_card,
    index_document,
    process_document,
    review_card,
    update_document_status,
    update_job_status,
)
from app.temporal.client import temporal_client
from app.temporal.workflows import CardGenerationWorkflow, DocumentProcessingWorkflow


async def run_worker() -> None:
    open_pool()
    client = await temporal_client()
    try:
        with ThreadPoolExecutor() as executor:
            worker = Worker(
                client,
                task_queue=settings.temporal_task_queue,
                workflows=[CardGenerationWorkflow, DocumentProcessingWorkflow],
                activities=[
                    update_document_status,
                    process_document,
                    index_document,
                    update_job_status,
                    extract_facts,
                    generate_card,
                    review_card,
                ],
                activity_executor=executor,
            )
            await worker.run()
    finally:
        close_pool()


def main() -> None:
    setup_logging()
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
