import structlog

from app.core.db import close_pool, open_pool
from app.core.logging import setup_logging
from app.services.indexing import create_indexing_service

logger = structlog.get_logger()


def main() -> None:
    setup_logging()
    open_pool()
    try:
        result = create_indexing_service().index_pending()
        logger.info(
            "document_indexing_completed",
            processed=result.processed,
            remaining=result.remaining,
        )
    finally:
        close_pool()


if __name__ == "__main__":
    main()
