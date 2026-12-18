"""Read-only database engine management."""

from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings


def create_readonly_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy engine configured for read-only MySQL sessions."""
    engine = create_engine(
        settings.build_database_url(),
        pool_pre_ping=True,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_readonly_session(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
        finally:
            cursor.close()

    return engine
