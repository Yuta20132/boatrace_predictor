"""Read-only database engine management."""

from typing import Any

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from boatrace_predictor.config import Settings


class DatabaseConnectionError(RuntimeError):
    """Raised when the collector database cannot be opened read-only."""


def connection_target(settings: Settings) -> str:
    """Return host, port, and schema without credentials."""
    return f"{settings.db_host}:{settings.db_port}/{settings.db_name}"


def _redact_secret(message: str, secret: str) -> str:
    if secret:
        return message.replace(secret, "***")
    return message


def create_readonly_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy engine configured for read-only MySQL sessions."""
    engine = create_engine(
        settings.build_database_url(),
        pool_pre_ping=True,
        future=True,
        connect_args={"connect_timeout": settings.db_connect_timeout},
    )

    @event.listens_for(engine, "connect")
    def _set_readonly_session(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("SET SESSION TRANSACTION READ ONLY")
        finally:
            cursor.close()

    return engine


def verify_readonly_connection(engine: Engine, settings: Settings) -> dict[str, Any]:
    """Open one session and require a reachable read-only MySQL connection."""
    try:
        with engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                        SELECT
                            DATABASE() AS db_name,
                            VERSION() AS db_version,
                            @@SESSION.transaction_read_only AS read_only
                        """
                    )
                )
                .mappings()
                .one()
            )
    except SQLAlchemyError as exc:
        detail = _redact_secret(str(exc), settings.db_password)
        raise DatabaseConnectionError(
            "Cannot connect read-only to MySQL at "
            f"{connection_target(settings)} as user {settings.db_user}. "
            "The database connection is missing or unreachable. "
            f"Detail: {detail}"
        ) from None

    info = dict(row)
    if not info.get("read_only"):
        raise DatabaseConnectionError(
            f"MySQL session at {connection_target(settings)} is not read-only."
        )
    return info


def open_readonly_engine(settings: Settings) -> Engine:
    """Create a read-only engine and fail if the database cannot be reached."""
    engine = create_readonly_engine(settings)
    try:
        verify_readonly_connection(engine, settings)
    except DatabaseConnectionError:
        engine.dispose()
        raise
    return engine
