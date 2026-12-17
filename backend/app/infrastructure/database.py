"""SQLAlchemy engine/session management (sync; used by API threadpool and workers)."""
from __future__ import annotations

import os
import weakref
from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def _register_fork_guard(engine: Engine) -> None:
    """Never share pooled DB connections across fork() (Celery prefork children, one per job).

    A forked child that reuses the parent's psycopg2 socket corrupts the protocol for both processes
    ("error with status PGRES_TUPLES_OK and no message from the libpq"). In the child we drop the inherited
    pool *without closing* the parent's connections, so the child opens its own.
    """
    if not hasattr(os, "register_at_fork"):  # Windows: no fork
        return
    ref = weakref.ref(engine)

    def _reset_in_child() -> None:
        eng = ref()
        if eng is not None:
            eng.dispose(close=False)

    os.register_at_fork(after_in_child=_reset_in_child)


class Database:
    def __init__(self, url: str) -> None:
        kwargs: dict = {"pool_pre_ping": True, "future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        else:
            kwargs.update(pool_size=10, max_overflow=20)
        self.engine: Engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA journal_mode=WAL")
                cur.close()
        _register_fork_guard(self.engine)
        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False, autoflush=False)

    def create_all(self) -> None:
        import app.models  # noqa: F401  (register mappers)

        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
