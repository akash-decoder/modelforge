"""Context-managed SQLite/PostgreSQL metadata connection with parameterized SQL."""
from contextlib import contextmanager
import sqlite3


class Session:
    def __init__(self, connection, postgres):
        self.connection = connection
        self.postgres = postgres

    def execute(self, sql, args=()):
        return self.connection.execute(sql.replace("?", "%s") if self.postgres else sql, args)


@contextmanager
def connect(path, dsn=None):
    if dsn:
        import psycopg
        connection = psycopg.connect(dsn, connect_timeout=5, client_encoding="UTF8")
    else:
        connection = sqlite3.connect(path, timeout=15)
        connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield Session(connection, bool(dsn))
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()
