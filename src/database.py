"""PostgreSQL connection and session settings shared by both live stages."""

import os
from getpass import getpass

from .config import TEMP_BUFFERS


def connect(password):
    import psycopg

    return psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDATABASE", "cost_estimation"),
        user=os.getenv("PGUSER", "postgres"),
        password=password,
        prepare_threshold=None,
    )


def get_password():
    return os.environ.get("PGPASSWORD") or getpass("PostgreSQL password: ")


def configure_buffers(db):
    """Set the session buffer limit before creating any temporary table."""
    db.execute(f"SET temp_buffers = '{TEMP_BUFFERS}'")
