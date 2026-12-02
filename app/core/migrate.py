from pathlib import Path

from psycopg import Connection

from app.core.db import close_pool, connection, open_pool

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "db" / "migrations"
LOCK_ID = 0xCA2D_4D47


def applied_versions(conn: Connection) -> set[str]:
    row = conn.execute("SELECT to_regclass('public.schema_migrations')").fetchone()
    if row is None or row[0] is None:
        return set()

    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {row[0] for row in rows}


def migrate() -> None:
    with connection() as conn:
        conn.autocommit = True
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
        try:
            applied = applied_versions(conn)
            pending = [
                path
                for path in sorted(MIGRATIONS_DIR.glob("*.sql"))
                if path.name not in applied
            ]
            for path in pending:
                with conn.transaction():
                    conn.execute(path.read_text(encoding="utf-8"))
                    conn.execute(
                        "INSERT INTO schema_migrations (version) VALUES (%s)",
                        (path.name,),
                    )
                print(f"Applied {path.name}")

            if not pending:
                print("No new migrations")
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))


def main() -> None:
    open_pool()
    try:
        migrate()
    finally:
        close_pool()


if __name__ == "__main__":
    main()
