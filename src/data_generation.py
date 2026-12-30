"""Generate matched PostgreSQL tables and exact selectivity cutoffs."""

from .config import SCALE, SELECTIVITIES


def make_table(db, seed, power, layout, n):
    """Recreate a seeded table with the requested physical row order."""
    # Same random draws across powers and layouts. Keep one table at a time.
    db.execute("SELECT setseed(%s)", (seed / 100,))
    db.execute("""CREATE TEMP TABLE jackets (
        id integer PRIMARY KEY, price bigint NOT NULL, description text NOT NULL
    )""")
    # Sorting the generated rows changes physical layout without changing prices.
    order = "price, id" if layout == "sorted" else "id"
    db.execute(
        f"""
        WITH draws AS MATERIALIZED (
            SELECT i AS id, floor(power(random(), %s) * %s)::bigint AS price
            FROM generate_series(1, %s) AS g(i)
        )
        INSERT INTO pg_temp.jackets
        SELECT id, price, repeat('X', 64) FROM draws ORDER BY {order}
    """,
        (power, SCALE, n),
    )
    db.execute("CREATE INDEX ON pg_temp.jackets(price)")
    db.execute("ANALYZE pg_temp.jackets")


def cutoffs(db, seed, power, n):
    """Find exact selectivity boundaries and reject ambiguous price ties."""
    # Find the first excluded price for each target. Row counts are verified
    # during execution. Abort if a price tie makes an exact split impossible.
    prices = [
        r[0] for r in db.execute("SELECT price FROM pg_temp.jackets ORDER BY price")
    ]
    if len(prices) != n:
        raise RuntimeError("Unexpected table size")
    cases = []
    for target in SELECTIVITIES:
        k = round(n * target / 100)
        if not 0 < k < n or prices[k - 1] == prices[k]:
            raise RuntimeError(
                f"Cannot isolate {k} rows exactly at seed {seed}, power {power}"
            )
        cases.append((target, k, prices[k]))
    return cases
