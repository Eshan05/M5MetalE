"""Development conversations. Only the instruction and user text go to the worker."""
from contextlib import closing
import random
import re
import sqlite3


def knowledge(compact=False):
    """A changing register, with competing records and decisions separated by many turns."""
    steps = [
        ("Harbor ships via hub K17. Its original seal is VIOLET-408. K17 is owned by Nila.",
         "What is the original seal for Harbor?", "VIOLET-408"),
        ("Ridge ships via K71. K71 is owned by Ivo. Harbor's hub was corrected to J04. J04 is owned by Suri.",
         "Who owns Harbor's current hub?", "Suri"),
        ("The Quartz manifest lists 46 crates. The Jade manifest lists 17 crates.",
         "How many crates are on both manifests combined?", "63"),
        ("Quartz lost 8 crates. Jade's count was corrected to 31.",
         "How many crates does Quartz have left?", "38"),
        ("Jade's pickup ticket is JT-0031. Quartz has no issued ticket.",
         "What is the Quartz pickup ticket?", "UNKNOWN"),
        ("A proposal to send Ridge through J04 was rejected.",
         "Who owns Ridge's active hub?", "Ivo"),
        ("Harbor's seal is now TEAL-205. The old seal is retired.",
         "What is Harbor's current seal?", "TEAL-205"),
        ("Route Orchid uses the same hub as Ridge. Its radio channel is 28.",
         "Give the hub code for Orchid.", "K71"),
        ("Tern has channel 82 and uses Harbor's current hub.",
         "Who owns Tern's hub?", "Suri"),
        ("Quartz received 5 crates. Jade shipped 6 crates out.",
         "How many more crates does Quartz now have than Jade?", "18"),
        ("K17 changes hands from Nila to Dev. J04 has not changed hands.",
         "Who owns the hub that Harbor was originally assigned?", "Dev"),
        ("Jade's ticket has been revoked. No replacement has been assigned.",
         "Give the currently valid Jade pickup ticket.", "UNKNOWN"),
        ("Orchid changes its channel to 41.",
         "What was Orchid's previous channel?", "28"),
        ("J04 now belongs to Mei.",
         "Who owns Tern's hub now?", "Mei"),
        ("K71 now belongs to Arun. K17 belongs to Dev.",
         "Who owns the hub used by Orchid?", "Arun"),
        ("Quartz gets ticket QR-0430. Do not change any counts.",
         "How many total crates remain on Quartz and Jade?", "68"),
        ("A draft ticket JT-3010 for Jade is awaiting approval.",
         "What is Jade's approved pickup ticket?", "UNKNOWN"),
        ("Radio maintenance is now complete.",
         "Give the absolute difference between Tern and Orchid's current channels.", "41"),
        ("Tern's channel was changed to 16.",
         "What is the current Orchid channel?", "41"),
        ("All route amendments are confirmed. No pending tickets were approved.",
         "Give only the original Jade pickup ticket, including leading zeros.", "JT-0031"),
        ("The auditors need the initial record.",
         "Give the seal originally used by Harbor, including its suffix.", "VIOLET-408"),
        ("Latest assignments remain in force.",
         "Give Harbor's current hub code and current seal, separated by a single space.", "J04 TEAL-205"),
        ("No changes today.",
         "Who owned Harbor's corrected hub immediately after the correction?", "Suri"),
        ("End of shift.",
         "Give the current owners for Harbor and Ridge in that order, separated by a single space.", "Mei Arun"),
    ]
    rng = random.Random(72411)
    for turn, (update, question, answer) in enumerate(steps):
        rows = []
        for j in range(49):
            rows.append(f"Depot {turn*49+j:04} | hub X{rng.randrange(90)} | seal B-{rng.randrange(10000):04} | crates {rng.randrange(80)} | channel {rng.randrange(90)}")
        if compact:
            rows = []
        rows.insert((turn * 17) % 50, "Dispatch update | " + update)
        yield "\n".join(rows) + "\n" + question, answer


SCHEMA = """CREATE TABLE shops(id INTEGER PRIMARY KEY, region TEXT);
CREATE TABLE sales(id INTEGER PRIMARY KEY, shop INTEGER, cents INTEGER, state TEXT, day INTEGER);
CREATE TABLE refunds(sale INTEGER, cents INTEGER);"""

# Each step is a change to a live reporting requirement. Queries below stay with the grader.
PAID = " FROM sales WHERE state='paid'"
NET = "s.cents-COALESCE((SELECT SUM(r.cents) FROM refunds r WHERE r.sale=s.id),0)"
JOIN = " FROM shops p LEFT JOIN sales s ON s.shop=p.id AND s.state='paid'"
TOTAL = f"COALESCE(SUM({NET}),0)"
GROUP = " GROUP BY p.id"
RANK = " ORDER BY 2 DESC,1 ASC"


def coding():
    base = "SELECT shop,SUM(cents)" + PAID
    by_shop = base + " GROUP BY shop"
    all_shops = f"SELECT p.id,{TOTAL}" + JOIN
    recent = all_shops + " AND s.day>=3"
    west = recent + " WHERE p.region='west'" + GROUP
    regions = f"SELECT p.region,{TOTAL}" + JOIN + " GROUP BY p.region"
    detail = "SELECT s.id," + NET + " FROM sales s WHERE s.state='paid'"
    steps = [
        (SCHEMA + "\nEach sales.shop refers to shops.id and refunds.sale to sales.id. "
         "Build a gross receipts report. Return one column with the count of paid sales (state 'paid').",
         "SELECT COUNT(*)" + PAID),
        ("Instead return a single total of their cents, zero if none.", "SELECT COALESCE(SUM(cents),0)" + PAID),
        ("Break that down by shop. Return shop id and total. Only include shops with paid sales. Sort by shop id ascending.", by_shop + " ORDER BY 1"),
        ("Sort by total descending, then shop id ascending. Keep this tiebreak for ranked shops.", by_shop + RANK),
        ("Restrict to day 3 onwards, inclusive. Keep ranking.", base + " AND day>=3 GROUP BY shop" + RANK),
        ("Add a third column counting qualifying sales.",
         "SELECT shop,SUM(cents),COUNT(*)" + PAID + " AND day>=3 GROUP BY shop" + RANK),
        ("Drop the count column. Include all shops, reporting zero for no qualifying sales. Keep the date filter and ranking.",
         "SELECT p.id,COALESCE(SUM(s.cents),0)" + JOIN + " AND s.day>=3" + GROUP + RANK),
        ("Switch to net instead of gross. Subtract all refunds on qualifying sales, possibly multiple per sale. Preserve all shops and ranking.", recent + GROUP + RANK),
        ("Keep only shops in region 'west', still including zeros.", west + RANK),
        ("Of those return the top two rows only.", west + RANK + " LIMIT 2"),
        ("Remove the limit and only keep shops with net at least 100.", west + " HAVING " + TOTAL + ">=100" + RANK),
        ("Remove region and minimum filters. Keep the date cutoff and net logic and include all shops again.", recent + GROUP + RANK),
        ("Remove the date cutoff for the rest of this project unless explicitly requested. Retain all other logic.", all_shops + GROUP + RANK),
        ("Now group by region instead of shop. Return region and total net, highest first, then region alphabetically.", regions + RANK),
        ("Include only regions whose total is strictly positive.", regions + " HAVING " + TOTAL + ">0" + RANK),
        ("Provide a drill-down for individual paid sales across all regions. Return sale id and net cents sorted by sale id ascending, including zeros.", detail + " ORDER BY 1"),
        ("Only include fully refunded sales with net zero.", detail + " AND " + NET + "=0 ORDER BY 1"),
        ("Instead return all paid sales with at least one refund, even partial, same columns and ordering.", detail + " AND EXISTS(SELECT 1 FROM refunds WHERE sale=s.id) ORDER BY 1"),
        ("Restore the ranked shop net report for every shop, including zero totals, without limits or filters other than payment status.", all_shops + GROUP + RANK),
        ("Return the original gross ranked two-column shop report, only shops with paid sales. No refund deductions.", by_shop + RANK),
    ]
    yield from steps


def fixtures():
    # Cancellation, multiple refunds, ties, day boundaries, inactive shops, and empty sales.
    shops = [(2, "west"), (7, "east"), (9, "west"), (13, "west"), (15, "north")]
    sales = [(11, 7, 80, "paid", 1), (20, 2, 180, "paid", 3), (12, 2, 60, "paid", 5),
             (15, 9, 100, "paid", 3), (17, 13, 450, "void", 7), (23, 7, 160, "paid", 2)]
    yield shops, sales, [(20, 80), (20, 40), (12, 60), (17, 50)]
    yield shops, [], []
    rng = random.Random(9104)
    for _ in range(5):
        rng.shuffle(shops)
        items, refunds = [], []
        for sale in range(27):
            shop = rng.choice(shops)[0]
            items.append((sale, shop, rng.randrange(60, 200), rng.choice(["paid", "paid", "void"]), rng.randrange(1, 6)))
            for _ in range(rng.randrange(3)):
                refunds.append((sale, rng.randrange(1, 30)))
        yield list(shops), items, refunds


def authorize(action, arg, name, db, trigger):
    allowed = (action == sqlite3.SQLITE_SELECT
               or (action == sqlite3.SQLITE_READ and arg in {"shops", "sales", "refunds"})
               or (action == sqlite3.SQLITE_FUNCTION and name in {
                   "count", "sum", "total", "ifnull", "coalesce", "round", "cast", "min", "max",
                   "nullif", "abs", "iif", "row_number", "rank", "dense_rank", "lower", "upper"}))
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def extract(reply):
    query = reply.strip()
    fence = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n```", query, re.I | re.S)
    if fence:
        query = fence[1].strip()
    return query if re.match(r"(?:select|with)\b", query, re.I) else None


def restrict(db):
    """Allow only bounded reads of the three in-memory tables and basic functions."""
    db.execute("PRAGMA query_only=ON")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16384)
    db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
    db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16384)
    db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 48)
    db.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 10)
    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: 1, 150000)


def diagnostic(reply):
    """Use the public schema alone. No test data or reference results."""
    query = extract(reply)
    if not query:
        return "Expected a single SELECT or WITH statement"
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        restrict(db)
        try:
            db.execute("EXPLAIN QUERY PLAN " + query)
        except (sqlite3.Error, ValueError) as err:
            return str(err)[:180]
    return None


def sql_score(reply, reference):
    query = extract(reply)
    if not query:
        return False, "expected a query"
    for i, tables in enumerate(fixtures()):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(SCHEMA)
            for table, rows, cols in zip(("shops", "sales", "refunds"), tables, ("?,?", "?,?,?,?,?", "?,?")):
                db.executemany(f"INSERT INTO {table} VALUES ({cols})", rows)
            ref_cursor = db.execute(reference)
            expected = ref_cursor.fetchall()
            restrict(db)
            try:
                db_cursor = db.execute(query)
                actual = db_cursor.fetchmany(len(expected) + 1)
            except (sqlite3.Error, ValueError) as err:
                return False, str(err)
            if len(db_cursor.description) != len(ref_cursor.description) or actual != expected:
                return False, f"fixture {i + 1} differed"
    return True, "passed"


def warehouse():
    """Same changes as coding, with the live tables dispersed in a legacy catalog."""
    rng = random.Random(101)
    tables = []
    for branch in range(445):
        for original in SCHEMA.splitlines():
            name = original.split()[2].split("(")[0]
            tables.append(original.replace(name + "(", f"{name}_legacy_{branch:03}("))
    rng.shuffle(tables)
    for index, ddl in zip((41, 670, 1287), SCHEMA.splitlines()):
        tables.insert(index, ddl)
    tasks = coding()
    first, sql = next(tasks)
    yield ("Use only the live tables without a _legacy_ suffix. Schema catalog follows.\n"
           + first.replace(SCHEMA, "\n".join(tables))), sql
    yield from tasks
