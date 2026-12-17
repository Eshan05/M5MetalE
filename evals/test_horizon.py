"""Offline checks of the multi-turn scorer and worker handoff."""
from contextlib import closing
import sqlite3
from unittest import TestCase, mock

import horizon
import horizon_cases as cases


class Horizon(TestCase):
    def test_reference_queries_and_archive(self):
        compact, large = list(cases.coding()), list(cases.warehouse())
        self.assertEqual(len(compact), 20)
        self.assertEqual([sql for _, sql in compact], [sql for _, sql in large])
        self.assertEqual(compact[1:], large[1:])
        for prompt, sql in compact:
            with self.subTest(prompt=prompt):
                self.assertTrue(cases.sql_score(sql, sql)[0])

    def test_semantics_and_restrictions(self):
        sql = list(cases.coding())[0][1]
        self.assertTrue(cases.sql_score("```sql\nSELECT count(id) FROM sales WHERE state='paid';\n```", sql)[0])
        for query in ("DELETE FROM sales", "SELECT 5", sql + "; SELECT 1",
                      "SELECT randomblob(100000)", "SELECT * FROM sqlite_schema",
                      "SELECT 1 FROM sales a, sales b, sales c, sales d, sales e, sales f WHERE a.id+b.id+c.id+d.id+e.id+f.id<0"):
            with self.subTest(query=query):
                self.assertFalse(cases.sql_score(query, sql)[0])
        for index in (3, 7, 10, 15, 19):
            turns = list(cases.coding())
            self.assertFalse(cases.sql_score(turns[index - 1][1], turns[index][1])[0])

    def test_failed_answer_enters_history_without_oracle(self):
        seen = []
        def answer(worker, messages, limit):
            seen.append(list(messages))
            return dict(answer="guess", reason="stop")
        with mock.patch.object(horizon, "generate", answer):
            results = list(horizon.conversation("knowledge", [("q", "secret"), ("q2", "guess")], None))
        self.assertEqual([r["passed"] for r in results], [False, True])
        self.assertEqual(seen[1][-2], {"role": "assistant", "content": "guess"})
        self.assertNotIn("secret", str(seen))

    def test_abstention_and_truncation(self):
        self.assertEqual(len(list(cases.knowledge())), 24)
        self.assertTrue(horizon.grade("knowledge", " UNKNOWN ", "UNKNOWN", "stop")[0])
        self.assertFalse(horizon.grade("knowledge", "UNKNOWN", "UNKNOWN", "length")[0])
        self.assertFalse(horizon.grade("knowledge", "JT-31", "JT-0031", "stop")[0])

    def test_controls_hold_requirements_fixed(self):
        for (long, expected), (short, answer) in zip(cases.knowledge(), cases.knowledge(True), strict=True):
            self.assertEqual(answer, expected)
            self.assertTrue(all(line in long for line in short.splitlines()))
            self.assertNotIn("Depot ", short)
        self.assertIn("no such column", cases.diagnostic("SELECT shop_id FROM sales"))
        self.assertIsNone(cases.diagnostic("SELECT shop FROM sales"))
        # Wrong on every fixture, yet valid SQL. The feedback channel must stay silent.
        self.assertIsNone(cases.diagnostic("SELECT 999999"))

    def test_reference_totals_on_hand_checked_sales(self):
        # Independently computed from the fixed fixture, including the inclusive
        # cutoff, two refunds on sale 20 and the fully refunded sale 12.
        answers = {
            1: [(5,)], 2: [(580,)], 4: [(2, 240), (7, 240), (9, 100)],
            6: [(2, 240, 2), (9, 100, 1)],
            8: [(9, 100), (2, 60), (7, 0), (13, 0), (15, 0)],
            11: [(9, 100)],
            14: [("east", 240), ("west", 160), ("north", 0)],
            17: [(12, 0)], 18: [(12, 0), (20, 60)],
            19: [(7, 240), (9, 100), (2, 60), (13, 0), (15, 0)],
        }
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(cases.SCHEMA)
            shops, sales, refunds = next(cases.fixtures())
            db.executemany("INSERT INTO shops VALUES (?,?)", shops)
            db.executemany("INSERT INTO sales VALUES (?,?,?,?,?)", sales)
            db.executemany("INSERT INTO refunds VALUES (?,?)", refunds)
            turns = list(cases.coding())
            for turn, rows in answers.items():
                with self.subTest(turn=turn):
                    self.assertEqual(db.execute(turns[turn - 1][1]).fetchall(), rows)

    def test_feedback_uses_only_public_schema_errors(self):
        seen = []
        def answer(worker, messages, limit):
            seen.append(messages[-1]["content"])
            query = "SELECT missing FROM sales" if len(seen) == 1 else "SELECT 999999"
            return dict(answer=query, reason="stop")
        with mock.patch.object(horizon, "generate", answer):
            rows = list(horizon.conversation("feedback", list(cases.coding())[:3], None))
        self.assertIn("no such column: missing", seen[1])
        self.assertEqual(seen[2], list(cases.coding())[2][0])
        self.assertFalse(any(row["passed"] for row in rows))

    def test_comparison_sessions_reset_and_keep_their_own_history(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import horizon_compare as compare

        sessions = []
        def factory():
            history = []
            sessions.append(history)
            def run(text, ids, limit):
                history.append(text)
                self.assertEqual(limit, 32)
                return dict(answer=f"reply-{len(sessions)}", reason="stop")
            return run
        plan = {name: [("first", "hidden"), ("second", "hidden")] for name in ("compact", "knowledge")}
        with TemporaryDirectory() as directory, mock.patch("builtins.print"), mock.patch.object(
                compare, "prompt", side_effect=lambda _, msgs, lim: (json.dumps(msgs), [1])):
            compare.evaluate(Path(directory), None, factory, plan)
            scores = json.loads((Path(directory) / "score.json").read_text())
        self.assertEqual(scores["knowledge"]["passed"], 0)
        self.assertEqual(len(sessions), 2)
        self.assertIn("reply-1", sessions[0][1])
        self.assertNotIn("reply-1", str(sessions[1]))
        self.assertIn("reply-2", sessions[1][1])
        self.assertNotIn("hidden", str(sessions))

    def test_comparison_rejects_mismatched_or_incomplete_ollama_output(self):
        import io
        import horizon_compare as compare

        for body in (b'{"response":"truncated"}\n',
                     b'{"done":true,"done_reason":"stop","prompt_eval_count":9,"eval_count":2}\n'):
            with mock.patch.object(compare, "urlopen", return_value=io.BytesIO(body)):
                with self.assertRaises(ValueError):
                    compare.ollama("http://localhost", "example", [1], 32)
