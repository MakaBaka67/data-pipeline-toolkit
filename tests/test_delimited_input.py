"""Regression tests for TSV detection and explicit input delimiters."""

import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline_toolkit import read_csv  # noqa: E402


class TestDelimitedInput(unittest.TestCase):
    ROWS = [
        {"id": "001", "name": "A\tB", "status": "ready"},
        {"id": "001", "name": "Ada, B", "status": "ready"},
        {"id": "002", "name": "", "status": "pending"},
    ]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)

    def make_input(self, filename, delimiter):
        path = self.directory / filename
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.ROWS[0]), delimiter=delimiter)
            writer.writeheader()
            writer.writerows(self.ROWS)
        return path

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "data_pipeline_toolkit", *map(str, args)],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=False, timeout=10,
        )

    def test_library_tsv_detection_preserves_strings_and_quoted_fields(self):
        for suffix in (".tsv", ".TSV"):
            with self.subTest(suffix=suffix):
                src = self.make_input("input" + suffix, "\t")
                self.assertEqual(read_csv(src), self.ROWS)

    def test_library_explicit_delimiter_overrides_extension(self):
        for filename, delimiter in (("input.tsv", ","), ("input.csv", "|")):
            with self.subTest(filename=filename):
                self.assertEqual(read_csv(self.make_input(filename, delimiter),
                                          delimiter=delimiter), self.ROWS)

    def test_library_default_comma_for_non_tsv(self):
        for suffix in (".csv", ".txt"):
            with self.subTest(suffix=suffix):
                self.assertEqual(read_csv(self.make_input("input" + suffix, ",")), self.ROWS)

    def test_library_header_only_and_empty_tsv(self):
        src = self.directory / "empty.tsv"
        for content in ("", "id\tname\n"):
            with self.subTest(content=content):
                src.write_text(content, encoding="utf-8")
                self.assertEqual(read_csv(src), [])

    def check_cli_commands(self, src, *options):
        out = self.directory / "converted.json"
        clean = self.directory / "clean.csv"
        db = self.directory / "local.db"

        with self.subTest(command="profile"):
            result = self.run_cli("profile", src, *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("rows: 3", result.stdout)
            self.assertIn("columns: 3", result.stdout)
            self.assertIn("name: nulls=1 distinct=3", result.stdout)

        with self.subTest(command="convert"):
            result = self.run_cli("convert", src, out, *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), self.ROWS)

        with self.subTest(command="dedupe"):
            result = self.run_cli("dedupe", src, clean, "--keys", "id", *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            # --delimiter applies to input only, not the comma-separated output.
            self.assertEqual(read_csv(clean, delimiter=","), [self.ROWS[0], self.ROWS[2]])

        with self.subTest(command="value-counts"):
            result = self.run_cli("value-counts", src, "status", *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"ready": 2, "pending": 1})

        with self.subTest(command="load"):
            result = self.run_cli("load", src, db, "items", *options)
            self.assertEqual(result.returncode, 0, result.stderr)
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute(
                    "SELECT id, name, status FROM items ORDER BY rowid"
                ).fetchall(), [tuple(row.values()) for row in self.ROWS])

    def test_cli_commands_detect_tsv(self):
        self.check_cli_commands(self.make_input("input.TSV", "\t"))

    def test_cli_commands_use_custom_csv_delimiter(self):
        self.check_cli_commands(self.make_input("input.csv", "|"), "--delimiter", "|")

    def test_cli_commands_override_tsv_with_comma(self):
        self.check_cli_commands(self.make_input("input.tsv", ","), "--delimiter", ",")

    def test_cli_rejects_invalid_delimiters(self):
        src = self.make_input("input.csv", ",")
        for delimiter in ("", "||", "\n", "\r"):
            with self.subTest(delimiter=delimiter):
                result = self.run_cli("profile", src, "--delimiter", delimiter)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("single character", result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_cli_csv_and_json_inputs_unchanged(self):
        src = self.make_input("input.csv", ",")
        out = self.directory / "converted.json"
        result = self.run_cli("convert", src, out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8")), self.ROWS)
        rows = [{"id": 1, "active": True}, {"id": 2, "active": False}]
        for suffix in (".json", ".jsonl", ".ndjson"):
            with self.subTest(suffix=suffix):
                src = self.directory / ("input" + suffix)
                content = (json.dumps(rows) if suffix == ".json" else
                           "\n".join(json.dumps(row) for row in rows))
                src.write_text(content, encoding="utf-8")
                result = self.run_cli("convert", src, out)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(out.read_text(encoding="utf-8")), rows)

    def test_cli_delimiter_is_only_for_csv_or_tsv_input(self):
        src = self.directory / "input.json"
        src.write_text('[{"id": 1}]', encoding="utf-8")
        result = self.run_cli("profile", src, "--delimiter", "|")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CSV and TSV", result.stderr)

    def test_cli_unsupported_input_and_output_formats_stay_unsupported(self):
        src = self.make_input("input.txt", "|")
        result = self.run_cli("profile", src, "--delimiter", "|")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported input format", result.stderr)
        src = self.make_input("input.csv", ",")
        result = self.run_cli("convert", src, self.directory / "output.tsv")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported output format", result.stderr)


if __name__ == "__main__":
    unittest.main()
