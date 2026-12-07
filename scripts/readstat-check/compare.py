"""Read every file of a corpus with two DuckDB shells and compare the results.

Usage: python compare.py <corpus-dir> <before-shell> <after-shell>

Compared for each file: the column names and types, the number of rows and a
checksum over all cells, or the error. Files that differ are listed with the
first cells that differ. See README.md in this directory.
"""
import collections
import csv
import io
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

EXTENSIONS = (".sas7bdat", ".xpt", ".sav", ".zsav", ".por", ".dta")


def corpus_files(root):
    return sorted(os.path.join(d, n) for d, _, names in os.walk(root) for n in names if n.lower().endswith(EXTENSIONS))


def query(shell, sql, *options):
    r = subprocess.run([os.path.abspath(shell), *options, "-c", sql], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    out = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    return r.returncode, out, r.stderr.decode("utf-8", "replace").strip().split("\n")[0]


def quoted(path):
    return "'" + os.path.abspath(path).replace("\\", "/").replace("'", "''") + "'"


def read(shell, path):
    """The columns, the number of rows and the checksum, or the error."""
    for part, sql in (
        ("columns", "SELECT column_name || ' ' || column_type FROM (DESCRIBE SELECT * FROM read_stat(%s))"),
        ("content", "SELECT count(*), sum(hash(t)::HUGEINT)::VARCHAR FROM read_stat(%s) t"),
    ):
        code, out, error = query(shell, sql % quoted(path), "-list", "-noheader")
        if code != 0:
            return {"error": error.replace(quoted(path), "<file>") or "exit code %d" % code}
        if part == "columns":
            result = {"columns": out.strip().split("\n")}
        else:
            rows, _, checksum = out.strip().partition("|")
            result.update(rows=int(rows), checksum=checksum)
    return result


def difference(before, after):
    if "error" in before and "error" in after:
        return "error before and after"
    if "error" in before:
        return "ERROR BEFORE, rows after"
    if "error" in after:
        return "rows before, ERROR AFTER"
    parts = [k for k in ("columns", "rows") if before[k] != after[k]]
    if not parts and before["checksum"] != after["checksum"]:
        parts = ["values"]
    return "DIFFERENT " + " and ".join(parts) if parts else "identical"


def cells(shell, path):
    _, out, _ = query(shell, "SELECT COLUMNS(*)::VARCHAR FROM read_stat(%s)" % quoted(path), "-csv", "-nullvalue", "<null>")
    return list(csv.DictReader(io.StringIO(out, newline="")))


def explain(path, before, after, old, new):
    if "error" in before or "error" in after:
        print("   before:", before.get("error") or "%d rows" % before["rows"])
        print("   after: ", after.get("error") or "%d rows" % after["rows"])
        return
    for b, a in [p for p in zip(before["columns"], after["columns"]) if p[0] != p[1]][:4]:
        print("   column %s -> %s" % (b, a))
    if before["rows"] != after["rows"]:
        print("   rows %d -> %d" % (before["rows"], after["rows"]))
        return
    seen = {}
    for i, (b, a) in enumerate(zip(cells(old, path), cells(new, path))):
        for name in b:
            if b[name] != a.get(name):
                seen.setdefault(name, []).append((i, b[name], a.get(name)))
    for name, found in list(seen.items())[:4]:
        row, b, a = found[0]
        print("   %s: %d cells, the first in row %d: %.60r -> %.60r" % (name, len(found), row, b, a))


def main():
    root, old, new = sys.argv[1:4]
    files = corpus_files(root)
    with ThreadPoolExecutor(8) as pool:
        before = list(pool.map(lambda f: read(old, f), files))
        after = list(pool.map(lambda f: read(new, f), files))
    table, details = collections.Counter(), []
    for path, b, a in zip(files, before, after):
        kind = difference(b, a)
        table[(path.rsplit(".", 1)[1].lower(), kind)] += 1
        if kind not in ("identical", "error before and after"):
            details.append((kind, path, b, a))
    print("files:", len(files))
    for (extension, kind), n in sorted(table.items()):
        print("  %-9s %-28s %d" % (extension, kind, n))
    for kind, path, b, a in sorted(details, key=lambda d: d[:2]):
        print("\n[%s] %s" % (kind, os.path.relpath(path, root)))
        explain(path, b, a, old, new)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
