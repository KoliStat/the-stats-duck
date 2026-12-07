"""Cut the files of a corpus and count how often read_stat returns a shorter table
without an error.

Usage: python cut_test.py <corpus-dir> <shell>

Every file that reads without an error is cut at four random sizes and at two
multiples of 4096 bytes. The sizes are the same on every run. See README.md in
this directory.
"""
import collections
import os
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from compare import corpus_files, query, quoted


def content(shell, path):
    code, out, _ = query(shell, "SELECT count(*), sum(hash(t)::HUGEINT)::VARCHAR FROM read_stat(%s) t" % quoted(path), "-list", "-noheader")
    return code, out.strip()


def sizes(path, rng):
    size = os.path.getsize(path)
    blocks = [b * 4096 for b in range(1, (size - 1) // 4096 + 1) if b * 4096 >= size * 3 // 10]
    return sorted({rng.randrange(size * 3 // 10, size) for _ in range(4)} | set(rng.sample(blocks, min(2, len(blocks)))))


def main():
    root, shell = sys.argv[1:3]
    rng = random.Random(107)
    jobs = [(f, sizes(f, rng)) for f in corpus_files(root) if os.path.getsize(f) > 500]

    with tempfile.TemporaryDirectory() as work:

        def cut(job):
            index, (path, cuts) = job
            code, whole = content(shell, path)
            found = []
            if code != 0:
                return found
            data = open(path, "rb").read()
            for size in cuts:
                part = os.path.join(work, "%d_%d%s" % (index, size, os.path.splitext(path)[1]))
                with open(part, "wb") as f:
                    f.write(data[:size])
                code, rest = content(shell, part)
                os.remove(part)
                kind = {0: "all rows" if rest == whole else "SHORTER TABLE", 1: "error"}.get(code, "CRASH")
                found.append((path, size, kind, rest.split("|")[0], whole.split("|")[0]))
            return found

        with ThreadPoolExecutor(8) as pool:
            results = [r for part in pool.map(cut, enumerate(jobs)) for r in part]

    table = collections.Counter((r[0].rsplit(".", 1)[1].lower(), r[2]) for r in results)
    print("cut files:", len(results))
    for (extension, kind), n in sorted(table.items()):
        print("  %-9s %-14s %d" % (extension, kind, n))
    for path, size, kind, rest, whole in results:
        if kind not in ("error", "all rows"):
            print("  %s: %s cut to %d bytes, %s of %s rows" % (kind, os.path.relpath(path, root), size, rest, whole))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
