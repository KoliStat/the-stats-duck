# readstat-check: read_stat on public files

Our own test files are few, and we wrote most of them ourselves. These scripts run
`read_stat` on about 740 public files. Use them when ReadStat moves to another
version, or when the reader in `src/read_stat_function.cpp` or
`src/read_stat_types.cpp` changes.

The update of December 2026 shows why (#111). All SQL tests passed with the new
ReadStat, and 15 of the public SAS files had lost their date columns.

## Compare two versions

```sh
# 1. Keep the shell of the version before the change.
cp build/release/Release/duckdb.exe build/duckdb-before.exe

# 2. Make the change and build the shell again (the target is `shell`).

# 3. Download the files once, then compare.
bash scripts/readstat-check/fetch-corpus.sh build/readstat-corpus
python scripts/readstat-check/compare.py build/readstat-corpus build/duckdb-before.exe build/release/Release/duckdb.exe
```

The script compares the column types, the number of rows and a checksum over all
cells. It lists every file that differs. Each difference needs an explanation.

## Cut files

```sh
python scripts/readstat-check/cut_test.py build/readstat-corpus build/release/Release/duckdb.exe
```

Each file is cut at up to six places. A cut file has to give an error (#107).
`SHORTER TABLE` is a query that succeeded with fewer rows. Nine XPT files are
expected there. They are cut exactly at the end of a row and of an 80-byte record,
and nothing in the format can tell.
