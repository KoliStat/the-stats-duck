# read_stat: a file that cannot be read to its end is an error (#107)

Date: 2026-12-07. Branch `fix/107-read-stat-late-errors`.

## What happened

`read_stat` raised a parse error only when no row had been read. After the first
row, an error ended the table without a message. A SAV file cut to 60% of its
bytes gave 1,793 of 3,000 rows. A wrong `encoding` ended the table at the first
string that it could not convert.

The row in which the parse stopped was returned too. Its remaining cells were
never written, so they showed the row 2,048 positions earlier.

## Five causes

**1. Errors were tolerated on purpose.** The loader kept the rows of an earlier
design, which had returned its chunks before the error came. Now an error fails
the query. `ignore_errors := true` returns the complete rows before it.

**2. A row counted as soon as its first cell was written.** Now it counts when
its last cell is written. The position in the staging chunk is the number of
complete rows, not ReadStat's row index. So no gap and no wrong index can leave
an unwritten row in the table.

**3. ReadStat accepts a cut XPT file.** An XPT header has no row count. When the
last read returns less than a row, ReadStat stops and reports success. The loader
now checks two things itself. An XPT file consists of 80-byte records, so its
size is a multiple of 80. Blanks fill the last record, so nothing else may follow
the last row. pandas warns on the first condition.

**4. A failed read was not noticed.** Our read handler caught the exception of the
file system and returned -1, as ReadStat asks. The SAS7BDAT reader then compares
the -1 with an unsigned length (`io->read(...) < ctx->page_size`). The comparison
is false, so the reader goes on with the bytes of the page before. One failed
read in a file of 60,000 rows gave 60,000 rows with 35,868 different ids. The SAV
reader takes the -1 for the end of the data. Now the handler keeps the exception,
and `ParseAndFree` raises it after the parse, for the load, the bind and
`read_stat_metadata`. The user also sees the reason, for example the message of
the HTTP client.

**5. A prepared query keeps the columns it was planned with.** The file can change
before the query runs. With one column less, the loader returned values from
memory that nobody had written: `sum(c)` was 20370009.0 on DuckDB 2.0.0. With one
column more, the query failed with an internal error. The load parse now compares
the name, the type and the format of each column with the bind parse.

A C++ exception inside the value handler, such as Out of Memory, used to pass
through ReadStat's C frames. ReadStat's cleanup did not run. 400 failing queries
in one process cost 9 MB. The handler now keeps the exception, stops the parse,
and the loader raises it after the parser is freed.

`ignore_errors` covers parse errors only. A failed read, Out of Memory and a
changed file are raised with it too.

## What was checked

Two questions matter for a stricter reader. Does a healthy file still read? Is a
damaged file noticed? Both were measured on public files: the test files of
pandas, haven and pyreadstat, and 529 XPT files of CDISC and PHUSE.

- **Healthy files.** 728 files, the number of rows and a checksum over all cells
  before and after. 712 are identical. 16 cannot be read before or after.
- **Damaged files.** Each readable file was cut at four random sizes and at two
  multiples of 4,096 bytes. A silent loss is a query that succeeds with fewer rows
  or other values.

| Format | Cut files | Silent loss before | Silent loss now |
|---|---|---|---|
| XPT | 2,930 | 2,646 | 9 |
| DTA | 430 | 60 | 0 |
| SAS7BDAT | 268 | 4 | 0 |
| SAV | 87 | 15 | 0 |
| POR | 8 | 1 | 0 |

The size rule was also checked against the file lists of the two XPT
repositories: 606 of 607 files have a size that is a multiple of 80. The other
one is a saved HTML page.

The failed read was provoked on Windows with a lock on 1,000 bytes in the middle of
the file. No SQL test can do that. The time to read 8 million cells did not change.

The browser build needed its own check. An exception leaves a callback in a
`std::exception_ptr`. In the browser its functions come from duckdb-wasm's main
module, and a symbol that is missing there fails only when it is called.
`scripts/wasm-verify/verify.cjs` has a probe that raises an error inside a
callback. It passes in duckdb-wasm 1.32.0.

## What cannot be noticed

- An XPT file that is cut exactly at the end of a row and of an 80-byte record is a
  valid shorter file. The nine cases in the table are of this kind.
- A SAV file whose header has no row count (-1). ReadStat reports success when its
  data ends early. None of the 23 SAV files in the corpus is of this kind.

## Testing with damaged files

A test needs no binary fixture. `read_blob` gives the bytes of a file that `COPY`
wrote, and `COPY ... (FORMAT blob)` writes them back:

- cut: `array_slice(content, 1, size * 99 // 100)`
- change bytes: `unhex(replace(hex(content), '636166C3A9', '636166E920'))`

`test/sql/read_stat_errors.test` uses both.
