# Updating ReadStat, and the dates that the test suite did not miss (#111)

Date: 2026-12-07. Branch `fix/111-update-readstat`.

## Why

Our copy of ReadStat was from February 2026 (`05cadd8`), 114 commits behind its `dev`
branch (`0fc1b47`). Two faults gave wrong results without an error:

- Rows that were deleted in SAS came back as data. SAS marks a deleted row and leaves
  its bytes in the file. ReadStat reads the marks since April 2026.
- An XPT file with several datasets gave the rows of the first one, followed by rows
  made of the bytes of the next one.

ReadStat looks inactive, because its last release is from February 2023. It is not:
2026 has 118 commits. We follow the `dev` branch by commit, not the releases.

## The trap: the format text changed

ReadStat used to report the format of a SAS7BDAT column as `MMDDYY`. The new version
reports `MMDDYY10.`, with the width. Our list of date formats held some widths and not
others. With the new version, all SQL tests passed, and 15 of 52 public SAS7BDAT files
had lost a date, time or datetime column: it came back as a number.

The list now holds names only. A SAS format name never ends in a digit, so the name is
what is left when the decimals and the digits before them are removed.

## The older fault behind it

The date system was guessed from the format text as well. SAS counts from 1960-01-01,
SPSS from 1582-10-14. `DATETIME20` is a format of both, and the code took it for SPSS.
These were wrong in every release since 0.1.0:

| File | Format | 2022-08-10 was read as |
|---|---|---|
| XPT | `DATE11.` | 1582-10-14 |
| XPT | `DATETIME17.`, `DATETIME20.`, `DATETIME23.2` | 1645-05-23 |
| SAV | `DATE9` | 5881570-07-12 |
| SAV | `DATETIME22.1` | 2399-10-28 |

Other formats were not known with their usual width and came back as numbers, for
example `MMDDYY10.`, `DDMMYY10.` and `E8601DA10.` in XPT files.

Our round-trip tests could not see this. `COPY` writes one format for each type, and
those were among the good ones. Now the type of the file decides the date system
(`DateSystemOfFile`). `test/sql/read_stat_formats.test` puts 58 formats into the bytes
of a file and reads each one.

## Several datasets in an XPT file

ReadStat `dev` still has this fault (WizardMac/ReadStat#412). A fix is in review
(WizardMac/ReadStat#447). Until it is merged, our read handler ends the file where the
second dataset starts (`EndAtNextDataset`). It looks for the three fixed header records
at the 80-byte boundaries, as their fix does. The result is the same: the first dataset.

When their fix is in our copy, `EndAtNextDataset` can go. The tests in
`test/sql/read_stat_xpt_datasets.test` stay.

## What else changed on 739 public files

The comparison is `scripts/readstat-check/compare.py`, the old version against the new
one. 695 files give the same columns, rows and values, and 16 cannot be read by either.
The other 28:

| Files | Change | Cause |
|---|---|---|
| 2 SAS7BDAT | fewer rows (5 to 3, 2,097 to 2,088) | deleted rows; the header of the second file says 9 |
| 7 SAS7BDAT | two more date columns each | format names without width |
| 1 SAS7BDAT, 1 XPT | datetimes move by 377 years | the date system |
| 11 DTA | long strings that were NULL have their text or are empty; blanks at the end of a string are kept | ReadStat |
| 4 SAS7BDAT, 1 SAV, 1 DTA | could not be read before | ReadStat |

pandas has 16 SAS files with a list of the expected values. All 16,000 cells are equal to
it. 15 of the files hold the same data in different layouts, and they give the same
checksum now. Before, 6 of them differed, because their dates were numbers.

Files written by the old version read the same in the new one, and the reverse, for
every format of `COPY`.

## The next update

1. Keep the old shell for the comparison.
2. Move the submodule. Compare `src/` for new `.c` files and add them to `CMakeLists.txt`.
   This time it was `sas/readstat_sas_rdc.c`.
3. Run `scripts/readstat-check/compare.py` and `cut_test.py`. Explain each difference.
   The SQL tests are not enough.
4. Build the browser version and run `scripts/wasm-verify`.
5. Start the distribution pipeline by hand on the branch. It builds with zlib, which the
   local Windows build does not have, and with the compilers of the other platforms.

Open on their side when this was written: WizardMac/ReadStat#445, a read before the start
of a buffer with a crafted SAS7BDAT file, in the code for deleted rows.
