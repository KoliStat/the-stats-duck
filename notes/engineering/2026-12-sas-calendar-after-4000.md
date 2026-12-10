# SAS dates after 28 February 4000

Date: 2026-12-10. Fixed in 0.9.1.

## What went wrong

`read_stat` read the SAS date 31DEC9999 as 9999-12-29. `COPY ... TO` an XPT or
SAS7BDAT file stored 9999-12-31 as a number that SAS reads as 2 January 10000.
Our tests did not see it. They wrote a file and read it back, and the reader and
the writer made the same mistake.

## Why

SAS stores a date as days since 1960-01-01, and a datetime as seconds since
1960-01-01 00:00. The calendar that SAS counts with leaves out 29 February in
the years 4000 and 8000. DuckDB uses the proleptic Gregorian calendar, which has
both days. The two counts agree up to 28 February 4000. From 1 March 4000 on,
the SAS count is one day lower. From 1 March 8000 on, it is two days lower.

| Date | DuckDB count from 1960-01-01 | SAS day number |
|---|---|---|
| 3999-12-31 | 745094 | 745094 |
| 4000-02-28 | 745153 | 745153 |
| 4000-03-01 | 745155 | 745154 |
| 8000-03-01 | 2206125 | 2206123 |
| 9999-12-31 | 2936549 | 2936547 |

## How it was found

The release check of 0.9.1 read 739 public test files with 0.9.0 and with 0.9.1
(`scripts/readstat-check` on `v0.10`). Three of the files hold dates after the
year 4000, and their projects state the dates they expect:

- haven's `far-future-dates.xpt`. haven expects 7777-07-07 and 9999-09-09; we
  read 7777-07-06 and 9999-09-07. haven's test is called "dates after year 4000
  match SAS's calendar (#728)".
- pandas' `dates_null.sas7bdat` and `max_sas_date.sas7bdat`. pandas expects
  9999-12-31; we read 9999-12-29. `max_sas_date.sas7bdat` also holds the date
  as a plain number: 2936547.

pandas 3.1.0 corrects for this in `pandas/io/sas/sas7bdat.py`
(`_sas_to_gregorian_correction`). Its comment links a SAS community thread,
"Leap Years divisible by 4000". haven corrects on read and on write.

## The fix

`src/include/read_stat_types.hpp` holds the SAS day numbers of 1 March 4000
(745154) and 1 March 8000 (2206123). Two functions count the days that SAS
leaves out: `SasSkippedLeapDays` for a SAS value, and
`SasSkippedLeapDaysForDuckDB` for a DuckDB value. The reader adds the days for
SAS files (XPT and SAS7BDAT). The writer takes them away. SPSS and Stata files
do not change: haven corrects only SAS files, and no file we have shows another
calendar for them.

29 February 4000 and 29 February 8000 have no SAS day number. The writer stores
1 March for them, so they read back as 1 March.

The fix covers the years 4000 and 8000, as pandas does. SAS accepts dates up to
the year 20000. If its calendar also leaves out 29 February in the years 12000
and 16000, those dates are still off. No file shows this, and the SAS date
formats show years of four digits.

## Files written by 0.9.0 and earlier

A SAS file that an earlier release wrote still holds the count of DuckDB. 0.9.0
stored 9999-12-31 as 2936549, and 0.9.1 reads that number as 10000-01-02. 0.9.0
read its own files back right, because its reader made the same mistake. So a
file with dates from 1 March 4000 on has to be written again. The other way
round, 0.9.0 reads 9999-12-31 written by 0.9.1 as 9999-12-29. Both were checked
with the two shells.

## The test

A copy and a read cannot show this fault. `test/sql/read_stat_sas_calendar.test`
writes dates with `COPY`, changes the format bytes of the XPT file from `DATE9`
and `DATETIME19` to `BEST12`, and reads the stored numbers. It does the same with
a SAV file and the format code 5 (`F`), to show that SPSS files keep every
29 February.

## Lesson

A round trip through our own reader and writer only shows that the two agree.
To test a file format, check the stored numbers, or read files that another
program wrote.
