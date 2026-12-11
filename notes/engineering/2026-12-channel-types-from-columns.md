# A channel takes the type of its column (#39)

Date: 2026-12-11. Branch `fix/39-channel-types-from-columns`.

## What happened

```sql
WITH t AS (SELECT * FROM (VALUES ('a', 1), ('a', 2), ('b', 5), ('b', 9)) v(g, val))
VISUALIZE g AS x, val AS y FROM t DRAW boxplot;
```

The spec had `"x":{"field":"x","type":"quantitative"}`. The column is text, so
Vega found no numeric extent, warned `Infinite extent for field "x"`, and drew
nothing. The chart needed `g AS x:nominal`.

## Why

The marks write the type of a channel from a fixed table: `x`, `y`, `x2`, `y2`,
`size`, `opacity` and `linewidth` are quantitative, the rest are nominal. The
generator never asked DuckDB what the column is.

## What does not work: leaving the type out

The issue proposed it as one of two ways. Vega-Lite does not read the type from
the data. Compiled with Vega-Lite 5.23.0, a field without a type gets a `point`
scale, which is the scale of a nominal channel, for a column of numbers as well
as for a column of text. So every numeric axis would become a list of
categories.

## The fix

`Compile` in `src/ggsql.cpp` binds each layer SQL and reads the names and the
types of its columns (`DescribeLayerSql`). Then `ApplyColumnTypes` sets the type
of each channel that reads one of these columns:

| SQL type | Vega-Lite type |
|----------|----------------|
| `VARCHAR`, `BOOLEAN`, `ENUM`, `UUID` | nominal |
| `DATE`, `TIMESTAMP` in every precision, `TIMESTAMPTZ` | temporal |
| any other type | no change |

A number is in the last row, so a numeric column keeps the default of its
channel. A `TIME` is there too: Vega-Lite reads a temporal value as a date, and
a time of day has none.

### Only a channel that is quantitative so far

A type that a mark chose for another reason stays: the ordinal `x` of a bar,
the ordinal `x` and `y` of a heatmap, the nominal `column` of a violin. A
channel with `"bin":true` stays too, because Vega-Lite bins numbers. This is why
the pass replaces `quantitative` only and never writes it.

A numeric column on `color` therefore stays nominal, as before. Changing that
would turn the legend of every chart that colors by an integer code into a
gradient. It is not part of this fix.

### Order of the passes

`ApplyColumnTypes`, then `ApplyTypeOverrides`, then `ApplyScales`. So a `:type`
suffix decides before the column does, and so do `VIA` and `BINNED`, which make
their channel quantitative. All three passes need the channel blocks to be flat,
and `ApplyScales` is the one that nests objects into them.

### The layer SQL, not the projection

The fields of a spec are columns of the layer SQL. For most marks this is the
projection (`SELECT g AS x, val AS y FROM t`), but a bar sums `y`, `STAT summary`
averages it, and a custom mark can return any columns. Binding the layer SQL
reads the type of what the client will hand to Vega. Layers often share their
SQL, so each distinct text is bound once per statement.

### How the bind runs

The plan function of a parser extension runs inside the statement, with the
lock of the connection held. Two usual ways to describe a query do not work
there:

- `ClientContext::Prepare` takes the same lock again.
- A second `Connection` does not see the temporary tables of the first, nor the
  tables that the open transaction created.

So the text is parsed with `Parser` and bound with `Binder::CreateBinder(context)`
on the context of the statement. This reads no rows. A table function is bound,
which means that `read_csv` opens its file to find the columns.

The parser needs the options of the connection. On the 1.x lines
`ClientContext::GetParserOptions()` returns them. On DuckDB 2.0 that function is
private and `Parser` has a constructor that takes the context. This is the one
line that differs between the lines.

### When the bind fails

Before this fix `VISUALIZE` never looked at its source. It returned a spec for a
table that did not exist, and the error came when the client ran the layer SQL.
That stays so: when the layer SQL does not parse or does not bind, the channels
keep their defaults and the statement returns its spec. Four kinds of error are
passed on, because they are not about the user's SQL: an internal error, a
fatal error, a cancelled query and a lack of memory.

## Checked in Vega

Each statement was run in our shell, once as it is and once with `:quantitative`
on the channel, which is the spec from before the fix. The rows of the layer
SQL were read as JSON and handed to Vega 5.33.1 through Vega-Lite 5.23.0. The
count is the marks with a finite position.

| chart | before | now |
|-------|--------|-----|
| boxplot, text on `x` (the report) | 0 | 8 of 8 |
| boxplot, text on `y` | 0 | 8 of 8 |
| point, `BOOLEAN` on `x` | 8 of 8, on a number axis from 0 to 1 | 8 of 8, two categories |
| line, `DATE` on `x` | 0 of 8 | 8 of 8 |
| point, `DATE` on `x` | 0 | 8 of 8 |
| point, text on `size` | 0 | 8 of 8 |
| heatmap, text on `color` | 0 | 8 of 8 |
| errorbar, text on `x` | 0 | 8 of 8 |
| errorband, `DATE` on `x` | 0 of 8 | 8 of 8 |
| rule, `DATE` on `x` | 0 | 8 of 8 |

## Open: a fit over a date column when the rows carry text

Vega-Lite converts a temporal field itself, from text, from a date or from
milliseconds. It does not do so for a field that a transform produces. The `x`
of a `regression` and of `STAT smooth` is such a field, so the fit runs on the
text and finds no numbers.

| rows carry | regression and loess, `x` quantitative (before) | `x` temporal (now) | temporal and a parse entry |
|------------|------------------------------------------------|--------------------|----------------------------|
| text | nothing drawn | nothing drawn | drawn, date axis |
| dates | drawn, axis in milliseconds | drawn, date axis | drawn, date axis |
| milliseconds | drawn, axis in milliseconds | drawn, date axis | drawn, date axis |

The parse entry is `"format":{"parse":{"x":"date"}}` in the data block of the
layer. It makes the first row work and changes nothing in the others. It is not
part of this fix: it changes the data block, not a channel.

## The browser build

A loadable extension in the browser imports DuckDB's functions from the main
module of duckdb-wasm. A function that the main module does not export fails at
the call with `t is not a function`, although the build succeeds
(`2026-06-duckdb-version-must-match-duckdb-wasm.md`). This fix calls `Parser`
and `Binder` for the first time. The probe `visualize-column-types` in
`scripts/wasm-verify` runs a boxplot by a text column and checks that `x` is
nominal. It passes in duckdb-wasm 1.32.0, so the bind runs there and does not
fall back to the defaults.
