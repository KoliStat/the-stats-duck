# `VISUALIZE` — grammar-of-graphics charts in SQL

`VISUALIZE` is a SQL dialect (a grammar-of-graphics parser extension shipped in
`stats_duck`) that turns a query into a chart. It does **not** draw anything
itself — it returns a complete [Vega-Lite v6](https://vega.github.io/vega-lite/)
JSON spec plus the SQL needed to feed it. Your client runs the SQL and hands the
rows to `vega-embed`.

> **See also** [posit-dev/ggsql-duckdb](https://github.com/posit-dev/ggsql-duckdb),
> the dedicated grammar-of-graphics DuckDB extension from the ggplot2 team that
> inspired this syntax. `stats_duck`'s `VISUALIZE` is not a reimplementation of
> ggsql. It is a WebAssembly-friendly built-in with the fixed set of marks and
> clauses documented below, for plotting stats output inline. Since 0.10 its
> syntax converges on ggsql's where the two overlap. The remaining gap is
> tracked in issue #58. For the full grammar of graphics, use ggsql.

```
VISUALIZE <expr> AS <aesthetic> [, …] FROM <table> DRAW <mark> [clauses…]
```

The keyword is also accepted as `VISUALISE`, the spelling upstream ggsql
documents; both spellings produce the same result.

Every `VISUALIZE` returns **one row, two columns**:

| column | type | what it is |
|--------|------|------------|
| `spec` | `VARCHAR` | a full Vega-Lite v6 JSON spec |
| `layer_sqls` | `MAP(VARCHAR, VARCHAR)` | one SQL string per named layer (`layer_0`, `layer_1`, …) |

The client renders it by running each layer's SQL and passing the results to
vega-embed through its `datasets` API (the spec references them by name).

The spec names the Vega-Lite v6 schema. Vega-Lite 6 and Vega-Lite 5 both draw
it, and they draw the same marks. Two things differ on Vega-Lite 5. vega-embed
logs one warning for each chart, because the major version in the schema
address is not its own. And an axis that is not discrete is 200 pixels long by
default, where Vega-Lite 6 makes it 300. The spec sets no size.

> A statement that doesn't start with `VISUALIZE` or `VISUALISE` (or `WITH …`
> followed by one of them) is handled by DuckDB's normal SQL parser, untouched.

---

## Setup

Every example below runs against this table:

```sql
CREATE TABLE penguins AS SELECT * FROM (VALUES
  ('Adelie',    'male',   2007, 39.1, 18.7, 181, 3750),
  ('Adelie',    'female', 2007, 39.5, 17.4, 186, 3800),
  ('Adelie',    'female', 2008, 40.3, 18.0, 195, 3250),
  ('Adelie',    'male',   2009, 41.1, 19.0, 192, 4050),
  ('Chinstrap', 'female', 2007, 46.5, 17.9, 192, 3500),
  ('Chinstrap', 'male',   2008, 50.0, 19.5, 196, 3900),
  ('Chinstrap', 'female', 2009, 45.4, 18.7, 188, 3525),
  ('Gentoo',    'male',   2007, 46.1, 13.2, 211, 4500),
  ('Gentoo',    'female', 2008, 46.5, 14.8, 217, 5200),
  ('Gentoo',    'male',   2009, 49.0, 16.3, 220, 5950),
  ('Gentoo',    'female', 2009, 48.7, 14.1, 210, 4875)
) AS t(species, sex, year, bill_len, bill_dep, flipper_len, body_mass);
```

---

## 1. Your first chart

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point;
```

A scatter plot. You map columns (or expressions) to **aesthetics** with `AS`, name
the data with `FROM`, and pick a **mark** with `DRAW`.

---

## 2. Aesthetics

Aesthetics are the visual channels a column drives:

```sql
VISUALIZE bill_len AS x, bill_dep AS y, species AS color FROM penguins DRAW point;
```

The full channel set: `x`, `y`, `color`, `fill`, `stroke`, `shape`, `size`,
`opacity`, `tooltip`, `text`, `x2`, `y2`, `linewidth`, `linetype`. Unknown
channels are silently dropped. `linewidth` and `linetype` are upstream ggsql's
names for the stroke width and the dash pattern. The spec carries them as
Vega-Lite's `strokeWidth` and `strokeDash` channels; the layer SQL keeps our
name for the field.

Upstream ggsql's channel names are accepted as aliases: `colour` for `color`,
`label` for `text`, `xmin` and `xmax` for `x` and `x2`, `ymin` and `ymax` for
`y` and `y2`, `xend` and `yend` for `x2` and `y2`. The alias is resolved when
the statement is parsed. The layer SQL and the spec carry our name, and a
`:type` suffix or a `SCALE` clause on the alias applies to our channel.

### Channel types

Each channel has a Vega-Lite type. The defaults:

| channels | default type |
|----------|--------------|
| `x`, `y`, `x2`, `y2`, `size`, `opacity`, `linewidth` | quantitative |
| `color`, `fill`, `stroke`, `shape`, `tooltip`, `text`, `linetype` | nominal |

A channel that is quantitative by default follows the SQL type of its column:

| SQL type of the column | type of the channel |
|------------------------|---------------------|
| a number | quantitative |
| `VARCHAR`, `BOOLEAN`, `ENUM`, `UUID` | nominal |
| `DATE`, `TIMESTAMP`, `TIMESTAMPTZ` | temporal |
| any other type, such as `TIME` | quantitative |

So a text column on `x` gives one position per value, and a date column gives a
time axis:

```sql
VISUALIZE species AS x, body_mass AS y FROM penguins DRAW boxplot;   -- x is nominal
VISUALIZE make_date(year, 1, 1) AS x, body_mass AS y FROM penguins DRAW point;   -- x is temporal
```

Before 0.10 such a channel was quantitative whatever the column was. A text
column has no numeric extent, so the chart came out empty.

Three rules limit this:

- A type that a mark chooses stays. The `x` of a `bar` is ordinal. The `x` and
  `y` of a `heatmap` are ordinal. The `color` of a `heatmap` is quantitative,
  and it follows its column like the channels of the first table.
- A binned channel stays quantitative, because Vega-Lite bins numbers. This is
  the `x` of a `histogram` and a channel with `SCALE BINNED`.
- A channel that is nominal by default stays nominal. A number on `color`
  gives one color per value. Write `:quantitative` for a gradient.

To read the types, `VISUALIZE` binds each layer SQL once, on the connection of
the statement. It reads no rows. For a table this costs nothing. For a file
source such as `read_csv` it opens the file to read its columns. When the layer
SQL does not bind, for example because the table does not exist yet, the
channels keep their defaults and the statement still returns its spec. The
error comes when the client runs the layer SQL.

Vega-Lite converts a temporal column itself when the rows carry text
(`"2024-01-31"`), dates or milliseconds. One case is an exception: a
`regression` or a `STAT smooth` over a date column fits nothing when the rows
carry text, because the fit runs before the conversion. Pass dates or numbers
for such a layer.

### Type overrides

Force a type by appending `:type`. It decides before the column does. It is
handy when an integer should be treated as a category:

```sql
VISUALIZE bill_len AS x, bill_dep AS y, year AS color:ordinal FROM penguins DRAW point;
```

Valid types: `:quantitative`, `:ordinal`, `:nominal`, `:temporal`.

---

## 3. Marks

`DRAW <mark>` chooses the geometry. The 17 built-in marks and the aesthetics they
require:

| mark | requires | use |
|------|----------|-----|
| `point` | x, y | scatter |
| `line` | x, y | trend / series (sorted by x) |
| `path` | x, y | connected points in data order |
| `area` | x, y | filled line |
| `bar` | x, y | categorical magnitudes |
| `histogram` | x | distribution of one column (auto-binned) |
| `tick` | — | 1-D strip of marks |
| `rule` | — | reference line (map only `x` **or** only `y`) |
| `segment` | x, y, x2, y2 | one straight line per row, from (x, y) to (x2, y2) |
| `text` | x, y, text | data labels |
| `boxplot` | x, y | distribution summary per category |
| `violin` | x, y | density per category (vertical violins) |
| `density` | x | smooth KDE curve |
| `errorbar` | x, y, y2 | interval whiskers (y…y2) |
| `errorband` | x, y, y2 | shaded interval band |
| `heatmap` | x, y, color or fill | matrix of a value over two categories |
| `regression` | x, y | server-side linear fit |

Upstream ggsql's mark names are accepted as aliases: `range` for `errorbar`,
`ribbon` for `errorband`, `tile` for `heatmap`, and `smooth` for
`line STAT smooth`. `DRAW smooth` takes no `STAT` clause of its own. Error
messages name our mark, so `DRAW range` without `x` reports `errorbar`.

### Points, lines, paths, areas

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW line;
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW area;
```

`line` and `area` wrap their layer SQL in `ORDER BY x`, so the line runs from
left to right.

`path` connects the rows in the order they come from the query instead. Use it
for a trajectory or a connected scatterplot, and sort the source in a CTE when
the table order is not the order you want. One path is drawn per `color` value:

```sql
WITH steps AS (SELECT * FROM track ORDER BY t)
VISUALIZE lon AS x, lat AS y, trip AS color FROM steps DRAW path;
```

The spec is a Vega-Lite `line` whose `order` channel keeps the data order, and
the layer SQL is the plain projection.

### Bars and histograms

```sql
VISUALIZE species AS x, body_mass AS y FROM penguins DRAW bar;
VISUALIZE body_mass AS x FROM penguins DRAW histogram;
```

`histogram` needs only `x`; Vega-Lite bins it.

### Distributions: boxplot, violin, density

```sql
VISUALIZE species AS x, body_mass AS y FROM penguins DRAW boxplot;
VISUALIZE species AS x, body_mass AS y FROM penguins DRAW violin;
VISUALIZE body_mass AS x FROM penguins DRAW density;
```

`violin` lays out one vertical violin per category of `x` using Vega-Lite's
`column` facet (it composes with `FACET BY … ROWS` but conflicts with
`FACET BY … COLS`). The header above the violins takes the `x` expression as
its title: `species` in the example above. `SCALE x LABEL '<text>'` gives it
another title. The other `SCALE x` options have no effect on a violin,
because its `x` is a header and not an axis.

`density` runs a KDE on `x`, grouped by `color` if mapped:

```sql
VISUALIZE bill_len AS x, species AS color FROM penguins DRAW density;
```

### Intervals: errorbar, errorband, rule, tick, segment

`errorbar` / `errorband` draw an interval from `y` to `y2`. Build the bounds with
a CTE (see §9):

```sql
WITH s AS (
  SELECT species, min(bill_len) AS lo, max(bill_len) AS hi FROM penguins GROUP BY species
)
VISUALIZE species AS x, lo AS y, hi AS y2 FROM s DRAW errorbar;
```

`rule` is a reference line — map only `x` for a vertical rule, only `y` for a
horizontal one; `tick` is a 1-D strip:

```sql
VISUALIZE 18 AS y FROM penguins DRAW rule;
VISUALIZE bill_len AS x FROM penguins DRAW tick;
```

`segment` draws one straight line per row from (`x`, `y`) to (`x2`, `y2`) and
requires all four channels. Upstream's `xend` and `yend` are aliases of `x2`
and `y2`. `rule` accepts the same four channels but does not require them:

```sql
VISUALIZE x0 AS x, y0 AS y, x1 AS xend, y1 AS yend, kind AS color FROM edges DRAW segment;
```

### Line width and dash pattern

`linewidth` drives the stroke width and `linetype` the dash pattern, one value
per row, under upstream ggsql's names. The spec carries them as the Vega-Lite
`strokeWidth` (quantitative by default) and `strokeDash` (nominal by default)
channels, so a legend shows one dash pattern per group:

```sql
VISUALIZE bill_len AS x, bill_dep AS y, species AS color, species AS linetype FROM penguins DRAW line;
VISUALIZE bill_len AS x, bill_dep AS y, body_mass AS linewidth FROM penguins DRAW line;
```

Every mark that takes the optional channels takes these two. Vega-Lite's
composite marks (`boxplot`, `errorbar`, `errorband`) document only `color`,
`opacity` and, for `boxplot`, `size`, so a width or dash pattern on them has no
documented effect. A `:type` suffix and a `SCALE linewidth ...` clause apply as
on any other channel.

### Text labels

```sql
VISUALIZE bill_len AS x, bill_dep AS y, species AS text FROM penguins DRAW text;
```

### Heatmap

A `rect` mark with categorical `x`/`y` and a quantitative value on `color` or
`fill`. Use it for contingency tables and correlation matrices:

```sql
VISUALIZE species AS x, sex AS y, body_mass AS color FROM penguins DRAW heatmap;
VISUALISE species AS x, sex AS y, body_mass AS fill FROM penguins DRAW tile;
```

### Regression

A server-side linear fit of `y ~ x` (grouped by `color` if mapped). Overlay it on
a scatter:

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point DRAW regression;
```

---

## 4. Layers

Repeat `DRAW` to stack marks. Each becomes its own Vega-Lite layer with its own
`layer_sqls` entry:

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point DRAW line;
```

---

## 5. Statistical transforms — `STAT`

Append `STAT` to a layer to transform it before drawing:

| `STAT` | effect |
|--------|--------|
| `identity` | no-op (the default) |
| `smooth` | LOESS fit (Vega-Lite `loess`), grouped by `color` |
| `summary` | rewrites the layer SQL to `AVG(y) GROUP BY x [, color, facets]` — collapse to per-group means |

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point DRAW line STAT smooth;
VISUALIZE bill_len AS x, bill_dep AS y, species AS color FROM penguins DRAW line STAT summary;
```

`smooth` is the idiomatic scatter-with-trend overlay (`DRAW point DRAW line STAT smooth`).

---

## 6. Facets — small multiples

Split into panels by a column. `ROWS` / `COLS` pick the direction (default
`COLS`-like single channel):

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point FACET BY species ROWS;
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point FACET BY species COLS;
```

A **2-D facet grid** — rows × columns — by giving two expressions:

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point FACET BY species, sex;
```

Each header takes its facet expression as the title: `species` over the rows
and `sex` over the columns in this example. An expression such as
`FACET BY upper(species)` is written as it stands in the statement.
`SCALE facet LABEL '<text>'` gives the header another title. The second
expression of a grid is `facet2`:

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point
FACET BY species, sex SCALE facet LABEL 'Species' SCALE facet2 LABEL 'Sex';
```

---

## 7. Scales & axes — `SCALE`

`SCALE <channel> <option…>` tunes a channel's scale or axis. Options:

| option | effect |
|--------|--------|
| `TO <scheme>` | color scheme (`viridis`, `accent`, …) |
| `ZERO true\|false` | include / exclude zero on a quantitative scale |
| `DOMAIN <lo> <hi>` | fixed numeric domain |
| `LABEL '<text>'` | axis title; for the `x` of a violin and for `facet` and `facet2`, the header title |
| `VIA <transform>` | transform the scale (table below) |
| `SETTING reverse => true\|false` | reverse the direction of the scale |

`SETTING` takes upstream ggsql's `name => value` form. Separate several
settings with commas. `reverse` is the only setting so far, and any other name
is an error. You may write `=>` with or without spaces around it.

| `VIA` | Vega-Lite scale |
|-------|-----------------|
| `linear` | none: a quantitative channel is linear by default |
| `log`, `log2`, `ln` | `log` with base 10, 2 and e |
| `sqrt` | `sqrt` |
| `square` | `pow` with exponent 2 |
| `asinh`, `pseudo_log`, `pseudo_log2`, `pseudo_ln` | `symlog` |

- The curve of `symlog` is close to upstream's but not the same.
- Upstream's `exp`, `exp2`, `exp10`, `integer`, `date`, `datetime` and `time` are not supported yet.
- `VIA` makes the channel quantitative, because Vega-Lite applies a
  continuous scale only to a quantitative channel. A `:type` suffix on the
  mapping takes precedence.
- `linear` is no transformation, so it writes no scale type. A chart with a
  quantitative channel stays as it is, also a binned one.
- When a channel has several `VIA`, the last one decides.
- `shape`, `linetype`, `text` and `tooltip` take no `VIA`.

`VIA` changes only the Vega-Lite scale that draws the values. Marks that
compute something from the data compute it on the untransformed values:
density, violin, regression, the smooth and summary stats, bar sums and
boxplot whiskers. ggplot2 computes these on the transformed values. To get
that result here, transform the column in the mapping (`log10(body_mass) AS
x`).

**Stack multiple options** on one `SCALE`, or repeat `SCALE <channel>` — they
merge into one scale/axis block either way:

```sql
VISUALIZE bill_len AS x, bill_dep AS y, species AS color
FROM penguins
DRAW point
SCALE color TO viridis
SCALE x LABEL 'Bill length (mm)' ZERO false
SCALE y ZERO false;
```

**`SCALE BINNED <channel>`** sets Vega-Lite's `"bin": true` on the channel.
It needs no further option, and it takes the others
(`SCALE BINNED color TO viridis`). Like `VIA`, it makes the channel
quantitative unless the mapping gives a type. A histogram bins its `x`
already, so `SCALE BINNED x` adds nothing there.

Vega-Lite makes bins of equal width in the data's own units. So a binned
channel takes no `VIA` other than `linear`, and neither does a histogram's
`x`. To bin on a log scale, transform the column in the mapping
(`log10(body_mass) AS x`). Upstream's other scale types (`CONTINUOUS`,
`DISCRETE`, `ORDINAL`, `IDENTITY`) are not supported yet.

`SCALE` on an unmapped channel is a silent no-op.

---

## 8. Titles

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins
DRAW point
TITLE 'Bill dimensions' SUBTITLE 'Source: Palmer Station LTER';
```

Single-quote escapes work the SQL way (`'Bill''s mom'` → `Bill's mom`).

---

## 9. CTEs — `WITH`

A leading `WITH` is supported and scoped to each layer's SQL, so it composes with
wrapping marks (`line`, `area`, `errorband`, `regression`, …):

```sql
WITH heavy AS (SELECT * FROM penguins WHERE body_mass > 4000)
VISUALIZE bill_len AS x, bill_dep AS y, species AS color FROM heavy DRAW point;
```

---

## 10. SQL expressions in mappings

Any aesthetic can be an expression — it rides through to the layer SQL verbatim
(parens, function calls, and subqueries are tokenized correctly):

```sql
VISUALIZE bill_len * 2 AS x, log(body_mass) AS y FROM penguins DRAW point;
VISUALIZE bill_len AS x, (SELECT avg(bill_dep) FROM penguins) AS y FROM penguins DRAW rule;
```

---

## 11. Comments

SQL comments may appear anywhere in a `VISUALIZE` statement — `--` to end of
line, and `/* … */`. They're skipped like whitespace (and never mistaken for
comments inside a string literal):

```sql
VISUALIZE
  bill_len AS x        -- horizontal axis
  , bill_dep AS y      /* vertical axis */
FROM penguins
DRAW point;
```

---

## 12. Custom marks

Each mark is a scalar function named `visualize_mark_v1_<name>`, discovered through
DuckDB's catalog. Other extensions can register their own marks the same way —
no change to `stats_duck` needed. Introspect a mark's contract:

```sql
SELECT visualize_mark_v1_violin();   -- {"name":"violin","required_aesthetics":["x","y"]}
```

List everything available:

```sql
SELECT function_name FROM duckdb_functions()
WHERE function_name LIKE 'visualize_mark_v1_%' ORDER BY 1;
```

The rule of [channel types](#channel-types) holds for a custom mark too. A
channel that the mark writes as quantitative follows the column that the
mark's layer SQL returns under the name of the field.

---

## Grammar reference

```
[WITH [RECURSIVE] <cte> AS (...) [, <cte> AS (...)]*]
VISUALIZE <expr> AS <aesthetic> [: <type>] (, <expr> AS <aesthetic> ...)
FROM <table>
DRAW <mark> [STAT <identity|smooth|summary>] (DRAW <mark> [STAT ...])*
[FACET BY <expr> [ROWS | COLS] | FACET BY <row_expr>, <col_expr>]
[SCALE [BINNED] <channel> {TO <scheme> | ZERO true|false | DOMAIN <lo> <hi> | LABEL '<text>'
                         | VIA <transform> | SETTING reverse => true|false}*]*
[TITLE '<text>' [SUBTITLE '<text>']]
```

- **Channels:** `x`, `y`, `color`, `fill`, `stroke`, `shape`, `size`, `opacity`,
  `tooltip`, `text`, `x2`, `y2`, `linewidth`, `linetype`. Aliases: `colour`,
  `label`, `xmin`, `xmax`, `ymin`, `ymax`, `xend`, `yend`.
- **Types:** `:quantitative`, `:ordinal`, `:nominal`, `:temporal`.
- **Marks:** `point`, `line`, `path`, `bar`, `histogram`, `text`, `area`, `rule`,
  `segment`, `tick`, `errorbar`, `errorband`, `boxplot`, `violin`, `heatmap`,
  `density`, `regression`. Aliases: `range`, `ribbon`, `tile`, `smooth`.
- **SCALE:** without `BINNED`, a `SCALE` needs at least one option.
- **Comments:** `--` and `/* … */` anywhere outside string literals.
