# The Vega-Lite v6 schema address, and what a check of the specs found (#40)

Date: 2026-12-11. Branch `feat/40-vega-lite-v6-schema`.

## What changed

Every spec starts with `"$schema"`. The value was
`https://vega.github.io/schema/vega-lite/v5.json`. It is now `.../v6.json`.
`src/ggsql.cpp` wrote the address at two sites. It now writes it from one
constant, `kSpecOpen`.

Nothing else in a spec changes.

## What the address does

A client reads the address to tell a Vega-Lite spec from a Vega spec.
vega-embed also compares the major version in it with the Vega-Lite it runs.
The rule is the same in vega-embed 6.29.0 and 7.1.0 (`src/embed.ts`):

```ts
if (!satisfies(VERSION[mode], `^${parsed.version.slice(1)}`)) {
  // "The input spec uses Vega-Lite v5, but the current version of Vega-Lite is v6.4.3."
}
```

It is a warning. The chart is drawn after it.

So one address cannot be right for both majors. Before this change a client
on Vega-Lite 6 got the warning for each chart. Now a client on Vega-Lite 5
gets it. Vega-Lite 6.0.0 is from 2025-03-28 and 5.23.0, the last v5, is from
2024-12-10.

The Vega-Lite compiler does not look at the address. The 134 specs of the
check below compile with the same warnings whether they carry v5 or v6.

## Vega-Lite 5 against Vega-Lite 6

The release notes of 6.0.0 mark three changes as breaking: the package is
ESM only, the default size of a continuous axis changed, and it needs Vega 6.
None of them is a change to the spec format.

Measured with Vega-Lite 5.23.0 on Vega 5.33.1 and Vega-Lite 6.5.0 on Vega
6.4.2:

| Check | Vega-Lite 5 | Vega-Lite 6 |
| --- | --- | --- |
| The 134 distinct specs that `test/sql` expects: valid against the JSON schema | 122 | 122, the same specs |
| The same 134: compiled without an error | 134 | 134 |
| The same 134: specs with a compiler warning | 8 | 8, the same warnings |
| The 34 chart statements of `docs/visualize.md` that run on its table: every mark at a finite position | 34 | 34 |
| The same 34: count of marks | | equal for all 34 |

The compiled Vega specs differ in three ways:

- the `$schema` of the Vega spec (v5, v6);
- the default length of an axis that is not discrete: 200 pixels in v5, 300 in
  v6. A facet cell follows the same rule. We write no `width` and no `height`,
  so a chart is larger on Vega-Lite 6;
- the text of the ARIA description and of the tooltip expressions. Version 6
  joins the items of an array value. For a single value the text is the same.

## How the check works

Three parts, in one Node script:

1. Read every line of `test/sql/*.test` that starts with `{"$schema":`. Take
   the JSON up to the tab. That gives 235 expected specs, 134 of them
   distinct. Validate each against `build/vega-lite-schema.json` of both
   packages with Ajv.
2. Compile each of the 134 with both versions. Collect the warnings through
   the `logger` option. Compare the two Vega specs.
3. Read every statement in a `sql` block of `docs/visualize.md`. Run the ones
   that are not charts as setup. For each chart statement, run it in our
   shell, run each SQL of `layer_sqls`, pass the rows to a headless
   `vega.View`, and count the items of the data marks.

The shell prints the `MAP` of `layer_sqls` as text. A value is quoted only
when it holds a comma or a quote, so a reader of that text must accept both
forms: `{layer_0='SELECT a, b FROM t', layer_1=SELECT a FROM t}`.

The scripts are not in the repository. No test in the repository draws a
spec, so the faults below were not seen before.

## Found on the way

All of these are the same under Vega-Lite 5 and 6. None is fixed here.

### A facet over two or more layers draws nothing

```sql
VISUALIZE bill_len AS x, bill_dep AS y FROM penguins DRAW point DRAW line FACET BY species;
```

| Statement | Facet cells | Items of the data marks |
| --- | --- | --- |
| `DRAW point FACET BY species` | 3 | 11 |
| `DRAW point DRAW line FACET BY species` | 0 | 0 |

There is no warning. The cause is in the shape of the spec. With one layer
the spec has `data` at the top level, and the facet splits that data. With
two layers each layer has its own `data`, and the top level has none:

```json
{"facet":{"field":"facet","type":"nominal"},
 "spec":{"layer":[{"data":{"name":"layer_0"},"mark":"point", ...},
                  {"data":{"name":"layer_1"},"mark":"line", ...}]}}
```

Vega-Lite then facets an empty data set named `source`. The JSON schema
rejects the shape too: a top-level facet spec requires `data`.
`test/sql/ggsql_visualize_facet.test` and `ggsql_visualize_facet_2d.test`
expect this shape, so the tests pass.

A fix needs one data set for the facet. The layers have different SQL (a
line layer is sorted, a statistic layer is aggregated), so this is a design
question and not a small change.

### `x2` and `y2` carry a type

The generic channel table writes `"x2":{"field":"x2","type":"quantitative"}`.
The schema allows no `type` on a secondary channel, which takes the type of
`x` or `y`. The compiler accepts the member without a warning. Six expected
specs have it: five in `ggsql_visualize_aliases.test` and one in
`ggsql_visualize_path_segment.test`.

### `"order":{"value":null}` on a path

The `path` mark writes this to keep the rows in the order of the query. The
schema rejects it, because `value` must be a number or an expression. But the
schema's own description of `order` recommends it: "Setting `order` to
`{"value": null}` makes the line marks use the original order in the data
sources." This is a fault of the schema, not of our spec. Four expected specs
have it.

### Two tutorial examples do not run

`docs/visualize.md` says that every example runs against the `penguins`
table. The `path` example reads a table `track` and the `segment` example
reads a table `edges`. The tutorial creates neither.

### Compiler warnings

Eight of the 134 expected specs make the compiler warn. In each case
Vega-Lite drops a part of what the statement asks for:

| Test line | Statement | Warning |
| --- | --- | --- |
| `ggsql_visualize_aesthetics.test:21` | `color`, `fill` and `stroke` on one point mark | Dropping color encoding as the plot also has fill and stroke. |
| `ggsql_visualize_text.test:33`, `:39` | `label AS text` with `DRAW point` | text dropped as it is incompatible with "point". |
| `ggsql_visualize_scale_reverse_via_binned.test:154` | `SCALE y VIA log ZERO false` | y-scale's "zero" is dropped as it does not work with log scale. |
| `ggsql_visualize_scale_reverse_via_binned.test:166` | `color:nominal` with `SCALE color VIA log` | FieldDef does not work with "log" scale. We are using "ordinal" scale instead. |
| `ggsql_visualize_scale_reverse_via_binned.test:312` | a text column on `color` with `SCALE color ZERO false` | color-scale's "zero" is dropped as it does not work with ordinal scale. |
| `ggsql_visualize_column_types.test:101`, `:106` | a text column on `size` or `linewidth` | Channel size should not be used with an unsorted discrete field. (`strokeWidth` for `linewidth`.) |

The comment above `ggsql_visualize_text.test:33` says that `text` on a point
is useful for a tooltip. Vega-Lite drops the channel, so it has no effect
there.
