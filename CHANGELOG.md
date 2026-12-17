# Changelog

All notable changes to **The Stats Duck** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The extension installs and loads in DuckDB under the technical name `stats_duck` —
that name is preserved across releases for backward compatibility.

## [Unreleased]

### Added

- **`VISUALISE` is accepted as a spelling of `VISUALIZE`** (#84). Upstream
  ggsql accepts both spellings. This is the first item of the 0.10 VISUALIZE
  block. That block converges on ggsql's syntax (#58). The new
  `test/sql/ggsql_compat_upstream.test` holds the example statements of the
  ggsql.org pages. The bundled `ggsql:` data sources are replaced by tables.
  A statement counts as passing when it parses and produces a spec. The
  pending statements are kept as expected errors. The file therefore fails
  the day a feature makes one of them pass, and that statement is then
  moved up. The grammar's error messages name the spelling the user wrote.
- **Upstream ggsql's channel and mark names are accepted as aliases** (#88,
  Tier 1 of #58). Channels: `colour` for `color`, `label` for `text`, `xmin`
  and `xmax` for `x` and `x2`, `ymin` and `ymax` for `y` and `y2`, `xend` and
  `yend` for `x2` and `y2`. Marks: `range` for `errorbar`, `ribbon` for
  `errorband`, `tile` for `heatmap`, `smooth` for `line STAT smooth`. An alias
  is resolved when the statement is parsed, so the layer SQL and the spec
  carry our name. A `:type` suffix or a `SCALE` clause on the alias applies
  to our channel. The heatmap mark takes `fill` as its value channel next to
  `color`, because upstream's `tile` maps the value to `fill`. Before this
  change `colour` was dropped without an error. Four more statements of
  `test/sql/ggsql_compat_upstream.test` pass: 11 of 55.
- **The `path` and `segment` marks** (#90, Tier 1 of #58). `path` connects the
  rows in the order they come from the query, where `line` sorts them by `x`.
  It is a Vega-Lite `line` mark whose `order` channel keeps the data order, and
  its layer SQL is the plain projection, so an `ORDER BY` in a CTE decides the
  order. `segment` draws one straight line per row from (`x`, `y`) to (`x2`,
  `y2`) as a Vega-Lite `rule` mark and requires all four channels. `rule` keeps
  accepting any subset of them. Both names and meanings are upstream ggsql's.
- **The `linewidth` and `linetype` channels** (#94, Tier 1 of #58). `AS
  linewidth` drives the stroke width and `AS linetype` the dash pattern, one
  value per row, under upstream ggsql's names. The spec carries them as the
  Vega-Lite `strokeWidth` (quantitative by default) and `strokeDash` (nominal
  by default) channels. The layer SQL keeps our name for the field, so a
  `:type` suffix and a `SCALE linewidth ...` clause apply as on any other
  channel. Every mark that takes the optional channels takes these two. Before
  this change both names were dropped without an error.
- **`SCALE ... SETTING reverse => true`, `SCALE ... VIA <transform>` and
  `SCALE BINNED <channel>`** (#98, Tier 1 item 6 of #58). The three follow
  upstream ggsql's syntax. `SETTING` takes the `name => value` form, and
  `reverse` is its only setting so far. `reverse` sets the scale's
  `reverse` property. `VIA` maps upstream's transform names to Vega-Lite
  scale types. `linear` writes no scale type: a quantitative channel is
  linear by default, and a binned color keeps one color per bin. `log`,
  `log2` and `ln` give a log scale with base 10, 2 and e. `sqrt` gives a square-root scale.
  `square` gives a power scale with exponent 2. `asinh` and the three
  `pseudo_log` names give `symlog`. `BINNED` sets `"bin": true` on the
  channel and needs no further option. `VIA` and `BINNED` make the channel
  quantitative unless its mapping carries a `:type` suffix. Vega-Lite drops
  a continuous scale on a nominal channel. The last `VIA` of a channel
  decides. `shape`, `linetype`, `text` and `tooltip` take no `VIA`. Vega-Lite bins in the data's own units. So a
  binned channel takes no transform other than `linear`, and neither does
  a histogram's `x`. `VIA` changes only the scale: density, violin,
  regression and stat layers still compute on the untransformed values.
  One more statement of `test/sql/ggsql_compat_upstream.test` passes: 12
  of 55.

### Changed

- **`VISUALIZE` names the Vega-Lite v6 schema** (#40). The `$schema` member of
  a spec was `https://vega.github.io/schema/vega-lite/v5.json`. It is now
  `.../v6.json`. Nothing else in a spec changes. A client on Vega-Lite 6 no
  longer gets the vega-embed warning "The input spec uses Vega-Lite v5, but
  the current version of Vega-Lite is v6". A client on Vega-Lite 5 now gets
  that warning the other way round, once for each chart, and its charts are
  drawn as before. Checked with Vega-Lite 5.23.0 on Vega 5.33.1 and Vega-Lite
  6.5.0 on Vega 6.4.2: the 134 distinct specs that the tests expect compile in
  both with the same warnings, and the 34 chart statements of
  `docs/visualize.md` that run on its table draw the same count of marks in
  both. Vega-Lite 6 makes an axis that is not discrete 300 pixels long by
  default, where Vega-Lite 5 makes it 200. That comes with the library and not
  with the spec, which sets no size.
- **ReadStat is updated from February to November 2026** (#111, `05cadd8` to
  `0fc1b47`). Rows that were deleted in SAS are no longer returned: SAS marks a
  deleted row and leaves its bytes in the file. Long strings in Stata files that
  were NULL have their text, and blanks at the end of a Stata string are kept.
  A string in a SAV file that has no continuation records is read whole. It was
  cut to 8 bytes, and the columns after it held wrong values.
  `read_stat_metadata` shows the format of a SAS column with its width,
  `MMDDYY10.` instead of `MMDDYY`. 739 public files were read with 0.9.1 and with
  this version. 704 give the same columns, rows and values. 14 differ, all for
  the reasons given here. 5 could not be read before. 16 cannot be read by
  either. `scripts/readstat-check` holds the scripts.
- **`read_stat` fails on a file that it cannot read to its end** (#107). It used
  to return the rows before the error and no message. A SAV file cut to 60% of
  its bytes gave 1,793 of 3,000 rows. A wrong `encoding` ended the table at the
  first string that it could not convert. The last row was wrong as well: the
  cells after the error held values of another row. The new parameter
  `ignore_errors := true` returns the complete rows before the error. Three more
  cases are errors now. An XPT file that ends inside a row or inside an 80-byte
  record: ReadStat reports success for it. A failed read: a SAS7BDAT file
  returned repeated rows after one. A file whose columns changed between
  `PREPARE` and `EXECUTE`: the values of a lost column came from unwritten
  memory. Out of Memory was an error before, and it no longer leaks ReadStat's
  buffers. Public test files were read before and after the change: all 712
  readable ones give the same rows and values. They were then cut at 3,723
  places. 2,726 of those read as shorter tables without an error before, and 9
  do now. These 9 are XPT files cut exactly at the end of a row and of a record.
  `test/sql/read_stat_errors.test` covers all five formats.
- **`emmeans` derives the Tukey multiplier once per distinct `(alpha, k, df)`**
  (#72). The studentized-range quantile behind the `'tukey'` confidence limits
  was searched again on every row, and it was most of the run. It is now kept
  in a small per-thread cache keyed on the exact triple; a per-thread table
  needs no lock, at the price of one derivation per thread per key. Over 1000
  rows of a five-mean grid that share one triple, the run went from 17.8 s to
  2.8 s on the same machine. Rows that each bring their own `df` still pay the
  full search, and the adjusted p-values still cost one integral per pair.
  Results are unchanged; `test/sql/emmeans.test` and `test/cpp/test_emmeans.cpp`
  check rows with differing keys against the quantile computed directly.
- **No deprecated DuckDB call is left in the binding layer** (#79). DuckDB 2.0
  deprecates `Vector::ToUnifiedFormat` with a row count, `DataChunk::SetValue`
  and `DataChunk::SetCardinality`. GCC warned at 126 call sites.
  MSVC builds showed none of them. The calls now go through
  `compat::ToUnified` and `compat::SetCardinality` in
  `src/include/duckdb_compat.hpp`, and through `Vector::SetValue`.
  `scripts/check-duckdb-deprecations.sh <duckdb-dir>` lists every deprecated
  call in `src/` against a DuckDB header tree. It compiles each file with
  `g++ -fsyntax-only`, so it needs no DuckDB build, and it also shows whether
  the sources compile on that DuckDB line. A CI job runs it against the v2.0.0
  headers on every pull request. The job also adds one deprecated call to its
  own checkout and checks that the script reports it.
- **CI compiles the binding layer against every DuckDB version of the
  distribution pipeline** (#106). A pull request into `v0.*` had no compile
  check on the 1.x lines. The distribution pipeline runs for a push or a pull
  request to `main`, and when started by hand. The check of #79 covered the
  v2.0.0 headers. It now runs once for each version that the pipeline builds:
  today v1.4.5, v1.5.6 and v2.0.0. `scripts/duckdb-lines.sh` reads the
  versions from `MainDistributionPipeline.yml`, so the two workflows cannot
  name different versions. On each version the job also adds a file that does
  not compile to its own checkout and checks that the script reports it.
- **The descriptions of `glm_fit` and `emmeans` start with one short line.**
  The community page shows the first line of a description and nothing else.
  These two had one line of about 500 characters. Now the first line says what
  the function is, and the details follow a newline, so `duckdb_functions()`
  still returns all of the text. The descriptions of `bin_edges`, `glm_fit`,
  `lm_fit` and `ttest_2samp` no longer hold an em dash or an en dash.
  `test/sql/function_docs.test` checks both rules for every function: a first
  line of at most 200 characters, and no such dash. The test now keeps its
  list of function names in one place. The `path` and `segment` marks were
  missing from it, and a new check reports a mark that is not in the list.
- **The README no longer promises what has shipped.** It said that future
  releases will add Spearman and Kendall correlations, regression and
  multiple-testing corrections, and it called the CR2 and CR3 cluster
  estimators a planned follow-up. A code fence in the `lm_fit` section had
  text on its closing line, so GitHub showed the paragraph after it and the
  heading of the `glm_fit` section as code.

### Fixed

- **`VISUALIZE` gives a channel the type of its column** (#39). A text column
  on `x`, `y`, `size`, `opacity` or `linewidth` was written as quantitative. It
  has no numeric extent, so a boxplot by a text column came out empty unless
  the mapping said `:nominal`. Now a `VARCHAR`, `BOOLEAN`, `ENUM` or `UUID`
  column is nominal, and a `DATE` or `TIMESTAMP` column is temporal. A number
  keeps the default of the channel. A `:type` suffix decides as before, and a
  type that a mark chooses stays, such as the ordinal `x` of a bar. To read the
  types, `VISUALIZE` binds each layer SQL once, on the connection of the
  statement. It reads no rows. When the layer SQL does not bind, the channels
  keep their defaults and the statement still returns its spec. Drawn in Vega
  5.33.1 through Vega-Lite 5.23.0, the boxplot of the report has 0 marks
  before and 8 after, and a line over a date column has 0 of its 8 points
  before and 8 after. One case stays as it was: a `regression` or a
  `STAT smooth` over a date column fits nothing when the client passes the
  dates as text.
- **An XPT file with several datasets gives the rows of the first one** (#111).
  `read_stat` went on after them and returned rows made of the bytes of the next
  dataset: 98 rows instead of 10 for a small file. ReadStat has the same fault
  (WizardMac/ReadStat#412), so the reader ends the file at the second dataset.
- **`anova_oneway`, `chisq_independence` and `chisq_goodness_of_fit` sum
  over their groups in ascending key order** (#54). They summed in the
  iteration order of a hash map. That order follows the order in which the
  groups first appear, and it differs between standard libraries. So the
  order of the groups, or the platform, could change a result in its last
  bits. Rounded results do not change. New tests in `anova_oneway.test` and the
  two chi-square test files feed the same rows in two orders and check one
  exact value.

- **Every aggregate works as a window function** (#69). `lm_fit(...) OVER ()`,
  `glm_fit(...) OVER ()`, `ttest_1samp(...) OVER ()` and every other
  aggregate of the extension under `OVER ()` or `OVER (PARTITION BY ...)`
  crashed the process. DuckDB's constant-frame window path calls an
  aggregate's update once per partition with a CONSTANT state vector, one
  state pointer for every input row, because these aggregates have no
  `simple_update`. Every update function read that vector as FLAT and indexed
  it by row, so the second row already read past the vector's one entry. The
  update functions now read the state vector through its unified format
  (`compat::AggregateStates`), which maps every row to its state for both
  shapes. A framed window (`ROWS BETWEEN ...`) took the segment-tree path
  with a flat vector and always worked. `test/sql/aggregates_over_window.test`
  compares `OVER ()` with the plain aggregate and `OVER (PARTITION BY)` with
  `GROUP BY`, struct by struct, for 22 aggregates, and runs `bootstrap` under
  a window.
- **Distribution functions give NULL for a NaN argument** (#102). Thirteen
  of them returned a number instead. `qt('nan', 5)` gave -1000.0, the end of
  its bisection bracket. `qchisq`, `qf`, `qgamma`, `qbeta`, `qpois`,
  `qnbinom` and `qhyper` stopped their searches at a starting value in the
  same way. `dpois`, `dnbinom`, `dhyper` and `phyper` gave 0 for a NaN
  count. `pweibull(1.0, 'nan')` gave 0.632, because `pow(1, NaN)` is 1. Each
  of these functions in `src/include/distributions.hpp` now returns NaN for
  a NaN argument, and the SQL scalars turn it into NULL.
  `test/sql/distribution_nan_args.test` calls every overload with NaN in
  each argument, and `test/cpp/test_distributions.cpp` does the same for
  the kernel functions.
- **Which statements are ours is decided by the grammar's tokenizer** (#86).
  The parser extension used a private byte scan to decide whether a
  statement was a `VISUALIZE` statement. The scan and the grammar's
  tokenizer disagreed at the edges. A SQL comment with an apostrophe or a
  parenthesis between the CTEs and the keyword made the scan hand the
  statement to DuckDB. A `WITH` statement that was not ours, but had the
  word `visualise` at depth 0 in a column alias or a comment, got an
  extension error instead of DuckDB's own. The claim now tokenizes the
  statement, walks a leading `WITH` block by its structure (`<name> AS
  (<query>)`, repeated after commas, with `RECURSIVE`, column lists and
  `MATERIALIZED`), and asks for the keyword after it. A CTE named
  `visualize` or `visualise` is a CTE. `VISUALIZE--comment` on one line
  parses. `VISUALIZE(` without a space is ours and gets a parse error of
  ours. A `WITH` clause without `AS (...)` before the keyword gets an error
  that names the `WITH` clause. The keyword pair is defined once, in
  `ggsql_grammar.hpp`, and the DuckDB 2.0 token adapter uses it too. The
  adapter also writes a space between `MATERIALIZED` and its parenthesis,
  so the layer SQL of a `WITH ... AS MATERIALIZED (...)` statement reads
  the same on both DuckDB lines.

- **The t-tests and the correlation tests write a NaN result field as NULL**
  (#53). The fitter conventions turn a NaN result field into SQL NULL and
  let an infinite value pass through. Five older aggregates wrote the NaN.
  `ttest_1samp` and `ttest_paired` with zero variance and a mean difference
  of 0 now give NULL for `t_statistic`, `p_value` and `cohens_d`.
  `ttest_2samp` with two constant samples gives NULL for Welch's `df`, the
  `p_value` and both interval bounds. Its interval used to collapse to the
  single point `mean_diff`, because `StudentTQuantile` returns a finite
  number for a NaN `df`. `pearson_test` and `spearman_test` give NULL
  interval bounds at `n = 3` or a perfect correlation, where the Fisher-z
  interval is not defined. The other fields keep their values, and an
  infinite `t_statistic` or `cohens_d` stays infinite. The rule lives in one
  helper, `compat::WriteDoubleOrNull` in `src/include/duckdb_compat.hpp`.

- **`meta()` works on wide tables on DuckDB 2.0** (#105). On DuckDB 2.0.0 a
  table of about 350 columns or more ended the process, with no error
  message. `meta()` asked for its counts in one query, with one
  `count(DISTINCT col)` per column. DuckDB 2.0 plans each DISTINCT aggregate
  as one more level of a nested plan, and that plan was too deep for the
  stack. The counts are now asked for in batches of 32 columns. On a table of
  12 rows and 300 columns, `meta()` took 3.5 s on DuckDB 2.0.0 and takes
  1.3 s. With 2,000 columns it takes 5.9 s there. DuckDB 1.4.3 never failed;
  2,000 columns went from 4.5 s to 1.8 s on it. `test/sql/meta.test` profiles
  tables of 32, 33, 65 and 501 columns.
- **Far-tail p-values, and `pnorm`'s lower tail** (#81). `pnorm(-8.5)`
  returned 0 and `pnorm(-5)` had lost five digits, because the normal CDF was
  `0.5 * (1 + erf(z / sqrt 2))` and that sum cancels for a negative `z`. It is
  now `0.5 * erfc(-z / sqrt 2)`, which is accurate in the lower tail:
  `pnorm(-37)` is 5.7e-300. Every upper-tail p-value in the extension was
  `1 - CDF`, which is exactly 0 once the tail drops below about 1e-16, so
  `anova_oneway`, `chisq_independence`, `chisq_goodness_of_fit`,
  `pearson_test`, `spearman_test`, `kendall_test`, `mann_whitney_u`,
  `wilcoxon_signed_rank`, `jarque_bera`, `shapiro_wilk`, the t-test
  aggregates, `lm_fit`, `glm_fit`, `lin_hyp` and `emmeans` all reported a
  `p_value` of 0 for a strong effect. `distributions.hpp` now has an
  upper-tail function for the normal, t, chi-square and F references, computed
  from `erfc`, the regularized incomplete beta at the complementary argument
  and the upper incomplete gamma, and every p-value site calls it. A p-value
  below about 1e-308 still underflows to 0. `test/sql/tail_pvalues.test` pins
  one far-tail p-value per function against scipy's survival function. The
  Tukey-adjusted p-value of `emmeans` keeps its `1 - CDF` form: that CDF is a
  quadrature with an absolute accuracy of 1e-12, so a smaller tail is below
  its resolution either way.
- **A quoted boolean for `add_intercept` gets the right error** (#70).
  `lm_fit(y, x, 'const', 'false')` resolved to the cluster overload, because
  `'false'` is a VARCHAR, and failed with a message about cluster-robust
  covariance. A cluster key is per-row data, so a constant string in that
  slot is never a cluster key. When DuckDB itself would read the string as a
  boolean, the error now says that `add_intercept` is a BOOLEAN and shows the
  call without the quotes.
- **Table functions pass DuckDB 2.0's vector verification** (#79). On DuckDB
  2.0 every vector carries its own size, next to the row count of its chunk.
  `corr_matrix`, `lm`, `lm_summary`, `meta`, `read_stat_metadata`, `table_one`
  and `VISUALIZE` set the row count of their output and left the vectors at
  size 0. No test showed a wrong result. With `SET debug_verification_mode =
  'VERIFY_VECTORS'` each of them failed with `INTERNAL Error:
  DataChunk::Verify - size mismatch`, and so did 34 of the 76 test files when
  the suite ran with that setting. They now set both through
  `DataChunk::SetChildCardinality`, as DuckDB's own table functions do. The
  1.x lines are unchanged, because a vector has no size of its own there. The
  new `test/sql/vector_verification.test` runs every table function with the
  verification on, and the whole suite passes with it on DuckDB 2.0.
- **A SCALE channel named in two cases** (#98). `SCALE COLOR TO viridis
  SCALE color ZERO false` wrote one scale object inside another. SCALE now
  matches channel names in any case.
- **A release reports its tag on every DuckDB version** (#49). The version of
  a build is `extension_version` of `duckdb_extensions()`. For one release it
  was the tag on DuckDB 2.0 and the commit hash on DuckDB 1.4 and 1.5: release
  0.9.0 reports `v0.9.0` on DuckDB 2.0.1 and `98aa4e3` on DuckDB 1.5.6. DuckDB
  1.x passes the tag pattern to git with quote characters around it, so no tag
  matches. `extension_config.cmake` now finds the release tag of the commit
  and passes it to DuckDB. A build of a commit without a release tag reports
  the short commit hash, as before.
  `STATS_DUCK_VERSION=v0.10.0` in the environment names the version by hand.
  The files under `docs/` need it, because they are built before the tag
  exists: those of 0.9.1 report `a615ad2`. `scripts/test-extension-version.sh`
  tests the rule and the Checks workflow runs it. The wasm check in
  `scripts/wasm-verify` prints the version that the extension reports, and it
  stops when `STATS_DUCK_VERSION` is set and the extension reports another
  one.

## [0.9.1-he-says-he-s-not-dead] - 2026-12-10

This release fixes dates in SAS and SPSS files. The update of ReadStat and the
other changes of #111 come with 0.10.

### Fixed

- **`read_stat` gave wrong dates for common SAS and SPSS formats** (#111). SAS
  counts dates from 1960 and SPSS from 1582, and the reader guessed which one from
  the display format. `DATETIME20.` in an XPT or SAS7BDAT file was taken for
  SPSS, so 2022-08-10 was read as 1645-05-23. `DATETIME17.`, `DATETIME23.2` and
  `DATE11.` had the same fault, and so had `DATE9` and `DATETIME22.1` in SAV
  files. Now the type of the file decides. Other formats came back as numbers
  because their width was not in a list, for example `MMDDYY10.`, `DDMMYY10.` and
  `E8601DA10.`. The width plays no role now. The fault is in every release since
  0.1.0. `test/sql/read_stat_formats.test` reads 58 formats.
- **SAS dates from 1 March 4000 on were one or two days off**, in `read_stat` and
  in `COPY ... TO` an XPT or SAS7BDAT file. SAS leaves out 29 February in the
  years 4000 and 8000, and the calendar of DuckDB does not. So 31DEC9999, a common
  SAS date for "no end", was read as 9999-12-29. A date written to a SAS file
  showed one or two days later in SAS. Both now follow the calendar of SAS, as
  pandas and haven do. SAS has no 29 February 4000 or 8000, so `COPY` writes
  1 March for these two days. SPSS and Stata files are not affected. The fault is
  in every release since 0.1.0. A SAS file that an earlier release wrote with
  such dates still holds the late numbers: 9999-12-31 written by 0.9.0 reads as
  10000-01-02. Write such a file again. `test/sql/read_stat_sas_calendar.test`
  checks the numbers in the file.

## [0.9.0-here-s-your-nine-pence] - 2026-10-28

### Added

- **`glm_fit(y, x [, family [, options]])` — a generalized linear model
  aggregate, fit by iteratively reweighted least squares** (#22). The
  iterative sibling of `lm_fit`: one model per `GROUP BY` group, over four
  families and their links — gaussian (`identity`, `log`, `inverse`),
  binomial (`logit`, `probit`, `cloglog`, `log`), poisson (`log`,
  `identity`, `sqrt`), and gamma (`inverse`, `log`, `identity`). `family`
  defaults to `'gaussian'`, which makes `glm_fit(y, [x1, x2])` the same fit
  as `lm_fit(y, [x1, x2])`, pinned exactly in the tests. The binomial
  response is a proportion in `[0, 1]`, with `weights` as the trial count,
  so 7 of 10 is `y = 0.7`, `weights = 10`; a count passed as `y` fails the
  domain check rather than being read as a proportion. Dispersion is fixed
  at 1 for binomial and poisson and is the Pearson estimate for gaussian
  and gamma. Options beyond `family` go in one trailing STRUCT, read by
  field name — `link`, `vcov`, `intercept`, `weights`, `offset`, `cluster`
  — since `weights` and `offset` are both per-row `DOUBLE` columns that no
  position could disambiguate; an unrecognized field name is a bind error
  listing the six valid ones, and `vcov` accepts exactly what `lm_fit`
  accepts (`'const'`, `'HC0'`–`'HC3'`, `'CR0'`/`'CR1'`). `z_statistic` uses
  a normal reference for all four families, including gaussian and gamma,
  where R and statsmodels switch to a t reference once dispersion is
  estimated; `df_residual` is reported for a caller who wants that
  reference instead. The robust and cluster-robust covariance estimators
  sandwich score residuals rather than response residuals, a different
  formula from `lm_fit`'s in general, which reduces to `lm_fit`'s exactly
  at gaussian with an identity link — asserted bit for bit in the tests.
  `separation` is a heuristic flag for a binomial fit that did not
  converge with a fitted value pinned near 0 or 1: it catches perfect
  separation and can also fire on severe near-separation, which it cannot
  tell apart from the perfect case, and it is never raised for a fit that
  converged, so an uninformative but converged fit (every response value
  the same) can still report `separation = false`. Validated against
  statsmodels' `sm.GLM` for one fit per family — binomial/`logit`,
  poisson/`log`, gamma/`log`, and gaussian/`identity`. The
  heteroskedasticity-consistent standard errors are validated against
  R 4.6.1, because statsmodels 0.15.0 cannot produce a GLM's `HC2` or
  `HC3` at all: it defines `cov_HC0`–`cov_HC3` only for OLS, so a GLM
  returns HC0's numbers under all four names
  (`notes/engineering/2026-10-statsmodels-hc-for-a-glm.md`). Gamma with its
  canonical `inverse` link, poisson with `sqrt`, and a weighted gaussian
  fit's `loglik` and `aic` are validated against R 4.6.1 as well. `probit`
  and `cloglog` are checked against an independent Nelder-Mead
  minimization of the deviance, and every link additionally through its
  round-trip identity. Gaussian with an identity link is additionally
  checked against `lm_fit` itself: coefficients and the full covariance
  under every estimator, and the log-likelihood to the last bit. The API
  boundary is the DuckDB-free header
  `src/include/glm_core.hpp`, with implementation split across
  `src/glm_core.cpp` (families, links, closed-form statistics) and
  `src/glm_fit_core.cpp` (the IRLS loop).
- **`emmeans(L, beta, cov, df [, alpha [, adjust]])` — estimated marginal
  means for a fit you already have** (#21). One row of `L` per marginal
  mean, each as wide as `beta`. Returns every mean's estimate, standard
  error, t, p and confidence limits, plus every pairwise difference among
  them with the same, and a multiplicity adjustment for that family:
  `'tukey'` (the default), `'bonferroni'`, `'holm'`, `'hochberg'`, `'BH'`
  (or `'fdr'`), `'BY'`, or `'none'`. It is what SAS prints as LSMEANS with
  the DIFF and CL options, and what R's `emmeans` package reports for a
  reference grid followed by `pairs()`. A mean's own confidence limits are
  never adjusted for multiplicity. Only `'tukey'` and `'bonferroni'` move a
  difference's limits, because the other four methods have no matching
  simultaneous interval. `'tukey'` is the Tukey-Kramer approximation
  whenever the compared means do not share a standard error, which is any
  unbalanced design, and is exact only when they do, matching SAS and R's
  `emmeans`. A mean is reported NULL for that element when it puts weight
  on a coefficient whose diagonal entry in `cov` is not finite (a
  rank-deficient fit leaves exactly that behind, but a hand-built `cov`
  can do the same with no such fit involved). It is also reported NULL
  when a non-finite value reaches it from elsewhere, or when its own
  variance is negative past a 1e-12 relative tolerance. A NULL inside the
  matching row of `L` costs only that one mean; a NULL anywhere in
  `beta`, or in an off-diagonal entry of `cov`, costs every mean at once
  instead, because both feed every row's calculation. A pair is reported
  NULL the same way, either by touching a mean that failed or by its own
  variance failing the same check; the rest of the grid is unaffected
  either way.
  That tolerance decides whether a slightly negative variance is a
  rounding artefact. It does not decide whether `cov` is a covariance in
  general, the same limit `lin_hyp`'s own checks have. `k_compare`, the
  number of estimable means, is echoed, and is exactly the family size
  `'tukey'` uses, so its adjusted p-value can be reproduced from
  `k_compare` and `df_den` directly. Validated against
  statsmodels' `t_test` for the per-mean and per-pair numbers. The API
  boundary is the DuckDB-free header `src/include/emmeans.hpp`, with
  implementation in `src/emmeans.cpp`.
- **`ptukey(q, k, df)` and `qtukey(p, k, df)` — the studentized range
  distribution** (#21), CDF and quantile, for `k` means on `df` degrees of
  freedom. This is the distribution behind Tukey's HSD and behind
  `emmeans`'s `'tukey'` adjustment. Exposing it as its own pair of scalars
  gives it independent SQL coverage, and lets a caller get a Tukey critical
  value or an adjusted p-value without going through `emmeans`. Accurate to
  about 1e-12 against `scipy.stats.studentized_range` for an integer `df`,
  or for any real `df` at or above 4. Below that, a non-integer `df` is
  accurate to about 1e-5 only, because the distribution's density has a
  branch point that a fixed-node quadrature resolves slowly there. See
  `notes/engineering/2026-10-studentized-range-quadrature.md` for the
  detail. Both functions return NULL rather than raising for an
  out-of-domain argument (`k < 2`, `df <= 0`). The mathematics is the
  published two-integral form (Copenhaver and Holland, 1988). The obvious
  reference implementation, R's own `ptukey`, is GPL-licensed, and no part
  of it was read, ported or paraphrased, since this repository is Apache
  2.0.
- **`lin_hyp(L, beta, cov, sigma2, df)` — the general linear hypothesis
  L·β = 0** (#20). One row of `L` per constraint, several rows for a joint
  test. Returns the per-constraint estimates with their standard errors, t and
  p, plus the joint test as a sum of squares, an F and a chi-square. It is
  stateless — coefficients and covariance in, no data — so it works with any
  fit, and it computes what SAS's CONTRAST and ESTIMATE compute, as well as
  Type III sums of squares when the caller builds `L` to select a term's
  columns. `df_num` is the rank of `L·cov·Lᵀ`, so redundant constraints count
  once, matching statsmodels' `wald_test`. A hypothesis that touches a
  rank-deficient fit's aliased coefficient is reported NULL, SAS's
  "non-estimable", while one that avoids it is evaluated normally. Two checks
  guard the supplied `cov`: a negative variance among the constraints, or a
  Wald statistic that is not `>= 0`, gives NULL for that row rather than a
  plausible-looking number. The rank decision is scale invariant: `L·cov·Lᵀ` is
  scaled to unit diagonal before the pseudo-inverse, so a change of units does
  not move `df_num` or the F
  (see `notes/engineering/2026-10-lin-hyp-rank-tolerance-and-scale.md`).
  Validated against statsmodels' `t_test` and `wald_test`; the API boundary is
  the DuckDB-free header `src/include/lin_hyp.hpp`, with implementation in
  `src/lin_hyp.cpp`. Type I and II sums of squares need nested refits and are
  not part of this function.
- Kernel: `linalg::independent_columns(A, tol = 1e-7)` selects a maximal
  linearly independent column subset left to right (modified Gram–Schmidt
  with a second pass; plain loops, no Eigen). The earlier column of a
  dependent set wins, as in R's `dqrdc2`, so the later duplicate becomes
  the alias; the default tolerance is R's `lm.fit` tolerance. This is the
  primitive the rank-deficient `lm_fit` path (#36, below) and `CholFactor`
  (#44) build on (#33). Tested standalone in `test/cpp/test_linalg.cpp`: full
  rank, duplicate and scaled columns, the dummy-variable trap, zero
  columns, near-dependence inside and outside the tolerance, and a wide
  matrix.
- Every SQL function now registers `FunctionDescription` metadata —
  description, parameter names, and a runnable example — so
  `duckdb_functions()` and the community-extensions docs page's
  "Added Functions" table (previously all-NULL for `stats_duck`) render real
  documentation (#47). One description covers every overload of a function;
  coverage is enforced by the new `test/sql/function_docs.test`.
- `docs/fitter_conventions.md`: the model-fitting API standard. Input
  conventions, the return-STRUCT standard with the `lm_fit` field table as
  the template, numeric and portability discipline, validation discipline,
  and an audit of the existing function surface against the standard
  (#17). The audit filed four follow-ups: NaN inputs reach the t-tests and
  rank tests unfiltered (#52), pre-standard aggregates write NaN or Inf
  where the standard wants NULL (#53), `anova_oneway` and `chisq_*` sum in
  hash-table order (#54), and `src/ttest_function.cpp` is unregistered
  dead code (#55). README now credits The Fat Duck as the inspiration for
  the project name and links the three docs pages.
- `lm_fit` returns three new STRUCT fields (#34, #35; lm_fit Increment A,
  #37): `rank` (field 12, equals `k` until rank-deficient fits land, #36),
  `loglik` (13, the Gaussian log-likelihood, R `logLik` / statsmodels
  `.llf`, `+inf` for an exact fit), and `cov` (14, the full k×k coefficient
  covariance for the chosen `vcov` as a flat row-major `LIST<DOUBLE>` in
  coefficient order). `cov` is the input `lin_hyp` (#20) and `emmeans` (#21)
  need. Goldens come from statsmodels `.llf` and `.cov_params()` for
  classical, HC1, CR0, and CR1. Existing fields and positions are unchanged.

### Changed

- **`lm` and `lm_summary` now run on the shared `lm_core` kernel** instead of
  their own Cholesky, so the table functions and the `lm_fit` aggregate cannot
  drift apart and the duplicate solve is gone (#45). Output on a full-rank fit
  is unchanged. Two deliberate consequences follow from the kernel's behavior:
  a collinear design fits instead of raising `singular` (the dependent column
  is dropped and reported with NULL estimate, standard error, t and p), and
  `df_residual` and `df_model` count estimated parameters, so they read
  `n − rank` and `rank − intercept`. Error messages now name the function that
  was called rather than the kernel behind it, which also fixes `lm_summary`
  reporting its runtime errors as `lm:`.
- **A collinear design no longer returns NULL for the group: `lm_fit` now
  fits it.** Dependent columns are dropped the way R drops them (selection
  runs left to right, so the earlier column of a dependent set is kept and
  the later one is aliased). The aliased term keeps its name but its
  `estimate`, `std_error`, `t_statistic` and `p_value` are NULL, and so are
  the `cov` entries in its row and column. `rank` reports the parameters
  actually estimated, and every degrees-of-freedom formula now counts rank
  rather than design columns: `df_residual = n − rank`, σ², adjusted R², the
  HC1 factor `n/(n−rank)`, the CR1 factor `[G/(G−1)]·[(N−1)/(N−rank)]`, the
  `t(n−rank)` reference, and the F numerator `rank − intercept`. A full-rank
  fit has `rank == k`, so every existing result is unchanged — the test suite
  keeps its goldens as the regression guard (#36, lm_fit Increment A #37).
  A group is still NULL when nothing is estimable: no independent column at
  all, no residual degrees of freedom (`n ≤ rank`), or fewer than two
  clusters for CR0/CR1. Oracled by reduced-model equivalence against
  statsmodels, which cannot validate the dropped fit directly because it
  spreads the coefficient across the dependent set instead of aliasing one;
  see the DS5 fixtures and `notes/engineering/`.
- Reworded README, CITATION.cff, engineering notes, code comments, and the
  `visualize_mark_v1_*` function descriptions to plain English. Removed
  buzzwords and slang ("first-class", "seamlessly", "plumbing", "footgun");
  statistical terms such as robust standard errors and leverage are unchanged.
- **DuckDB compatibility checked against v1.5.6 part-way through this
  cycle.** The SQL suite as it then stood (2044 assertions) and the
  `VISUALIZE` suite (321 assertions) passed on a local v1.5.6 build, using
  a git worktree of the `duckdb/` submodule at tag `v1.5.6` kept outside
  the submodule checkout, with the extension's absolute test path, the way
  `make test_release` does. That run predates `emmeans` and `glm_fit`, so it
  does not cover them: the suite has since grown to 2639 assertions. Those
  2639 and the 3269 C++ checks are verified on the v1.4.3 submodule pin that
  this repository builds against locally. Read the v1.5.6 line as checked
  for the release's earlier work, not re-checked for all of it.
- **Verified against DuckDB v1.4.5, the LTS line, on the final release
  tree.** Built from this commit against DuckDB at tag `v1.4.5`
  (`f31be57c`, the pin the community registry's LTS channel uses) with
  extension-ci-tools `v1.4-andium`, in a checkout kept outside this one.
  Zero compile errors, and the full SQL suite passes: 2639 assertions in
  67 test cases, `emmeans` and `glm_fit` included. No source change was
  needed. Unlike the v1.5.6 line above, this one covers the whole
  release.
- CI: the distribution pipeline now builds against DuckDB v1.5.6 with
  extension-ci-tools v1.5.6 (up from v1.4.3). That matches the DuckDB stable
  the community registry builds against. The `windows_amd64` (MSVC) job is
  back in the matrix: the v1.5.6 reusable workflow checks both the VS 18 and
  the VS 2022 `vcvars` paths, which removes the mingw fallback that v1.4.3
  hit on the current `windows-latest` image (duckdb/extension-ci-tools#371).
  The `duckdb/` submodule stays on v1.4.3 for the browser builds in `docs/`,
  because `@duckdb/duckdb-wasm` 1.32.0 and 1.33.0 both bundle v1.4.3.
- **The binding layer builds on DuckDB 2.0, and still on 1.4 and 1.5, from
  one tree** (#46). v2.0.0 went stable on 2026-10-21. Building this tree
  against it first failed in 30 of the `*_function.cpp` binding files; the
  numeric kernels compiled clean, which is what `docs/kernel_api.md`'s
  DuckDB-free design was for. `src/include/duckdb_compat.hpp` now detects
  v2 with `__has_include`, the way `src/ggsql.cpp` already detects the 1.5
  parser change, and carries every shim; thirty binding files route
  through it. What v2.0 changed in shape: the aggregate bind callback
  takes one input object (44 binds, behind a macro), aggregate Init
  initializes a batch (20 Inits, behind a macro), and the parser
  extension's parse callback receives tokens and must report how many it
  consumed. `Function::EraseArgument` and the `ExecuteWithNulls` executors
  were removed and are re-provided. The `VISUALIZE` parser registration
  survives unchanged, which #46 had not expected. Five more differences
  showed only when the test suite ran against 2.0, and each is handled: a
  keyword-only table-function parameter without a default is required
  there, so the named parameters of `read_stat`, `table_one`, `lm` and
  `corr_matrix` carry a NULL default; a scalar function that throws while
  executing must be marked fallible, so `adjust_p`, `lin_hyp` and
  `emmeans` are; `row(...)` builds a TUPLE rather than an unnamed STRUCT,
  which `glm_fit`'s options check accepts before rejecting it for having
  no names; the arrow lambda `x -> ...` is a binder error under 2.0's
  default setting, so the tests and the README use `lambda x: ...`, which
  1.4 accepts as well; and the parse callback's token view has no
  positions, so on 2.0 the layer SQL that `VISUALIZE` reports carries
  conventional spacing rather than the user's. `extension_config.cmake`
  opts into static linking on 2.0 (`duckdb_extension_statically_link`,
  behind `if(COMMAND ...)`): without it 2.0 builds the extension loadable
  and unlinked, and the test suite reports a pass with all 67 files
  skipped. Verified on one tree with each stage's exit code recorded to a
  file: v2.0.0 compiles clean and passes 2639 assertions in 67 test cases,
  the same count as before the port on 1.x; v1.4.3 and v1.4.5 each compile clean and pass
  that same count after the port. CI builds against
  v2.0.0 with extension-ci-tools v2.0-cyanoptera as a third job, with
  `windows_arm64` and `osx_amd64` opted in, which is what the community
  registry builds by default since 2026-10-20. Engineering note:
  `notes/engineering/2026-10-duckdb-v2-port.md`.

### Fixed

- `ttest_1samp`, `ttest_paired`, `ttest_2samp`, `mann_whitney_u`, and
  `wilcoxon_signed_rank` now skip NaN inputs the way they skip NULL (#52).
  Before, a NaN entered the accumulator: the t-tests returned NaN for every
  field, and the two rank tests handed the NaN to `std::sort`, whose
  ordering is undefined for NaN. The other tests already dropped NaN.
  `test/sql/nan_inputs.test` checks each function against a NULL twin of
  the same data.
- `RegisterDocumented` now sets `ALTER_ON_CONFLICT`, as the bare
  `RegisterFunction` overloads do. The #47 helper had left the `CreateInfo`
  default (`ERROR_ON_CONFLICT`) in place for all 95 registrations. Found
  through the metadata audit in #50.

## [0.8.0-nothing] - 2026-08-06

### Added

- Kernel: `optimize.hpp` — header-only Nelder-Mead minimizer
  (`statsduck::optimize::nelder_mead`), DuckDB-free and Eigen-free; groundwork
  for downstream mixed-model REML fitting (#42). Documented alongside the rest
  of the DuckDB-free core in `docs/kernel_api.md`; validated standalone via
  `test/cpp/test_optimize.cpp` (`scripts/run-cpp-tests.sh`).

### Fixed

- **`VISUALIZE` type overrides now target the channel that renders the
  aesthetic's field**, not the literal channel name. Transform marks broke the
  old assumption: on `DRAW violin` the `x` aesthetic renders as the `column`
  facet while the spec's literal `x` channel is the computed KDE density sweep,
  so `era AS x:nominal … DRAW violin` retyped the density axis and shattered
  each violin into one discrete band per KDE sample. Overrides on violin's `x`
  now land on the facet (`x:ordinal` meaningfully controls category sort);
  overrides on aesthetics consumed by a transform (violin/density `y`,
  histogram's count axis) are silently ignored like any unmapped channel.
  Direct marks (point, line, bar, boxplot, heatmap, …) emit field == channel
  name and are byte-identical.

### Changed

- README: introduced the [KoliStat](https://kolistat.com/) section
  (product page + Bedevere Wise links) and genericized the zig/libc++ consumer
  notes; historical `sassy` references renamed to `kolilang` in build comments.
- **DuckDB compatibility verified through v1.5.5.** The 0.7.0 `__has_include`
  guard compiles unchanged against v1.5.5 (callback-manager registration
  path): full SQL suite (2041 assertions) and the `VISUALIZE` suite (321
  assertions) pass on a local v1.5.5 build. v1.5.5's bundled fmt no longer
  needs the local VS2026 `_SECURE_SCL` patch — that remains a v1.4.3-only
  concern. Shipped binaries still target v1.4.3 (the duckdb-wasm bundle pin);
  v1.5.x users install from the community registry, which serves each current
  DuckDB stable.

## [0.7.0-what] - 2026-07-01

### Added

- **`lm_fit(y, x [, vcov [, cluster] [, add_intercept]])` — OLS regression
  aggregate with robust standard errors.** The aggregate companion to
  `lm`/`lm_summary`: it fits one model per `GROUP BY` group, consuming the
  design-matrix row as a `LIST(DOUBLE)` of predictor values (coefficients come
  back by position). A constant `vcov` argument selects the covariance
  estimator — `'const'` (default); the heteroskedasticity-consistent `'HC0'`,
  `'HC1'` (Stata `,robust`), `'HC2'`, `'HC3'` (small-sample default); or the
  cluster-robust `'CR0'` and `'CR1'` (the Stata `vce(cluster)` / statsmodels
  default, `'cluster'` accepted as an alias) — so only the standard errors / t / p
  change, not the point estimates. Cluster-robust SEs take a per-row `cluster`
  VARCHAR key (cast a non-text key with `::VARCHAR`) and use a `t(G−1)` reference
  distribution (G = number of clusters). Returns a `STRUCT` whose `coefficients`
  field is a `LIST<STRUCT(term, estimate, std_error, t_statistic, p_value)>`
  alongside `n`, `k`, `df_residual`, `r_squared`, `adj_r_squared`, `sigma`,
  `f_statistic`, `f_p_value`, `has_intercept`, `vcov_type`, and `n_clusters`
  (NULL unless clustered). Degenerate groups (`n ≤ k`, a singular design, or fewer
  than two clusters) yield NULL for that group rather than aborting the query.
  Validated against statsmodels `cov_type='HC*'` / `'cluster'`; see
  `test/cpp/test_lm_fit.cpp`. The bias-reduced CR2/CR3 cluster estimators are a
  planned follow-up.
- **Dense linear-algebra kernel** (`src/include/linalg.hpp` + `src/linalg.cpp`)
  backing the modeling functions — Cholesky / QR / SVD solves, rank, Moore–Penrose
  pseudo-inverse, SPD inverse, and the covariance sandwich, implemented on Eigen
  but behind a header-only, DuckDB-free / Eigen-free API so it can be shared with
  downstream extensions without pulling in DuckDB. Not SQL-exposed; `lm_fit` is
  its first consumer (and `lm`/`lm_summary` will be re-hosted on it). The C++ API
  is documented in `docs/kernel_api.md`; build and validate it standalone with
  `scripts/run-cpp-tests.sh`.
- **DuckDB v1.5.1 source compatibility.** The `VISUALIZE` parser hook now
  feature-detects DuckDB's parser-extension registration API — v1.5.1 moved it
  from `DBConfig::parser_extensions` to the extension callback manager — so the
  same source compiles against both the pinned **v1.4.3** (the duckdb-wasm bundle
  target) and **v1.5.1**. Verified on both: full SQL suite green and the
  `VISUALIZE` parser hook attaches at runtime. Shipped binaries still target
  v1.4.3.

### Changed

- **`bootstrap()` is now reproducible across platforms.** Resample indices were
  drawn with `std::uniform_int_distribution`, whose algorithm the C++ standard
  leaves implementation-defined — so the same `seed` produced different resample
  streams on libstdc++ (Linux / MinGW), libc++, and MSVC. Indices are now drawn
  from the `mt19937_64` engine directly (the engine *is* standard-specified) with
  an unbiased rejection bound, so a seeded `bootstrap` returns identical output on
  every platform. Per-platform results are unchanged in distribution; only the
  exact resample stream moves, and the `seed`'s reproducibility promise now holds
  across machines. See `notes/engineering/2026-06-bootstrap-rng-portability.md`.

## [0.6.0-i-m-not-dead] - 2026-06-15

### Added

- **`meta(table)` table function** — per-column dataset profile in one shot.
  Returns one row per column with `(column_name, column_type, kind, n_rows,
  n_missing, n_distinct, min, p25, median, p75, max, mean, stddev, top,
  top_freq)`. `kind` is a semantic classification —
  `numeric` / `categorical` / `temporal` / `boolean` / `other` — driving
  which slots are populated: the distribution stats fill for numeric
  columns (cast to DOUBLE; quantile_cont type 7, sample stddev), and `top`
  / `top_freq` (the mode and its frequency, ties broken by smaller value)
  fill for categorical and boolean. Dataset-level summaries fall out via
  aggregation, e.g.
  `SELECT count(*) FILTER (WHERE kind='numeric'), sum(n_missing) FROM meta('t')`.
  Complements DuckDB's built-in `SUMMARIZE` statement: ours is a table
  function (joinable, filterable, composable in CTEs), adds the kind
  classifier, and reports the mode for categorical / boolean columns.

- **Negative binomial and hypergeometric distributions** — d/p/q/r quartets
  matching R's signatures. `dnbinom(k, size, prob)` / `pnbinom` / `qnbinom` /
  `rnbinom`: PMF via lgamma + closed-form CDF identity
  `P(X ≤ k) = I_prob(size, k+1)` (regularized incomplete beta from
  `distributions.hpp`); quantile is monotone integer search seeded from the
  normal approximation. `dhyper(x, m, n, k)` / `phyper` / `qhyper` /
  `rhyper`: PMF via three log-binomial-coefficients; CDF is direct PMF
  summation (no closed form), bounded by `min(m, k)` so it's tractable for
  the population sizes sampling-without-replacement workloads actually use.
  Cross-verified to 6 decimals against hand-computed PMFs and direct CDF
  summation; rnbinom mean matches `size·(1-prob)/prob` and rhyper mean
  matches `k·m/(m+n)` within sampling noise on 50k draws.

- **`lm` / `lm_summary`: R-style formula DSL** — both functions now accept a
  `formula := '<lhs> ~ <rhs>'` named parameter as an alternative to the
  explicit `y := ...` / `x := [...]` form (they are mutually exclusive).
  The DSL supports additive predictors (`y ~ x1 + x2 + x3`), intercept
  removal via `- 1` or `+ 0`, bare and quoted (`"my col"`) identifiers, and
  free whitespace. Not supported in v0.6: interactions (`x1:x2`), wildcards
  (`*`, `^`, `.`), inline expressions (`I(x^2)`, `log(x)`) — wrap into a
  CTE if needed. When the intercept is removed the model summary uses R's
  *uncentered* R² convention (`TSS = Σ y²`, not `Σ(y - ȳ)²`); interpret
  with care.

- **`lm(table, y := 'col', x := ['c1', 'c2', ...])` and `lm_summary(...)`
  table functions** — OLS linear regression via Cholesky decomposition of
  `X'X`. `lm` returns one row per term (`(Intercept)` followed by each
  predictor in user-supplied order) with columns
  `(term VARCHAR, estimate, std_error, t_statistic, p_value)`. `lm_summary`
  returns a single-row model summary
  `(r_squared, adj_r_squared, f_statistic, f_p_value, df_model BIGINT,
  df_residual BIGINT, sigma, n BIGINT)`. Both share a bind path and a fit
  routine — calling `lm` and `lm_summary` with the same arguments fits the
  model twice; collapse with a CTE if you need both shapes from one fit.
  Complete-case row filtering (any NULL in y or any x drops the row) at
  the SQL level so the OLS solver always sees a complete design matrix.
  Cross-verified against R on the built-in `cars` (simple) and `mtcars`
  (multi-predictor) datasets to ≥4 decimals on coefficients / standard
  errors / R² / F. Singular `X'X` (e.g. perfectly collinear predictors) or
  insufficient data (`n ≤ p + 1`) raises a clear bind error rather than
  silently NaN'ing.

- **Random sampling functions** — completes the d/p/q/**r** quartet for every
  distribution family currently in the extension: `rnorm([mean=0, sd=1])`,
  `rt(df)`, `rchisq(df)`, `rf(df1, df2)`, `rgamma(shape, [rate=1])`,
  `rbeta(alpha, beta)`, `rexp([rate=1])`, `rweibull(shape, [scale=1])`,
  `rlnorm([meanlog=0, sdlog=1])`, `rpois(lambda)`. Per-row inverse-CDF on a
  thread-local `std::mt19937_64` (seeded from `std::random_device` on first
  use). The functions are marked VOLATILE and use explicit per-row loops
  rather than `UnaryExecutor` / `BinaryExecutor` so that constant-vector
  parameter inputs (`rnorm(0, 1)`) don't trip the per-chunk-cache fast path
  that would otherwise produce only ~N/vector_size unique values across an
  N-row scan. Uniform draws use the bit-shift method on the top 53 bits of a
  single mt19937_64 draw (MSVC's `uniform_real_distribution` /
  `generate_canonical` have biased tails on the platform we ship today).

- **`bootstrap(value DOUBLE, statistic VARCHAR, n_iters BIGINT [, seed BIGINT])`
  → LIST<DOUBLE>** — buffer-based aggregate that resamples the input with
  replacement `n_iters` times and emits the chosen summary statistic for
  each resample. `statistic` ∈ `{mean, median, sum, stddev (alias sd),
  variance (alias var), min, max}`. When `seed` is provided the RNG
  (std::mt19937_64) is seeded deterministically — mixed with the per-row
  index so multi-group `GROUP BY` bootstraps produce stable but distinct
  streams. Empty input → NULL list. Composes with `list_quantile`
  for percentile CIs:
  ```
  WITH b AS (SELECT bootstrap(price, 'mean', 1000, 42) AS samples FROM t)
  SELECT list_quantile(samples, 0.025) AS lo,
         list_quantile(samples, 0.975) AS hi
  FROM b;
  ```

- `table_one`: new `effect_size` output column carrying the between-group
  magnitude alongside `p_value`. Numeric variables get **η² (eta-squared)**
  from `anova_oneway` (`ss_between / ss_total`); categorical variables
  get **Cramér's V** computed inline as `√(χ²/(n · (min(rows, cols) - 1)))`
  from `chisq_independence`. Both are in [0, 1] and larger means stronger
  association, so a single uniform column name works across kinds — the
  variable's `statistic` rows tell the consumer which is which. NULL under
  the same conditions as `p_value` (no `by`, single stratum, test
  infeasible). Repeated on every row of a variable so a downstream PIVOT
  can grab it via `FIRST(effect_size)`.

- **Weibull, log-normal, and Poisson distribution functions** — d/p/q
  triples in the same R-style API as the existing distribution families.
  `dweibull(x, shape, [scale])` / `pweibull` / `qweibull` (scale defaults
  to 1; closed-form quantile). `dlnorm(x, [meanlog, [sdlog]])` / `plnorm`
  / `qlnorm` (meanlog defaults to 0, sdlog to 1; reuses NormalCDF /
  NormalQuantile). `dpois(k, lambda)` / `ppois` / `qpois` (discrete; CDF
  uses the regularized upper incomplete gamma identity from Numerical
  Recipes §6.2, quantile is integer search seeded from the normal
  approximation). Non-integer `k` in `dpois` returns 0 (matches R's
  warn-and-zero). Cross-verified against R to 6 decimal places.

- VISUALIZE: per-layer `STAT smooth | summary | identity` modifier — appended
  after a mark name as `DRAW <mark> STAT <name>`. `smooth` injects a
  Vega-Lite loess transform on `(x, y)` and groups by `color` when mapped
  (rejected on marks that already emit their own transform — `regression`,
  `density`, `violin`, `histogram`). `summary` rewrites the layer's data
  SQL to `AVG(y) GROUP BY x [, color, facet, facet2] ORDER BY x` so each
  cell collapses to its mean. `identity` is the explicit no-op. Multi-
  layer composition like `DRAW point DRAW line STAT smooth` produces the
  canonical scatter-with-LOESS overlay without a separate transform
  function.

- VISUALIZE: 2D `FACET BY <row_expr>, <col_expr>` — two comma-separated
  expressions produce a row × column grid via vega-lite's facet operator
  with both `row` and `column` sub-channels. Composes with `SCALE`,
  `TITLE`, multi-layer `DRAW`, and `WITH … VISUALIZE`. The 1D form
  (`FACET BY <expr>` with optional `ROWS` / `COLS` layout) is unchanged.
  `ROWS` / `COLS` is rejected in the 2D form since the layout is fixed.
  The bar mark's GROUP BY extends to both facet columns so per-cell
  ordinal bins compute correctly.

- VISUALIZE: `violin` mark — per-category density rendered as horizontal
  Vega-Lite area marks via the canonical `density` transform + `column`
  facet idiom. Required aesthetics `x` (categorical) and `y` (numeric);
  optional channels (`color`, `opacity`, ...) propagate through the
  encoding. Composes with `FACET BY ... ROWS` (vega `row` channel) but
  conflicts with `FACET BY ... COLS` because both would request the
  `column` channel. Pairs with `boxplot` for distribution
  comparison overlays.

### Changed

- **`read_stat()` now reads each file's data exactly once — XPT / SAS / SPSS /
  Stata imports are no longer O(N²).** The reader previously re-invoked the
  ReadStat parser for every 2048-row output chunk with an increasing row offset;
  because ReadStat's row offset reads and decodes skipped rows rather than
  seeking (and each chunk re-opened the file from byte 0), a full scan cost
  ≈ N²/4096 row reads — a 200k-row, 7 MB XPT took ~67 s. The file is now parsed
  a single time into a buffered, spillable column collection that `Execute`
  streams from, so scans are linear in row count: that 200k file now reads in
  ~1.3 s (52×), the real-world CDISC pilot `qs.xpt` (122k rows) drops from ~39 s
  to ~1.1 s (36×), and 1.6M rows read in ~15 s (was ~70 min by extrapolation).
  `bind` also stops after the header instead of reading the entire data section
  just to discover the schema, so a query reads the data once, not twice.
  Trade-off: the parse is now eager (the whole file is read at init, before the
  first row is returned), so a tiny `LIMIT` on a very large file reads the whole
  file rather than a single chunk.

## [0.5.0-dead-person] - 2026-05-31

### Added

- **`corr_matrix(data, variables [, method])` table function** — long-format
  pairwise correlation matrix as `(row_var, col_var, coef, p_value, n)` rows.
  `method` is `'pearson'` (default), `'spearman'`, or `'kendall'`; the `coef`
  column carries the method-appropriate coefficient (r / rho / tau) under one
  uniform name so downstream pipelines compose without method-specific casing.
  All n² rows emitted (full symmetric matrix including diagonal and mirror
  pairs) so the result drops straight into a `DRAW heatmap` without a
  CROSS JOIN. Upper triangle is computed once in C++ and mirrored — for k
  variables that's k·(k+1)/2 aggregate runs instead of k². Pairwise-complete
  NULL handling per the underlying `pearson_test` / `spearman_test` /
  `kendall_test` aggregates. Non-numeric columns are rejected at bind time.

- **VISUALIZE: `WITH … VISUALIZE`** — a leading CTE clause is now accepted in
  front of a `VISUALIZE` statement. The captured `WITH [RECURSIVE] <cte> AS
  (...) [, <cte> AS (...)]*` block is prepended to each layer's projected
  SQL, so the `FROM` clause and aesthetic expressions can reference
  CTE-bound names. Composes with every existing modifier (`FACET BY`,
  `SCALE`, `TITLE`, multi-layer `DRAW`) — wrapping marks like `line` and
  `bar` keep the CTE scoped to the inner subquery via standard SQL CTE
  scoping rules. Leading SQL comments (`--`, `/* … */`) before the `WITH`
  are skipped during keyword detection. Statements that start with `WITH`
  but contain no top-level `VISUALIZE` keyword fall through to DuckDB's
  regular SQL parser unchanged, so existing CTE-using queries are
  unaffected.

- **`bin_edges` / `bin_label` — auto-binning helpers.**
  `bin_edges(x [, method]) → LIST<DOUBLE>` is a buffer-based aggregate that
  returns the edge vector for the chosen rule: `'sturges'` (default,
  `k = ⌈log₂(n)+1⌉`, R's `hist()` default), `'fd'` (Freedman-Diaconis), `'scott'`
  (normal-reference), `'sqrt'`, `'rice'`, or `'auto'` (numpy's `max(sturges, fd)`).
  Methods that depend on robust scale (FD, Scott) silently fall back to
  Sturges when IQR/sd is zero. `bin_label(x, edges) → VARCHAR` formats the
  bin containing `x` as `'[lo, hi)'` (or `'[lo, hi]'` for the rightmost bin so
  the maximum is never dropped). Pairs with `table_one` — bin a
  numeric column up front, then summarise the binned column categorically.

- **Local DuckDB submodule patch (`duckdb/third_party/fmt/include/fmt/format.h`).**
  Upstream fmt checks `#ifdef _SECURE_SCL` to decide whether to use
  `stdext::checked_array_iterator`, but Microsoft's CRT auto-defines
  `_SECURE_SCL=0` in Release builds — and the v145 MSVC toolset (VS2026)
  removed `stdext::checked_array_iterator` entirely, so the `#ifdef` branch
  now fails to compile. Patched to `#if defined(_SECURE_SCL) && _SECURE_SCL > 0`,
  which correctly takes the plain-pointer branch in Release. The patch is
  localized and a candidate for upstream contribution; re-apply if the
  DuckDB submodule moves.

- `poibin_cdf(probs LIST<DOUBLE>, k BIGINT) → DOUBLE` — Poisson Binomial CDF.
  Returns `P(X ≤ k)` where `X = Σᵢ Bᵢ`, each `Bᵢ ∼ Bernoulli(pᵢ)` independent
  with its own success probability. Computed by Hong (2013)'s direct
  convolution: O(n²) time, O(n) memory, numerically stable for the n that
  show up in biostat-scale queries. Reduces exactly to `pbinom(k, n, p)` when
  all probabilities are equal. NULL handling: NULL in either argument or
  inside the list → NULL; any `pᵢ` outside `[0, 1]` → NULL.

- **Gamma / Beta / Exponential distribution functions.** d/p/q triples in the
  same R-style API as the existing `d/p/qnorm` / `d/p/qt` / `d/p/qchisq` /
  `d/p/qf` families. `dgamma(x, shape, [rate])` / `pgamma` / `qgamma` (rate
  defaults to 1, matching R); `dbeta(x, alpha, beta)` / `pbeta` / `qbeta` on
  the [0, 1] support; `dexp(x, [rate])` / `pexp` / `qexp` (rate defaults to 1;
  `qexp` is closed-form `-log(1-p)/rate`). All implemented on top of the
  existing regularized incomplete gamma / beta infrastructure in
  `distributions.hpp`. Cross-verified against R to 6+ decimal places.

- **Kolmogorov-Smirnov tests.** Two new aggregates:

  - `ks_test_1samp(x)` — one-sample KS against the fitted normal
    `N(mean(x), sd(x))`. Returns `STRUCT(test_type, d_statistic, p_value, n)`.
    Buffer-based aggregate; valid for `n >= 3`. P-value via the asymptotic
    Kolmogorov distribution with Stephens (1970) small-sample correction.
    Because mu/sigma are estimated from the sample the p-value is
    **conservative** — pair with `shapiro_wilk` / `anderson_darling` when
    normality is the primary question.
  - `ks_test_2samp(x, y)` — two-sample KS on whether `x` and `y` come from
    the same underlying distribution. Returns
    `STRUCT(test_type, d_statistic, p_value, n_x, n_y)`. Asymptotic p-value
    evaluated at the effective sample size `n_x*n_y/(n_x+n_y)`. Per-column
    NULL handling (NULL in `x` doesn't drop the value from `y` on the same
    row), matching `ttest_2samp` semantics.

- `table_one`: new `p_value` output column carrying the between-group test
  result. NULL when no `by` is set or there's only one stratum. Numeric
  variables use one-way ANOVA via `anova_oneway(value, group)`; categorical
  variables use chi-square independence via `chisq_independence(var, group)`.
  Multi-column `by` folds into a single grouping by concatenating columns
  with `' / '` (the same separator used for stratum labels). The same
  p_value is stamped on every row of a given variable so a PIVOT can grab
  it via `FIRST(p_value)`. Test failures (zero variance, too few samples
  for a 2×2, etc.) → NULL rather than throwing — keeps the whole table
  rendering even when one variable's test can't run.
- `table_one`: `force_categorical := [...]` and `force_numerical := [...]`
  named parameters to override the per-variable auto-classification. Useful
  for integer columns that are really categorical (e.g. `stage ∈ {1,2,3,4}`,
  treatment codes) and VARCHAR columns holding numeric strings. Each entry
  must appear in `variables` (typos surface as bind errors); the two lists
  must not overlap.

### Changed

- `table_one`: `by` named parameter is now `LIST<VARCHAR>` instead of
  `VARCHAR`. Single-column callers need to wrap the column name in a list:
  `by := ['arm']` instead of `by := 'arm'`. Multi-column stratification
  (Cartesian product of distinct value tuples across the listed columns,
  e.g. `by := ['species', 'sex']`) is the motivation — the v0.4 single-
  column form had no place to grow. Stratum labels join values with
  `' / '` in declared order (e.g. `'Adelie / female'`); rows where any
  by-column is NULL are excluded from the breakdown.

### Added

- VISUALIZE: three new marks — `heatmap`, `density`, `regression`. `heatmap` is a
  `rect` mark with ordinal x/y and quantitative color (correlation matrices,
  contingency tables). `density` is a KDE via Vega-Lite's `density` transform
  on the `x` aesthetic; groups by `color` if mapped (one curve per level).
  `regression` is a `line` mark via Vega-Lite's `regression` transform fitting
  `y ~ x`; groups by `color` if mapped. Pairs with `DRAW point
  DRAW regression` for scatter-with-fit overlays.
- VISUALIZE: `TITLE '<text>' [SUBTITLE '<text>']` clause appended after any
  `SCALE` clauses. Emitted as a Vega-Lite `TitleParams` object (always object
  form, even without subtitle) so consumers don't need to handle both string
  and object shapes. `SUBTITLE` without a preceding `TITLE` is a parse error.
- VISUALIZE: `SCALE <channel> LABEL '<text>'` operator injects an `axis.title`
  block alongside the channel's existing `scale` block. Composes with
  `TO` / `ZERO` / `DOMAIN` on the same channel and with `FACET BY` and
  multi-layer specs. LABEL on an unmapped channel is a silent no-op, matching
  the existing `SCALE` semantics.

## [0.4.0-nine-pence] - 2026-05-19

Two themes for v0.4: rounding out the normality-test family that v0.3
left at jarque_bera only, and shipping the first table-function helper
oriented at clinical-trial reporting workflows. Plus a multiple-testing
correction primitive that the rest of the test family was missing.

### Added

- **Normality tests.** Two new aggregates complete the family alongside
  the existing `jarque_bera`:

  - `anderson_darling(x)` — Anderson-Darling normality test against the
    fitted normal (mean and variance estimated from the sample, "case 3").
    Buffer-based aggregate: state holds the values; sort + scan happen in
    Finalize. Statistic is the standard A² with Stephens' size adjustment
    `(1 + 0.75/n + 2.25/n²)`, p-value via Stephens (1986)'s four-segment
    polynomial approximation. Valid for `n >= 8` (returns NULL otherwise,
    matching R's `nortest::ad.test`). Returns
    `STRUCT(test_type, a_squared, a_squared_adjusted, p_value, n)`.

  - `shapiro_wilk(x)` — Shapiro-Wilk normality test via Royston (1995)'s
    AS R94 polynomial approximation. Valid for n in [3, 5000]. The same
    algorithm shipped by scipy.stats.shapiro and R's shapiro.test, with
    no exact coefficient table to keep around — modern best practice for
    any n. W and p-values agree with R to 7+ decimal places on R's
    reference cases (W = 0.96038, p = 0.5514 for `shapiro.test(1:20)`,
    exact match). Special-cased for n = 3 (exact arcsine formula) and
    the small-n branch n in [4, 11] (log-of-log transformation per AS R94).
    Returns `STRUCT(test_type, w_statistic, p_value, n)`.

- **Multiple-testing correction.** `adjust_p(pvals LIST<DOUBLE>, method
  VARCHAR) → LIST<DOUBLE>` — methods match R's `p.adjust`: `'bonferroni'`,
  `'holm'`, `'hochberg'`, `'BH'` (alias `'fdr'`), `'BY'`, `'none'`. Returns
  adjusted p-values in input order; NULLs pass through and are excluded
  from `n`. R-verified to all displayed digits across all five methods on
  a standard reference set. Pairs with any of the per-row tests via
  `LIST(p_value)` over a `GROUP BY` analysis.

- **Table 1 helper.** `table_one(data, variables [, by])` — Table-1-style
  descriptives summary as a DuckDB table function. Auto-classifies each
  variable from its catalog column type (integer / floating-point →
  numeric, everything else → categorical) and emits long-format rows
  `(variable, level, statistic, stratum, display)` with `level` = NULL
  for numeric variables. Numeric stats: `n`, `missing`, `mean (sd)`,
  `median [q1, q3]`, `min, max`. Categorical: per-level `n (%)` followed
  by a `Missing` level row that is always emitted (even when its count
  is zero) so downstream PIVOTs see a stable shape — filter with `WHERE
  level <> 'Missing'` if you don't want it. All categorical-level
  percentages share the same denominator (stratum total including
  missings) so they sum to 100%. With `by`, emits an `Overall` stratum
  plus one stratum per distinct `by` value. v0.4 MVP — between-group
  p-value column, `force_categorical` / `force_numerical` overrides, and
  the `overall := false` toggle land in a follow-up.

## [0.3.2-here-s-one] - 2026-05-13

### Fixed

- `scripts/zig-shims/zig-cxx.py`: switched `shlex.split` from non-POSIX
  to POSIX mode when expanding CMake response files. The previous
  non-POSIX variant preserved each token's surrounding double quotes
  literally, so zig clang received `-I"C:/path"` with the quote
  characters embedded in the path and failed to find every header in
  `src/include` (and similar). POSIX mode strips the quotes. CMake's
  MinGW Makefiles generator emits forward slashes inside the response
  files, so the POSIX backslash-as-escape rule doesn't bite. `make
zig_mingw_release` now completes from a clean state.

## [0.3.1-customer] - 2026-05-13

### Fixed

- CI: excluded `windows_amd64` from the build / deploy matrix to work
  around [duckdb/extension-ci-tools#371][371]. The hardcoded
  `vcvars64.bat` path in v1.5.1 of the reusable workflow no longer
  resolves on the current `windows-latest` image, so cmake silently
  fell back to mingw and the link failed against the MSVC-built
  `x64-windows-static-release` vcpkg libs. Identical code to v0.3.0
  otherwise. Windows users without the MSVC artifact should use the
  `windows_amd64_mingw` build (which uses mingw natively and is
  unaffected). Revisit once upstream ships the fix.

[371]: https://github.com/duckdb/extension-ci-tools/issues/371

## [0.3.0-customer] - 2026-05-13

Focused on closing the gap with SAS PROC UNIVARIATE / PROC MEANS /
PROC FREQ / PROC CORR while keeping modern statistical defaults. Every
new optional parameter ships with a `false` / population / no-correction
default; existing callers see no behavioural change.

### Added

- **Rank correlations.** `spearman_test(x, y, [alpha], [alternative])`
  and `kendall_test(x, y, [alternative])` complete the correlation family
  started in v0.1. Spearman: midrank tie correction, Pearson-on-ranks
  Student's t (df = n-2), Fisher-z CI on rho. Kendall: tau-b only, O(n²)
  pair counting with Knight's tie-corrected variance and a normal-
  approximation z. Result-struct shape mirrors `pearson_test`. SAS-
  verified against PROC CORR.

- **Sign tests.** `sign_test_1samp(x, [mu], [alternative])` and
  `sign_test_paired(x, y, [alternative])` complete PROC UNIVARIATE's
  "Tests for Location" trio (alongside Student's t and Wilcoxon
  signed-rank). M = (n_pos - n_neg) / 2 matches SAS exactly (M = -4.5,
  p = 0.0039 on R's sleep dataset). Binomial p-value via the
  regularized incomplete beta identity.

- **`summary_stats` gets three new fields and two options.**
  - `mode` (smallest modal value), `mode_frequency`, `is_multimodal`
    fields. For all-distinct input → `NaN / 0 / false`, matching SAS
    PROC UNIVARIATE's "Mode ." convention.
  - `bias_correction` (BOOLEAN, default `true`) toggles between
    bias-corrected sample formulas for skewness/kurtosis (SAS / pandas
    / Excel) and population formulas `m3/m2^1.5` / `m4/m2² - 3` (R /
    scipy default). Mean, SD, variance, quantiles, IQR unaffected.
  - `quantile_type` (INTEGER, default `7`) picks the Hyndman & Fan
    quantile algorithm. Type 7 (R / Excel INC) is the default; type 5
    matches SAS PROC UNIVARIATE — `Q1 = 1.5` / `Q3 = 3.5` on `[1,2,3,4]`
    vs Type 7's `1.75` / `3.25`.

- **Continuity-correction toggles** on three nonparametric tests, all
  defaulting to `false` (matching scipy / R `correct=FALSE`):
  - `mann_whitney_u(x, y, [alternative], [continuity])` — set `true`
    for SAS PROC NPAR1WAY (Z = -2.5067, p = 0.0122 on `[1..5]` vs
    `[6..10]`).
  - `wilcoxon_signed_rank(x, y, [alternative], [continuity])` — set
    `true` for SAS PROC UNIVARIATE's asymptotic signed-rank Z.
  - `chisq_independence(row, col, [continuity])` — set `true` for
    Yates' (2x2 only; silently dropped on larger tables, matching
    `chisq.test(correct=TRUE)`). SAS-verified: χ² = 9.9556 on the
    (30, 10, 15, 25) table.

- **SPSS Portable (POR) export**: `COPY tbl TO 'file.por'`. Same type
  and NULL semantics as the SAV writer, with XPT-style strict
  column-name rules (≤ 8 chars uppercase, A-Z 0-9 \_) and no compression
  (POR is plain ASCII). The reader has supported `.por` since v0.1.0.

- **XPT version-8 export**: `COPY tbl TO 'file.xpt' (VERSION 8)` lifts
  the v5 column-name limit (8 chars) to 32 chars and raises the dataset
  name limit similarly. Default remains v5 for backward compatibility.
  v8 files round-trip through `read_stat()`, pyreadstat, haven, and R;
  some legacy SAS toolchains still expect v5.

- **Column-label propagation on export**: `COPY tbl TO
'file.{xpt,sas7bdat,sav,por}'` picks up DuckDB column comments
  (`COMMENT ON COLUMN tbl.col IS '...'`) and writes them as ReadStat
  variable labels — visible in SAS, SPSS, pyreadstat, haven, and R as
  the column's descriptive label. Only applies when the COPY source is
  a named base table; `COPY (SELECT …) TO …` writes empty labels. XPT
  v8 stores labels longer than 40 chars in the `LABELV8` long-label
  subrecord.

- **`read_stat_metadata(path, [format], [encoding])`** — table function
  returning one row per variable with `(column_name, type, format,
label)`, without scanning the data. Useful for inspecting SAS / SPSS
  / Stata files before importing, and for verifying that column
  comments propagated through to ReadStat variable labels on export.

- **Local mingw build targets**: `make mingw_release` produces a
  `windows_amd64_mingw`-stamped extension for loading into mingw-built
  DuckDB hosts. `make zig_mingw_release` does the same with zig's
  bundled clang + libc++ for libc++-linked DuckDB hosts (e.g. the
  zig-bundled DuckDB inside `kolilang` with `link_libcpp = true`). See the
  README's "Building with MinGW" / "Building with zig" sections.

- **SAS compatibility section** in the README — single-table reference
  for every per-call toggle and how to set it to reproduce SAS PROC
  output exactly.

- **Test suite expanded from 32 to 39 cases / 848 to 1117 assertions.**
  New `.test` files for `anova_oneway`, `chisq_independence`,
  `chisq_goodness_of_fit`, `jarque_bera`, `summary_stats`,
  `distribution_functions`, `sign_test`, plus the rank-correlation
  tests. Reference values are R 4.5.3-verified via an out-of-tree
  script. Backfills `pearson_test.test`, which was previously missing.

### Fixed

- `pearson_test` and `spearman_test` no longer return `p_value = 0`
  when `|r| = 1` produces an infinite t-statistic. The hard-coded
  short-circuit was wrong for one-sided alternatives (`r = 1` with
  `alternative = 'less'` must give `p = 1`, not `0`). `StudentTCDF`
  handles `±inf` correctly; the short-circuit is removed.

- Readstat's `iconv` cast in `readstat_convert.c` mismatched
  `win_iconv`'s `WINICONV_CONST char **` by one `const`, which mingw
  GCC ≥ 15 (the toolchain on `windows-latest` after early-May 2026)
  rejects as an error. CMakeLists now defines `ICONV_CONST=const` on
  Windows so the typedef chain lines up.

## [0.2.0-bring-out-your-dead] - 2026-05-03

### Added

- **VISUALIZE — Grammar of Graphics for SQL.** New `VISUALIZE … FROM <table> DRAW <mark>`
  parser extension that compiles at plan time into a Vega-Lite v5 spec plus one SQL
  string per layer, returned as `(spec VARCHAR, layer_sqls MAP(VARCHAR, VARCHAR))`.
  Clients (e.g. Bedevere Wise in DuckDB-WASM) execute each layer's SQL and feed Arrow
  rows into vega-embed via the `datasets` API — no server-side rendering. Supports
  11 marks (`point`, `line`, `bar`, `histogram`, `text`, `area`, `rule`, `tick`,
  `errorbar`, `errorband`, `boxplot`), 12 aesthetic channels, multi-layer overlays
  (`DRAW point DRAW line`), `FACET BY <expr> [ROWS|COLS]`, `SCALE` clauses
  (`TO <scheme>` for color schemes, `ZERO true|false`, `DOMAIN <lo> <hi>`),
  type-annotated aesthetics (`year AS color:ordinal`), and SQL expressions in
  mappings (`bill_len * 2 AS x`, `coalesce(a, b) AS x`). Marks are registered
  through a catalog-mediated registry (`visualize_mark_v1_<name>` scalar functions),
  so other extensions can ship custom marks without modifying stats_duck.
- `COPY tbl TO 'file.xpt'` — write SAS Transport (XPT v5) files via ReadStat.
  Supports BOOLEAN, all integer/float/decimal types, VARCHAR, DATE, TIMESTAMP, and
  TIME columns. Numeric NULLs round-trip as SAS system-missing; VARCHAR NULLs
  collapse to empty strings (SAS character columns have no NULL/empty distinction).
  Output goes through DuckDB's `FileSystem` so registered/remote/WASM paths work
  the same as `read_stat()`. Optional `LABEL` and `TABLE_NAME` options. XPT v5
  column-name rules (≤ 8 chars uppercase, A-Z 0-9 \_) are validated at bind — no
  silent truncation. Buffers the full result set in a `ColumnDataCollection`
  (spillable via DuckDB's buffer manager) before emitting, since ReadStat's writer
  requires the row count up front.
- `COPY tbl TO 'file.sas7bdat'` — write SAS7BDAT files via ReadStat. Same type and
  NULL semantics as XPT, but allows ≤ 32-char mixed-case column names. Optional
  `LABEL` and `COMPRESSION` (`'none'` / `'rows'`) options. **Caveat:** ReadStat's
  SAS7BDAT writer is reverse-engineered, and the produced files round-trip through
  ReadStat-family readers (this extension's `read_stat()`, pyreadstat, haven, R)
  but **are not opened by real SAS / SAS Universal Viewer / SAS OnDemand**. This
  is a long-standing upstream limitation. Use XPT if you need SAS-native readability.
- `COPY tbl TO 'file.sav'` — write SPSS SAV files via ReadStat. Same scaffolding
  as the SAS exports; uses SPSS-native epoch (seconds since 1582-10-14) and SPSS
  format strings (`DATE11`, `DATETIME20`, `TIME8`) for temporal columns. Optional
  `LABEL` and `COMPRESSION` (`'none'` / `'rows'`) options.

### Changed

- Target DuckDB v1.5.1 (up from v1.2.2). Extensions built for 0.1.x are
  not ABI-compatible and must be reinstalled.
- Switched from the `ExtensionUtil::RegisterFunction(db, ...)` API to the
  newer `ExtensionLoader::RegisterFunction(...)` pattern required by
  DuckDB v1.5.x.
- Re-enabled `linux_amd64_musl` CI job (the upstream Alpine Dockerfile bug
  that affected v1.2.2 is fixed in v1.5.1's extension-ci-tools).

## [0.1.0-mortician] - 2026-04-13

First public release.

### Hypothesis tests (aggregate functions)

- `ttest_1samp(column, [mu], [alpha], [alternative])` — one-sample t-test.
- `ttest_2samp(column1, column2, [equal_var], [alpha], [alternative])` — two-sample t-test (Welch's by default, Student's pooled when `equal_var := true`).
- `ttest_paired(column1, column2, [alpha], [alternative])` — paired t-test.
- `mann_whitney_u(column1, column2, [alternative])` — Mann–Whitney U test (Wilcoxon rank-sum).
- `wilcoxon_signed_rank(column1, column2, [alternative])` — Wilcoxon signed-rank test.
- `pearson_test(x, y, [alpha], [alternative])` — Pearson correlation with t-test significance and Fisher-z confidence interval.
- `anova_oneway(value, group)` — one-way ANOVA with F-statistic, p-value, SS, and eta-squared.
- `chisq_independence(row, col)` — chi-square test of independence on a contingency table.
- `chisq_goodness_of_fit(category)` — chi-square goodness-of-fit against the uniform distribution.
- `jarque_bera(column)` — Jarque–Bera normality test based on skewness and kurtosis.

### Descriptive statistics (aggregate functions)

- `summary_stats(column)` — returns n, n_missing, mean, sd, variance, min, q1, median, q3, max, iqr, skewness, and excess kurtosis as a STRUCT.

### Distribution functions (scalar)

- `dnorm` / `pnorm` / `qnorm` — normal distribution PDF, CDF, and quantile (1–3 argument overloads).
- `dt` / `pt` / `qt` — Student's t distribution.
- `dchisq` / `pchisq` / `qchisq` — chi-square distribution.
- `df` / `pf` / `qf` — F distribution.

### Data import (table function)

- `read_stat(path, [format], [encoding])` — read SAS (`.sas7bdat`, `.xpt`), SPSS (`.sav`, `.zsav`, `.por`) and Stata (`.dta`) files via [ReadStat](https://github.com/WizardMac/ReadStat).
- Replacement scan so `SELECT * FROM 'data.sas7bdat'` works without an explicit `read_stat()` call.
- Automatic detection of date, datetime, and time columns from format metadata, converted to DuckDB temporal types.
- All ReadStat I/O is routed through DuckDB's `FileSystem`, enabling reads from `httpfs://`, `s3://`, registered WASM file buffers, and any other DuckDB-registered virtual filesystem.
- Non-UTF-8 strings (e.g., Windows-1252 in XPT files) are sanitized to valid UTF-8 with U+FFFD replacement.

### Build & CI

- Targets DuckDB v1.2.2.
- Builds for `linux_amd64`, `osx_amd64`, `osx_arm64`, `windows_amd64`, `windows_amd64_mingw`, `wasm_mvp`, `wasm_eh`, `wasm_threads`.
- Vendored `win_iconv` is always used on Windows; `find_package(Iconv)` is only consulted on non-Windows platforms.
- `linux_amd64_musl` is excluded due to a known upstream issue in the v1.2.2 extension-ci-tools Alpine Dockerfile.
- WASM binaries served via GitHub Pages at `https://caerbannogwhite.github.io/the-stats-duck`.

[0.9.0-here-s-your-nine-pence]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.9.0
[0.8.0-nothing]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.8.0
[0.7.0-what]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.7.0
[0.6.0-i-m-not-dead]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.6.0
[0.5.0-dead-person]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.5.0
[0.4.0-nine-pence]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.4.0
[0.3.2-here-s-one]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.3.2
[0.3.1-customer]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.3.1
[0.3.0-customer]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.3.0
[0.2.0-bring-out-your-dead]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.2.0
[0.1.0-mortician]: https://github.com/KoliStat/the-stats-duck/releases/tag/v0.1.0
