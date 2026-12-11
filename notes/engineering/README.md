# Engineering notes

Short writeups about non-obvious decisions and bugs that future contributors
(or future-us) will want to know about. Each note is dated and self-contained;
they are not living documentation, they are postmortems / decision records.

If you hit a subtle bug while developing on stats_duck and the fix was longer
than the diagnosis, please add a note here. It is much easier to find a thing
that has been written down than to re-derive it.

## Inventory

- [`2026-06-volatile-and-rng-bias.md`](2026-06-volatile-and-rng-bias.md) — two
  RNG pitfalls hit while building the `r*` random-sampling family: DuckDB's
  `UnaryExecutor` caches the lambda result for constant-vector inputs (the
  `VOLATILE` flag does not disable this), and MSVC's
  `std::uniform_real_distribution<double>` clips the upper tail. Fixes and
  diagnostic checklist.

- [`2026-06-xpt-reader-quadratic.md`](2026-06-xpt-reader-quadratic.md) — the
  `read_stat()` XPT/SAS/SPSS reader was O(N²) because it re-parsed the file per
  output chunk and ReadStat's `row_offset` reads-and-decodes skipped rows instead
  of seeking (and `bind` read the whole data section for the schema). Fix:
  parse-once buffering + header-only bind; why not a producer thread (WASM).

- [`2026-06-bootstrap-rng-portability.md`](2026-06-bootstrap-rng-portability.md) —
  `bootstrap`'s `seed` promised reproducibility, but `std::uniform_int_distribution`
  is implementation-defined, so the same seed produced different resample streams
  on libstdc++ / libc++ / MSVC. Fix: draw indices from `mt19937_64` directly with
  an unbiased rejection bound. General rule: consume the engine, not the distribution.

- [`2026-06-lm-fit-robust-se-aggregate.md`](2026-06-lm-fit-robust-se-aggregate.md)
  — why `lm_fit` (OLS aggregate with HC0–HC3 SEs) **can't stream**: HC2/HC3
  leverages `hᵢᵢ = xᵢᵀ(X'X)⁻¹xᵢ` and cluster scores don't reduce to sufficient
  statistics, so the state buffers raw rows. Also: building the first
  `LIST<STRUCT>` aggregate output, and why aggregates take positional constants
  (not `:=` named params) — which is what makes its coefficients by-position.

- [`2026-10-lin-hyp-rank-tolerance-and-scale.md`](2026-10-lin-hyp-rank-tolerance-and-scale.md)
  — `lin_hyp`'s joint test reported `df_num` 1 instead of 2, and an F of 9.47
  instead of 132.53, when one predictor was rescaled by 1e3 and another by
  1e-3. `linalg::pinv` decides the numerical rank against `1e-12 · σ_max`, and
  the matrix it was given carries variances on its diagonal, so widely
  different constraint scales read as redundant. Fix: equilibrate C by its
  diagonal first, `C⁻ = D·(D·C·D)⁻·D`. The design spec had mandated the
  unconditioned call. Applies to any kernel that inverts a covariance with
  `pinv`, `emmeans` (#21) included.

- [`2026-06-duckdb-version-must-match-duckdb-wasm.md`](2026-06-duckdb-version-must-match-duckdb-wasm.md)
  — `table_one()` crashed in `@duckdb/duckdb-wasm` with `r/t is not a function`.
  Overturned two hypotheses (the DuckDB version retarget and the `-sWASM_BIGINT`
  flag — `=1` actually LinkErrors, `=0` is required) before `wasm-dis` pinned the
  cause to **one** unresolved import: libc++ `std::__hash_memory`, pulled in by
  `std::unordered_map<std::string>` in anova/chisq and not exported by duckdb-wasm.
  Fixed by an in-extension string hash (`portable_string_hash.hpp`). Includes a
  reusable `@duckdb/duckdb-wasm` Node verification harness.

- [`2026-10-studentized-range-quadrature.md`](2026-10-studentized-range-quadrature.md)
  — the studentized range distribution (#21) passed all 224 scipy goldens, all
  four identities and the k = 2 closed form to 1.2e-15, while carrying a 1.8e-9
  error at k = 20. Why the closed-form case certifies nothing about the hard
  one, why self-convergence against an over-resolved copy of the same rule is
  the check that found it, why nodes beat panels for an entire integrand
  (48 x 2 is 2.3e-15 and 10 x 10 is 1.8e-9 at the same cost), and the branch
  point in `s^(df-1)` that leaves a non-integer df below 4 less accurate than
  the band. Also: `GammaP` stops after 200 terms, and an offline measurement
  against scipy's `chi2.ppf` puts the resulting drift in `ChiSquareQuantile`
  above about df = 1e4. Nothing in the repository tests that second claim.

- [`2026-10-statsmodels-hc-for-a-glm.md`](2026-10-statsmodels-hc-for-a-glm.md) —
  `GLM(...).fit(cov_type="HC2")` in statsmodels 0.15.0 returns HC0's standard
  errors and labels them HC2, and so do HC1 and HC3; an OLS fit distinguishes
  all four. `statsmodels/base/covtype.py` dispatches on
  `getattr(self, "cov_" + cov_type.upper(), None)`, `cov_HC0`–`cov_HC3` are
  defined only on `OLSResults`, and a GLM falls through to one
  `cov_white_simple` call. Measured against R on DS1, with the OLS control.
  R is the only available oracle for a GLM's HC2 and HC3. A #22 comment had
  told a later task to extend the fixture generator instead, which would have
  committed HC0's numbers three more times under three other names.

- [`2026-10-verifying-against-a-stale-binary.md`](2026-10-verifying-against-a-stale-binary.md)
  — two incidents (#20/#21) of a real command against a real binary giving a
  confident, wrong answer because the binary was not the one the diff
  produced. Piping `cmake --build` through `tail`/`head` reports `tail`'s
  exit status, not the build's, so a compile failure still "succeeds" — this
  is how an earlier task shipped a wrong claim about DuckDB's `VALUES`
  execution model. Separately, `build/release/Release/duckdb.exe` statically
  links `stats_duck` via the `shell` CMake target, so `LOAD` of a freshly
  built extension can be a silent no-op: the catalog already has the
  function, by name, from the stale static copy. How to detect each, and
  what to run instead.

- [`2026-11-aggregate-states-under-a-window.md`](2026-11-aggregate-states-under-a-window.md)
  — every aggregate crashed the process under `OVER ()` and `OVER (PARTITION
  BY ...)` while `GROUP BY` and framed windows worked (#69). DuckDB's
  constant-frame window aggregator hands `update` a CONSTANT state vector
  with one pointer for all rows when the aggregate has no `simple_update`,
  and every hand-written update read it as FLAT and indexed it by row. Fix:
  `compat::AggregateStates`, a unified-format read of the state vector. Why
  the ungrouped path never showed it, and why a crash test's evidence is the
  runner's exit code.

- [`2026-11-meta-wide-tables.md`](2026-11-meta-wide-tables.md) — `meta()`
  ended the process on DuckDB 2.0.0 for a table of about 350 columns (#105).
  It asked for one `count(DISTINCT col)` per column in one query, and DuckDB
  2.0 plans each DISTINCT aggregate as one more level of a nested plan. Fix:
  the counts are asked for in batches of 32 columns. Why the optimizer
  setting is not an option for an extension, why each batch keeps its own row
  count, and the timings behind 32.

- [`2026-10-duckdb-v2-port.md`](2026-10-duckdb-v2-port.md) — one source
  tree builds on DuckDB 1.4, 1.5 and 2.0 through `src/include/duckdb_compat.hpp`,
  detected with `__has_include`. What 2.0 changed in shape (the aggregate bind
  and Init signatures, the parser extension's parse callback) and what it
  removed. The transformer's counts were wrong five times and the compiler
  right. Then five things the compiler could not see and the suite did: a
  keyword-only parameter without a default is required, the parse callback
  must report consumed tokens from a view without byte offsets, a throwing
  scalar function must be marked fallible, `row()` is a TUPLE, and the arrow
  lambda is rejected. Also: 2.0 links an extension into `unittest` only on
  request, and a suite with every file skipped still exits 0.

- [`2026-11-statement-claim-on-tokens.md`](2026-11-statement-claim-on-tokens.md) —
  the parser extension decided which statements were ours with a private byte
  scan while the grammar tokenized the same text its own way, and the two
  disagreed on comments, string literals and a CTE named `visualize` (#86).
  Fix: one claim function in the grammar, on the grammar's tokens, that walks
  the `WITH` block by its structure. Why a tokenizer error does not decide
  ownership, what the DuckDB 2.0 token adapter cannot know (spacing), and why
  negative tests pin `Parser Error` only.

- [`2026-11-tail-probabilities.md`](2026-11-tail-probabilities.md) — `pnorm(-8.5)`
  was 0 and every test and fitter reported a `p_value` of exactly 0 below
  about 1e-16 (#81). The special functions were accurate; the digits were lost
  in two subtractions, `1 + erf` in the normal CDF and `1 - CDF` at every
  p-value site. Fix: `erfc`, and an upper-tail function per reference
  distribution (normal, t, chi-square, F) from the complementary incomplete
  beta and gamma. Why the Tukey tail keeps `1 - CDF`, and why the tests pin a
  ratio to scipy's survival function rounded to six places rather than the
  p-value's digits.

- [`2026-11-tukey-multiplier-cache.md`](2026-11-tukey-multiplier-cache.md) —
  `emmeans` with `adjust = 'tukey'` searched the studentized-range quantile
  on every row, 15 of 17.8 s over 1000 rows (#72). The quantile depends only
  on `(alpha, k, df)`, so a small per-thread cache keeps the last sixteen
  triples: 2.8 s on the same rows, unchanged when every row brings its own
  `df`. Why `thread_local` rather than a mutex, and why a timing outlier is
  measured twice before it is quoted.

- [`2026-11-scale-reverse-via-binned.md`](2026-11-scale-reverse-via-binned.md) —
  `SCALE ... SETTING reverse => true`, `VIA <transform>` and `SCALE BINNED`
  (#98). Four findings: the `=>` arrow is one token or three depending on the
  DuckDB line, Vega-Lite drops a scale type that does not fit the field's
  type, Vega-Lite bins in data units where upstream bins in transformed units,
  and `symlog` is only close to upstream's pseudo-log curves. Added later:
  `VIA linear` writes no scale type, because an explicit one turns a binned
  color into a gradient, and the last `VIA` of a channel decides.

- [`2026-12-channel-types-from-columns.md`](2026-12-channel-types-from-columns.md) —
  a boxplot by a text column came out empty, because `VISUALIZE` wrote
  `quantitative` for `x` without a look at the column (#39). The generator now
  binds each layer SQL and reads the column types. Why leaving the type out
  does not work, why the bind runs on the statement's own context and on the
  layer SQL, which types change and which stay, what happens when the bind
  fails, and the check in Vega. Open: a fit over a date column when the rows
  carry text.

- [`2026-12-vega-lite-v6-schema.md`](2026-12-vega-lite-v6-schema.md) —
  `VISUALIZE` names the Vega-Lite v6 schema (#40). What the address does in
  vega-embed, and what differs between Vega-Lite 5 and 6 for our specs: the
  default size and the ARIA text, nothing in the marks. How the check works
  (validate, compile and draw under both versions). Found on the way: a facet
  over two layers draws nothing, `x2` and `y2` carry a type that the schema
  forbids, the schema rejects the `order` value that it recommends, and two
  tutorial examples read tables that do not exist.

- [`2026-11-duckdb2-vector-sizes.md`](2026-11-duckdb2-vector-sizes.md) —
  seven table functions set a chunk's row count and left its vectors at size
  0 (#79). No test showed a wrong result. `SET debug_verification_mode =
  'VERIFY_VECTORS'` on DuckDB 2.0 failed them with `DataChunk::Verify - size
  mismatch`. Fix: `compat::SetCardinality`, which calls `SetChildCardinality`
  on 2.0. A script lists deprecated calls, and a CI job runs it.

- [`2026-12-read-stat-late-errors.md`](2026-12-read-stat-late-errors.md) —
  `read_stat` returned a shorter table without a message when a file was
  damaged, and its last row held values of another row (#107). Five causes,
  among them two in ReadStat: it accepts an XPT file that ends inside a row, and
  its SAS7BDAT reader does not notice a failed read. Fix: an error, with
  `ignore_errors := true` for the complete rows before it. How a stricter reader
  was checked on 728 public files and 3,723 cut ones, what cannot be noticed, and
  how to damage a file in SQL for a test.

- [`2026-12-readstat-update.md`](2026-12-readstat-update.md) — ReadStat moved by 114
  commits (#111). All SQL tests passed, and 15 public SAS files had lost their
  dates, because the new version reports a format with its width. Behind it was an
  older fault: the date system was guessed from the format, so `DATETIME20.` in an
  XPT file was 377 years off. Also: deleted rows, several datasets in an XPT file,
  what changed on 739 public files, and the steps for the next update.

- [`2026-12-sas-calendar-after-4000.md`](2026-12-sas-calendar-after-4000.md) —
  SAS leaves out 29 February in the years 4000 and 8000, and DuckDB does not.
  So `read_stat` read 31DEC9999 as 9999-12-29, and `COPY` stored dates that SAS
  shows one or two days later. Our round-trip tests could not see it; test
  files of haven and pandas did. The reader now adds the left-out days for SAS
  files and the writer takes them away.
