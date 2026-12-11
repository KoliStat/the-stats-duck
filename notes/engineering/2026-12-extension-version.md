# One release reported two versions, one per DuckDB line

Date: 2026-12-11. Issue #49. Branch `feat/49-extension-version`.

## What happened

Issue #49 asked for the release tag where a build shows its commit hash. The
value in question is the version field at the end of the extension file.
DuckDB reads it and shows it as `extension_version` in `duckdb_extensions()`.

These are the files of release 0.9.0 that the community registry serves:

| Built for DuckDB | Reported version |
| --- | --- |
| v2.0.1 | `v0.9.0` |
| v2.0.0 | `v0.9.0` |
| v1.5.6 | `98aa4e3` |

The three were built from one commit, and that commit has the tag `v0.9.0`.
The files under `docs/v1.4.3` for release 0.9.1 report `a615ad2`.

## Why

There are two causes.

### DuckDB 1.x never finds the tag

DuckDB sets the version of an extension in `duckdb_extension_generate_version`.
It runs `git describe` in the source directory of the extension. When the
answer has the form of a version tag, the answer is the version. Otherwise the
version is the short commit hash.

This is the line in DuckDB 1.4.3. It is the same in 1.4.5, 1.5.0, 1.5.1, 1.5.5
and 1.5.6:

```cmake
COMMAND ${GIT_EXECUTABLE} describe --tags --always --match '${VERSIONING_TAG_MATCH}'
```

CMake has no single-quoted strings. The two quote characters are part of the
argument, so git gets the pattern `'v*.*.*'` with the quotes in it. No tag
starts with a quote character, so no tag matches. `--always` then makes git
print the short hash. The hash does not have the form of a tag, and the hash
is the version.

DuckDB 2.0.0 writes `"${VERSIONING_TAG_MATCH}"`, and there the rule finds the
tag.

Both forms, run through `cmake -P` on this repository:

| Commit | 1.x form | 2.x form |
| --- | --- | --- |
| the commit of `v0.9.1` | `f2a7d86` | `v0.9.1` |
| the commit of `v0.9.0` | `98aa4e3` | `v0.9.0` |
| 66 commits after `v0.9.1` | `d2bdb18` | `v0.9.1-66-gd2bdb18` |

The last answer does not have the form of a tag, so DuckDB 2.x uses the hash
for that commit.

### The files under `docs/` are built before the tag exists

The release process builds the three wasm files on the release branch. The
merge into `main` and the tag come later. No rule can find a tag that is not
there yet. This cause does not depend on the DuckDB version.

## The fix

`extension_config.cmake` now finds the version and passes it to
`duckdb_extension_load` as `EXTENSION_VERSION`. It has three rules, in this
order:

1. `STATS_DUCK_VERSION` in the environment names the version by hand.
2. A commit with a release tag reports the tag.
3. In any other case the config passes no version. DuckDB then writes the
   short commit hash, as before.

Rule 2 covers the first cause and rule 1 the second.

### Choices

- **The tags of the commit, not `git describe`.** The config runs
  `git tag --points-at HEAD` and keeps the tags of the form
  `vMAJOR.MINOR.PATCH`. `git describe --match 'v*.*.*'` also matches a tag
  such as `v1.2.3.4`, and it can then hide a release tag on the same commit.
  For a commit with the tags `v1.2.3.4` and `v3.4.5` it prints `v1.2.3.4`,
  which is not a version, so the build would report the hash.
- **The pre-release form counts.** DuckDB accepts a tag such as `v2.0.0-rc1`.
  If the config did not, such a build would report the tag on DuckDB 2.x and
  the hash on 1.x, which is the fault that this change removes. When a commit
  has both `v2.0.0-rc1` and `v2.0.0`, the config takes `v2.0.0`.
- **An environment variable, not a CMake variable.** A value given with `-D`
  stays in `CMakeCache.txt`. The build tree would report that version for
  every later commit. The environment variable is read at each configure and
  leaves nothing behind. `make` and a workflow both pass it without a change.
- **The form of the variable is checked.** `STATS_DUCK_VERSION=0.10.0` stops
  the configure with a message. Without the check the release would report
  `0.10.0` in the files under `docs/` and `v0.10.0` in the registry files.
- **Rule 3 stays with DuckDB.** The config does not compute the hash itself.
  DuckDB 2.0.1 has its own rule for which commit to name, and a build of a
  commit without a tag reports what it reported before this change.

## What a build needs for rule 2

- **The tags.** The distribution workflow checks out with `fetch-depth: 0`,
  which fetches them. A shallow clone has no tags and reports the hash.
- **The tag before the build.** The release process tags the merge commit and
  then asks the registry to build, so the registry sees the tag.
- **A configure step.** The version is set when CMake configures. `make`
  configures on every run. `cmake --build` alone does not, so a build tree
  keeps the version of its last configure. The local trees reported `0dc9baa`
  when HEAD was 14 commits later.

## How to read the version of a file

DuckDB writes eight fields of 32 bytes at the end of an extension file, last
field first, and 256 bytes for a signature after them
(`scripts/append_metadata.cmake` in DuckDB). The extension version is the
fourth field. This prints it:

```bash
tail -c 512 stats_duck.duckdb_extension.wasm | head -c 160 | tail -c 32 | tr -d '\0'
```

With `head -c 192` the same line prints the DuckDB version, and with
`head -c 224` the platform.

## How it was checked

- **The rule.** `scripts/test-extension-version.sh` has 20 cases. It puts a
  copy of the config into small git repositories and runs it with a stand-in
  for `duckdb_extension_load`. Before the change, 13 of the first 17 cases
  failed: every case that expects a version. The test also fails on four
  broken copies of the config, each time at the case that names the fault:
  all tags of the repository instead of the tags of the commit, a release
  form without its end, no version sort, and no check of the variable.
- **Real commits.** In a clone of this repository the config gives `v0.9.1`,
  `v0.9.0`, `v0.8.0` and `v0.1.0` for the commits of those tags, and no
  version for the head of `v0.10`.
- **A build with the variable.** With `STATS_DUCK_VERSION=v9.9.9` on DuckDB
  1.4.3 the shell reports `v9.9.9`, and the extension file has `v9.9.9` in
  its version field. This holds for the MSVC build and for the `wasm_eh`
  build. The wasm check passes its 22 probes on that file. On DuckDB 2.0.0
  the configure step names `v9.9.9`. No 2.0.0 binary was built with it.
- **A build without it.** The same builds report `6cbc151`, the hash of the
  commit. DuckDB 2.0.0 reports `6cbc15125c`: it writes ten characters of the
  hash where DuckDB 1.x writes seven.
- **The suite.** 3,867 assertions in 83 files pass on DuckDB 1.4.3 and on
  2.0.0, and on 2.0.0 with `VERIFY_VECTORS`.
- **The wasm check.** With `STATS_DUCK_VERSION=v9.9.9` and a file that reports
  `6cbc151`, it stops with `VERIFY_FAIL` and exit code 1. Before the change it
  printed `PROBE_DONE`.

Not checked: a build of a real tagged commit, and a build on DuckDB 1.4.5,
1.5.6 or 2.0.1. Their CMake code takes the version from the config in the
same lines as 1.4.3 and 2.0.0.

## Not done

- A copy of the source inside another git repository takes the release tag of
  that repository. DuckDB's own rule does the same on 2.x, and the config
  follows it.
- A version of more than 32 characters is cut in the file, and not in the
  function that DuckDB calls for a linked extension. The config does not check
  the length. `v0.10.0` has 7 characters.
- On DuckDB 1.x a new version recompiles every source file of the extension,
  because DuckDB defines `EXT_VERSION_STATS_DUCK` for all of them. DuckDB 2.0
  has `set_extension_version_sources` to name the one file that reads it.
  `CMakeLists.txt` does not call it yet.
