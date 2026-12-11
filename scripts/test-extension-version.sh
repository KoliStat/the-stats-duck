#!/usr/bin/env bash
# Tests which version extension_config.cmake asks DuckDB to stamp on a build
# of the extension (#49).
#
# The script makes small git repositories in a temporary directory and puts a
# copy of extension_config.cmake in each one. It then runs the copy with a
# stand-in for DuckDB's duckdb_extension_load, which prints the version that
# the config passes. An empty version means that the config leaves the version
# to DuckDB, and DuckDB writes the short commit hash.
#
# It needs git and cmake. It builds nothing.
#
# Usage: bash scripts/test-extension-version.sh [<config file>]
#
# <config file> is the file to test. The default is extension_config.cmake of
# this repository. The Checks workflow passes a copy with a broken rule, to
# show that the test can fail.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="${1:-$repo_root/extension_config.cmake}"
if [[ ! -f "$config" ]]; then
	echo "FAIL: no such config file: $config"
	exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# cmake and git can be native Windows programs. They need Windows paths.
if command -v cygpath >/dev/null 2>&1; then
	work="$(cygpath -m "$work")"
	config="$(cygpath -m "$config")"
fi

# The repositories must not depend on the git configuration of this machine,
# and git must not find a repository above the temporary directory.
: > "$work/gitconfig"
export GIT_CONFIG_GLOBAL="$work/gitconfig"
export GIT_CONFIG_NOSYSTEM=1
export GIT_CEILING_DIRECTORIES="$work"
export GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.invalid
export GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.invalid
unset STATS_DUCK_VERSION

# The stand-in reads its arguments as DuckDB does, under the CMake policies that
# DuckDB asks for.
cat > "$work/probe.cmake" <<'EOF'
cmake_minimum_required(VERSION 3.5...3.29)
function(duckdb_extension_load NAME)
    set(options DONT_BUILD LOAD_TESTS APPLY_PATCHES)
    set(oneValueArgs SOURCE_DIR INCLUDE_DIR TEST_DIR GIT_URL GIT_TAG SUBMODULES EXTENSION_VERSION LINKED_LIBS)
    cmake_parse_arguments(duckdb_extension_load "${options}" "${oneValueArgs}" "" ${ARGN})
    message("version=[${duckdb_extension_load_EXTENSION_VERSION}]")
endfunction()
include("${CONFIG}")
EOF

# plain_dir <name>: a directory with the config and no git repository.
plain_dir() {
	local dir="$work/$1"
	mkdir -p "$dir"
	cp "$config" "$dir/extension_config.cmake"
	echo "$dir"
}

# new_repo <name>: a git repository with the config and one commit.
new_repo() {
	local dir
	dir="$(plain_dir "$1")"
	git -c init.defaultBranch=main -C "$dir" init -q
	echo one > "$dir/file.txt"
	git -C "$dir" add file.txt
	git -C "$dir" commit -q -m "first"
	echo "$dir"
}

# version_of <dir> [<cmake argument>...]: the version that the config in <dir>
# passes to DuckDB. A run that stops with an error gives
# "CMAKE ERROR: <the output>".
version_of() {
	local out line
	if ! out="$(cmake -DCONFIG="$1/extension_config.cmake" "${@:2}" -P "$work/probe.cmake" 2>&1)"; then
		echo "CMAKE ERROR: $(tr '\r\n' '  ' <<<"$out")"
		return
	fi
	out="${out//$'\r'/}"
	line="$(grep '^version=\[' <<<"$out" || true)"
	if [[ -z "$line" ]]; then
		echo "NO RESULT: $(tr '\n' ' ' <<<"$out")"
		return
	fi
	line="${line#version=[}"
	echo "${line%]}"
}

cases=0
failures=0

# check <what the case shows> <expected> <actual>
check() {
	cases=$((cases + 1))
	if [[ "$2" == "$3" ]]; then
		echo "ok    $1"
	else
		echo "FAIL  $1: expected [$2], got [$3]"
		failures=$((failures + 1))
	fi
}

# check_stops <what the case shows> <actual> <text that the error must hold>...
check_stops() {
	local name="$1" actual="$2" text
	shift 2
	cases=$((cases + 1))
	if [[ "$actual" != "CMAKE ERROR: "* ]]; then
		echo "FAIL  $name: expected an error, got [$actual]"
		failures=$((failures + 1))
		return
	fi
	for text in "$@"; do
		if [[ "$actual" != *"$text"* ]]; then
			echo "FAIL  $name: the error does not hold [$text]: $actual"
			failures=$((failures + 1))
			return
		fi
	done
	echo "ok    $name"
}

# --- A build that is not a release: the version is left to DuckDB. ---

dir="$(plain_dir no-git)"
check "outside a git repository the version is left to DuckDB" "" "$(version_of "$dir")"

repo="$(new_repo no-tag)"
check "a commit without a tag is left to DuckDB" "" "$(version_of "$repo")"

repo="$(new_repo after-the-tag)"
git -C "$repo" tag v1.2.3
echo two > "$repo/file.txt"
git -C "$repo" commit -q -a -m "second"
check "a commit after the release tag is left to DuckDB" "" "$(version_of "$repo")"

# CMake splits a list at each semicolon. The tag below must stay one tag.
repo="$(new_repo tag-with-semicolon)"
git -C "$repo" tag 'x;v7.7.7'
check "a tag that holds a semicolon is one tag, not two" "" "$(version_of "$repo")"

repo="$(new_repo other-tags)"
for tag in nightly v1.2 1.2.3 v1.2.3.4 v1.2.x release-v1.2.3 v1.2.3-; do
	git -C "$repo" tag "$tag"
done
check "a tag of another form is not a release tag" "" "$(version_of "$repo")"

# --- A release: the commit has a tag vMAJOR.MINOR.PATCH. ---

git -C "$repo" tag v3.4.5
check "the release tag is found among other tags" "v3.4.5" "$(version_of "$repo")"

repo="$(new_repo lightweight-tag)"
git -C "$repo" tag v1.2.3
check "a commit with the tag v1.2.3 reports v1.2.3" "v1.2.3" "$(version_of "$repo")"

repo="$(new_repo annotated-tag)"
git -C "$repo" tag -a v0.10.0 -m "0.10.0-here"
check "an annotated tag counts" "v0.10.0" "$(version_of "$repo")"

repo="$(new_repo two-digit-parts)"
git -C "$repo" tag v10.20.30
check "each part can have several digits" "v10.20.30" "$(version_of "$repo")"

repo="$(new_repo release-candidate)"
git -C "$repo" tag v2.0.0-rc1
check "a pre-release tag counts, as it does in DuckDB" "v2.0.0-rc1" "$(version_of "$repo")"

git -C "$repo" tag v2.0.0
check "the release tag goes before a pre-release tag on the same commit" "v2.0.0" "$(version_of "$repo")"

repo="$(new_repo two-release-tags)"
git -C "$repo" tag v1.9.0
git -C "$repo" tag v1.10.0
check "of two release tags on one commit the higher version counts" "v1.10.0" "$(version_of "$repo")"

# A CMake cache can hold the path of a git that is gone. DuckDB reports that
# itself. The config must not stop the configure before DuckDB does.
check "when git does not run, the version is left to DuckDB" "" \
	"$(version_of "$repo" -DGIT_EXECUTABLE="$work/no-such-git")"

# --- STATS_DUCK_VERSION names the version by hand. ---

repo="$(new_repo by-hand)"
check "STATS_DUCK_VERSION names the version of a commit without a tag" "v9.8.7" \
	"$(STATS_DUCK_VERSION=v9.8.7 version_of "$repo")"

git -C "$repo" tag v1.2.3
check "STATS_DUCK_VERSION goes before the tag" "v9.8.7" "$(STATS_DUCK_VERSION=v9.8.7 version_of "$repo")"
check "an empty STATS_DUCK_VERSION is the same as none" "v1.2.3" "$(STATS_DUCK_VERSION= version_of "$repo")"

dir="$(plain_dir by-hand-no-git)"
check "STATS_DUCK_VERSION works outside a git repository" "v9.8.7" \
	"$(STATS_DUCK_VERSION=v9.8.7 version_of "$dir")"

# cmd.exe keeps the space before && in `set STATS_DUCK_VERSION=v0.10.0 && make`.
check "spaces around STATS_DUCK_VERSION do not count" "v9.8.7" \
	"$(STATS_DUCK_VERSION=' v9.8.7 ' version_of "$dir")"

check_stops "STATS_DUCK_VERSION without the v stops the configure" \
	"$(STATS_DUCK_VERSION=0.10.0 version_of "$repo")" "STATS_DUCK_VERSION" "0.10.0" "vMAJOR.MINOR.PATCH"
check_stops "STATS_DUCK_VERSION with two parts stops the configure" \
	"$(STATS_DUCK_VERSION=v0.10 version_of "$repo")" "STATS_DUCK_VERSION" "v0.10" "vMAJOR.MINOR.PATCH"

if ((failures > 0)); then
	echo "FAIL: $failures of $cases cases"
	exit 1
fi
echo "PASS: $cases cases"
