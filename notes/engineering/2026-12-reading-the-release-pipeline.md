# What a result of the release pipeline means

Date: 2026-12-10. Found while releasing 0.9.1.

Three results of the pipeline do not mean what they seem to mean. The first
one put a wrong sentence into two release notes. The second one was taken for
a random fault.

## 1. A green deploy job uploads nothing

The pipeline has a stage "Deploy extension binaries". It comes from the
extension template. On `main` it runs nine jobs, "Deploy to nightly
(<platform>)", and all of them end with success.

No file is uploaded. Each job calls DuckDB's
`scripts/extension-upload-single.sh`. The script checks `AWS_ACCESS_KEY_ID`
first. This repository has no keys, so the script prints

    No AWS key found, skipping..

and ends with exit code 0. The line is in all nine jobs of run 48651719693
(0.9.1) and in run 40727800984 (0.9.0).

So users get the extension in two ways only:

- The community registry builds the native binaries from source, at the
  commit in its `description.yml`.
- GitHub Pages serves the browser files in `docs/`.

The binaries that the pipeline builds stay with the run as artifacts for 90
days. The 0.9.1 run has 29 of them.

Two texts were wrong because of this:

- The release notes of 0.9.0 and 0.9.1 said "Native binaries for DuckDB v1.5.6
  are deployed by the release pipeline".
- The 0.10 plan asked whether a tag should start a second deploy, named by the
  tag. There is nothing to decide. Neither run uploads.

The build jobs keep their use. They build and test on every platform against
three DuckDB lines. They use DuckDB's extension CI tools, and so does the
registry.

Open: keep the stage or remove it. It costs ten short jobs on each push to
`main`. With keys and a bucket of our own it would do the upload. #46 lists a
signed repository of our own.

## 2. A red Windows arm64 job can be the runner image

On 2026-12-10 the job `windows_arm64` of the DuckDB 2.0 line failed twice in
the step "Setup / Ccache":

    /usr/bin/bash: line 1: unzip: command not found
    Restoring cache failed: Error: The process 'C:\Program Files\Git\bin\sh.exe' failed with exit code 127

The two Windows x64 jobs of the same matrix were cancelled with it. A rerun
passed, so we took it for a random fault. It is not. Four arm64 jobs ran that
day:

| Start (UTC) | Image `windows-11-vs2026-arm64` | Git for Windows | Result |
|---|---|---|---|
| 20:05 | 20261207.238.1 | 2.56.1.windows.2 | `unzip` missing, failed |
| 20:50 | 20261127.230.1 | 2.56.1.windows.1 | passed |
| 21:42 | 20261127.230.1 | 2.56.1.windows.1 | passed |
| 22:02 | 20261207.238.1 | 2.56.1.windows.2 | `unzip` missing, failed |

The result follows the image. Git for Windows 2.56.1.windows.2 no longer
ships `unzip`. `hendrikmuhs/ccache-action` downloads ccache as a zip file on
arm64 and calls `unzip` through Git's `sh.exe`.

Windows x64 is not affected. Those images have ccache at
`C:\Strawberry\c\bin\ccache.exe`, so the action downloads nothing. A x64 job
passed on the new image 20261207.335.1.

GitHub moves its runners to a new image over several days. In that time a
rerun passes when the job gets a runner with the old image. After that it
fails every time, until the tools are fixed.

It is reported upstream. All three were open on 2026-12-10:
actions/runner-images#15504, hendrikmuhs/ccache-action#487 and
duckdb/extension-ci-tools#505. Only the 2.0 line builds `windows_arm64`, with
the tools of the branch `v2.0-cyanoptera`, so the fix has to reach that
branch. The registry builds `windows_arm64` for us with the same tools.

How to tell: each job log starts with the runner image and its version.
Compare a failed job with a passed one. If the versions differ, suspect the
image before the code and before chance.

## 3. A cancelled macOS job without steps is GitHub's capacity

A macOS job sometimes ends as cancelled after 15 to 25 minutes, and no step
has run. Its annotation reads "The job was not acquired by Runner of type
hosted even after multiple attempts". GitHub had no free runner. It happened
in the 0.9 cycle and again on 2026-12-10, to `osx_amd64` of the LTS line.

`gh run rerun <id> --failed` runs the cancelled jobs again. The command works
only after the whole run has ended.

## Reading a run

- Green deploy jobs: no upload happened. Do not write "deployed" in release
  notes.
- Red `windows_arm64` in "Setup / Ccache": look for `unzip: command not found`
  and compare the image versions.
- Cancelled macOS job without steps: run the failed jobs again when the run
  has ended.
