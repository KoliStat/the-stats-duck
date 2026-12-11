# The version that a build of the extension reports: the extension_version
# column of duckdb_extensions(), and the version field at the end of the
# extension file.
#
#   1. STATS_DUCK_VERSION in the environment names the version by hand. A
#      build that runs before the release tag exists needs it. The docs build
#      of a release is such a build.
#   2. A commit with a release tag reports the tag, for example v0.10.0.
#   3. Any other build is left to DuckDB, which reports the short commit hash.
#
# DuckDB has rule 2 as well. DuckDB 1.x passes the tag pattern to git with
# quote characters around it, so no tag matches, and a release reports its
# hash. DuckDB 2.x passes the pattern without them. With this function a
# release reports the same version on every DuckDB version (#49).
#
# scripts/test-extension-version.sh tests the rules.
function(stats_duck_version OUTPUT_VAR SOURCE_DIR)
    # The form that DuckDB accepts as a version tag: vMAJOR.MINOR.PATCH, and
    # the same with a pre-release suffix such as -rc1.
    set(RELEASE_FORM "^v[0-9]+\\.[0-9]+\\.[0-9]+$")
    set(PRE_RELEASE_FORM "^v[0-9]+\\.[0-9]+\\.[0-9]+-[a-zA-Z0-9.]+$")

    # cmd.exe keeps the space before && in `set STATS_DUCK_VERSION=v0.10.0 && make`.
    string(STRIP "$ENV{STATS_DUCK_VERSION}" BY_HAND)
    if(NOT BY_HAND STREQUAL "")
        if(NOT BY_HAND MATCHES "${RELEASE_FORM}" AND NOT BY_HAND MATCHES "${PRE_RELEASE_FORM}")
            message(FATAL_ERROR
                    "STATS_DUCK_VERSION is '${BY_HAND}'. It must have the form of a release tag, "
                    "vMAJOR.MINOR.PATCH, for example v0.10.0.")
        endif()
        set(${OUTPUT_VAR} "${BY_HAND}" PARENT_SCOPE)
        return()
    endif()

    set(${OUTPUT_VAR} "" PARENT_SCOPE)
    find_package(Git QUIET)
    if(NOT Git_FOUND)
        return()
    endif()
    # The tags of the commit, in the order of their versions.
    execute_process(
            COMMAND ${GIT_EXECUTABLE} tag --points-at HEAD --sort=version:refname
            WORKING_DIRECTORY "${SOURCE_DIR}"
            RESULT_VARIABLE GIT_RESULT
            OUTPUT_VARIABLE TAGS
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT GIT_RESULT EQUAL 0)
        # Not a git repository, or git did not run.
        return()
    endif()
    # One tag per line. A semicolon in a tag name must not split the name.
    string(REPLACE ";" "\\;" TAGS "${TAGS}")
    string(REPLACE "\n" ";" TAGS "${TAGS}")
    set(RELEASE "")
    set(PRE_RELEASE "")
    foreach(TAG IN LISTS TAGS)
        if(TAG MATCHES "${RELEASE_FORM}")
            set(RELEASE "${TAG}")
        elseif(TAG MATCHES "${PRE_RELEASE_FORM}")
            set(PRE_RELEASE "${TAG}")
        endif()
    endforeach()
    if(NOT RELEASE STREQUAL "")
        set(${OUTPUT_VAR} "${RELEASE}" PARENT_SCOPE)
    else()
        set(${OUTPUT_VAR} "${PRE_RELEASE}" PARENT_SCOPE)
    endif()
endfunction()

stats_duck_version(STATS_DUCK_EXT_VERSION "${CMAKE_CURRENT_LIST_DIR}")
set(STATS_DUCK_VERSION_ARGUMENT "")
if(NOT STATS_DUCK_EXT_VERSION STREQUAL "")
    set(STATS_DUCK_VERSION_ARGUMENT EXTENSION_VERSION "${STATS_DUCK_EXT_VERSION}")
endif()

duckdb_extension_load(stats_duck
    SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}
    LOAD_TESTS
    ${STATS_DUCK_VERSION_ARGUMENT}
)

# DuckDB 2.0 links an extension into its targets (the unittest binary that
# runs test/sql, and the shell) only if the extension config asks for it;
# otherwise it is built loadable and left out, and every `require stats_duck`
# in the suite is skipped rather than run. 1.x linked it by default, and has
# no such function, hence the guard.
if(COMMAND duckdb_extension_statically_link)
    duckdb_extension_statically_link(stats_duck)
endif()
