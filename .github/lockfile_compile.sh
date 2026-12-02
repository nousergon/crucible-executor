#!/usr/bin/env bash
# SINGLE SOURCE OF TRUTH for the requirements.in -> requirements.txt compile.
#
# Sourced by exactly two call sites, which must never disagree:
#
#   scripts/check_lock_reproducible.sh   VERIFIES the committed lock is what
#                                        requirements.in compiles to.
#   .github/upgrade_lock.sh              PRODUCES that lock.
#
# A flag present in the verifier and absent in the producer makes every
# produced lockfile unverifiable by the guard — which is the shape of
# alpha-engine-config-I9060: Dependabot produced requirements.txt with no
# knowledge of requirements.in at all, so `lockfile-reproducible` failed on
# every pip PR it ever opened and the standing auto-merge exception for
# Dependabot could never fire in this repo. Keeping the flags in one file is
# what stops the replacement producer inheriting the same defect quietly.
#
# Defines: LOCK_REPO_ROOT, LOCK_PYVER, LOCK_COMPILE_FLAGS[], lockfile_compile().
# Sets no shell options — both callers set `-euo pipefail` themselves.

LOCK_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_PYVER="$(cat "$LOCK_REPO_ROOT/.python-version")"

# The SSoT interpreter, same source `lockfile-python-parity` uses.
#
# --python-platform is pinned to the one platform this repo deploys to (the
# trading box, x86_64 Linux), so the lock resolves the same on every host.
# Unpinned, uv resolves for whatever machine runs it, and that is not only a
# question of environment markers: a package that ships no sdist is usable
# only where a wheel exists. arcticdb publishes x86_64 manylinux wheels and
# no aarch64 Linux wheel, so on 2026-11-30 the weekly lockfile-upgrade-sweep,
# then on an aarch64 CodeBuild runner, failed with "your requirements are
# unsatisfiable" for a lock that resolves cleanly on x86_64
# (alpha-engine-config-I15023). crucible-dashboard pins the same platform
# for the same reason.
# Resolve for the oldest PATCH the lock is allowed to run on, not bare
# "3.11" (which uv reads as 3.11.0). soupsieve's CVE fixes (3.0.2+) declare
# Requires-Python >=3.11.5, so a 3.11.0 floor made the fixed version
# unresolvable and pinned the vulnerable 2.10. Every interpreter that runs
# this lock is newer: CI's setup-python takes the latest 3.11.x and the
# trading box installs AL2023's python3.11 package. Raise this when a pin
# needs a later patch; keep its minor equal to .python-version.
LOCK_PY_FLOOR="${LOCK_PYVER}.5"
LOCK_PLATFORM="x86_64-unknown-linux-gnu"
LOCK_COMPILE_FLAGS=(--python-version "$LOCK_PY_FLOOR" --python-platform "$LOCK_PLATFORM")

# The exact command a human should run to regenerate the lock by hand, for
# the guard's failure message. Pure.
lockfile_compile_hint() {
    echo "uv pip compile requirements.in --output-file requirements.txt ${LOCK_COMPILE_FLAGS[*]}"
}

# lockfile_compile <output-file> [extra uv flags...]
#
# The caller owns the seeding decision: the verifier copies the committed
# lock into <output-file> first (hold current pins unless a constraint moves
# them); the producer passes --upgrade (move every pin to the newest release
# requirements.in still permits).
#
# UV_CUSTOM_COMPILE_COMMAND pins the provenance header uv writes into the
# lockfile. Without it the header records the ABSOLUTE paths of whatever
# checkout and temp file produced it, so requirements.txt would churn on
# every run and differ between a laptop and a runner — a diff that says
# nothing about dependencies. Pinned, the header is the exact command a
# human would run, and it is byte-stable.
lockfile_compile() {
    local out="$1"
    shift
    UV_CUSTOM_COMPILE_COMMAND="$(lockfile_compile_hint)" \
    uv pip compile "$LOCK_REPO_ROOT/requirements.in" \
        --output-file "$out" \
        "${LOCK_COMPILE_FLAGS[@]}" \
        "$@"
}
