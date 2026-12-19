#!/usr/bin/env bash
# Shared Rust-definition matcher for the family ownership checks (Issue #1014).
#
# Sourced, never run: each check script names its owned-symbol policy and hands
# it to rust_ownership_main. This file holds the ONE definition of the pattern
# that recognises a Rust item definition (rust_definition_ere), the comment
# stripper it is matched through, the per-checkout scan, and the CLI driver, so
# a later check for another symbol set (#1017, #1022) reuses them instead of
# copying the regex. A check may also name retired paths (#1017): files a
# checkout must no longer have at all. Contract:
# docs/research/backprop-ownership-gate.md.
#
# Nothing here touches the network or writes a file. The caller sets its own
# shell options; these functions report failure through their exit status.

RUST_OWNERSHIP_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# The family inventory is owned by the compaction guard; these checks use the
# same list minus NEAT-AI-core, which is where the names are owned.
RUST_OWNERSHIP_INVENTORY="$RUST_OWNERSHIP_LIB_DIR/../check-compaction-ownership.sh"
RUST_OWNERSHIP_OWNER=NEAT-AI-core

# rust_definition_ere NAME... — print the ERE matching a Rust item definition of
# any NAME at line start: optional outer attributes (`#[inline]`), optional
# `pub` / `pub(crate)` / `pub(super)` / `pub(in path)`, any of the qualifiers
# `async`, `const`, `unsafe`, `extern "ABI"`, then `fn`, `struct`, `enum`,
# `type`, `const`, `static` (optionally `mut`), `trait` or `mod`, the exact name,
# and a non-identifier character or end of line. Imports, calls and longer
# names do not match; comments are removed first by strip_rust_comments.
# Returns 2, printing nothing on stdout, for an empty or non-identifier name list.
rust_definition_ere() {
  local name names=''
  if [[ $# -eq 0 ]]; then
    echo 'rust_definition_ere: no names given' >&2
    return 2
  fi
  for name in "$@"; do
    if [[ ! "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
      echo "rust_definition_ere: not a Rust identifier: '$name'" >&2
      return 2
    fi
    names+="${names:+|}$name"
  done
  local space='[[:space:]]'
  local attrs="(#\\[[^]]*\\]$space*)*"
  local vis="(pub($space*\\([^)]*\\))?$space+)?"
  local quals="((async|const|unsafe|extern($space+\"[^\"]*\")?)$space+)*"
  local kind="(fn|struct|enum|type|const|static($space+mut)?|trait|mod)"
  printf '%s\n' "^$space*$attrs$vis$quals$kind$space+($names)([^A-Za-z0-9_]|\$)"
}

# strip_rust_comments — copy Rust source from stdin to stdout with the text of
# `//` line comments (doc comments included) and `/* */` block comments (nested,
# and spanning lines) replaced by spaces, so line numbers are preserved and only
# code is matched. String, raw-string and char literals are copied through
# verbatim, so `"src/**/*.rs"` does not open a comment; a definition-shaped line
# inside a multi-line string literal is therefore still reported (fail closed).
strip_rust_comments() {
  LC_ALL=C awk '
    function ident(ch) { return ch ~ /[A-Za-z0-9_]/ }
    {
      line = $0; n = length(line); out = ""; i = 1
      while (i <= n) {
        c = substr(line, i, 1); d = substr(line, i, 2)
        if (st == "block") {
          if (d == "/*") { depth++; out = out "  "; i += 2; continue }
          if (d == "*/") { if (--depth == 0) st = ""; out = out "  "; i += 2; continue }
          out = out " "; i++; continue
        }
        if (st == "str") {
          out = out c
          if (c == "\\") { out = out substr(line, i + 1, 1); i += 2; continue }
          if (c == "\"") st = ""
          i++; continue
        }
        if (st == "raw") {
          out = out c
          if (c == "\"" && substr(line, i + 1, length(fence)) == fence) {
            out = out fence; i += 1 + length(fence); st = ""; continue
          }
          i++; continue
        }
        if (d == "//") break
        if (d == "/*") { st = "block"; depth = 1; out = out "  "; i += 2; continue }
        if (c == "\"") { st = "str"; out = out c; i++; continue }
        # A raw string r"…", r#"…"#, br#"…"# or cr#"…"#: the closing quote
        # must be followed by as many # as opened it.
        if (c == "r") {
          p = substr(line, i - 1, 1)
          if (i == 1 || !ident(p) || ((p == "b" || p == "c") && (i == 2 || !ident(substr(line, i - 2, 1))))) {
            j = i + 1; fence = ""
            while (substr(line, j, 1) == "#") { fence = fence "#"; j++ }
            if (substr(line, j, 1) == "\"") {
              st = "raw"; out = out substr(line, i, j - i + 1); i = j + 1; continue
            }
          }
        }
        # A char literal, so a quote inside one (\047"\047) opens no string; a
        # lone apostrophe is a lifetime or label and is copied as code.
        if (c == "\047") {
          if (substr(line, i + 1, 1) == "\\") {
            k = index(substr(line, i + 3), "\047")
            if (k > 0) { out = out substr(line, i, k + 3); i += k + 3; continue }
          } else if (substr(line, i + 2, 1) == "\047") {
            out = out substr(line, i, 3); i += 3; continue
          }
        }
        out = out c; i++
      }
      print out
    }'
}

# rust_ownership_checkouts — print the family checkouts in scope: the compaction
# guard's inventory minus NEAT-AI-core. Returns 2 if the inventory cannot be read
# or leaves nothing in scope.
rust_ownership_checkouts() {
  local list repo kept=''
  list="$(bash "$RUST_OWNERSHIP_INVENTORY" --list-checkouts)" || {
    echo "cannot read the family inventory from $RUST_OWNERSHIP_INVENTORY" >&2
    return 2
  }
  while IFS= read -r repo; do
    [[ -n "$repo" && "$repo" != "$RUST_OWNERSHIP_OWNER" ]] || continue
    kept+="$repo"$'\n'
  done <<<"$list"
  if [[ -z "$kept" ]]; then
    echo "the family inventory in $RUST_OWNERSHIP_INVENTORY lists no checkout to scan" >&2
    return 2
  fi
  printf '%s' "$kept"
}

# scan_rust_definitions ROOT LABEL NAME... — print `LABEL/<path>:<line>: <name>`
# for every definition of a NAME in the `*.rs` files under ROOT, skipping
# `target/` and `.git/` directories at any depth, sorted by path and line.
# Returns 0 when there is none, 1 when there is at least one, and 2 when a file
# cannot be read or the name list is invalid (an incomplete scan never passes).
scan_rust_definitions() {
  local root="$1" label="$2"
  shift 2
  local alternation hits='' status=0 file code name ere line
  rust_definition_ere "$@" >/dev/null || return 2
  alternation=''
  for name in "$@"; do
    alternation+="${alternation:+|}$name"
  done
  # grep only nominates files that mention a name as a whole word; each is then
  # stripped of comments and matched against the definition pattern.
  local candidates
  candidates="$(LC_ALL=C grep -r -l -w -E -I --include='*.rs' \
    --exclude-dir=target --exclude-dir=.git -e "$alternation" -- "$root")" || status=$?
  if [[ "$status" -gt 1 ]]; then
    echo "$label: cannot scan the Rust sources" >&2
    return 2
  fi
  while IFS= read -r file; do
    [[ -n "$file" ]] || continue
    code="$(strip_rust_comments <"$file")" || {
      echo "$label: cannot read ${file#"$root"/}" >&2
      return 2
    }
    for name in "$@"; do
      ere="$(rust_definition_ere "$name")" || return 2
      while IFS=: read -r line _; do
        [[ -n "$line" ]] || continue
        hits+="$label/${file#"$root"/}:$line: $name"$'\n'
      done < <(printf '%s\n' "$code" | LC_ALL=C grep -n -a -E -e "$ere" || true)
    done
  done <<<"$candidates"
  [[ -n "$hits" ]] || return 0
  printf '%s' "$hits" | LC_ALL=C sort -t: -k1,1 -k2,2n
  return 1
}

# rust_ownership_retired_ok CHECKOUTS PATH... — return 0 when every PATH is a
# retired-path entry `<checkout>/<relative path>` whose checkout is one of the
# newline-separated CHECKOUTS and whose relative path has no empty, `.` or `..`
# segment. Otherwise name the first bad entry on stderr and return 2, so a
# malformed policy cannot pass by pointing at a file that never exists.
rust_ownership_retired_ok() {
  local checkouts=$'\n'"$1"$'\n' path repo rest segment
  shift
  for path in "$@"; do
    repo="${path%%/*}"
    rest="${path#*/}"
    if [[ "$path" != */* || -z "$repo" || -z "$rest" || "$path" == */ ]]; then
      echo "retired path is not <checkout>/<path>: '$path'" >&2
      return 2
    fi
    if [[ "$checkouts" != *$'\n'"$repo"$'\n'* ]]; then
      echo "retired path names a checkout outside the scope: '$path'" >&2
      return 2
    fi
    while IFS= read -r -d / segment; do
      if [[ -z "$segment" || "$segment" == . || "$segment" == .. ]]; then
        echo "retired path has an empty, '.' or '..' segment: '$path'" >&2
        return 2
      fi
    done <<<"$rest/"
  done
}

# scan_retired_paths WORKSPACE REPO PATH... — print `<path>: retired` for every
# PATH that starts with `REPO/` and still exists under WORKSPACE (a file, a
# directory or a symbolic link, dangling or not), in PATH order. Returns 0 when
# none exists and 1 when at least one does.
scan_retired_paths() {
  local workspace="$1" repo="$2" path found=0
  shift 2
  for path in "$@"; do
    [[ "$path" == "$repo"/* ]] || continue
    if [[ -e "$workspace/$path" || -L "$workspace/$path" ]]; then
      echo "$path: retired"
      found=1
    fi
  done
  return "$found"
}

# rust_ownership_usage TOOL [RETIRED] — print the shared CLI synopsis for TOOL;
# a non-empty RETIRED adds the --list-retired option.
rust_ownership_usage() {
  printf 'Usage: %s --workspace DIR\n       %s --list-checkouts | --list-owned-symbols%s\n' \
    "$1" "$1" "${2:+ | --list-retired}"
}

# rust_ownership_main NAME... [--retired PATH...] -- ARG... — the CLI every
# ownership check shares. NAME... is the check's owned-symbol policy; PATH... is
# its optional retired-path policy, each `<checkout>/<relative path>` (a file
# that checkout must no longer have); ARG... is the check's own argv.
#   --workspace DIR       scan the family checkouts under DIR
#   --list-checkouts      print the checkouts in scope
#   --list-owned-symbols  print the owned-symbol policy
#   --list-retired        print the retired-path policy (only when it has one)
# Exit status: 0 no definition and no retired path found, 1 a definition or a
# retired path found or a checkout missing or unscannable, 2 a usage or
# dependency error (an empty or malformed policy included).
rust_ownership_main() {
  local -a owned=() retired=()
  while [[ $# -gt 0 && "$1" != -- && "$1" != --retired ]]; do
    owned+=("$1")
    shift
  done
  if [[ "${1:-}" == --retired ]]; then
    shift
    while [[ $# -gt 0 && "$1" != -- ]]; do
      retired+=("$1")
      shift
    done
    if [[ ${#retired[@]} -eq 0 ]]; then
      echo 'rust_ownership_main: --retired names no path' >&2
      return 2
    fi
  fi
  if [[ $# -eq 0 ]]; then
    echo 'rust_ownership_main: missing -- before the command-line arguments' >&2
    return 2
  fi
  shift
  local tool checkouts
  tool="$(basename "$0")"
  # An empty or malformed policy is a dependency error, whatever was asked.
  rust_definition_ere "${owned[@]}" >/dev/null || return 2
  checkouts="$(rust_ownership_checkouts)" || return 2
  rust_ownership_retired_ok "$checkouts" "${retired[@]}" || return 2

  if [[ $# -eq 1 ]]; then
    case "$1" in
      --list-checkouts) printf '%s\n' "$checkouts"; return 0 ;;
      --list-owned-symbols) printf '%s\n' "${owned[@]}"; return 0 ;;
      --list-retired)
        if [[ ${#retired[@]} -gt 0 ]]; then
          printf '%s\n' "${retired[@]}"
          return 0
        fi
        ;;
      -h | --help)
        rust_ownership_usage "$tool" "${retired[*]}"
        return 0
        ;;
    esac
  fi
  if [[ $# -ne 2 || "$1" != --workspace || ! -d "$2" ]]; then
    rust_ownership_usage "$tool" "${retired[*]}" >&2
    return 2
  fi
  local dep
  for dep in awk grep sort; do
    command -v "$dep" >/dev/null || {
      echo "$dep is required" >&2
      return 2
    }
  done

  local workspace repo status hits=0 missing=0 unscanned=0
  workspace="$(cd "$2" && pwd -P)"
  while IFS= read -r repo; do
    if [[ ! -d "$workspace/$repo" ]]; then
      echo "$repo: missing checkout"
      missing=$((missing + 1))
      continue
    fi
    if [[ ${#retired[@]} -gt 0 ]]; then
      scan_retired_paths "$workspace" "$repo" "${retired[@]}" || hits=1
    fi
    status=0
    scan_rust_definitions "$workspace/$repo" "$repo" "${owned[@]}" || status=$?
    case "$status" in
      0) ;;
      1) hits=1 ;;
      *) echo "$repo: cannot scan"; unscanned=$((unscanned + 1)) ;;
    esac
  done <<<"$checkouts"

  local what="defines a name ${RUST_OWNERSHIP_OWNER} owns"
  [[ ${#retired[@]} -eq 0 ]] || what+=" or keeps a retired path"
  if [[ "$hits" -ne 0 || "$missing" -ne 0 || "$unscanned" -ne 0 ]]; then
    echo "FAIL: a family checkout still ${what}, or a checkout is missing or unscannable." >&2
    return 1
  fi
  local none="defines a name ${RUST_OWNERSHIP_OWNER} owns"
  [[ ${#retired[@]} -eq 0 ]] || none+=" or keeps a retired path"
  echo "PASS: no family checkout ${none}; this does not prove training outputs are unchanged." >&2
  return 0
}
