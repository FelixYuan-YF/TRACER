#!/usr/bin/env bash
# Download the official WBench case files, images and masks.
set -euo pipefail

usage() {
    while IFS= read -r line; do printf '%s\n' "$line"; done <<'EOF'
Usage: ./download_wbench.sh --data-root DIR [options]

  --data-root DIR   Asset root; WBench is downloaded into DIR/wbench/.
  --revision REF    Optional Hugging Face dataset revision (default: main).
  --dry-run         Print the download command without writing files.
  -h, --help        Show this help.

Source: https://huggingface.co/datasets/meituan-longcat/WBench
The download keeps the upstream cases/, images/ and masks/ layout and excludes
the separate splits/ Parquet exports, as in WBench's installation guide.
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

require_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
}

data_root=''
revision=''
dry_run=0
while (($#)); do
    case "$1" in
        --data-root) require_value "$@"; data_root=$2; shift 2 ;;
        --revision) require_value "$@"; revision=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done

[[ -n "$data_root" ]] || fail '--data-root is required'
args=(download meituan-longcat/WBench --repo-type dataset
      --local-dir "${data_root%/}/wbench" --exclude 'splits/*')
if [[ -n "$revision" ]]; then args+=(--revision "$revision"); fi

if (( dry_run )); then
    printf '[dry-run] '
else
    command -v hf >/dev/null 2>&1 || fail 'hf is not installed; see the Hugging Face CLI guide linked in README.md'
fi
printf 'hf'
printf ' %q' "${args[@]}"
printf '\n'

if (( ! dry_run )); then
    if hf "${args[@]}"; then
        printf 'WBench downloaded to %s/wbench/\n' "${data_root%/}"
    else
        status=$?
        printf 'Error: WBench download failed (exit %s).\n' "$status" >&2
        exit "$status"
    fi
fi
