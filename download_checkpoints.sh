#!/usr/bin/env bash
# Download external model assets into a user-selected directory.
set -euo pipefail

usage() {
    while IFS= read -r line; do printf '%s\n' "$line"; done <<'EOF'
Usage: ./download_checkpoints.sh --data-root DIR [options]

  --data-root DIR     Download directory; required, also used by benchmark.py.
  --model MODEL       HYWorld, MatrixGame2, LingBotV2_1_3B, LingBotV2_14B,
                      or all (default: all).
  --method METHOD     gptq or turboboa (default: gptq).
  --weight-bits BITS  3 or 4 (default: 4).
  --activation-bits BITS
                      6 or 8 (default: 8). W4A6 is available for HYWorld and
                      LingBotV2_1_3B only. With W4A6, --model all selects
                      these two models. BF16 ignores both bit settings.
  --variant VARIANT   bf16, quant, tracer, or all (default: all).
                      gptq is a legacy alias for quant with --method gptq.
  --repo OWNER/REPO   Prepared quantized/TRACER Hugging Face model repository.
                      Defaults to HF_RELEASE_REPO or FelixYuan-YF/TRACER.
  --revision REF      Optional revision of the prepared release repository.
                      Does not select revisions of upstream base models.
  --dry-run          Print commands only; no hf installation or writes needed.
  -h, --help         Show this help.

TRACER downloads the selected method's quantized base and fitted correction.
The all variant selects both for that method and bit width. All variants download the model's
upstream base assets. LingBot 1.3B also needs shared T5/VAE assets from the 14B
repository.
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
model='all'
method='gptq'
weight_bits='4'
activation_bits='8'
variant='all'
release_repo="${HF_RELEASE_REPO:-FelixYuan-YF/TRACER}"
revision=''
dry_run=0
while (($#)); do
    case "$1" in
        --data-root) require_value "$@"; data_root=$2; shift 2 ;;
        --model) require_value "$@"; model=$2; shift 2 ;;
        --method) require_value "$@"; method=$2; shift 2 ;;
        --weight-bits) require_value "$@"; weight_bits=$2; shift 2 ;;
        --activation-bits) require_value "$@"; activation_bits=$2; shift 2 ;;
        --variant) require_value "$@"; variant=$2; shift 2 ;;
        --repo) require_value "$@"; release_repo=$2; shift 2 ;;
        --revision) require_value "$@"; revision=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done

[[ -n "$data_root" ]] || fail '--data-root is required'
case "$model" in
    all) models=(HYWorld MatrixGame2 LingBotV2_1_3B LingBotV2_14B) ;;
    HYWorld|MatrixGame2|LingBotV2_1_3B|LingBotV2_14B) models=("$model") ;;
    *) fail "Unsupported model: $model" ;;
esac
case "$method" in
    gptq) method_label='GPTQ' ;;
    turboboa) method_label='TurboBoA' ;;
    *) fail "Unsupported method: $method" ;;
esac
case "$weight_bits" in
    3|4) ;;
    *) fail "Unsupported weight bits: $weight_bits (expected 3 or 4)" ;;
esac
case "$activation_bits" in
    6|8) ;;
    *) fail "Unsupported activation bits: $activation_bits (expected 6 or 8)" ;;
esac
case "$variant" in
    gptq)
        [[ "$method" == gptq ]] || fail '--variant gptq requires --method gptq; use --variant quant for TurboBoA'
        variant='quant'
        ;;
    bf16|quant|tracer|all) ;;
    *) fail "Unsupported variant: $variant" ;;
esac
if [[ "$variant" != bf16 ]]; then
    if [[ "$activation_bits" == 6 ]]; then
        [[ "$weight_bits" == 4 ]] || fail 'W3A6 is unavailable. Use --weight-bits 4 for A6.'
        case "$model" in
            all) models=(HYWorld LingBotV2_1_3B) ;;
            HYWorld|LingBotV2_1_3B) ;;
            *) fail 'W4A6 is available only for HYWorld and LingBotV2_1_3B' ;;
        esac
    fi
    [[ "$release_repo" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
        fail '--repo must have the form OWNER/REPOSITORY'
    if [[ "$release_repo" == YOUR_ORG/YOUR_RELEASE_REPO && "$dry_run" == 0 ]]; then
        fail 'Replace YOUR_ORG/YOUR_RELEASE_REPO with the published checkpoint repository'
    fi
elif [[ -n "$revision" ]]; then
    fail '--revision selects prepared quantized/TRACER weights and cannot be used with --variant bf16'
fi
if (( ! dry_run )); then
    command -v hf >/dev/null 2>&1 || fail 'hf is not installed; see the Hugging Face CLI guide linked in README.md'
fi

download() {
    # Arrays preserve spaces and shell metacharacters without eval.
    local args=(download "$@")
    if (( dry_run )); then printf '[dry-run] '; fi
    printf 'hf'
    printf ' %q' "${args[@]}"
    printf '\n'
    if (( ! dry_run )); then
        if hf "${args[@]}"; then
            :
        else
            local status=$?
            printf 'Error: hf download failed (exit %s); remaining downloads were not started.\n' "$status" >&2
            exit "$status"
        fi
    fi
}

for family in "${models[@]}"; do
    case "$family" in
        HYWorld)
            download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
                --local-dir "$data_root/pretrained_models/Wan-AI/Wan2.2-TI2V-5B-Diffusers"
            download tencent/HY-WorldPlay --include 'wan_transformer/*' \
                --local-dir "$data_root/pretrained_models/tencent/HY-WorldPlay"
            download tencent/HY-WorldPlay wan_distilled_model/model.pt \
                --local-dir "$data_root/pretrained_models/tencent/HY-WorldPlay"
            ;;
        MatrixGame2)
            download Skywork/Matrix-Game-2.0 \
                --local-dir "$data_root/pretrained_models/Skywork/Matrix-Game-2.0"
            ;;
        LingBotV2_1_3B)
            download robbyant/lingbot-world-v2-1.3b-causal-fast \
                --local-dir "$data_root/pretrained_models/robbyant/lingbot-world-v2-1.3b-causal-fast"
            # W4A6 skips the full 14B model but still needs its shared assets.
            if [[ " ${models[*]} " != *" LingBotV2_14B "* ]]; then
                download robbyant/lingbot-world-v2-14b-causal-fast \
                    models_t5_umt5-xxl-enc-bf16.pth Wan2.1_VAE.pth \
                    --local-dir "$data_root/pretrained_models/robbyant/lingbot-world-v2-14b-causal-fast"
                download robbyant/lingbot-world-v2-14b-causal-fast --include 'google/umt5-xxl/*' \
                    --local-dir "$data_root/pretrained_models/robbyant/lingbot-world-v2-14b-causal-fast"
            fi
            ;;
        LingBotV2_14B)
            download robbyant/lingbot-world-v2-14b-causal-fast \
                --local-dir "$data_root/pretrained_models/robbyant/lingbot-world-v2-14b-causal-fast"
            ;;
    esac
done

if [[ "$variant" != bf16 ]]; then
    checkpoint="W${weight_bits}A${activation_bits}_${method_label}"
    release_args=(--local-dir "$data_root")
    if [[ -n "$revision" ]]; then release_args+=(--revision "$revision"); fi
    for family in "${models[@]}"; do
        download "$release_repo" "$family/$checkpoint/quant_model.pt" "${release_args[@]}"
        if [[ "$variant" == tracer || "$variant" == all ]]; then
            download "$release_repo" "$family/$checkpoint/tracer.pt" "${release_args[@]}"
        fi
    done
fi
