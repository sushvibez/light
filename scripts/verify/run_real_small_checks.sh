#!/usr/bin/env bash
# Real-weight checks of the small ports verified so far only on tiny
# weights, for one 16 GB card and about 30 GB of RAM: Florence-2 base and
# large, RMBG-2.0, the text embedders, SNAC 32 / 44 kHz with EnCodec 48 kHz,
# Veena 3B, IndicF5, indic-speak 3B, Breeze TTS 2 and MotionBricks.
#
#   bash scripts/verify/run_real_small_checks.sh <weights cache dir> <out dir> [model ...]
#
# models (default: all, in this order):
#   codecs          snac_32khz, snac_44khz, encodec_48khz      0.5 GB
#   florence2_base  florence-community + microsoft -base        0.9 GB
#   rmbg2           briaai/RMBG-2.0 (gated: HF_TOKEN)           0.9 GB
#   motionbricks    nvidia/MotionBricks soma/ + g1/             1.6 GB
#   florence2_large florence-community + microsoft -large       3.1 GB
#   embed           six text embedders                          6.3 GB
#   veena           maya-research/Veena (BF16)                  7.6 GB
#   indicf5         ai4bharat/IndicF5 (gated: HF_TOKEN)         1.4 GB
#   indicspeak      bodhan-ai/indic-speak (BF16, gated) + SNAC  7.1 GB
#   breeze          BreezeBlue/Breeze-TTS-2 (BF16) + codec      7.7 GB
#
# For each model, in turn: the reference (scripts/verify/ref_<script>_real.py:
# the official code, F32 on the CPU, Veena, indic-speak and Breeze BF16 on the card) writes
# <out>/<model>/ref.*; then its Go test replays it with Light (CUDA when
# Light's CUDA build works, the CPU too where the test runs both). One
# model failing does not stop the others. Logs go to <out>/logs/, a table
# to <out>/summary.md. Only one job runs at a time.
#
# The weights cache is HF_HOME for both: a reference downloads a model once
# and Light reads the same files. PRUNE=1 deletes a model's repos from the
# cache after its checks.
#
# Environment:
#   HF_TOKEN     for briaai/RMBG-2.0: the token's account must have been
#                granted access on the model's page (a 403 "not in the
#                authorized list" means the token was sent but not granted;
#                the preflight checks it)
#                ai4bharat/IndicF5 and bodhan-ai/indic-speak are gated too
#   PY           Python with torch, torchvision, transformers >= 4.56,
#                huggingface_hub, safetensors, numpy, pillow, plus timm and
#                kornia (RMBG-2.0's remote code) and snac (pip install snac);
#                sentence-transformers is optional (a cross-check); IndicF5 also
#                needs x_transformers, torchdiffeq, jieba, pypinyin and vocos
#                (pip install them, or SITE=<folder> with them unpacked) (python3).
#                Run with: torch 2.8.0+cu128, torchvision 0.23.0,
#                transformers 4.57.1, huggingface_hub 0.36.2, safetensors
#                0.8.0, numpy 2.5.4, timm 1.0.32, kornia 0.9.2, snac 1.2.1,
#                sentence-transformers 5.7.0
#   TF4573_PACKAGES a folder with transformers 4.57.3 for Breeze TTS 2 (its
#                pin; 4.57.1 fails in check_model_inputs); default
#                <out>/_src/tf4573-packages, filled once by pip install
#                --target. The breeze-tts code (GitHub, pinned commit) and
#                the qwen-tts 0.1.1 wheel are fetched into <out>/_src.
#   TF5_PACKAGES a folder with transformers 5.12.1 and its dependencies for
#                Nemotron-3.5-Embed (its text model is ministral3, which
#                transformers 4.x lacks); default <out>/_src/tf5-packages,
#                filled once by pip install --target (about 60 MB)
#   REF_DEVICE   cpu (default) or cuda for the F32 references
#   REDO_REF=1   run a reference again although its ref.json exists
#   NO_GO=1      references only
#   GO_TIMEOUT   per Go test (default 90m)
#
# Run from the repo root (cgo set up for CUDA as for any CUDA test:
# go test -run TestDeviceCount ./internal/cudart). For one model by hand:
#   HF_HOME=<cache> python3 -I scripts/verify/ref_florence2_real.py <out>/florence2_base florence-community/Florence-2-base
#   HF_HOME=<cache> LIGHT_FLORENCE2_REF=<out>/florence2_base go test ./cli -run TestFlorence2RealMatchesTransformers -count=1 -v
set -u

if [ $# -lt 2 ]; then
	sed -n '2,65p' "$0"
	exit 2
fi
CACHE=$(mkdir -p "$1" && cd "$1" && pwd)
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-python3}
export HF_HOME=$CACHE
export PYTHONUNBUFFERED=1
export LIGHT_SRC=$OUT/_src
LOGS=$OUT/logs
mkdir -p "$LOGS" "$LIGHT_SRC"

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(codecs florence2_base rmbg2 motionbricks florence2_large embed veena indicf5 indicspeak breeze)

say() { printf '\n=== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

# model -> reference script and its extra argument, Go package, test,
# reference variable, the Hub repos it reads (for PRUNE)
declare -A SCRIPT=([codecs]=codecs [florence2_base]=florence2 [florence2_large]=florence2 [rmbg2]=rmbg2
	[motionbricks]=motionbricks [embed]=embeddings [veena]=veena [indicf5]=indicf5 [indicspeak]=indicspeak [breeze]=breeze_tts)
declare -A ARG=([florence2_base]=florence-community/Florence-2-base [florence2_large]=florence-community/Florence-2-large)
declare -A PKG=([codecs]=./models [florence2_base]=./cli [florence2_large]=./cli [rmbg2]=./models
	[motionbricks]=./models [embed]=./engine [veena]=./models [indicf5]=./models [indicspeak]=./models [breeze]=./models)
declare -A TEST=([codecs]=TestCodecRealMatchesReference [florence2_base]=TestFlorence2RealMatchesTransformers
	[florence2_large]=TestFlorence2RealMatchesTransformers [rmbg2]=TestRMBG2RealMatchesReference
	[motionbricks]=TestMotionBricksRealMatchesReference [embed]=TestEmbedRealMatchesTransformers
	[veena]=TestVeenaRealMatchesReference [indicf5]=TestIndicF5RealMatchesReference
	[indicspeak]=TestIndicSpeakRealMatchesReference [breeze]=TestBreezeTTSRealMatchesReference)
declare -A REFVAR=([codecs]=LIGHT_CODECS_REF [florence2_base]=LIGHT_FLORENCE2_REF [florence2_large]=LIGHT_FLORENCE2_REF
	[rmbg2]=LIGHT_RMBG2_REF [motionbricks]=LIGHT_MOTIONBRICKS_REF [embed]=LIGHT_EMBED_REF [veena]=LIGHT_VEENA_REF
	[indicf5]=LIGHT_INDICF5_REF [indicspeak]=LIGHT_INDICSPEAK_REF [breeze]=LIGHT_BREEZE_TTS_REF)
declare -A REPOS=(
	[codecs]="hubertsiuzdak/snac_32khz hubertsiuzdak/snac_44khz facebook/encodec_48khz"
	[florence2_base]="florence-community/Florence-2-base microsoft/Florence-2-base"
	[florence2_large]="florence-community/Florence-2-large microsoft/Florence-2-large"
	[rmbg2]=briaai/RMBG-2.0
	[motionbricks]=nvidia/MotionBricks
	[embed]="Qwen/Qwen3-Embedding-0.6B answerdotai/ModernBERT-base nomic-ai/modernbert-embed-base FacebookAI/roberta-base sentence-transformers/all-distilroberta-v1 nvidia/Nemotron-3.5-Embed-1B-BF16"
	[veena]="maya-research/Veena hubertsiuzdak/snac_24khz"
	[indicf5]=ai4bharat/IndicF5
	[indicspeak]="bodhan-ai/indic-speak hubertsiuzdak/snac_24khz"
	[breeze]=BreezeBlue/Breeze-TTS-2
)

# --- preflight ---------------------------------------------------------------
say "preflight"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
free -g 2>/dev/null | head -2
$PY - <<'PY' || echo "the Python environment is incomplete"
import importlib
for m in ("torch", "torchvision", "transformers", "huggingface_hub", "safetensors", "numpy", "PIL", "timm", "kornia", "snac",
          "sentence_transformers", "x_transformers", "torchdiffeq", "jieba", "pypinyin", "vocos"):
    try:
        v = getattr(importlib.import_module(m), "__version__", "")
        print(f"{m} {v}")
    except Exception as e:
        print(f"{m}: missing ({e.__class__.__name__})")
import torch
print("cuda", torch.cuda.is_available())
PY
[ -n "${HF_TOKEN:-}" ] || echo "HF_TOKEN is not set: RMBG-2.0, IndicF5 and indic-speak are gated and will not download"
if [[ " ${MODELS[*]} " == *" rmbg2 "* ]]; then
	$PY - <<'PY'
# huggingface_hub reads HF_TOKEN itself; 401: no token, 403: not granted.
from huggingface_hub import get_hf_file_metadata, hf_hub_url
try:
    get_hf_file_metadata(hf_hub_url("briaai/RMBG-2.0", "config.json"))
    print("briaai/RMBG-2.0: access ok")
except Exception as e:
    print(f"briaai/RMBG-2.0: no access ({e.__class__.__name__}): ask for access on "
          "https://huggingface.co/briaai/RMBG-2.0 with the HF_TOKEN account; rmbg2 will fail")
PY
fi
GO_OK=1
if [ -n "${NO_GO:-}" ]; then
	GO_OK=0
elif ! go test -count=1 -run 'TestDeviceCount' ./internal/cudart >"$LOGS/cudart.log" 2>&1; then
	echo "Light's CUDA build does not work here (see $LOGS/cudart.log): the Go tests run on the CPU only"
fi

# --- the checks ----------------------------------------------------------------
declare -A STATUS SECS
for m in "${MODELS[@]}"; do
	if [ -z "${TEST[$m]:-}" ]; then
		echo "unknown model $m"
		continue
	fi
	dir=$OUT/$m
	mkdir -p "$dir"
	if [ -f "$dir/ref.json" ] || ls "$dir"/*/ref.json >/dev/null 2>&1; then
		have=1
	else
		have=0
	fi
	if [ "$have" = 1 ] && [ -z "${REDO_REF:-}" ]; then
		say "$m: reference exists ($dir)"
		STATUS[$m.ref]=kept
	else
		say "$m: reference"
		t0=$(date +%s)
		extra=()
		if [ "$m" = breeze ]; then
			TF4573=${TF4573_PACKAGES:-$OUT/_src/tf4573-packages}
			if [ ! -d "$TF4573/transformers" ]; then
				say "transformers 4.57.3 for Breeze TTS 2"
				$PY -m pip install -q --target "$TF4573" transformers==4.57.3 || echo "pip install failed"
			fi
			extra=(TRANSFORMERS_PACKAGES="$TF4573")
		fi
		env ${REF_DEVICE:+DEVICE=$REF_DEVICE} "${extra[@]}" timeout "${REF_TIMEOUT:-2h}" $PY -I "scripts/verify/ref_${SCRIPT[$m]}_real.py" "$dir" ${ARG[$m]:-} 2>&1 |
			tee "$LOGS/$m-ref.log"
		rc=${PIPESTATUS[0]}
		SECS[$m.ref]=$(($(date +%s) - t0))
		STATUS[$m.ref]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		echo "$m reference: ${STATUS[$m.ref]} in ${SECS[$m.ref]} s"
	fi
	nemo=nvidia/Nemotron-3.5-Embed-1B-BF16
	if [ "$m" = embed ] && { [ ! -f "$dir/${nemo//\//--}/ref.json" ] || [ -n "${REDO_REF:-}" ]; }; then
		# Nemotron needs transformers 5 (ref_embeddings_real.py skips it on 4.x):
		# a run of its own with transformers 5.12.1 first on sys.path.
		TF5=${TF5_PACKAGES:-$OUT/_src/tf5-packages}
		if [ ! -d "$TF5/transformers" ]; then
			say "transformers 5.12.1 for $nemo"
			$PY -m pip install -q --target "$TF5" transformers==5.12.1 || echo "pip install failed"
		fi
		say "$m: reference for $nemo (transformers 5)"
		t0=$(date +%s)
		env ${REF_DEVICE:+DEVICE=$REF_DEVICE} TRANSFORMERS_PACKAGES="$TF5" timeout "${REF_TIMEOUT:-2h}" \
			$PY -I scripts/verify/ref_embeddings_real.py "$dir" "$nemo" 2>&1 | tee "$LOGS/$m-ref-nemotron.log"
		rc=${PIPESTATUS[0]}
		SECS[$m.ref_nemotron]=$(($(date +%s) - t0))
		STATUS[$m.ref_nemotron]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		echo "$nemo reference: ${STATUS[$m.ref_nemotron]} in ${SECS[$m.ref_nemotron]} s"
	fi
	if [ "$GO_OK" = 1 ] && { [ -f "$dir/ref.json" ] || ls "$dir"/*/ref.json >/dev/null 2>&1; }; then
		say "$m: Light"
		t0=$(date +%s)
		env "${REFVAR[$m]}=$dir" go test "${PKG[$m]}" -run "^${TEST[$m]}\$" -count=1 -v -timeout "${GO_TIMEOUT:-90m}" 2>&1 |
			tee "$LOGS/$m-light.log" | grep -E '^(=== RUN|\s*--- |ok|FAIL|panic)|_test\.go:[0-9]+:'
		rc=${PIPESTATUS[0]}
		SECS[$m.light]=$(($(date +%s) - t0))
		STATUS[$m.light]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
	fi
	if [ "${PRUNE:-}" = 1 ]; then
		for r in ${REPOS[$m]}; do
			rm -rf "$CACHE/hub/models--${r//\//--}"
		done
		echo "pruned ${REPOS[$m]} from the cache"
	fi
done

# --- summary -------------------------------------------------------------------
say "summary"
{
	for k in "${!STATUS[@]}"; do echo "status $k ${STATUS[$k]}"; done
	for k in "${!SECS[@]}"; do echo "secs $k ${SECS[$k]}"; done
} | sort >"$OUT/status.txt"
$PY - "$OUT" "${MODELS[@]}" <<'PY' | tee "$OUT/summary.md"
import os, re, sys
out, models = sys.argv[1], sys.argv[2:]
st, secs = {}, {}
for line in open(os.path.join(out, "status.txt")).read().splitlines():
    kind, key, val = line.split(" ", 2)
    (st if kind == "status" else secs)[key] = val
def fails(m):
    p = os.path.join(out, "logs", f"{m}-light.log")
    if not os.path.exists(p):
        return "-"
    text = open(p, errors="replace").read()
    subs = re.findall(r"--- (PASS|FAIL|SKIP): (\S+)", text)
    bad = [n for r, n in subs if r == "FAIL" and "/" in n]
    passed = sum(1 for r, n in subs if r == "PASS" and "/" in n)
    if not any("/" in n for r, n in subs):
        # no subtests (Veena): the test's own result and its first lines
        top = [r for r, n in subs]
        return (top[0] if top else "no result") + ("; " + " / ".join(
            l.strip() for l in text.splitlines() if re.search(r"(differ|parts from|want|failed)", l))[:300]
            if "FAIL" in top else "")
    return f"{passed} passed, {len(bad)} failed" + (f": {', '.join(bad[:4])}" if bad else "")
print("| model | reference | s | Light | s | subtests |")
print("|---|---|---|---|---|---|")
for m in models:
    ref = st.get(m + '.ref', '-') + (f"; Nemotron {st[m + '.ref_nemotron']}" if m + '.ref_nemotron' in st else "")
    print(f"| {m} | {ref} | {secs.get(m + '.ref', '-')} | {st.get(m + '.light', '-')} | "
          f"{secs.get(m + '.light', '-')} | {fails(m)} |")
print()
print(f"Numbers per check in {out}/<model>/light.json and the logs in {out}/logs")
PY
