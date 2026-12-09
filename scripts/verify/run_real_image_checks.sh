#!/usr/bin/env bash
# Real-weight checks of five image models against their references, on one
# CUDA card (96 GB for the references; MiniMax-H3-Image needs it):
# Qwen-Image 2.1, FLUX 3 Image Klein, Krea 2, Ming-Image-0.2-Design and
# MiniMax-H3-Image.
#
#   bash scripts/verify/run_real_image_checks.sh <weights cache dir> <out dir> [model ...]
#
# models: qwenimage21 flux3 krea2 ming_image minimax_h3_image (default: all
# but minimax_h3_image, which runs only with H3_LICENCE_OK=1: the H3 licence
# limits where its weights may be used).
#
# For each model, in turn: the reference script (scripts/verify/ref_<model>_real.py,
# the official pipeline in BF16) writes <out>/<model>/ref.*; then the Go
# test replays it with Light on the whole card and, with VRAM16=1 (the
# default), again with all but 16 GB of the card held back
# (LIGHT_REAL_VRAM_GB=16; files end in -16gb). One model failing does not
# stop the others. Logs go to <out>/logs/, a table to <out>/summary.md.
#
# The weights cache is HF_HOME for both (diffusers and Light read
# <cache>/hub): a reference downloads a model once and Light reads the same
# files. Downloads: Qwen-Image 2.1 33 GB, Klein 20 GB, Krea-2-Turbo 36 GB,
# Ming-Image 53 GB, MiniMax-H3-Image 135 GB. PRUNE=1 deletes a model's
# cache after its checks (the disk then needs only the largest).
#
# Environment:
#   HF_TOKEN       for the gated repos (Klein and Krea 2: accept their licences
#                  on the Hub with the token's account first)
#   PY             the Python with torch + diffusers 0.42.1 + transformers (python3)
#   DIFFUSERS_SRC  src of a diffusers checkout with MiniMax-H3-Image (cloned at
#                  eeac7c817dc16f5b65ab3bcbedd05f3c98a3055b into <out>/_src when unset)
#   MING_CODE      a clone of inclusionAI/Ming-Image (cloned into <out>/_src when unset)
#   MING_PACKAGES  its pinned packages (pip install --target into <out>/_src when unset)
#   SIZE, STEPS, PROMPT, SEED   the references' inputs (real_image_common.py)
#   REDO_REF=1     run a reference again although its ref.json exists
#   VRAM16=0       skip the 16 GB runs
#   NO_GO=1        references only
#
# Run from the repo root in a shell where Light's CUDA build works (cgo set
# up as for any CUDA test: go test -run TestDeviceCount ./internal/cudart).
# Then, for any model alone, the two steps by hand are:
#   HF_HOME=<cache> python3 -I scripts/verify/ref_qwenimage21_real.py <out>/qwenimage21
#   HF_HOME=<cache> LIGHT_QWENIMAGE21_REF=<out>/qwenimage21 go test ./diffusion -run TestQwenImage21RealMatchesDiffusers -count=1 -v -timeout 120m
set -u

if [ $# -lt 2 ]; then
	sed -n '2,45p' "$0"
	exit 2
fi
CACHE=$(mkdir -p "$1" && cd "$1" && pwd)
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
PY=${PY:-python3}
export HF_HOME=$CACHE
export PYTHONUNBUFFERED=1
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/_src"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
	MODELS=(qwenimage21 flux3 krea2 ming_image)
	[ "${H3_LICENCE_OK:-}" = 1 ] && MODELS+=(minimax_h3_image)
fi

say() { printf '\n=== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

# model -> reference script, Go test, the test's reference variable
declare -A TEST=(
	[qwenimage21]=TestQwenImage21RealMatchesDiffusers
	[flux3]=TestFlux3RealMatchesDiffusers
	[krea2]=TestKrea2RealMatchesDiffusers
	[ming_image]=TestMingImageRealMatchesReference
	[minimax_h3_image]=TestMiniMaxH3ImageRealMatchesDiffusers
)
declare -A REFVAR=(
	[qwenimage21]=LIGHT_QWENIMAGE21_REF
	[flux3]=LIGHT_FLUX3_REF
	[krea2]=LIGHT_KREA2_REF
	[ming_image]=LIGHT_MING_REF
	[minimax_h3_image]=LIGHT_H3IMAGE_REF
)
declare -A REPO=(
	[qwenimage21]=Qwen/Qwen-Image-2.1
	[flux3]=black-forest-labs/flux-3-image-klein
	[krea2]=krea/Krea-2-Turbo
	[ming_image]=inclusionAI/Ming-Image-0.2-Design
	[minimax_h3_image]=MiniMaxAI/MiniMax-H3-Image
)

# --- preflight ---------------------------------------------------------------
say "preflight"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
$PY -c 'import torch, diffusers, transformers; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "diffusers", diffusers.__version__, "transformers", transformers.__version__)' ||
	echo "the Python environment is missing torch / diffusers / transformers"
[ -n "${HF_TOKEN:-}" ] || echo "HF_TOKEN is not set: Klein and Krea 2 are gated and will not download"
GO_OK=1
if [ -n "${NO_GO:-}" ]; then
	GO_OK=0
elif ! go test -count=1 -run 'TestDeviceCount' ./internal/cudart >"$LOGS/cudart.log" 2>&1; then
	echo "Light's CUDA build does not work here (see $LOGS/cudart.log): references only"
	GO_OK=0
fi

has() { local m; for m in "${MODELS[@]}"; do [ "$m" = "$1" ] && return 0; done; return 1; }

# --- reference code that is not in the environment ----------------------------
if has minimax_h3_image && [ -z "${DIFFUSERS_SRC:-}" ]; then
	D=$OUT/_src/diffusers
	if [ ! -d "$D/src/diffusers" ]; then
		say "diffusers checkout for MiniMax-H3-Image"
		git init -q "$D" && git -C "$D" remote add origin https://github.com/huggingface/diffusers 2>/dev/null
		git -C "$D" fetch -q --depth 1 origin eeac7c817dc16f5b65ab3bcbedd05f3c98a3055b && git -C "$D" checkout -q FETCH_HEAD ||
			echo "could not fetch the diffusers commit"
	fi
	export DIFFUSERS_SRC=$D/src
fi
if has ming_image; then
	if [ -z "${MING_CODE:-}" ]; then
		MING_CODE=$OUT/_src/Ming-Image
		[ -d "$MING_CODE" ] || { say "Ming-Image code"; git clone -q --depth 1 https://github.com/inclusionAI/Ming-Image "$MING_CODE"; }
	fi
	if [ -z "${MING_PACKAGES:-}" ]; then
		MING_PACKAGES=$OUT/_src/ming-packages
		if [ ! -d "$MING_PACKAGES/transformers" ]; then
			say "Ming-Image's pinned packages"
			$PY -m pip install -q --no-deps --target "$MING_PACKAGES" transformers==4.57.1 diffusers==0.36.0 \
				huggingface-hub==0.34.0 tokenizers==0.22.2 accelerate==1.13.0 safetensors==0.7.0 || echo "pip install failed"
		fi
	fi
	export MING_CODE MING_PACKAGES
fi

# --- the checks ----------------------------------------------------------------
declare -A STATUS
for m in "${MODELS[@]}"; do
	if [ -z "${TEST[$m]:-}" ]; then
		echo "unknown model $m"
		continue
	fi
	dir=$OUT/$m
	mkdir -p "$dir"
	if [ -f "$dir/ref.json" ] && [ -z "${REDO_REF:-}" ]; then
		say "$m: reference exists ($dir/ref.json)"
		STATUS[$m.ref]=kept
	else
		say "$m: reference (${REPO[$m]})"
		t0=$(date +%s)
		timeout "${REF_TIMEOUT:-4h}" $PY -I "scripts/verify/ref_${m}_real.py" "$dir" "${REPO[$m]}" 2>&1 | tee "$LOGS/$m-ref.log"
		rc=${PIPESTATUS[0]}
		STATUS[$m.ref]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		echo "$m reference: ${STATUS[$m.ref]} in $(( $(date +%s) - t0 )) s"
	fi
	if [ "$GO_OK" = 1 ] && [ -f "$dir/ref.json" ]; then
		runs=("")
		[ "${VRAM16:-1}" = 1 ] && runs+=(16)
		for gb in "${runs[@]}"; do
			tag=light${gb:+-${gb}gb}
			say "$m: Light ($tag)"
			env "${REFVAR[$m]}=$dir" ${gb:+LIGHT_REAL_VRAM_GB=$gb} \
				go test ./diffusion -run "^${TEST[$m]}\$" -count=1 -v -timeout "${GO_TIMEOUT:-180m}" 2>&1 | tee "$LOGS/$m-$tag.log" |
				grep -E '^(=== RUN|\s*--- |ok|FAIL|panic)|_test\.go:[0-9]+:'
			rc=${PIPESTATUS[0]}
			STATUS[$m.$tag]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		done
	fi
	if [ "${PRUNE:-}" = 1 ]; then
		rm -rf "$CACHE/hub/models--${REPO[$m]//\//--}"
		echo "pruned ${REPO[$m]} from the cache"
	fi
done

# --- summary -------------------------------------------------------------------
say "summary"
for k in "${!STATUS[@]}"; do echo "$k ${STATUS[$k]}"; done | sort >"$OUT/status.txt"
$PY - "$OUT" "${MODELS[@]}" <<'PY' | tee "$OUT/summary.md"
import json, os, sys
out, models = sys.argv[1], sys.argv[2:]
status = dict(l.split(" ", 1) for l in open(os.path.join(out, "status.txt")).read().splitlines() if " " in l)
def load(m, f):
    try:
        return json.load(open(os.path.join(out, m, f)))
    except Exception:
        return {}
def rel(j, k):
    v = j.get("compare", {}).get(k, {}).get("relative_rms")
    return f"{v:.3g}" if v is not None else "-"
def last_step(j):
    ks = sorted((k for k in j.get("compare", {}) if k.startswith("step")), key=lambda k: int(k[4:]))
    return rel(j, ks[-1]) if ks else "-"
f = lambda v, p=2: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
print("| model | reference | Light | Light 16 GB | s/step ref | s/step Light | s/step 16 GB | peak GB ref | peak GB Light | peak GB 16 GB | step 1 | last step | image |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
runs = set()
for m in models:
    r, l, s = load(m, "ref.json"), load(m, "light.json"), load(m, "light-16gb.json")
    if r:
        runs.add(f"{r.get('width')}x{r.get('height')}, {r.get('steps')} steps")
    st =lambda t: status.get(f"{m}.{t}", "-")
    print(f"| {m} | {st('ref')} | {st('light')} | {st('light-16gb')} | {f(r.get('steady_step_s'))} | {f(l.get('steady_step_s'))} | "
          f"{f(s.get('steady_step_s'))} | {f(r.get('peak_gib'), 1)} | {f(l.get('peak_gib'), 1)} | {f(s.get('peak_gib'), 1)} | "
          f"{rel(l, 'step0')} | {last_step(l)} | {rel(l, 'image')} |")
print()
print(f"{'; '.join(sorted(runs)) or 'no references'}. Relative RMS of Light's full-card run against the reference; logs in {out}/logs")
PY
