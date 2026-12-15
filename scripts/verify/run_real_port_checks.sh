#!/usr/bin/env bash
# Real-weight checks of the larger ports verified so far only on tiny
# weights, on one 96 GB CUDA card: Vidu S3 Editing Mini, the try-on ports
# (IDM-VTON, Leffa, CatVTON, OOTDiffusion, StableVITON, CatV2TON), LTX-2.3
# (one stage, and two stages with its spatial and temporal x2 upsamplers),
# LTX-2.5 and TRELLIS.2.
#
#   bash scripts/verify/run_real_port_checks.sh <weights cache dir> <out dir> [model ...]
#
# models, in order of value (default: all whose inputs are set; vidu_s3
# only with VIDU_LICENCE_OK=1):
#   vidu_s3       GensPI/Vidu-S3 + T5Gemma 9B encoder + Wan2.2 VAE      57 GB
#   idm_vton      yisol/IDM-VTON (F32 .bin UNets)                       28 GB
#   leffa         franciszzj/Leffa virtual_tryon.pth                     8 GB
#   catvton       zhengchong/CatVTON + SD 1.5 inpainting                 3 GB
#   ltx2_23       diffusers/LTX-2.3-Distilled-Diffusers                  95 GB
#   ltx2_23_up    the same, two stages with the spatial x2 upsampler    +1 GB
#   ltx2_23_tup   the same, two stages with the temporal x2 upsampler   +0.3 GB
#   ltx25         Lightricks/LTX-2.5-Diffusers (gated; distilled DiT,   116 GB
#                 duration head, diffusion decoder; torch 2.11 or 2.12
#                 for the NATTEN kernels; LTX_REF_DIAG=1 for the F32
#                 yardstick, LIGHT_LTX2_F32_ACT=exact for its exact run)
#   trellis2      microsoft/TRELLIS.2-4B + DINOv3 ViT-L (gated)         18 GB
#   ootd          levihsu/OOTDiffusion hd and dc                         17 GB
#   stableviton   rlawjdghek/StableVITON (needs SV_* inputs)             12 GB
#   catv2ton      zhengchong/CatV2TON + EasyAnimate V4 (needs C2_* inputs) 7 GB
#
# For each model, in turn: the reference (scripts/verify/ref_<model>_real.py:
# the official code at a small real size with few steps, recording the
# noise, the latents of every step and the output) writes <out>/<model>/;
# then its Go test (diffusion/<model>_real_test.go) replays it with Light
# on CUDA. One model failing does not stop the others. Logs go to
# <out>/logs/, a table to <out>/summary.md. Official code is cloned into
# <out>/_src (LIGHT_SRC) at the pinned commits unless <NAME>_CODE names a
# checkout (VIDU_S3_CODE, IDM_VTON_CODE, LEFFA_CODE, CATVTON_CODE,
# TRELLIS2_CODE, OOTD_CODE, STABLEVITON_CODE, CATV2TON_CODE).
#
# The weights cache is HF_HOME for both. PRUNE=1 deletes a model's repos
# from the cache after its checks (the disk then needs only the largest).
#
# Environment:
#   HF_TOKEN          for the gated repos (DINOv3 for TRELLIS.2, LTX-2.5)
#   PY                the Python with torch + diffusers 0.42.1 + transformers
#                     (python3); PY_<MODEL> overrides it per model, for the
#                     references that need their own environment:
#                     PY_VIDU_S3 (Vidu's requirements: CPython 3.14, torch
#                     2.11, triton, pip install -e the checkout),
#                     PY_TRELLIS2 (TRELLIS.2's setup.sh environment),
#                     PY_STABLEVITON (pytorch-lightning 1.5, omegaconf,
#                     open-clip-torch), PY_OOTD (or OOTD_PACKAGES: a folder
#                     with diffusers 0.24, transformers 4.36 ... installed
#                     with pip --target)
#   VIDU_LICENCE_OK=1 allows vidu_s3: its licence excludes the EU, the UK,
#                     the US and South Korea; run it only where it applies
#   SV_DATA, SV_NAME  StableVITON's VITON-HD inputs (or SV_PERSON,
#                     SV_AGNOSTIC, SV_MASK, SV_DENSEPOSE, SV_GARMENT)
#   C2_VIDEO, C2_MASK, C2_GARMENT [C2_POSE], or C2_AUTOMASK=1: CatV2TON's
#   SIZE, STEPS, SEED, PROMPT and each script's own variables (see its
#                     docstring) pass through
#   REDO_REF=1        run a reference again although its ref.json exists
#   NO_GO=1           references only
#   VRAM16=1          rerun each Go test with LIGHT_REAL_VRAM_GB=16 (only
#                     the LTX-2.3 tests stream; the others skip or fail)
#
# Run from the repo root in a shell where Light's CUDA build works. For one
# model by hand:
#   HF_HOME=<cache> python3 -I scripts/verify/ref_catvton_real.py <out>/catvton
#   HF_HOME=<cache> LIGHT_CATVTON_REF=<out>/catvton go test ./diffusion -run TestCatVTONRealMatchesReference -count=1 -v -timeout 120m
set -u

if [ $# -lt 2 ]; then
	sed -n '2,66p' "$0"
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

ready() { # whether a model's inputs are there; prints why not
	case $1 in
	vidu_s3) [ "${VIDU_LICENCE_OK:-}" = 1 ] || { echo "VIDU_LICENCE_OK is not 1 (its licence excludes the EU, UK, US and KR)"; return 1; } ;;
	stableviton) [ -n "${SV_DATA:-}" ] || [ -n "${SV_PERSON:-}" ] || { echo "no SV_DATA or SV_* inputs (VITON-HD style, with DensePose)"; return 1; } ;;
	catv2ton) [ -n "${C2_VIDEO:-}" ] || [ "${C2_AUTOMASK:-}" = 1 ] || { echo "no C2_VIDEO / C2_MASK / C2_GARMENT inputs"; return 1; } ;;
	esac
	return 0
}

ALL=(vidu_s3 idm_vton leffa catvton ltx2_23 ltx2_23_up ltx2_23_tup ltx25 trellis2 ootd stableviton catv2ton)
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
	for m in "${ALL[@]}"; do
		if why=$(ready "$m"); then MODELS+=("$m"); else echo "skipping $m: $why"; fi
	done
fi

say() { printf '\n=== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

# model -> Go test, the test's reference variable, the Hub repos it reads
declare -A TEST=(
	[vidu_s3]=TestViduS3RealMatchesReference
	[idm_vton]=TestIDMVTONRealMatchesReference
	[leffa]=TestLeffaRealMatchesReference
	[catvton]=TestCatVTONRealMatchesReference
	[ltx2_23]=TestLTX23RealMatchesDiffusers
	[ltx2_23_up]=TestLTX23TwoStageRealMatchesDiffusers
	[ltx2_23_tup]=TestLTX23TemporalTwoStageRealMatchesDiffusers
	[ltx25]=TestLTX25RealMatchesDiffusers
	[trellis2]=TestTrellis2RealMatchesReference
	[ootd]=TestOOTDRealMatchesReference
	[stableviton]=TestStableVITONRealMatchesReference
	[catv2ton]=TestCatV2TONRealMatchesReference
)
declare -A REFVAR=(
	[vidu_s3]=LIGHT_VIDU_S3_REF [idm_vton]=LIGHT_IDM_VTON_REF [leffa]=LIGHT_LEFFA_REF [catvton]=LIGHT_CATVTON_REF
	[ltx2_23]=LIGHT_LTX2_23_REF [ltx2_23_up]=LIGHT_LTX2_23_UP_REF [ltx2_23_tup]=LIGHT_LTX2_23_TUP_REF [ltx25]=LIGHT_LTX25_REF
	[trellis2]=LIGHT_TRELLIS2_REF [ootd]=LIGHT_OOTD_REF [stableviton]=LIGHT_STABLEVITON_REF [catv2ton]=LIGHT_CATV2TON_REF
)
declare -A REPOS=(
	[vidu_s3]="GensPI/Vidu-S3 google/t5gemma-9b-9b-prefixlm-it Wan-AI/Wan2.2-TI2V-5B"
	[idm_vton]=yisol/IDM-VTON
	[leffa]=franciszzj/Leffa
	[catvton]="zhengchong/CatVTON stable-diffusion-v1-5/stable-diffusion-inpainting stabilityai/sd-vae-ft-mse"
	# the three LTX-2.3 checks share the weights: pruned after the last
	# of them in the list
	[ltx2_23]=""
	[ltx2_23_up]=""
	[ltx2_23_tup]=""
	[ltx25]=Lightricks/LTX-2.5-Diffusers
	[trellis2]="microsoft/TRELLIS.2-4B microsoft/TRELLIS-image-large facebook/dinov3-vitl16-pretrain-lvd1689m"
	[ootd]="levihsu/OOTDiffusion openai/clip-vit-large-patch14"
	[stableviton]=rlawjdghek/StableVITON
	[catv2ton]="zhengchong/CatV2TON alibaba-pai/EasyAnimateV4-XL-2-InP zhengchong/CatVTON"
)

# --- preflight ---------------------------------------------------------------
say "preflight"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
$PY -c 'import torch, diffusers, transformers; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "diffusers", diffusers.__version__, "transformers", transformers.__version__)' ||
	echo "the Python environment is missing torch / diffusers / transformers"
[ -n "${HF_TOKEN:-}" ] || echo "HF_TOKEN is not set: DINOv3 (TRELLIS.2) is gated and will not download"
GO_OK=1
if [ -n "${NO_GO:-}" ]; then
	GO_OK=0
elif ! go test -count=1 -run 'TestDeviceCount' ./internal/cudart >"$LOGS/cudart.log" 2>&1; then
	echo "Light's CUDA build does not work here (see $LOGS/cudart.log): references only"
	GO_OK=0
fi

# --- the checks ----------------------------------------------------------------
declare -A STATUS SECS
have_ref() { [ -f "$1/ref.json" ] || ls "$1"/*/ref.json >/dev/null 2>&1; }
for m in "${MODELS[@]}"; do
	if [ -z "${TEST[$m]:-}" ]; then
		echo "unknown model $m"
		continue
	fi
	if ! why=$(ready "$m"); then
		echo "skipping $m: $why"
		STATUS[$m.ref]="skipped"
		continue
	fi
	dir=$OUT/$m
	mkdir -p "$dir"
	if have_ref "$dir" && [ -z "${REDO_REF:-}" ]; then
		say "$m: reference exists ($dir)"
		STATUS[$m.ref]=kept
	else
		pyvar=PY_${m^^}
		case $m in ltx2_23* | ltx25) pyvar=PY_LTX2_23 ;; esac
		py=${!pyvar:-$PY}
		say "$m: reference ($py)"
		t0=$(date +%s)
		timeout "${REF_TIMEOUT:-4h}" $py -I "scripts/verify/ref_${m}_real.py" "$dir" 2>&1 | tee "$LOGS/$m-ref.log"
		rc=${PIPESTATUS[0]}
		SECS[$m.ref]=$(($(date +%s) - t0))
		STATUS[$m.ref]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		echo "$m reference: ${STATUS[$m.ref]} in ${SECS[$m.ref]} s"
	fi
	if [ "$GO_OK" = 1 ] && have_ref "$dir"; then
		runs=("")
		[ "${VRAM16:-}" = 1 ] && runs+=(16)
		for gb in "${runs[@]}"; do
			tag=light${gb:+-${gb}gb}
			say "$m: Light ($tag)"
			t0=$(date +%s)
			env "${REFVAR[$m]}=$dir" ${gb:+LIGHT_REAL_VRAM_GB=$gb} \
				go test ./diffusion -run "^${TEST[$m]}\$" -count=1 -v -timeout "${GO_TIMEOUT:-180m}" 2>&1 | tee "$LOGS/$m-$tag.log" |
				grep -E '^(=== RUN|\s*--- |ok|FAIL|panic)|_test\.go:[0-9]+:'
			rc=${PIPESTATUS[0]}
			SECS[$m.$tag]=$(($(date +%s) - t0))
			STATUS[$m.$tag]=$([ "$rc" = 0 ] && echo ok || echo "failed ($rc)")
		done
	fi
	if [ "${PRUNE:-}" = 1 ]; then
		if [[ $m == ltx2_23* ]]; then
			last=""
			for x in "${MODELS[@]}"; do [[ $x == ltx2_23* ]] && last=$x; done
			[ "$m" = "$last" ] && REPOS[$m]="diffusers/LTX-2.3-Distilled-Diffusers Lightricks/LTX-2.3"
		fi
		for r in ${REPOS[$m]}; do
			rm -rf "$CACHE/hub/models--${r//\//--}"
		done
		[ -n "${REPOS[$m]}" ] && echo "pruned ${REPOS[$m]} from the cache"
	fi
done

# --- summary -------------------------------------------------------------------
say "summary"
{
	for k in "${!STATUS[@]}"; do echo "status $k ${STATUS[$k]}"; done
	for k in "${!SECS[@]}"; do echo "secs $k ${SECS[$k]}"; done
} | sort >"$OUT/status.txt"
$PY - "$OUT" "${MODELS[@]}" <<'PY' | tee "$OUT/summary.md"
import json, os, sys
out, models = sys.argv[1], sys.argv[2:]
st, secs = {}, {}
for line in open(os.path.join(out, "status.txt")).read().splitlines():
    kind, key, val = line.split(" ", 2)
    (st if kind == "status" else secs)[key] = val
def load(m, f):
    for d in (os.path.join(out, m), *sorted(os.path.join(out, m, s) for s in os.listdir(os.path.join(out, m))
                                           if os.path.isdir(os.path.join(out, m, s)))):
        try:
            return json.load(open(os.path.join(d, f)))
        except Exception:
            pass
    return {}
def rel(j, k):
    v = j.get("compare", {}).get(k, {}).get("relative_rms")
    return f"{v:.3g}" if v is not None else "-"
def last_step(j):
    ks = sorted((k for k in j.get("compare", {}) if k.startswith("step")), key=lambda k: int(k[4:]))
    return rel(j, ks[-1]) if ks else "-"
f = lambda v, p=2: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
print("| model | reference | Light | s/step ref | s/step Light | peak GB ref | peak GB Light | step 1 | last step | output |")
print("|---|---|---|---|---|---|---|---|---|---|")
for m in models:
    if not os.path.isdir(os.path.join(out, m)):
        print(f"| {m} | {st.get(m + '.ref', '-')} | - | - | - | - | - | - | - | - |")
        continue
    r, l = load(m, "ref.json"), load(m, "light.json")
    outk = "video" if "video" in l.get("compare", {}) else "image"
    print(f"| {m} | {st.get(m + '.ref', '-')} | {st.get(m + '.light', '-')} | {f(r.get('steady_step_s'))} | "
          f"{f(l.get('steady_step_s'))} | {f(r.get('peak_gib'), 1)} | {f(l.get('peak_gib'), 1)} | {rel(l, 'step0')} | "
          f"{last_step(l)} | {rel(l, outk)} |")
print()
print(f"Relative RMS of Light against the reference (first subfolder for ootd); everything in {out}/<model>/light.json, logs in {out}/logs")
PY
