#!/usr/bin/env bash
# Real-weight checks of seven image models against their references, on one
# CUDA card (96 GB for the references; MiniMax-H3-Image needs it):
# Qwen-Image 2.1, FLUX 3 Image Klein, Krea 2, Ming-Image-0.2-Design,
# Ideogram 4, GLM-Image and MiniMax-H3-Image.
#
#   bash scripts/verify/run_real_image_checks.sh <weights cache dir> <out dir> [model ...]
#
# models: qwenimage21 flux3 krea2 ming_image ideogram4 glm_image minimax_h3_image (default: all
# but minimax_h3_image, which runs only with H3_LICENCE_OK=1: the H3 licence
# limits where its weights may be used).
#
# For each model, in turn: the reference script (scripts/verify/ref_<model>_real.py,
# the official pipeline in BF16) writes <out>/<model>/ref.*; then the Go
# test replays it with Light on the whole card and, with VRAM16=1 (the
# default), again with all but 16 GB of the card held back
# (LIGHT_REAL_VRAM_GB=16; files end in -16gb). One model failing does not
# stop the others. Logs go to <out>/logs/, two tables to <out>/summary.md
# (run time and memory; accuracy).
#
# What the checks tell apart. Both sides run BF16 and round differently,
# and a few-step sampler carries any difference to the end, so the free
# run's final numbers cannot tell a bug from drift. The full-card run of
# the Go test (LIGHT_REAL_TEACHER=1, the default here) therefore runs
# Light twice more (diffusion/image_real_check_test.go):
#   free         Light's own text encoder and trajectory, as a user runs it
#   cond-forced  the reference's conditioning tensors in place of Light's
#                text side, Light's own trajectory
#   teacher      the reference's conditioning, and every step started from
#                the reference's latents before that step (ref pre<i>);
#                Light's velocity is compared with the reference's model
#                output (v<i>) and its latents after the step with step<i>
# so a gap splits into the text side's (free against cond-forced), each
# step's own transformer error (teacher) and what the steps add up
# (cond-forced against teacher).
#
# Bars (relative RMS):
#   conditioning       2e-2, enforced only where the reference's text side
#                      computes in Light's precision (ref.json's precision,
#                      or the F32 pass below); otherwise information: a BF16
#                      encoder against an F32 one differs by 1-10% here.
#                      Light: Qwen-Image, FLUX 3, Krea 2 and H3 run their
#                      text encoders at F32 arithmetic on BF16 weights
#                      ("f32"), Ming-Image its language model with BF16
#                      GEMMs ("mixed16"); every transformer "mixed16"
#                      (BF16 GEMMs, F32 accumulation and the rest F32); the
#                      references run everything "bf16".
#   step 1             3e-2 on the latents after the first step, free and
#                      teacher (the same noise on both sides): enforced.
#   teacher, per step  a step's velocity error at most 3x the first step's,
#                      and never less than 1e-2: enforced. The first run
#                      measured step 1 at 6e-4 to 2.3e-3 of the latents; a
#                      step with no bug stays near its first step's error,
#                      while a wrong timestep, schedule or cache shows as one
#                      step far off. The velocity is free of the step size
#                      and of the reference rounding its latents to BF16;
#                      when the reference has no model outputs, or the first
#                      step's velocities differ by more than 25% (the two
#                      write different quantities), the bar takes the update
#                      (latents after minus before) instead.
#   teacher, F32       where the reference also replays its transformer at
#                      F32 on each step's inputs (FLUX 3: REF_V_F32, on by
#                      default; v<i>_f32), that yardstick replaces the 3x
#                      bar: Light's velocity may be no further from it than
#                      the reference's own BF16 velocity is, at every step.
#   free / cond-forced last step 8e-2 and image 8e-2: information only.
# REF_TEXT_F32=1 (the default here) adds an F32 text encoder pass to the
# Qwen-Image, FLUX 3 and Krea 2 references (ref_f32.safetensors; the
# encoder loaded again at F32 beside the pipeline: 34, 32 and 20 GB). Light's
# conditioning is then also held to 2e-2 against that one, which runs in its
# precision. Ming-Image's reference frees its DiT and VAE first, then runs
# its language model at F32 (about 64 GB) and saves every layer's prompt
# states too (hs<i>_f32; LIGHT_MING_DIAG=1 compares them layer by layer).
# H3's encoder does not fit at F32 (130 GB).
#
# The weights cache is HF_HOME for both (diffusers and Light read
# <cache>/hub): a reference downloads a model once and Light reads the same
# files. Downloads: Qwen-Image 2.1 33 GB, Klein 20 GB, Krea-2-Turbo 36 GB,
# Ming-Image 53 GB, Ideogram 4 (FP8) 27.5 GB,
# GLM-Image 36 GB, MiniMax-H3-Image 135 GB. PRUNE=1 deletes a model's
# cache after its checks (the disk then needs only the largest).
#
# Environment:
#   HF_TOKEN       for the gated repos (Klein, Krea 2 and Ideogram 4: accept their licences
#                  on the Hub with the token's account first)
#   PY             the Python with torch + diffusers 0.42.1 + transformers (python3)
#   DIFFUSERS_SRC  src of a diffusers checkout with MiniMax-H3-Image (cloned at
#                  eeac7c817dc16f5b65ab3bcbedd05f3c98a3055b into <out>/_src when unset)
#   MING_CODE      a clone of inclusionAI/Ming-Image (cloned into <out>/_src when unset)
#   MING_PACKAGES  its pinned packages (pip install --target into <out>/_src when unset)
#   SIZE, STEPS, PROMPT, SEED   the references' inputs (real_image_common.py)
#   REDO_REF=1     run a reference again although its ref.json exists (a
#                  reference from before the teacher passes has no pre<i>,
#                  v<i> or precision: the passes then fall back to step<i-1>
#                  and the update, and no conditioning bar is enforced)
#   REF_TEXT_F32=0 skip the references' F32 text encoder pass
#   TEACHER=0      skip the cond-forced and teacher runs
#   VRAM16=0       skip the 16 GB runs
#   NO_GO=1        references only
#
# Run from the repo root in a shell where Light's CUDA build works (cgo set
# up as for any CUDA test: go test -run TestDeviceCount ./internal/cudart).
# Then, for any model alone, the two steps by hand are:
#   HF_HOME=<cache> REF_TEXT_F32=1 python3 -I scripts/verify/ref_qwenimage21_real.py <out>/qwenimage21
#   HF_HOME=<cache> LIGHT_QWENIMAGE21_REF=<out>/qwenimage21 LIGHT_REAL_TEACHER=1 go test ./diffusion -run TestQwenImage21RealMatchesDiffusers -count=1 -v -timeout 180m
set -u

if [ $# -lt 2 ]; then
	sed -n '2,97p' "$0"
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
export REF_TEXT_F32=${REF_TEXT_F32:-1}
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/_src"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
	MODELS=(qwenimage21 flux3 krea2 ming_image ideogram4 glm_image)
	[ "${H3_LICENCE_OK:-}" = 1 ] && MODELS+=(minimax_h3_image)
fi

say() { printf '\n=== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

# model -> reference script, Go test, the test's reference variable
declare -A TEST=(
	[qwenimage21]=TestQwenImage21RealMatchesDiffusers
	[flux3]=TestFlux3RealMatchesDiffusers
	[krea2]=TestKrea2RealMatchesDiffusers
	[ming_image]=TestMingImageRealMatchesReference
	[ideogram4]=TestIdeogram4RealMatchesDiffusers
	[glm_image]='TestGLMImageReal(Edit)?MatchesDiffusers' # the edit's numbers are in glm_image/edit
	[minimax_h3_image]=TestMiniMaxH3ImageRealMatchesDiffusers
)
declare -A REFVAR=(
	[qwenimage21]=LIGHT_QWENIMAGE21_REF
	[flux3]=LIGHT_FLUX3_REF
	[krea2]=LIGHT_KREA2_REF
	[ming_image]=LIGHT_MING_REF
	[ideogram4]=LIGHT_IDEOGRAM4_REF
	[glm_image]=LIGHT_GLM_IMAGE_REF
	[minimax_h3_image]=LIGHT_H3IMAGE_REF
)
declare -A REPO=(
	[qwenimage21]=Qwen/Qwen-Image-2.1
	[flux3]=black-forest-labs/flux-3-image-klein
	[krea2]=krea/Krea-2-Turbo
	[ming_image]=inclusionAI/Ming-Image-0.2-Design
	[ideogram4]=ideogram-ai/ideogram-4-fp8
	[glm_image]=zai-org/GLM-Image
	[minimax_h3_image]=MiniMaxAI/MiniMax-H3-Image
)

# --- preflight ---------------------------------------------------------------
say "preflight"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
$PY -c 'import torch, diffusers, transformers; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "diffusers", diffusers.__version__, "transformers", transformers.__version__)' ||
	echo "the Python environment is missing torch / diffusers / transformers"
[ -n "${HF_TOKEN:-}" ] || echo "HF_TOKEN is not set: Klein, Krea 2 and Ideogram 4 are gated and will not download"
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
			teach=
			[ -z "$gb" ] && [ "${TEACHER:-1}" = 1 ] && teach=1 # the teacher passes: the full-card run only
			env "${REFVAR[$m]}=$dir" ${gb:+LIGHT_REAL_VRAM_GB=$gb} ${teach:+LIGHT_REAL_TEACHER=1} \
				go test ./diffusion -run "^${TEST[$m]}\$" -count=1 -v -timeout "${GO_TIMEOUT:-300m}" 2>&1 | tee "$LOGS/$m-$tag.log" |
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
g = lambda v: f"{v:.3g}" if isinstance(v, (int, float)) else "-"
def rel(j, k):
    return g(j.get("compare", {}).get(k, {}).get("relative_rms"))
def last_step(j, prefix=""):
    ks = [k[len(prefix):] for k in j.get("compare", {}) if k.startswith(prefix + "step")]
    ks = sorted(ks, key=lambda k: int(k[4:]))
    return rel(j, prefix + ks[-1]) if ks else "-"
f = lambda v, p=2: f"{v:.{p}f}" if isinstance(v, (int, float)) else "-"
print("| model | reference | Light | Light 16 GB | s/step ref | s/step Light | s/step 16 GB | peak GB ref | peak GB Light | peak GB 16 GB |")
print("|---|---|---|---|---|---|---|---|---|---|")
runs, accuracy = set(), []
for m in models:
    r, l, s = load(m, "ref.json"), load(m, "light.json"), load(m, "light-16gb.json")
    if r:
        runs.add(f"{r.get('width')}x{r.get('height')}, {r.get('steps')} steps")
    st =lambda t: status.get(f"{m}.{t}", "-")
    print(f"| {m} | {st('ref')} | {st('light')} | {st('light-16gb')} | {f(r.get('steady_step_s'))} | {f(l.get('steady_step_s'))} | "
          f"{f(s.get('steady_step_s'))} | {f(r.get('peak_gib'), 1)} | {f(l.get('peak_gib'), 1)} | {f(s.get('peak_gib'), 1)} |")
    pr = l.get("precision") or {}
    ref_p, light_p = pr.get("reference") or r.get("precision") or {}, pr.get("light") or {}
    pair = lambda part: f"{ref_p.get(part, '?')} / {light_p.get(part, '?')}"
    # Each conditioning tensor: relative RMS, "(bar)" where enforced; and against the F32 text encoder pass.
    cond, cond32 = [], []
    for c in (l.get("conditioning") or {}).values():
        cond.append(g(c.get("relative_rms")) + (" (bar)" if c.get("enforced") else ""))
        if "relative_rms_f32" in c:
            cond32.append(g(c["relative_rms_f32"]) + (" (bar)" if c.get("enforced_f32") else "") +
                          f"; ref {g(c.get('reference_bf16_vs_f32'))}")
    te = l.get("teacher") or {}
    worst = "-"
    if "worst" in te:
        worst = f"{g(te['worst'])} at {te.get('worst_step')} ({te['worst'] / max(te.get('step1') or 1e-30, 1e-30):.1f}x; bar {g(te.get('bar'))})"
    accuracy.append(f"| {m} | {pair('text_encoder')} | {pair('transformer')} | {', '.join(cond) or '-'} | {', '.join(cond32) or '-'} | "
                    f"{rel(l, 'step0')} | {last_step(l)} | {rel(l, 'image')} | {g(te.get('forced_last_step'))} | {g(te.get('forced_image'))} | "
                    f"{te.get('metric', '-')} | {g(te.get('step1'))} | {worst} | {g(te.get('worst_latents'))} |")
print()
print(f"{'; '.join(sorted(runs)) or 'no references'}; logs in {out}/logs")
print()
print("| model | text side ref / Light | DiT ref / Light | conditioning | conditioning vs F32 text encoder | step 1 | last step | image | "
      "cond-forced last step | cond-forced image | teacher metric | teacher step 1 | teacher worst step | teacher worst latents |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(accuracy))
print()
print("Relative RMS of Light's full-card run against the reference. Precision: bf16 = BF16 arithmetic, f32 = F32 arithmetic "
      "(on BF16 weights), mixed16 = BF16 GEMMs with F32 accumulation, F32 elsewhere. conditioning: \"(bar)\" where held to 2e-2 "
      "(the same precision on both sides); vs F32 text encoder: Light against the reference's REF_TEXT_F32 pass, and the "
      "reference's own BF16 against that pass (ref). step 1 / last step / image: the free run. cond-forced: the reference's "
      "conditioning, Light's trajectory. teacher: every step from the reference's latents before it; its error is the "
      "velocity's (or the update's) relative RMS, held to the bar; teacher worst latents: the largest error of the latents "
      "after one step.")
PY
