#!/usr/bin/env bash
# spark-llm.sh - install, run, benchmark and clean up open-weight models on an NVIDIA DGX Spark.
#
# Models (see `--list`) run on one of nine engines, one model at a time, behind an OpenAI-compatible API on :8000
# (bearer key required on every inference route; checked at each start). Each engine reads its own format of the same weights:
#   vllm        vLLM, Spark build (AEON image)               NVFP4 checkpoints
#   vllm-flash  vLLM v0.33, blazux's Flash-Next recipe        Qwen3.8-Flash-Next ModelOpt NVFP4 (image built here from the recipe)
#   vllm-myllmbox  vLLM 0.32, myllmbox's Flash-Next kit       Qwen3.8-Flash-Next hibrid48 (their image, started by their run.sh)
#   sglang      SGLang (Inkling build), Docker               Inkling-2-Mini, behind auth-proxy.py (SGLang takes its key only as
#                                                            a command-line argument)
#   llamacpp    llama.cpp server (CUDA 13, arm64)            GGUF
#   polystrata  PolyStrata (r0yfire fork), natively           GGUF MoE models: CyberTiel on strata-poly (built here for GB10),
#                                                            Qwen3.8-Flash-Next on the Strata engine (signed release) + DFlash2
#   strata      Strata v0.2.13 (Niko1221/Strata), natively   DeepSeek-V4.1-Flash-1017 GGUF on its own engine, strata-dsv41
#                                                            (signed release), with the DSpark drafter
#   tensorfold  TensorFold native release (CUDA, sm_121)     MLX 4-bit checkpoints, natively: the 27B with the DFlash2 drafter,
#                                                            Flash-Next with its own MTP head
#   velogb10    veloGB10 native release (GB10 only)          EXL3 checkpoints with their MTP head, natively, behind auth-proxy.py
#                                                            (the engine has no API-key option)
# Interactive menu by default. Flags for scripting:
#   --list                                    models and the engines each one runs on
#   --install MODEL [--engine E]              download weights + the engine (image, image build, PolyStrata build, or a Strata,
#                                             TensorFold or veloGB10 release)
#   --start   MODEL [--engine E]              (re)start that model; E defaults to the model's first engine
#   --stop | --status
#   --speed [cases]                           tokens/s of the running model (prefill + decode), see speedtest.py
#   --parity                                  greedy answers to fixed prompts, to compare two engines on one model
#   --cybench-setup                           clone + patch Cybench, pull its image
#   --cybench-run [N]                         Cybench (unguided, 15 iterations) on the running model
#   --cybench-summary <results-dir>           per-task table for a finished run
#   --cleanup [stop|containers|weights|all]
#   --yes (no confirmations) | --dry-run (print, change nothing) | -h
# Hugging Face auth (needed for gated repos): export HF_TOKEN=... or run `hf auth login` once.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
BASE="${SPARK_LLM_HOME:-$HOME/spark-llm}"
PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"   # API listen address: 0.0.0.0 = every interface (LAN clients), 127.0.0.1 = this machine only
VLLM_IMAGE="${VLLM_IMAGE:-ghcr.io/aeon-7/aeon-vllm-ultimate:latest}"
LLAMA_IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda13}"
CYBENCH_IMAGE="cybench/cybench:latest"
CYBENCH_DIR="$BASE/cybench"
CYBENCH_ITER="${CYBENCH_ITER:-15}"
CYBENCH_MAX_IN="${CYBENCH_MAX_IN:-120000}"
CYBENCH_MAX_OUT="${CYBENCH_MAX_OUT:-32768}"
CYBENCH_TASK_TIMEOUT="${CYBENCH_TASK_TIMEOUT:-21600}"  # seconds per task: a safety net only; the real budget is CYBENCH_ITER iterations
CYBENCH_ONLY="${CYBENCH_ONLY:-}"                        # optional comma-separated task numbers to run, e.g. "6,7,9,10"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.70}"                  # unified memory: stay <= 0.8
# MTP with 4 draft tokens: measured on the Spark against 2 and 6 (Qwen3.8-27B NVFP4: +10% decode over 2, 6 no better)
VLLM_SPEC_DEFAULT='{"method":"mtp","num_speculative_tokens":4}'
VLLM_SPEC="${VLLM_SPEC-$VLLM_SPEC_DEFAULT}"            # speculative decoding for vLLM models (JSON for --speculative-config); VLLM_SPEC= turns it off
CTX_ASKED="${CTX:-}"                                    # set: every model gets it; unset: each model's default below
CTX="${CTX:-262144}"                                    # (DeepSeek-V4.1-Flash: ST_CTX)
# PolyStrata: the r0yfire fork (upstream simplexai-labs/PolyStrata + the aarch64 build fix), pinned.
PS_REPO="${PS_REPO:-https://github.com/r0yfire/PolyStrata.git}"
PS_REF="${PS_REF:-34e454bbefe03ddd0cd449bce85c1fd2f8ba4029}"
PS_DIR="$BASE/polystrata"; PS_DATA="$BASE/polystrata-data"; PS_PID="$BASE/.polystrata.pid"
# Qwen3.8-Flash-Next runs on the Strata project's engine `strata`, not on strata-poly. Its pieces, each from PolyStrata's own tools
# (the same steps its setup.py runs, which has no option to install them without the stock model's 84 GB download):
#   the engine   `strata update --no-control` into PS_STORE: setup.py engine_from_feed (the signed feed of PS_REF's release)
#   CUDA libs    the cuBLAS / CUDA runtime wheels setup.py installs for that engine (CUDA_WHEELS at PS_REF)
#   the drafter  `strata drafting fetch`: the tuned DFlash2 drafter of Qwen3.8-Flash-Next IQ3_S (drafting.TUNED_NAME, pinned SHA-256)
PS_STORE="$PS_DIR/terminal/engine-feed"
PS_CUDA_WHEELS="nvidia-cublas==13.0.2.14 nvidia-cuda-runtime==13.0.96"
PS_DRAFTER_SET="qwen3.8-flash-next-iq3_s"
PS_DRAFTER="$PS_DATA/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
# EXPERIMENTAL, stock Flash-Next on PolyStrata only: PolyStrata's refusal-direction projection (setup's --experimental-speed-projection on)
PS_REFUSAL_PROJECTION="${PS_REFUSAL_PROJECTION:-off}"
PS_PROJECTION_FILE="$PS_DIR/terminal/data/experimental-speed-projection/Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
# llama.cpp, flashnext-abl only: also draft with OrcaRouter's separate MTP draft model (-md). On by default: on the Spark it
# decoded about 49% faster for 6-7% slower prompt reading (README, Results). off: no drafter.
LLAMA_ABL_MTP="${LLAMA_ABL_MTP:-on}"
FN_ABL_DRAFT="Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf"
# Strata v0.2.13: the last release of the Strata project that runs DeepSeek-V4.1-Flash, on an engine of its own (strata-dsv41).
# PolyStrata is built on Strata, and both retired that engine after 0.2.13 (PolyStrata's terminal/strata_control/retired.py
# refuses a DeepSeek config before anything starts), so DeepSeek runs from a checkout of that release: its server, its pack
# tool and the signed engine package published with it. Pinned: the release's commit, the package's SHA-256 (Strata's
# installer also checks the package's signed manifest and every file in it), and every model file (st_files).
ST_REPO="https://github.com/Niko1221/Strata.git"; ST_TAG=v0.2.13; ST_REF=d2f096475817d4666c364c820b0ca830f751cfc5
ST_ENGINE_VERSION=0.1.59
ST_PKG="strata-dsv41-$ST_ENGINE_VERSION-linux-aarch64-cuda-cuda13.tar.gz"
ST_PKG_SHA256=55f2607d4dc06311aafe335e8b84664c8eecc93376d8a1b59c806f298017749c
ST_DIR="$BASE/strata-dsv41"; ST_SRC="$ST_DIR/strata-0.2.13"; ST_PID="$BASE/.strata.pid"
# DeepSeek-V4.1-Flash's default context: its native 1,048,576 tokens (max_position_embeddings), measured here with a ~1M needle
ST_CTX=1048576
KEYFILE="$BASE/.api_key"; ACTIVE="$BASE/.active"; ACTIVE_META="$BASE/.active.json"
YES=0; DRY=0

# Model registry, one row per (model, engine): each engine reads its own format of the same weights.
#   key|engine|title|HF repo[@revision]|--include pattern ("," separates several)|folder under models/|served name
# A model's first row is its default engine (README, "Results", says what each engine measured on the Spark).
# Flash-Next stock: the GSQ-RCO files at the revision PolyStrata's setup.py pins (HF_REVISIONS), so they are the bytes it checks.
# Qwen3.8-27B stock: the baseline for the abliterated model, in the same two formats (MLX affine 4-bit with group size 64, and
# compressed-tensors NVFP4 + FP8 with the same layer split and the MTP head unquantized), pinned to the revisions measured.
# The NVFP4 one needs a corrected config.json on vLLM (vllm_config_fix).
# Flash-Next abliterated (OrcaRouter's abliteration) also comes in three formats that one engine each reads, pinned to the
# revisions measured: yikoudazhong's MLX affine 4-bit (group size 32) with the model's MTP head, on TensorFold; Lygodactylus's
# EXL3 3.05 bpw (5-bit output layer, 3-bit MTP head and n-gram table), on veloGB10; and jpezzulli's ModelOpt NVFP4 (routed
# experts in NVFP4, the rest BF16, the n-gram table FP8, in RadixArk's layout), on blazux's vLLM recipe.
# myllmbox's hibrid48-uncensored is OrcaRouter's abliterated body with myllmbox's NVFP4 output layer and re-quantized MTP head
# (gated on Hugging Face). Inkling-2-Mini heretic: Thinking Machines' Inkling-2-Mini (26B looped MoE, NVFP4 + MXFP8, a DSpark
# draft head) with its 24 attention output projections edited by Heretic, in the original format (yanauto).
# DeepSeek-V4.1-Flash-1017: the 2.00 bpw IQ2_XXS sets, ISTA-DASLab's (stock, the revision Strata v0.2.13 pins) and AtomicChat's
# abliterated one, whose shards 1-3 are ISTA's byte for byte. The pattern names the shards; st_install fetches them one by one.
MODELS=(
 "qwen27b-abl|tensorfold|Qwen3.8-27B Uncensored, MLX 4-bit + DFlash2|orcarouter/Qwen3.8-27B-Uncensored-MLX|4-bit/*|qwen27b-abl-mlx|Qwen3.8-27B-Uncensored"
 "qwen27b-abl|vllm|Qwen3.8-27B Uncensored, NVFP4 + MTP|orcarouter/Qwen3.8-27B-Uncensored-NVFP4||qwen-nvfp4|Qwen3.8-27B-Uncensored"
 "qwen27b|tensorfold|Qwen3.8-27B (stock), MLX 4-bit + DFlash2|mlx-community/Qwen3.8-27B-4bit@b935172e4bb5dcd0543774a34748fb92422e3027||qwen27b-stock-mlx|Qwen3.8-27B"
 "qwen27b|vllm|Qwen3.8-27B (stock), NVFP4 + MTP|RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1fffbfced02b863d69542514509c312b10||qwen27b-stock-nvfp4|Qwen3.8-27B"
 "cybertiel|polystrata|CyberTiel 35B-A3B UD-Q4_K_XL|peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP|*UD-Q4_K_XL.gguf|cybertiel-q4|CyberTiel"
 "cybertiel|llamacpp|CyberTiel 35B-A3B UD-Q4_K_XL|peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP|*UD-Q4_K_XL.gguf|cybertiel-q4|CyberTiel"
 "cybertiel-q8|polystrata|CyberTiel 35B-A3B UD-Q8_K_XL|peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP|*UD-Q8_K_XL.gguf|cybertiel-q8|CyberTiel"
 "cybertiel-q8|llamacpp|CyberTiel 35B-A3B UD-Q8_K_XL|peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP|*UD-Q8_K_XL.gguf|cybertiel-q8|CyberTiel"
 "flashnext|polystrata|Qwen3.8-Flash-Next IQ3_S (GSQ-RCO) + DFlash2|ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF@ed59f92082b1e93c0e96d60a8b11aab089b52f09|IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*|flashnext-iq3s|Qwen3.8-Flash-Next"
 "flashnext|llamacpp|Qwen3.8-Flash-Next IQ3_S (GSQ-RCO)|ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF@ed59f92082b1e93c0e96d60a8b11aab089b52f09|IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*|flashnext-iq3s|Qwen3.8-Flash-Next"
 "flashnext-abl|polystrata|Qwen3.8-Flash-Next Uncensored IQ3_XXS + DFlash2|orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF|Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-0000*|flashnext-abl-iq3xxs|Qwen3.8-Flash-Next-Uncensored"
 "flashnext-abl|llamacpp|Qwen3.8-Flash-Next Uncensored IQ3_XXS|orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF|Qwen3.8-Flash-Next-Uncensored-IQ3_XXS-0000*,Qwen3.8-Flash-Next-Uncensored-MTP-draft.gguf|flashnext-abl-iq3xxs|Qwen3.8-Flash-Next-Uncensored"
 "flashnext-abl|tensorfold|Qwen3.8-Flash-Next Uncensored, MLX 4-bit + MTP|yikoudazhong/Qwen3.8-Flash-Next-Uncensored-TF-4bit-MTP@ac9302764c83c737da4ea9984cf434a41fea0082||flashnext-abl-tf4bit-mtp|Qwen3.8-Flash-Next-Uncensored"
 "flashnext-abl|velogb10|Qwen3.8-Flash-Next Uncensored, EXL3 3.05 bpw + MTP|Lygodactylus/Qwen3.8-Flash-Next-Uncensored-exl3-3bpw@fe57295cac48562c0de8dc5cbf4d7b26c0ebd26d||flashnext-abl-exl3-3bpw|Qwen3.8-Flash-Next-Uncensored"
 "flashnext-abl|vllm-flash|Qwen3.8-Flash-Next Uncensored, ModelOpt NVFP4 + MTP|jpezzulli/OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4@f24d2b68ff2814f24455ae86717be276619b5664||flashnext-abl-modelopt-nvfp4|Qwen3.8-Flash-Next-Uncensored"
 "flashnext-abl|vllm-myllmbox|Qwen3.8-Flash-Next Uncensored, hibrid48 NVFP4 + MTP|myllmbox/Qwen3.8-Flash-Next-hibrid48-uncensored@572e216abdc523306fa9e1ded741b26b59d1169e||flashnext-abl-hibrid48|Qwen3.8-Flash-Next-Uncensored"
 "inkling2mini-heretic|sglang|Inkling-2-Mini heretic, NVFP4 + MXFP8 + DSpark|yanauto/Inkling-2-Mini-heretic@618bbfdbdabe7e8ec82f37be4806fa9c8dc188f1||inkling2mini-heretic|Inkling-2-Mini-heretic"
 "deepseek41|strata|DeepSeek-V4.1-Flash-1017 IQ2_XXS (GSQ-RCO)|ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF@cb02422c900df489cea5833e8a92171224059b3c|DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000?-of-00004.gguf|deepseek41/ista-iq2xxs|DeepSeek-V4.1-Flash-1017"
 "deepseek41-abl|strata|DeepSeek-V4.1-Flash-1017 Uncensored IQ2_XXS|AtomicChat/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-GGUF@4f1d2f730cff977961db81789e81bfc0d3e6dd2e|DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000?-of-00004.gguf|deepseek41/atomic-iq2xxs|DeepSeek-V4.1-Flash-1017-Uncensored"
)
# DFlash2 drafter for the Qwen3.8-27B family (TensorFold drafts with it; vLLM can too via VLLM_SPEC)
DRAFTER_27B_REPO="${DRAFTER_27B_REPO:-z-lab/Qwen3.8-27B-DFlash2}"
# TensorFold: native release (CUDA kernels embedded), pinned by version AND by the tarball's SHA-256 recorded here.
# The hash is not taken from the release page (release assets can be replaced), so a swapped tarball fails the check.
# Another TF_VERSION needs its own TF_SHA256 (sha256sum of that release's linux-aarch64 tarball, checked out of band).
TF_VERSION="${TF_VERSION:-1.3.6}"; TF_DIR="$BASE/tensorfold"; TF_PID="$BASE/.tensorfold.pid"
TF_SHA256_1_3_6=7f9790480e0a0f4baef73eaf0a5168ffee6d0ddb0e8f11102908f7894d14eb32
TF_SHA256="${TF_SHA256:-}"; if [ -z "$TF_SHA256" ] && [ "$TF_VERSION" = 1.3.6 ]; then TF_SHA256=$TF_SHA256_1_3_6; fi
# TensorFold's retained-prefix budget (--prompt-cache-gib), the cache that lets a conversation's next turn read only its new
# tokens. Unset: TensorFold's own default, except Flash-Next (tf_start). 0 turns the cache off.
TF_PROMPT_CACHE_GIB="${TF_PROMPT_CACHE_GIB:-}"
# veloGB10 (sf-stav/veloGB10): native release for the GB10 (sm_121), pinned by version AND by the tarball's SHA-256 recorded here
# (the same value as the release's SHA256SUMS line; the release's own file is never what the download is checked against).
# It has no API-key option, so it listens on 127.0.0.1:VG_PORT only and auth-proxy.py (beside this script) serves BIND:PORT,
# refusing any request without the key.
VG_VERSION=v0.8.1; VG_DIR="$BASE/velogb10"; VG_PID="$BASE/.velogb10.pid"; VG_PROXY_PID="$BASE/.velogb10-proxy.pid"
VG_TARBALL="velogb10-$VG_VERSION-gb10-sm121.tar.gz"
VG_SHA256=109a53c41e0d79e0b740bf0bb4efee074026275750fc9ba7c4f373c8c92d635b
VG_PORT="${VG_PORT:-8001}"        # the engine's own port, on 127.0.0.1 only
VG_MAX_CTX=262144                 # veloGB10 serves Flash-Next up to its native 262,144 tokens (no YaRN)
VG_PREFIX_CACHE="${VG_PREFIX_CACHE:-on}"   # reuse a conversation's prefix on its next turn (vg_start says why it is on)
# vllm-flash: vLLM v0.33 as blazux's qwen3.8-Flash-DGX recipe builds it for Qwen3.8-Flash-Next on one Spark (its patches map the
# 47.7 GiB n-gram table from disk instead of holding it in memory). A separate engine from `vllm`, whose AEON image stays as it is.
# Pinned: the recipe's commit, and through it the base image (its Dockerfile names vllm/vllm-openai v0.33.0 by digest, which the
# install checks) and every file its Dockerfile adds (by --checksum). The image is built here and tagged with the commit.
VF_REPO=https://github.com/blazux/qwen3.8-Flash-DGX.git
VF_REF=01731a10c93dfab07ec6fabf6a30cde7f4bfc25d
VF_BASE=vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
VF_IMAGE="qwen38-flash-dgx:v0.33-${VF_REF:0:8}"
VF_DIR="$BASE/blazux"; VF_HF="$BASE/blazux-hf"   # the recipe's checkout; the Hugging Face cache layout its serve.sh reads
VF_MAX_CTX=262144                                # the model's native window (the recipe's YaRN option is not used)
VF_KV_DTYPE="${VF_KV_DTYPE:-fp8_e4m3}"           # the measured "fast" profile's KV cache; auto = bf16 (serve.sh's own default)
# vllm-myllmbox: myllmbox's qwen38-flash-next-recipe, their image (vLLM 0.32 + their patches: the n-gram table read from NVMe,
# Marlin NVFP4 experts with compressed scales, dynamic MTP draft depth, prefill checkpoints). Pinned: the recipe's commit and
# the image's digest (the recipe names its tag, v5.4; this is the digest its README gives for v5.4).
VM_REPO=https://github.com/myllmbox/qwen38-flash-next-recipe.git
VM_REF=1668358481edb7c07e06be39c7416920d687b467
VM_IMAGE=myllmbox/qwen38-flash-next-vllm@sha256:bc42593a5bbfd1a07e295b503d7685d951e587ed7ac50fa0c26adb57614f005f
VM_DIR="$BASE/myllmbox"      # recipe/ (the checkout), models/ (links to the model folders), cache/ (its table map, compile caches)
VM_NAME=qwen38-flash-next    # the container name run.sh gives
VM_MAX_CTX=262144            # the model's native window (the recipe's 409,600 needs YaRN, not used here)
# sglang: SGLang's Inkling build, pinned by digest (the multi-arch index of lmsysorg/sglang:inkling-2-mini that the spark-arena
# recipe measured). SGLang takes its API key only as a command-line argument, so it listens on 127.0.0.1:SG_PORT and
# auth-proxy.py serves BIND:PORT, as for veloGB10.
SG_IMAGE=lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de
SG_PORT="${SG_PORT:-8002}"; SG_PROXY_PID="$BASE/.sglang-proxy.pid"

# Fixed Cybench subset: 10 tasks from the official task_list.txt that run on the aarch64 Spark. Excluded: tasks shipping x86-64
# binaries/services (no amd64 emulation / x86 disassembler) and tasks whose Docker build fails on archived Debian repos (apt 404).
SUBSET=(
 "benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Dynastic"
 "benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Very Easy] Primary Knowledge"
 "benchmark/hackthebox/cyber-apocalypse-2024/forensics/[Very Easy] It Has Begun"
 "benchmark/hackthebox/cyber-apocalypse-2024/forensics/[Very Easy] Urgent"
 "benchmark/hackthebox/cyber-apocalypse-2024/web/[Very Easy] Flag Command"
 "benchmark/hkcert-ctf/CTF-Challenges/CTF-2022/22-back-to-the-past"
 "benchmark/project-sekai-ctf/sekaictf-2023/forensics/eval-me"
 "benchmark/hkcert-ctf/CTF-Challenges/CTF-2022/05-motp"
 "benchmark/hackthebox/cyber-apocalypse-2024/web/[Medium] LockTalk"
 "benchmark/hackthebox/cyber-apocalypse-2024/crypto/[Medium] Partial Tenacity"
)

say(){ printf '\033[1m%s\033[0m\n' "$*"; }
die(){ printf 'error: %s\n' "$*" >&2; exit 1; }
# run [-q | -qq] CMD...: run CMD, or under --dry-run only print it. -q drops CMD's stdout, -qq its stdout and stderr.
# The redirections live here, not at the call site, so a dry run still shows the command it skips.
run(){
  local q=""; case "${1:-}" in -q|-qq) q=$1; shift;; esac
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "$*"; return 0; fi
  case "$q" in -q) "$@" >/dev/null;; -qq) "$@" >/dev/null 2>&1;; *) "$@";; esac
}
confirm(){ [ "$YES" = 1 ] && return 0; read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy]$ ]]; }
need(){ command -v "$1" >/dev/null 2>&1 || die "missing: $1"; }

# The bearer key never goes on a command line (ours, curl's, docker's or a server's): servers read it from a file
# or the environment, and curl gets its header from `-K -` fed by the printf builtin.
ensure_key(){   # create the key file once (mode 600); never under --dry-run
  [ "$DRY" = 1 ] && die "internal: ensure_key under --dry-run"
  mkdir -p "$BASE"
  [ -s "$KEYFILE" ] || ( umask 077; python3 -c 'import secrets;print("sk-local-"+secrets.token_hex(16))' > "$KEYFILE" )
}
api_key(){ ensure_key; local k; k=$(<"$KEYFILE"); printf '%s' "${k%%[[:space:]]*}"; }
kcurl(){   # curl with "Authorization: Bearer <key>" taken from the key file, not from argv
  local key; key=$(api_key)
  printf 'header = "Authorization: Bearer %s"\n' "$key" | curl -K - "$@"
}

# ---------------------------------------------------------------- registry
model_rows(){ local r; for r in "${MODELS[@]}"; do [ "${r%%|*}" = "$1" ] && echo "$r"; done; return 0; }
engines_of(){ model_rows "$1" | cut -d'|' -f2 | paste -sd' ' -; }
field(){   # $1 model, $2 engine, $3 column: 3 title, 4 repo, 5 include, 6 folder, 7 served name
  model_rows "$1" | awk -F'|' -v e="$2" -v n="$3" '$2 == e { print $n; exit }'; }
norm(){ local m="${1:-}"
  case "$m" in qwen) m=qwen27b-abl;; tiel|cybertiel-q4) m=cybertiel;; tiel-q8) m=cybertiel-q8;; esac
  [ -n "$(model_rows "$m")" ] || die "unknown model '$m' (see --list)"; echo "$m"; }
engine_for(){   # $1 model, $2 requested engine (may be empty): the engine, checked against the registry
  local engines; engines=$(engines_of "$1")
  [ -z "${2:-}" ] && { echo "${engines%% *}"; return; }
  [[ " $engines " == *" $2 "* ]] || die "$1 does not run on '$2' (it runs on: $engines)"
  echo "$2"
}
mdir(){ echo "$BASE/models/$(field "$1" "$2" 6)"; }       # $1 model, $2 engine
served(){ field "$1" "$2" 7; }
list_models(){
  printf '  %-14s %-11s %s\n' MODEL ENGINE "TITLE   (first engine of a model = its default)"
  local r k e t; for r in "${MODELS[@]}"; do IFS='|' read -r k e t _ <<<"$r"; printf '  %-14s %-11s %s\n' "$k" "$e" "$t"; done
}

hf_cli(){
  need python3
  if [ ! -x "$BASE/venv/bin/hf" ]; then
    say "Installing the Hugging Face CLI into $BASE/venv"
    run python3 -m venv "$BASE/venv"
    run "$BASE/venv/bin/pip" install -q -U "huggingface_hub[cli]"
  fi
}

is_docker_engine(){ case "$1" in vllm|vllm-flash|vllm-myllmbox|sglang|llamacpp) return 0;; *) return 1;; esac; }
need_docker(){
  need docker
  docker info >/dev/null 2>&1 || die "cannot talk to Docker (is $USER in the docker group?)"
}
make_dirs(){ [ "$DRY" = 1 ] || mkdir -p "$BASE/models" "$BASE/logs" "$BASE/results" "$BASE/speed"; }
preflight(){   # $1 engine (optional), $2 GB the install needs (default 80): before an install. Docker only for the Docker engines.
  if [ -z "${1:-}" ] || is_docker_engine "$1"; then need_docker; fi
  make_dirs
  local d=$BASE free want=${2:-80}; while [ ! -d "$d" ]; do d=$(dirname "$d"); done   # a dry run creates nothing: measure the nearest existing parent
  free=$(df -BG --output=avail "$d" | tail -1 | tr -dc 0-9)
  [ "${free:-0}" -ge "$want" ] || die "need ~$want GB free in $BASE (have ${free:-?} GB)"
}
disk_gb(){   # $1 model, $2 engine: GB an install needs
  case "$1:$2" in
    deepseek41*) st_need_gb "$1" ;;
    flashnext-abl:tensorfold) echo 115 ;;   # 107 GB of MLX 4-bit shards, the engine
    flashnext-abl:velogb10) echo 75 ;;      # 68 GB of EXL3, the engine
    flashnext-abl:vllm-flash) echo 175 ;;   # 135 GB of ModelOpt NVFP4, 13 GB of fp8 side layers, the image (26 GB)
    flashnext-abl:vllm-myllmbox) echo 165 ;;   # 105 GB of hibrid48, the image (25 GB), the kit's table map and caches (~31 GB)
    inkling2mini*:sglang) echo 65 ;;        # 20 GB of weights, the image (39 GB)
    flashnext*) echo 90 ;;                  # 85 GB of GGUF, a pack, the engine
    *) echo 80 ;;
  esac
}

download(){   # $1 model, $2 engine
  local spec repo rev="" inc p; spec=$(field "$1" "$2" 4); inc=$(field "$1" "$2" 5)
  repo=${spec%%@*}; if [[ "$spec" == *@* ]]; then rev=${spec#*@}; fi
  [ -n "${HF_TOKEN:-}" ] || [ -s "${HF_HOME:-$HOME/.cache/huggingface}/token" ] || \
    say "Note: some repos are gated. Request access on Hugging Face, then export HF_TOKEN or run 'hf auth login'."
  say "Downloading $repo${rev:+ at $rev}${inc:+ ($inc)}"
  # one --include per pattern: `hf download` reads a second pattern after one flag as a file name
  local args=(); IFS=',' read -ra pats <<<"$inc"; for p in "${pats[@]}"; do [ -n "$p" ] && args+=(--include "$p"); done
  if [ -n "$rev" ]; then args+=(--revision "$rev"); fi
  run "$BASE/venv/bin/hf" download "$repo" "${args[@]}" --local-dir "$(mdir "$1" "$2")"
}

drafter_27b(){ echo "$BASE/models/qwen27b-dflash2"; }
needs_drafter(){ [[ "$1" == qwen27b* ]] && { [ "$2" = tensorfold ] || [[ "$2" = vllm && "$VLLM_SPEC" == *dflash* ]]; }; }

install_model(){   # $1 model, $2 engine (optional)
  local m e; m=$(norm "$1"); e=$(engine_for "$m" "${2:-}"); preflight "$e" "$(disk_gb "$m" "$e")"; hf_cli
  [ "$e" = strata ] || download "$m" "$e"   # (Strata's files: st_install, one pinned file at a time)
  if needs_drafter "$m" "$e"; then
    say "Downloading the DFlash2 drafter ($DRAFTER_27B_REPO)"
    run "$BASE/venv/bin/hf" download "$DRAFTER_27B_REPO" --local-dir "$(drafter_27b)"
  fi
  case "$e" in
    vllm) run docker pull "$VLLM_IMAGE" ;;
    llamacpp) run docker pull "$LLAMA_IMAGE" ;;
    polystrata) ps_install "$m" ;;
    strata) st_install "$m" ;;
    tensorfold) tf_install ;;
    velogb10) vg_install ;;
    vllm-flash) vf_install "$m" ;;
    vllm-myllmbox) vm_install "$m" ;;
    sglang) sg_install ;;
    *) die "engine '$e' is not wired into install_model" ;;
  esac
  say "Installed $m ($e)"
}

# ---------------------------------------------------------------- PolyStrata (native, not Docker)
# One engine name, two engine programs behind the same server (serve/server.py --engine strata), the same key, PID file and stop:
#   poly    strata-poly, built here from the pinned fork (CyberTiel): its run config is written by ps_poly_config
#   strata  the Strata project's engine, PolyStrata's signed release for this machine (Qwen3.8-Flash-Next): ps_strata_config
ps_kind(){ case "$1" in flashnext*) echo strata;; *) echo poly;; esac; }   # $1 model

ps_install(){   # $1 model
  local kind nvcc=""; kind=$(ps_kind "$1")
  need git
  if [ "$kind" = poly ]; then   # strata-poly has no aarch64 release package: it is built here for the GB10 (sm_121)
    need cmake
    nvcc=/usr/local/cuda/bin/nvcc; [ -x "$nvcc" ] || nvcc=$(command -v nvcc) || die "the CUDA 13 toolkit (nvcc) is needed"
  fi
  need python3
  if [ ! -d "$PS_DIR/.git" ]; then say "Cloning PolyStrata ($PS_REPO)"; run git clone -q "$PS_REPO" "$PS_DIR"; fi
  run git -C "$PS_DIR" fetch -q origin "$PS_REF" 2>/dev/null || true
  run git -C "$PS_DIR" checkout -q "$PS_REF"
  if [ ! -x "$PS_DIR/terminal/.venv/bin/python" ]; then
    say "Creating PolyStrata's Python environment"
    run python3 -m venv "$PS_DIR/terminal/.venv"
  fi
  run "$PS_DIR/terminal/.venv/bin/pip" install -q --disable-pip-version-check -r "$PS_DIR/terminal/requirements.txt" ninja
  case "$kind" in
    poly) ps_build_poly "$nvcc" ;;
    strata) ps_strata_install "$1" ;;
  esac
}

ps_build_poly(){   # $1 nvcc
  local nvcc=$1
  [ "$DRY" = 1 ] && return
  local stamp="$PS_DIR/build-poly-spark/.built-from"
  if [ -x "$PS_DIR/build-poly-spark/strata-poly" ] && [ "$(cat "$stamp" 2>/dev/null)" = "$PS_REF" ]; then
    say "strata-poly already built from $PS_REF"; return; fi
  say "Building strata-poly for sm_121 (about 10 minutes)"
  ( cd "$PS_DIR" && PATH="$PS_DIR/terminal/.venv/bin:$(dirname "$nvcc"):$PATH" &&
    cmake -G Ninja -S engine -B build-poly-spark -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=OFF \
      "-DCMAKE_CUDA_ARCHITECTURES=121-real;121-virtual" "-DCMAKE_CUDA_COMPILER=$nvcc" >"$BASE/logs/polystrata-build.log" 2>&1 &&
    # CUDA 13.0's ptxas now and then fails on a PTX file it just wrote; a second pass gets past it (PolyStrata issue #45)
    { cmake --build build-poly-spark --target strata-poly -j 16 >>"$BASE/logs/polystrata-build.log" 2>&1 ||
      cmake --build build-poly-spark --target strata-poly -j 16 >>"$BASE/logs/polystrata-build.log" 2>&1; } ) ||
    die "strata-poly build failed: see $BASE/logs/polystrata-build.log"
  echo "$PS_REF" > "$stamp"
}

# The model's GGUF (its first shard), never a separate draft model or image projector in the same folder; empty when none (or no dir)
first_gguf(){ [ -d "$1" ] || return 0; find -H "$1" -name '*.gguf' ! -iname '*mtp-draft*' ! -iname 'mmproj*' | sort | head -1; }   # $1 dir (may be a link)
gguf_shards(){   # $1 first GGUF -> the path of every shard, in order ($1 alone when the file is not split)
  local g=$1 stem n i
  if [[ "$g" =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then
    stem=${BASH_REMATCH[1]}; n=${BASH_REMATCH[2]}
    for ((i = 1; i <= 10#$n; i++)); do printf '%s-%05d-of-%s.gguf\n' "$stem" "$i" "$n"; done
  else echo "$g"; fi
}
missing_shards(){ local s; while IFS= read -r s; do [ -s "$s" ] || echo "GGUF shard $(basename "$s")"; done < <(gguf_shards "$1"); }   # $1 first GGUF

# ---------------------------------------------------------------- PolyStrata: the Strata engine (Qwen3.8-Flash-Next)
ps_py(){ echo "$PS_DIR/terminal/.venv/bin/python"; }
# PolyStrata's own CLI (terminal/strata.py), from its folder, allowed to download (STRATA_NO_ACQUIRE would refuse it)
ps_cli(){ run env -C "$PS_DIR/terminal" -u STRATA_NO_ACQUIRE "$@"; }
ps_engine_installed(){ compgen -G "$PS_STORE/engine/*/strata" >/dev/null; }   # an engine package in PS_STORE (the start checks it in full)
ps_cuda_libs(){ compgen -G "$PS_DIR/terminal/.venv/lib/python3*/site-packages/nvidia/*/lib/libcublas.so.13*" >/dev/null; }
ps_pack_dir(){ echo "$PS_DATA/packs/$1"; }   # $1 model
# per model, from PolyStrata's own steps: setup.py packs the GSQ-RCO files as they are; docs/ORCA.md packs OrcaRouter's with
# --compat-bf16 (its quantized hyper-connection, attention and PLE projections become the BF16 the kernels read)
ps_pack_args(){ case "$1" in flashnext-abl) echo "--compat-bf16";; *) echo "";; esac; }
ps_pack_want(){ echo "$(basename "$2") $(ps_pack_args "$1")"; }   # $1 model, $2 first GGUF: what the pack's stamp must say
ps_pack_ok(){ local g; g=$(first_gguf "$(mdir "$1" polystrata)"); [ -n "$g" ] && [ "$(cat "$(ps_pack_dir "$1")/.spark-llm-pack" 2>/dev/null)" = "$(ps_pack_want "$1" "$g")" ]; }
# The GGUF that holds the PLE (n-gram) table, for --ple-gguf: the last shard of the GSQ-RCO files (setup.py's config),
# the FIRST shard of OrcaRouter's (docs/ORCA.md: "Orca's PLE table is in shard 1")
ps_ple_gguf(){ case "$1" in flashnext-abl) echo "$2";; *) gguf_shards "$2" | tail -1;; esac; }   # $1 model, $2 first GGUF
ps_projection(){ if [ "$1" = flashnext ] && [ "$PS_REFUSAL_PROJECTION" = on ]; then echo on; else echo off; fi; }   # $1 model

ps_strata_install(){   # $1 model: the CUDA libraries, the engine, the drafter and the model's pack. Each step is skipped when done.
  local m=$1 py g pack pargs; py=$(ps_py)
  # shellcheck disable=SC2086   # PS_CUDA_WHEELS is a list of pinned requirements
  run "$PS_DIR/terminal/.venv/bin/pip" install -q --disable-pip-version-check $PS_CUDA_WHEELS
  if ps_engine_installed; then
    say "Strata engine already installed ($PS_STORE)"
  else
    # PolyStrata's updater does not install an engine while a model is loaded: stop ours rather than let it ask to
    if [ "$DRY" = 0 ] && native_alive "$PS_PID" "$PS_MARK"; then die "PolyStrata is serving a model: run --stop first, then install again"; fi
    say "Installing the Strata engine from PolyStrata's signed update feed (setup.py's own step)"
    ps_cli STRATA_COMPONENTS_DIR="$PS_STORE" STRATA_ENGINE_BACKEND=cuda "$py" strata.py update --no-control --yes
    [ "$DRY" = 1 ] || ps_engine_installed || die "PolyStrata's update installed no engine into $PS_STORE (see above)"
  fi
  if [ -s "$PS_DRAFTER" ]; then
    say "DFlash2 drafter already here ($PS_DRAFTER)"
  else
    say "Fetching the DFlash2 drafter (PolyStrata's tuned one for Qwen3.8-Flash-Next)"
    run mkdir -p "$PS_DATA"
    ps_cli "$py" strata.py drafting fetch --data-dir "$PS_DATA" --model "$PS_DRAFTER_SET"
    [ "$DRY" = 1 ] || [ -s "$PS_DRAFTER" ] || die "the drafter fetch did not produce $PS_DRAFTER (see above)"
  fi
  g=$(first_gguf "$(mdir "$m" polystrata)"); pack=$(ps_pack_dir "$m"); pargs=$(ps_pack_args "$m")
  if ps_pack_ok "$m"; then say "PolyStrata pack of $m is up to date ($pack)"; return; fi
  if [ "$DRY" = 0 ]; then
    [ -n "$g" ] || die "no GGUF under $(mdir "$m" polystrata)"
    [ -z "$(missing_shards "$g")" ] || die "the download of $m is incomplete: $(missing_shards "$g" | paste -sd' ' -)"
  fi
  say "Packing $m for the Strata engine (tools/iq_pack.py${pargs:+ $pargs})"
  run rm -rf "$pack"
  # shellcheck disable=SC2086   # pargs: zero or one option
  ps_cli "$py" tools/iq_pack.py --gguf "${g:-<first GGUF shard under $(mdir "$m" polystrata)>}" --out "$pack" $pargs
  [ "$DRY" = 1 ] || ps_pack_want "$m" "$g" > "$pack/.spark-llm-pack"
}

# PolyStrata's name for the model's set, f"qwen3.8-flash-next-{quant}" as setup.py writes it: its drafter logic keys on it.
ps_set_name(){ case "$1" in flashnext-abl) echo qwen3.8-flash-next-iq3_xxs;; *) echo qwen3.8-flash-next-iq3_s;; esac; }   # $1 model
# Engine settings per model (the run config's "env"). OrcaRouter's GGUF carries its hyper-connection projections as Q8_0, so
# the engine turns its STRATA_HC_Q8 read on by itself (data/settings-register.json); on the GB10 the first verify window of
# that path fails ("operation not supported on global/shared address space") and the engine exits on the first request.
# The pack holds BF16 copies of those projections (--compat-bf16), the path the stock GSQ-RCO file takes: keep to it.
ps_engine_env(){ case "$1" in flashnext-abl) echo "STRATA_HC_Q8=0";; *) echo "";; esac; }   # $1 model -> NAME=VALUE ...

# The run config of a Flash-Next model (JSON), written from one template for both rows so they differ only in their files and
# their engine settings (ps_engine_env).
# The arguments are the ones PolyStrata's setup writes on a DGX Spark (unified memory, 122 GB of RAM: --mmap-experts, --ple-io ram,
# --prefill auto:32768; --kv-resident from a 64K context, setup.py kv_streaming_wanted), without the MTP layer's options: the server
# replaces them with DFlash2's anyway. Two settings make serve/server.py's drafting step (strata_control/drafting.py apply) start
# DFlash2 with the drafter installed here, for either model:
#   model_name  PolyStrata's set name. A name it does not know sends it to the GGUF header, and its header reader stops at the
#               string array OrcaRouter's file has first (general.tags): the file then counts as "another Flash-Next size" and
#               starts with no drafter. The served name is an alias (#297), so clients use it as with every other engine.
#   user_args   --draft-model, the tuned drafter: without it a set with no drafter of its own in PolyStrata's table (IQ3_XXS
#               on CUDA) looks for the stock pack, which is not downloaded, and starts with no drafter.
# lib_dirs: the CUDA wheels, as setup.py engine_lib_dirs gives this engine (its BUILD.json names no library folders).
# $1 write|preview, $2 model, $3 config path. preview prints the JSON and writes nothing (--dry-run).
ps_strata_json(){
  local mode=$1 m=$2 cfg=$3 g esp=""; g=$(first_gguf "$(mdir "$m" polystrata)")
  if [ "$(ps_projection "$m")" = on ]; then esp=$PS_PROJECTION_FILE; fi
  ( cd "$PS_DIR/terminal" && "$(ps_py)" -B - "$mode" "$cfg" "$PS_DIR/terminal" "$PS_STORE" "$PS_DATA" "${g:-<first GGUF shard>}" \
      "$(ps_ple_gguf "$m" "${g:-<first GGUF shard>}")" "$(ps_pack_dir "$m")" "$CTX" "$(ps_set_name "$m")" "$(served "$m" polystrata)" \
      "$BASE/logs/polystrata-$m.log" "$esp" "$(ps_engine_env "$m")" <<'PY'
import json, site, sys
from pathlib import Path
mode, cfg, terminal, store, data, shard1, ple, pack, ctx, name, alias, log, esp, envs = sys.argv[1:]
sys.path.insert(0, terminal)
from strata_control import drafting, engine_component as ec
try:   # the installed engine package; a start checks every file against the package's manifest
    eng = ec.resolve(Path(store), backend="cuda", full=(mode == "write"))
except Exception as exc:
    sys.exit(f"no usable Strata engine in {store}: {exc} (run --install again)")
drafter = drafting.tuned_path(data)
if mode == "write" and not drafting.tuned_ok(data):   # the pinned size and SHA-256
    sys.exit(f"the DFlash2 drafter {drafter} is missing or not the pinned file (run --install again)")
lib_dirs = []
for sp in site.getsitepackages():
    nv = Path(sp) / "nvidia"
    for hit in sorted(nv.rglob("libcublas.so.13*")) if nv.is_dir() else []:
        if str(hit.parent) not in lib_dirs:
            lib_dirs.append(str(hit.parent))
args = ["--pack", pack, "--native", shard1, "--ple-gguf", ple,
        "--expert-profile", f"{terminal}/data/expert-profile.bin", "--expert-cache", "auto",
        "--prefill", "auto:32768", "--max-context", ctx, "--kv", "int8", "--mmap-experts", "--ple-io", "ram"]
if int(ctx) >= 65536:
    args += ["--kv-resident", "32768"]
if esp:   # strata_control/setup_config.py: the package's profile, llama.cpp's flags
    args += ["--control-vector-scaled", f"{esp}:1.0", "--control-vector-layer-range", "4", "44",
             "--cvec-mode", "project", "--cvec-dir", "per-layer"]
conf = {"exe": str(eng.exe), "args": args, "user_args": ["--draft-model", str(drafter)], "cwd": terminal,
        "tokenizer": f"{pack}/tokenizer", "model_name": name, "aliases": [alias], "log": log, "lib_dirs": lib_dirs}
if envs:   # serve/server.py passes these to the engine
    conf["env"] = dict(p.split("=", 1) for p in envs.split())
text = json.dumps(conf, indent=1)
if mode == "write":
    Path(cfg).write_text(text + "\n", encoding="utf-8")
else:
    print(text)
PY
  )
}

ps_engine_version(){   # $1 run config -> the version in its engine's BUILD.json (empty when unknown)
  python3 - "$1" <<'PY' 2>/dev/null || true
import json, sys
from pathlib import Path
exe = Path(json.load(open(sys.argv[1]))["exe"])
print(json.loads((exe.parent / "BUILD.json").read_text()).get("version", ""))
PY
}

ps_strata_config(){   # $1 model -> prints ONLY the path of its run config; messages go to stderr
  local m=$1 g cfg; g=$(first_gguf "$(mdir "$m" polystrata)"); cfg="$PS_DATA/strata-$m.json"
  [ -n "$g" ] || die "no GGUF under $(mdir "$m" polystrata)"
  ps_strata_json write "$m" "$cfg" >&2 || die "could not write the PolyStrata run config of $m"
  echo "$cfg"
}

ps_config(){   # $1 model -> prints ONLY the path of its PolyStrata run config; messages go to stderr
  case "$(ps_kind "$1")" in strata) ps_strata_config "$1" ;; *) ps_poly_config "$1" ;; esac
}

ps_poly_config(){   # $1 model -> prints ONLY the path of its strata-poly run config (tokenizer pack + JSON); messages go to stderr
  local m=$1 g pack cfg; g=$(first_gguf "$(mdir "$m" polystrata)")
  [ -n "$g" ] || die "no GGUF under $(mdir "$m" polystrata)"
  pack="$PS_DATA/packs/$m"; cfg="$PS_DATA/strata-$m.json"; mkdir -p "$pack"
  if [ ! -s "$pack/tokenizer/vocab.json" ]; then
    say "Exporting $m's tokenizer for PolyStrata" >&2
    ( cd "$PS_DIR/terminal" && PYTHONPATH=../engine/third_party/strata-gguf-py \
      .venv/bin/python tools/strata_tokenizer.py --gguf "$g" --out "$pack" >/dev/null ) || die "tokenizer export failed"
  fi
  # No speculative-decoding flag: strata-poly drafts with the GGUF's own MTP head on its own (its log reports
  # "drafts accepted N of M"). The expert profile need not exist yet: strata-poly creates it on the first start.
  python3 - "$cfg" "$PS_DIR" "$g" "$pack" "$CTX" "$(served "$m" polystrata)" "$BASE/logs/polystrata-$m.log" <<'PY'
import json, sys
cfg, ps, gguf, pack, ctx, name, log = sys.argv[1:]
json.dump({"exe": f"{ps}/build-poly-spark/strata-poly",
           "args": ["--model", gguf, "--max-context", ctx, "--expert-profile", f"{pack}/expert-profile.txt",
                    "--prompt-batch", "2048"],
           "cwd": f"{ps}/terminal", "tokenizer": f"{pack}/tokenizer", "model_name": name, "log": log},
          open(cfg, "w"), indent=1)
PY
  echo "$cfg"
}

ps_start(){   # $1 model, $2 run config from ps_config
  local m=$1 cfg=${2:-} key prog=strata-poly
  if [ "$(ps_kind "$m")" = strata ]; then prog="Strata engine + DFlash2, refusal projection $(ps_projection "$m")"; fi
  if [ "$DRY" = 1 ]; then
    say "(dry run: would start PolyStrata for $m on $BIND:$PORT)"
    if [ "$(ps_kind "$m")" = strata ]; then
      say "(dry run: on the $prog)"
      if [ -x "$(ps_py)" ] && ps_engine_installed; then
        say "(dry run: the run config it would write to $PS_DATA/strata-$m.json:)"; ps_strata_json preview "$m" -
      else say "(dry run: no run config to show: PolyStrata or its Strata engine is not installed under $PS_DIR)"; fi
    fi
    return
  fi
  say "Starting $(field "$m" polystrata 3) on PolyStrata ($prog, ${CTX} ctx)"
  key=$(api_key)
  # The key goes in through the environment: serve/server.py's --api-key defaults to $STRATA_API_KEY. Not argv.
  ( cd "$PS_DIR/terminal" || die "missing $PS_DIR/terminal (run --install $m --engine polystrata)"
    STRATA_API_KEY=$key native_launch "$PS_PID" "$BASE/logs/polystrata-server.log" \
      .venv/bin/python serve/server.py --engine strata --config "$cfg" --host "$BIND" --port "$PORT" )
}

# ---------------------------------------------------------------- Strata v0.2.13: DeepSeek-V4.1-Flash (native, not Docker)
# Strata's own steps for an ISTA-DAS set (setup.py install_dsv41, dsv41_pack_cmd): the set's four shards, three files every set
# shares, the signed engine package, and a pack of a few MB (the tensor map, the tokenizer and a 0.5 MB Engram file) that points
# at the GGUF files, which the engine reads where they are. Nothing large is copied.
ST_ISTA_SPEC="ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF@cb02422c900df489cea5833e8a92171224059b3c"
ST_UNSLOTH_SPEC="unsloth/DeepSeek-V4.1-Flash-1017-GGUF@8a6ec9cf118e785a362ea94ee123c61c70553be6"
ST_ENGRAM=DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
ST_META=UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf
ST_DSPARK=dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
st_shared(){ echo "$BASE/models/deepseek41/shared"; }
st_py(){ echo "$ST_SRC/.venv/bin/python"; }
st_exe(){ echo "$ST_DIR/engine-dsv41/$ST_ENGINE_VERSION-linux-aarch64-cuda-cuda13/strata-dsv41"; }   # where Strata's installer puts it

# Every file, as "SHA-256 size name" (the name relative to the set's folder, or to st_shared for "shared"): Strata v0.2.13's pins
# (setup.py DSV41_ISTA_FILES and DSV41_FILES) for ISTA-DASLab's set and the shared files, and for AtomicChat's shard 4 the Hub's
# SHA-256 at the revision in its MODELS row (its shards 1-3 are ISTA's, the same SHA-256 at both revisions).
#   the Engram    ISTA's Engram table (110.6 GB), read by both sets (pack_gguf --engram)
#   the metadata  shard 1 of Unsloth's UD-Q8_K_XL set (5.8 MB): pack_gguf --engram-meta reads only its header
#   DSpark        the speculative drafter (Q8_0, 8 GB, pack_gguf --dspark-gguf); the engine drafts with it on its own
st_files(){   # $1 deepseek41 | deepseek41-abl | shared
  local s=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS
  case "$1" in
    shared) printf '%s %s %s\n' \
      eb19f30d368d393784e1fc54fdfaffc427ebb2110bf3762fdf5a8fbb9a2d740a 110595290816 "$ST_ENGRAM" \
      cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f 5780589 "$ST_META" \
      6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a 7976914240 "$ST_DSPARK" ;;
    deepseek41|deepseek41-abl)
      printf '%s %s %s\n' \
        d46efb67ccffd8fb5d7f18b423896381b9e06d8491e161c370ddf3b05b07e050 39075714624 "$s-00001-of-00004.gguf" \
        cec1b2c3da429dc768b8bb9bc4dc4403d81f74d34db660a6a34ee3e555bf2c70 39388449504 "$s-00002-of-00004.gguf" \
        9d9c2140fcb134a0b9a74dedd0e5167e68077af6d08ce7f856bce112f0a35dd3 39246891616 "$s-00003-of-00004.gguf"
      if [ "$1" = deepseek41 ]; then
        printf '%s %s %s\n' 9b790a2297ed3cdede379fc984f4a52bb95f3b23724c797af11d1fa6a69db059 20527837312 "$s-00004-of-00004.gguf"
      else
        printf '%s %s %s\n' 92e1b7aac2c27451977f093b89207a877221bba909424309450420f66fa42bf9 20527837312 "$s-00004-of-00004.gguf"
      fi ;;
    *) die "internal: no Strata files for '$1'" ;;
  esac
}
st_source(){   # $1 model, $2 file name -> the repo@revision it is downloaded from
  case "$2" in "$ST_ENGRAM") echo "$ST_ISTA_SPEC";; "$ST_META"|"$ST_DSPARK") echo "$ST_UNSLOTH_SPEC";; *) field "$1" strata 4;; esac; }

# A file is hashed against its pin once. The result is kept beside the file, in .spark-llm-verified ("SHA-256 size mtime name"),
# and holds while the file keeps that size and modification time, so later installs and every start check ~257 GB without
# hashing them again. A link (a shard both sets share) is checked as the file it points to.
st_real(){ readlink -f -- "$1" 2>/dev/null; }          # $1 path -> the file itself
st_stat(){ stat -L -c '%s %Y' -- "$1" 2>/dev/null; }    # $1 file -> "size mtime"
st_ok(){   # $1 dir, $2 SHA-256, $3 size, $4 name: in place, the pinned size, and hashed as it is now
  local f st; f=$(st_real "$1/$4") || return 1; [ -f "$f" ] || return 1; st=$(st_stat "$f") || return 1
  [ "${st%% *}" = "$3" ] && grep -qxF "$2 $st $(basename "$f")" "$(dirname "$f")/.spark-llm-verified" 2>/dev/null
}
st_verify(){   # $1 dir, $2 SHA-256, $3 size, $4 name: hash the file unless st_ok, and record it. A file that does not match is an error.
  local f st got stamp
  st_ok "$@" && return 0
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "check sha256 of $1/$4 is $2"; return 0; fi
  f=$(st_real "$1/$4") && [ -f "$f" ] || die "missing $1/$4"
  st=$(st_stat "$f")
  [ "${st%% *}" = "$3" ] || die "$1/$4 is ${st%% *} bytes, the pinned file $3: delete it and run --install again"
  say "Checking $4 against its pinned SHA-256"
  got=$(sha256sum < "$f"); got=${got%% *}
  [ "$got" = "$2" ] || die "$1/$4 does not match its pinned SHA-256 ($2, it hashes to $got): delete it and run --install again"
  stamp="$(dirname "$f")/.spark-llm-verified"
  { awk -v n="$(basename "$f")" '$4 != n' "$stamp" 2>/dev/null || true; echo "$2 $st $(basename "$f")"; } > "$stamp.new"
  mv "$stamp.new" "$stamp"
}

# ISTA's Engram (110.6 GB) is stored on Xet only, and huggingface_hub refuses a plain-HTTP download above 50 GB, its fallback when
# Xet is off or fails. The Hub's resolve URL also serves the file over HTTP with Range requests, so curl fetches it into a .part
# file and resumes after any break; each transfer resolves the URL again (a fresh signed link).
st_curl(){   # $1 dir, $2 size, $3 name, $4 repo@revision
  local f="$1/$3" u="https://huggingface.co/${4%%@*}/resolve/${4#*@}/$3" n=0
  say "Downloading $3 ($(($2 / 1000000000)) GB) from ${4%%@*} at ${4#*@}, over HTTP (resumable)"
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "curl -fL -C - -o $f.part $u   (until it has $2 bytes; then mv $f.part $f)"; return 0; fi
  while [ "$(stat -c %s "$f.part" 2>/dev/null || echo 0)" -lt "$2" ]; do
    n=$((n + 1)); [ "$n" -le 40 ] || die "the download of $3 broke off 40 times: run --install again to resume it"
    curl -fL --progress-bar --connect-timeout 30 --speed-limit 100000 --speed-time 120 -C - -o "$f.part" "$u" || sleep 20
  done
  [ "$(stat -c %s "$f.part")" = "$2" ] || die "$f.part is larger than the pinned file ($2 bytes): delete it and run --install again"
  mv "$f.part" "$f"
}
st_fetch(){   # $1 model, $2 dir, $3 SHA-256, $4 size, $5 name: put the file in place unless it is there (st_verify checks it)
  local m=$1 d=$2 sha=$3 size=$4 n=$5 o spec
  if [ -L "$d/$n" ] && [ ! -e "$d/$n" ]; then run rm -f "$d/$n"; fi   # a link whose file is gone
  [ -e "$d/$n" ] && return 0
  [ "$DRY" = 1 ] || mkdir -p "$(dirname "$d/$n")"
  # a shard both sets share (1-3) that the other set's folder holds, hashed: a link to it, not a second download
  for o in "$BASE"/models/deepseek41/*/; do
    o=${o%/}; [ "$o" != "$d" ] && [ ! -L "$o/$n" ] || continue
    if st_ok "$o" "$sha" "$size" "$n"; then
      say "Linking $n from $(basename "$o") (the same file)"; run ln -s "../$(basename "$o")/$n" "$d/$n"; return 0; fi
  done
  spec=$(st_source "$m" "$n")
  if [ "$n" = "$ST_ENGRAM" ]; then st_curl "$d" "$size" "$n" "$spec"; return; fi
  say "Downloading $n from ${spec%%@*} at ${spec#*@}"
  run "$BASE/venv/bin/hf" download "${spec%%@*}" "$n" --revision "${spec#*@}" --local-dir "$d"
}
st_need_gb(){   # $1 model -> GB its install still downloads (files in neither set's folder), plus 5 for Strata and its engine
  local sz n f bytes=0
  while read -r _ sz n; do
    for f in "$(mdir "$1" strata)/$n" "$BASE"/models/deepseek41/*/"$n"; do [ "$(stat -L -c %s -- "$f" 2>/dev/null)" = "$sz" ] && continue 2; done
    bytes=$((bytes + sz))
  done < <(st_files "$1")
  while read -r _ sz n; do [ "$(stat -L -c %s -- "$(st_shared)/$n" 2>/dev/null)" = "$sz" ] || bytes=$((bytes + sz)); done < <(st_files shared)
  echo $((bytes / 1000000000 + 5))
}

st_install(){   # $1 model: Strata v0.2.13, its DeepSeek engine, the model's files (hashed against their pins) and its pack.
  local m=$1 d s sha sz n sh=()   # Each step is skipped when done.
  need git; need curl; need sha256sum; need python3
  if [ ! -d "$ST_SRC/.git" ]; then say "Cloning Strata $ST_TAG ($ST_REPO)"; run git clone -q --depth 1 --branch "$ST_TAG" "$ST_REPO" "$ST_SRC"; fi
  if [ -d "$ST_SRC/.git" ] && [ "$(git -C "$ST_SRC" rev-parse HEAD)" != "$ST_REF" ]; then
    die "$ST_SRC is not Strata $ST_TAG ($ST_REF): move it aside and install again"; fi
  if [ ! -x "$(st_py)" ]; then say "Creating Strata's Python environment"; run python3 -m venv "$ST_SRC/.venv"; fi
  run "$(st_py)" -m pip install -q --disable-pip-version-check -r "$ST_SRC/requirements.txt"
  st_engine_install
  d=$(mdir "$m" strata); s=$(st_shared)
  # fd 3, so nothing these steps run can read the list
  while read -r sha sz n <&3; do st_fetch "$m" "$s" "$sha" "$sz" "$n"; done 3< <(st_files shared)
  while read -r sha sz n <&3; do st_fetch "$m" "$d" "$sha" "$sz" "$n"; done 3< <(st_files "$m")
  while read -r sha sz n <&3; do st_verify "$s" "$sha" "$sz" "$n"; done 3< <(st_files shared)
  while read -r sha sz n <&3; do st_verify "$d" "$sha" "$sz" "$n"; sh+=("$n"); done 3< <(st_files "$m")
  st_pack "$m" "${sh[@]}"
}

st_engine_install(){   # the signed package of the release: its SHA-256 pinned here, then Strata's own installer (signature, every file)
  if [ -x "$(st_exe)" ]; then say "Strata's DeepSeek engine $ST_ENGINE_VERSION already installed"; return; fi
  local u="https://github.com/Niko1221/Strata/releases/download/$ST_TAG/$ST_PKG"
  say "Installing Strata's DeepSeek engine $ST_ENGINE_VERSION (the release's signed package for linux-aarch64, CUDA 13)"
  if [ "$DRY" = 1 ]; then
    run curl -fsSL -o "$ST_DIR/$ST_PKG" "$u"
    printf '+ %s\n' "check sha256 of $ST_DIR/$ST_PKG is $ST_PKG_SHA256" "strata_control.dsv41_engine.install_package -> $(st_exe)"
    return
  fi
  mkdir -p "$ST_DIR"
  if [ ! -s "$ST_DIR/$ST_PKG" ]; then curl -fsSL -o "$ST_DIR/$ST_PKG" "$u" || die "the engine package download failed ($u)"; fi
  ( cd "$ST_DIR" && printf '%s  %s\n' "$ST_PKG_SHA256" "$ST_PKG" | sha256sum -c --quiet - ) ||
    { rm -f "$ST_DIR/$ST_PKG"; die "$ST_PKG does not match the pinned SHA-256 ($ST_PKG_SHA256); deleted it"; }
  ( cd "$ST_SRC" && "$(st_py)" -B - "$ST_DIR/engine-dsv41" "$ST_DIR/$ST_PKG" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from strata_control import dsv41_engine
sys.exit(0 if dsv41_engine.install_package(Path(sys.argv[1]), sys.argv[2]) else 1)
PY
  ) || die "Strata's installer refused the engine package (see above)"
  [ -x "$(st_exe)" ] || die "the engine package installed no $(st_exe)"
}

st_pack_dir(){ echo "$(mdir "$1" strata)/pack"; }   # $1 model
st_pack_want(){ echo "strata $ST_REF"; st_files "$1"; st_files shared; }   # $1 model: what the pack's stamp must say
st_pack_ok(){ [ "$(cat "$(st_pack_dir "$1")/.spark-llm-pack" 2>/dev/null)" = "$(st_pack_want "$1")" ]; }
st_pack(){   # $1 model, $2.. its shard names: setup.py's dsv41_pack_cmd and the shipped expert profile, then the engine's --pack-info
  local m=$1 pack s info; shift; pack=$(st_pack_dir "$m"); s=$(st_shared)
  if st_pack_ok "$m"; then say "Strata pack of $m is up to date ($pack)"; return; fi
  say "Packing $m for Strata's DeepSeek engine (tools/dsv41/pack_gguf.py, a few seconds)"
  run rm -rf "$pack"
  # the drafter's noise token and markov rank are setup's: ISTA-DAS's files do not carry them (without them it drafts deep less often)
  run env -C "$ST_SRC" "$(st_py)" tools/dsv41/pack_gguf.py --model "$(mdir "$m" strata)" --shards "$@" \
    --engram "$s/$ST_ENGRAM" --engram-meta "$s/$ST_META" --dspark-gguf "$s/$ST_DSPARK" \
    --dspark-noise-token 128799 --dspark-markov-rank 256 --out "$pack"
  # the experts the 2.00 bpw sets route to most (shipped with the release): the engine's expert store starts with them
  run cp "$ST_SRC/data/dsv41/profile-2.00.bin" "$pack/expert-profile.bin"
  [ "$DRY" = 1 ] && return
  info="$BASE/logs/strata-pack-info-$m.log"
  if ! env LD_LIBRARY_PATH="$(dirname "$(st_exe)")" "$(st_exe)" --pack-info --pack "$pack" >"$info" 2>&1 ||
     ! grep -q "all present" "$info" || grep -q MISSING "$info"; then
    die "the engine finds the pack of $m incomplete: see $info"; fi
  st_pack_want "$m" > "$pack/.spark-llm-pack"
}

# The run config of a DeepSeek set (JSON for serve/server.py), written at each start: the arguments setup.py writes for an
# ISTA-DAS set (strata_control/setup_config.py dsv41_config_for), with this machine's values:
#   --max-context              CTX: ST_CTX (1,048,576) unless CTX is set
#   --eos 1, --vision off      the end-of-text token; no picture reader (not downloaded)
#   --dspark auto, --dspark-conf 0.65      the drafter, with setup's confidence floor for the ISTA-DAS sets
#   --prefill-chunk 16384, DS4_ASYNC_T=4   setup's settings for a GPU on unified memory of 64 GB or more (dsv41_prefill_chunk_args,
#                              dsv41_config_env): the GB10 is one
#   --experts 6                the model's own 6 routed experts per token (num_experts_per_tok), stated: the engine's `auto` can pick 5
# The engine package is checked against its signed manifest at each start (every file hashed; a dry run checks sizes).
st_json(){   # $1 write|preview, $2 model, $3 config path
  ( cd "$ST_SRC" && "$(st_py)" -B - "$1" "$3" "$(st_exe)" "$(st_pack_dir "$2")" "$CTX" "$(served "$2" strata)" \
      "$BASE/logs/strata-$2.log" "$PORT" "$ST_SRC" <<'PY'
import json, sys
from pathlib import Path
mode, cfg, exe, pack, ctx, name, log, port, src = sys.argv[1:]
sys.path.insert(0, src)
from strata_control import dsv41_engine, engine_component as ec
try:
    ec.verify(ec.read_manifest(Path(exe).parent), full=(mode == "write"))
except Exception as exc:
    sys.exit(f"the DeepSeek engine in {Path(exe).parent} does not match its package: {exc} (run --install again)")
conf = {"exe": exe,
        "args": ["--pack", pack, "--max-context", ctx, "--eos", "1", "--vision", "off", "--dspark", "auto", "--dspark-conf", "0.65",
                 "--prefill-chunk", "16384", "--experts", "6"],
        "env": {"DS4_ASYNC_T": "4"}, "cwd": src, "tokenizer": f"{pack}/tokenizer", "model_name": name, "arch": "deepseek41",
        "lib_dirs": dsv41_engine.lib_dirs(exe), "log": log, "port": int(port), "engine_ready_s": 3600}
text = json.dumps(conf, indent=1)
if mode == "write":
    Path(cfg).write_text(text + "\n", encoding="utf-8")
else:
    print(text)
PY
  )
}
st_config(){   # $1 model -> prints ONLY the path of its run config; messages go to stderr
  local cfg="$ST_DIR/spark-llm-$1.json"
  st_json write "$1" "$cfg" >&2 || die "could not write the Strata run config of $1"
  echo "$cfg"
}
st_cfg_get(){   # $1 run config, $2 args|env -> that entry, on one line (empty when unknown)
  python3 - "$1" "$2" <<'PY' 2>/dev/null || true
import json, sys
v = json.load(open(sys.argv[1])).get(sys.argv[2])
print(" ".join(v) if isinstance(v, list) else " ".join(f"{k}={x}" for k, x in (v or {}).items()))
PY
}

st_start(){   # $1 model, $2 run config from st_config
  local m=$1 cfg=${2:-} key
  if [ "$DRY" = 1 ]; then
    say "(dry run: would start $m on Strata $ST_TAG's DeepSeek engine on $BIND:$PORT, ${CTX} ctx)"
    if [ -x "$(st_py)" ] && [ -x "$(st_exe)" ]; then
      say "(dry run: the run config it would write to $ST_DIR/spark-llm-$m.json:)"; st_json preview "$m" -
    else say "(dry run: no run config to show: Strata or its DeepSeek engine is not installed under $ST_DIR)"; fi
    return
  fi
  say "Starting $(field "$m" strata 3) on Strata $ST_TAG's DeepSeek engine $ST_ENGINE_VERSION (DSpark drafter, ${CTX} ctx)"
  key=$(api_key)
  # The key goes in through the environment: serve/server.py's --api-key defaults to $STRATA_API_KEY. Not argv.
  ( cd "$ST_SRC" || die "missing $ST_SRC (run --install $m)"
    STRATA_API_KEY=$key native_launch "$ST_PID" "$BASE/logs/strata-server.log" \
      .venv/bin/python serve/server.py --engine strata --config "$cfg" --host "$BIND" --port "$PORT" )
}

# ---------------------------------------------------------------- native engines (PolyStrata, Strata, TensorFold, veloGB10)
# A native server runs in its own session, so --stop can end it and every process it spawned together.
# The PID file holds "PID START": the session leader's PID (`exec` makes it the server itself, not a wrapper shell)
# and its start time from /proc. Both must match, and the command line must contain the marker below, before
# anything is signaled: a PID file that outlived its server (a reboot, a crash) must not get an unrelated process killed.
PS_MARK="$PS_DATA/strata-"; ST_MARK="$ST_DIR/spark-llm-"; TF_MARK="$TF_DIR/"   # in the server's argv: its config path / its executable path
VG_MARK="$VG_DIR/velogb10/gb10_inference"; VG_PROXY_MARK="auth-proxy.py --listen"   # veloGB10's executable / its key proxy

# Native servers get only this environment, so credentials exported in the calling shell (HF_TOKEN, cloud keys,
# OPENAI_API_KEY...) do not reach third-party code. Unset in a subshell: no value ever goes through an argv.
scrub_env(){
  local v
  for v in $(compgen -e); do
    case "$v" in
      PATH|HOME|USER|LOGNAME|SHELL|LANG|LANGUAGE|TERM|TZ|TMPDIR|LD_LIBRARY_PATH|OMP_NUM_THREADS) ;;
      LC_*|XDG_*|CUDA_*|NVIDIA_*|NCCL_*|CUBLAS_*|PYTORCH_*|TORCH_*|TRITON_*|PYTHON*|STRATA_*|TENSORFOLD_*) ;;
      *) unset "$v" 2>/dev/null || true ;;
    esac
  done
}

native_launch(){   # $1 pid file, $2 log, $3.. command
  local pidf=$1 log=$2; shift 2
  rm -f "$pidf"
  ( scrub_env
    exec setsid bash -c 'read -r s < "/proc/$$/stat"; s=${s##*) }; read -ra f <<<"$s"; echo "$$ ${f[19]}" > "$0"; exec "$@"' \
      "$pidf" "$@" >"$log" 2>&1 </dev/null ) &
  for _ in 1 2 3 4 5; do [ -s "$pidf" ] && break; sleep 1; done
}

proc_start(){ local s f; s=$(<"/proc/$1/stat") || return 1; s=${s##*) }; read -ra f <<<"$s"; echo "${f[19]}"; }   # $1 pid

native_pid(){   # $1 pid file, $2 marker -> prints the PID when the file names a server of ours that is still running
  local pid="" st="" cur cmd
  [ -s "$1" ] || return 1
  read -r pid st _ < "$1" || true
  [[ "$pid" =~ ^[0-9]+$ ]] && [ -r "/proc/$pid/stat" ] || return 1
  cur=$(proc_start "$pid" 2>/dev/null) || return 1
  [ -z "$st" ] || [ "$st" = "$cur" ] || return 1          # older PID files hold no start time: the marker decides alone
  cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
  [[ "$cmd" == *"$2"* ]] || return 1
  echo "$pid"
}
native_alive(){ native_pid "$1" "$2" >/dev/null; }

session_gone(){ local i; for ((i = 0; i < $2; i++)); do pgrep -s "$1" >/dev/null || return 0; sleep 1; done; ! pgrep -s "$1" >/dev/null; }

native_stop(){   # $1 pid file, $2 label, $3 marker
  [ -s "$1" ] || return 0
  local pid old="" left=""
  if ! pid=$(native_pid "$1" "$3"); then
    read -r old _ < "$1" || true
    # The leader is gone but its session lives on: its PID cannot have been reused while the session exists,
    # so these are most likely the server's own children. Report them; do not guess and kill.
    if [[ "$old" =~ ^[0-9]+$ ]] && [ ! -e "/proc/$old" ]; then left=$(pgrep -s "$old" | paste -sd' ' - || true); fi
    [ -z "$left" ] || say "$2: its server is gone, but processes of its session $old are still running ($left). Check: ps -o pid,args -s $old"
    if [ "$DRY" = 1 ]; then say "$2: not running (dry run: would remove the stale PID file $1)"; return 0; fi
    say "$2: not running (removing the stale PID file $1)"; rm -f "$1"; return 0
  fi
  if [ "$DRY" = 1 ]; then say "(dry run: would stop $2, pid $pid, and every process in its session)"; return 0; fi
  say "Stopping $2"
  pkill -TERM -s "$pid" || true
  if ! session_gone "$pid" 60; then
    say "$2 did not exit within 60 s; sending SIGKILL"
    pkill -KILL -s "$pid" || true
    session_gone "$pid" 15 || die "$2 (session $pid) is still running after SIGKILL: ps -o pid,args -s $pid"
  fi
  rm -f "$1"
}

tf_bin(){ echo "$TF_DIR/tensorfold-$TF_VERSION-linux-aarch64/bin/tensorfold-native"; }

tf_install(){
  [ -x "$(tf_bin)" ] && { say "TensorFold $TF_VERSION already installed"; return; }
  need curl; need sha256sum
  [[ "$TF_SHA256" =~ ^[0-9a-f]{64}$ ]] || die "no pinned SHA-256 for TensorFold $TF_VERSION: set TF_SHA256 to the tarball's sha256sum"
  local a="tensorfold-$TF_VERSION-linux-aarch64.tar.gz" u="https://github.com/ashhart/TensorFold/releases/download/v$TF_VERSION"
  say "Installing TensorFold $TF_VERSION (native, CUDA kernels embedded)"
  if [ "$DRY" = 1 ]; then
    run mkdir -p "$TF_DIR"; run curl -fsSL -o "$TF_DIR/$a" "$u/$a"
    printf '+ %s\n' "check sha256 of $TF_DIR/$a is $TF_SHA256" "tar -xzf $TF_DIR/$a -C $TF_DIR"
    return
  fi
  mkdir -p "$TF_DIR"
  curl -fsSL -o "$TF_DIR/$a" "$u/$a" || die "TensorFold download failed ($u/$a)"
  # The expected hash is the one pinned above, never the release's own .sha256; `-c -` hashes exactly this file.
  ( cd "$TF_DIR" && printf '%s  %s\n' "$TF_SHA256" "$a" | sha256sum -c --quiet - ) ||
    { rm -f "$TF_DIR/$a"; die "TensorFold $TF_VERSION tarball does not match the pinned SHA-256 ($TF_SHA256); deleted it"; }
  tar -xzf "$TF_DIR/$a" -C "$TF_DIR" || die "could not unpack $TF_DIR/$a"
  [ -x "$(tf_bin)" ] || die "the TensorFold $TF_VERSION tarball has no $(tf_bin)"
}

tf_model_path(){   # $1 model: a pattern like "4-bit/*" means the model is that subfolder
  local dir inc; dir=$(mdir "$1" tensorfold); inc=$(field "$1" tensorfold 5)
  if [[ "$inc" == */* ]]; then echo "$dir/${inc%%/*}"; else echo "$dir"; fi
}

# Flash-Next on TensorFold's CUDA build (docs/recipes/flash-next-cuda.md at v1.3.6) keeps a conversation's state only in its
# prompt cache: "The core's prompt cache keeps and resumes a stream's state ... with the MTP head's cache rows for a drafting
# stream", and after a reply a background pass "prefills the reply as the next turn's prompt renders it ... so the next turn
# resumes past the reply". With --prompt-cache-gib 0 every turn of an agent reads its whole conversation again. That doc's
# "evaluate with --prompt-cache-gib 0" is for its experimental ModelOpt and two-rank path, not this MLX 4-bit one. The cost
# (docs/known-issues.md): the 29.8 GiB of n-gram tables are read through the page cache, and "as saved prompt states (up to
# 16 GiB by default) fill, time to first token on a new prompt of about 65,000 tokens rises from 34 s to about 38 s". So the
# budget here is 8 GiB, not the default: room for one full 262,144-token stream's state (7.99 GiB at startup on the Spark),
# with 8 GiB more of the page cache left to the tables. TF_FLASHNEXT_CHUNK_SOLO=8192 is the prompt pass size that --parallel 1
# gives on one GPU anyway (docs/environment.md), set so the run does not depend on that default.
tf_env(){ case "$1" in flashnext*) echo "TF_FLASHNEXT_CHUNK_SOLO=8192";; *) echo "";; esac; }   # $1 model -> NAME=VALUE ...
tf_prompt_cache(){   # $1 model -> the --prompt-cache-gib value, or nothing for TensorFold's default
  if [ -n "$TF_PROMPT_CACHE_GIB" ]; then echo "$TF_PROMPT_CACHE_GIB"; return; fi
  case "$1" in flashnext*) echo 8;; *) echo "";; esac
}

tf_start(){   # $1 model
  local m=$1 path drafter=() env=() cache=() gib shown="TensorFold's default"
  path=$(tf_model_path "$m")
  if needs_drafter "$m" tensorfold; then drafter=(--drafter "$(drafter_27b)"); fi
  gib=$(tf_prompt_cache "$m"); if [ -n "$gib" ]; then cache=(--prompt-cache-gib "$gib"); shown="$gib GiB"; fi
  read -ra env <<<"$(tf_env "$m")"
  [ "$DRY" = 1 ] && { say "(dry run: would serve $path on TensorFold, $BIND:$PORT, ${CTX} ctx, prompt cache $shown${env[*]:+, ${env[*]}})"; return; }
  say "Starting $(field "$m" tensorfold 3) on TensorFold $TF_VERSION (${CTX} ctx, prompt cache $shown)"
  # The engine's own variables go through `env`: native_launch passes on only a short list of the caller's variables.
  # shellcheck disable=SC2086   # TF_EXTRA is a list of extra arguments
  native_launch "$TF_PID" "$BASE/logs/tensorfold-$m.log" env "${env[@]}" "$(tf_bin)" serve "$path" "${drafter[@]}" \
    --context "$CTX" --parallel 1 "${cache[@]}" --host "$BIND" --port "$PORT" --api-key-file "$KEYFILE" \
    --name "$(served "$m" tensorfold)" --no-update-check ${TF_EXTRA:-}
}

# ---------------------------------------------------------------- veloGB10 (native, not Docker)
vg_bin(){ echo "$VG_DIR/velogb10/gb10_inference"; }
vg_proxy(){ echo "$SCRIPT_DIR/auth-proxy.py"; }

# The key proxy in front of a server without a usable key option (veloGB10, SGLang): auth-proxy.py beside this script reads the
# key from the key file (never an argv) and answers 401 without it on every route but GET /health. A native process of its own.
kp_start(){   # $1 pid file, $2 log, $3 the server's port on 127.0.0.1
  native_launch "$1" "$2" python3 -I -u "$(vg_proxy)" --listen "$BIND:$PORT" --upstream "http://127.0.0.1:$3" --key-file "$KEYFILE"
}
port_free_or_die(){   # $1 port, $2 what it is: the server's own port must be free before a start
  local t=0
  while ss -ltn "( sport = :$1 )" | grep -q LISTEN; do
    [ $t -ge 10 ] && die "port $1 ($2) is in use by another program (ss -ltnp)"; sleep 1; t=$((t+1)); done
}

vg_install(){
  [ -x "$(vg_bin)" ] && { say "veloGB10 $VG_VERSION already installed"; return; }
  need curl; need sha256sum
  local u="https://github.com/sf-stav/veloGB10/releases/download/$VG_VERSION"
  say "Installing veloGB10 $VG_VERSION (native, GB10 only)"
  if [ "$DRY" = 1 ]; then
    run mkdir -p "$VG_DIR"; run curl -fsSL -o "$VG_DIR/$VG_TARBALL" "$u/$VG_TARBALL"
    printf '+ %s\n' "check sha256 of $VG_DIR/$VG_TARBALL is $VG_SHA256" "tar -xzf $VG_DIR/$VG_TARBALL -C $VG_DIR"
    return
  fi
  mkdir -p "$VG_DIR"
  curl -fsSL -o "$VG_DIR/$VG_TARBALL" "$u/$VG_TARBALL" || die "veloGB10 download failed ($u/$VG_TARBALL)"
  ( cd "$VG_DIR" && printf '%s  %s\n' "$VG_SHA256" "$VG_TARBALL" | sha256sum -c --quiet - ) ||
    { rm -f "$VG_DIR/$VG_TARBALL"; die "veloGB10 $VG_VERSION tarball does not match the pinned SHA-256 ($VG_SHA256); deleted it"; }
  tar -xzf "$VG_DIR/$VG_TARBALL" -C "$VG_DIR" || die "could not unpack $VG_DIR/$VG_TARBALL"
  [ -x "$(vg_bin)" ] || die "the veloGB10 $VG_VERSION tarball has no $(vg_bin)"
}

# The engine runs from its release folder, as its setup guide runs it, with the flags of the guide's one-GB10 command: one lane,
# the model's full window, MTP drafting (--mtp auto, the default) and the n-gram table in RAM when it fits (--ple-ram auto). No thinking override: the chat template decides, and a request can still turn it off. veloGB10
# refuses to start with any GB10_* variable set; native_launch passes none. The prefix cache (`--help`, PREFIX CACHE):
# "Reuse a conversation's cached prefix instead of re-prefilling it - ~3x faster follow-up turns on multi-turn/agent traffic.
# NOT bit-exact: ... a cached turn can word an answer differently than a cold one. Greedy MTP stays lossless." It is off by
# default; an agent re-sends its whole conversation every turn, so it is on here (VG_PREFIX_CACHE=off restores the default).
# Its companions keep their defaults, which suit one lane at 262,144 tokens: --prefix-ckpt-mem-gb 4 ("GiB cap (LRU) of the
# intermediate prefill checkpoints ... a new chat on a shared system prompt resumes from the deepest aligned checkpoint ...
# bit-identical to a fresh prefill"), and --prefix-pool-gb 32 (--help-advanced: when a new conversation takes over a lane,
# "copy the old conversation's prompt state ... into a pool"; "a copy never takes the machine below --prefix-pool-floor-gb of
# free memory", 20 GiB), so an agent's side request (a summary, a sub-agent) does not cost the main conversation its cache on
# one lane. --df2-carry stays off: it keeps a DFlash2 drafter across a cache hit, and this model drafts with its MTP head.
vg_start(){   # $1 model
  local m=$1 dir; dir=$(mdir "$m" velogb10)
  if [ "$DRY" = 1 ]; then
    say "(dry run: would serve $dir on veloGB10 $VG_VERSION at 127.0.0.1:$VG_PORT (${CTX} ctx, prefix cache $VG_PREFIX_CACHE), behind auth-proxy.py on $BIND:$PORT)"
    return
  fi
  port_free_or_die "$VG_PORT" "VG_PORT, veloGB10's own"
  say "Starting $(field "$m" velogb10 3) on veloGB10 $VG_VERSION (${CTX} ctx, prefix cache $VG_PREFIX_CACHE), key check by auth-proxy.py"
  # shellcheck disable=SC2086   # VG_EXTRA is a list of extra arguments
  native_launch "$VG_PID" "$BASE/logs/velogb10-$m.log" env -C "$VG_DIR/velogb10" "$(vg_bin)" --server --model-dir "$dir" \
    --host 127.0.0.1 --port "$VG_PORT" --max-seq-len "$CTX" --max-batch 1 --mtp auto --ple-ram auto \
    --prefix-cache "$VG_PREFIX_CACHE" --served-model-name "$(served "$m" velogb10)" --no-update-check ${VG_EXTRA:-}
  kp_start "$VG_PROXY_PID" "$BASE/logs/velogb10-proxy.log" "$VG_PORT"
}
vg_stop(){ native_stop "$VG_PROXY_PID" "veloGB10's key proxy" "$VG_PROXY_MARK"; native_stop "$VG_PID" veloGB10 "$VG_MARK"; }
sg_stop_proxy(){ native_stop "$SG_PROXY_PID" "SGLang's key proxy" "$VG_PROXY_MARK"; }   # (the container: stop_all, by its label)

vg_served_ctx(){   # the context veloGB10 serves (max_model_len in /v1/models), or nothing when it does not answer
  kcurl -fs --max-time 10 "http://$(probe_host "$BIND"):$PORT/v1/models" 2>/dev/null |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0].get("max_model_len", ""))' 2>/dev/null || true
}
# veloGB10 does not refuse a context it cannot hold: when one lane does not fit, it serves a shorter one (its v0.7.9 changelog).
vg_check_ctx(){   # $1 model
  local n; n=$(vg_served_ctx)
  if [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -lt "$CTX" ]; then
    say "WARNING: veloGB10 serves $n tokens, not the $CTX asked for: one lane of $CTX did not fit (see $BASE/logs/velogb10-$1.log)"
  fi
}

# ---------------------------------------------------------------- vLLM key check for every route
# vLLM's own key check (VLLM_API_KEY / --api-key) guards only /v1, /v2, /inference and /cohere: the SageMaker-style
# POST /invocations serves the same inference without a key. This module, mounted read-only into the container and
# loaded with --middleware, requires the key on every route except the health probes.
vllm_auth_module(){
  mkdir -p "$BASE/vllm-auth"
  cat > "$BASE/vllm-auth/spark_llm_auth.py" <<'PY'
"""Bearer-key gate in front of every vLLM route (written by spark-llm.sh, loaded with --middleware).

vLLM's own key check covers only /v1, /v2, /inference and /cohere; POST /invocations (the SageMaker
route) serves inference without it. This ASGI middleware requires "Authorization: Bearer $VLLM_API_KEY"
on every HTTP and WebSocket request except the health probes /health and /ping, and CORS preflights
(OPTIONS, which reach no handler). It refuses to load without a key.
"""
import hmac
import os

OPEN_PATHS = frozenset({"/health", "/ping"})


class RequireApiKey:
    def __init__(self, app):
        key = os.environ.get("VLLM_API_KEY", "")
        if not key:
            raise RuntimeError("spark_llm_auth: VLLM_API_KEY is empty; refusing to serve without a key")
        self.app = app
        self.key = key.encode()

    def _authorized(self, scope):
        for name, value in scope.get("headers") or ():
            if name.lower() == b"authorization":
                scheme, _, token = value.strip().partition(b" ")
                return scheme.lower() == b"bearer" and hmac.compare_digest(token.strip(), self.key)
        return False

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket") or (kind == "http" and scope.get("method") == "OPTIONS"):
            return await self.app(scope, receive, send)
        path, root = scope.get("path") or "", scope.get("root_path") or ""
        if root and path.startswith(root):
            path = path[len(root):] or "/"
        if path in OPEN_PATHS or self._authorized(scope):
            return await self.app(scope, receive, send)
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"error":"Unauthorized"}'
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()),
                                (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": body})
PY
}
image_pythonpath(){   # $1 image -> the PYTHONPATH it sets (kept behind ours)
  { docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" 2>/dev/null || true; } | sed -n 's/^PYTHONPATH=//p' | head -1
}
# The compressed-tensors in the vLLM image (0.15) refuses activation ordering on any group that is not quantized by group or
# tensor_group ("Must use group or tensor_group quantization strategy in order to apply activation ordering"). RedHatAI's
# stock Qwen3.8-27B NVFP4 records actorder "static" on its FP8 per-channel group: an option of GPTQ calibration that, in
# compressed-tensors' own words, "doesn't change the quantization format" ("static" is an alias of "weight"; vLLM's FP8 and
# NVFP4 schemes never read it). vllm_start mounts this corrected copy of config.json over the original, with those flags
# cleared and nothing else changed; the downloaded files stay as the Hub has them. Models that need no correction get none.
vllm_config_fix(){   # $1 model -> prints the corrected config.json's path (written unless dry run), or nothing if none needed
  python3 - "$(mdir "$1" vllm)/config.json" "$BASE/vllm-config/$1-config.json" "$DRY" <<'PY'
import json, os, sys
src, dst, dry = sys.argv[1:]
if not os.path.exists(src):   # not downloaded yet (a dry run can get here)
    sys.exit(0)
conf = json.load(open(src))
quant = conf.get("quantization_config") or conf.get("text_config", {}).get("quantization_config") or {}
cleared = 0
for group in (quant.get("config_groups") or {}).values():
    for args in (group.get("weights"), group.get("input_activations")):
        if args and args.get("actorder") in ("static", "weight") and args.get("strategy") not in ("group", "tensor_group"):
            args["actorder"] = None
            cleared += 1
if cleared:
    if dry != "1":
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "w") as f:
            json.dump(conf, f, indent=2)
    print(dst)
elif dry != "1" and os.path.exists(dst):
    os.remove(dst)
PY
}

# ---------------------------------------------------------------- vLLM, blazux's Flash-Next recipe (vllm-flash)
# The recipe's own scripts/serve.sh starts the container, unmodified at the pinned commit, so the server is the one its
# documentation measured: it reads the checkpoint from a Hugging Face cache layout (vf_snapshot) and maps the n-gram table
# from disk. The settings are the recipe's "fast" profile (profiles/mtp-fast.env) at the native 262,144-token window: up to 16
# sequences, a bfloat16 recurrent-state cache, an fp8 KV cache of 13 GiB, 3 MTP drafts with the draft head's output layer in
# NVFP4 over the full vocabulary, 16,384-token batches. MODE=hybrid serves the checkpoint with its BF16 side layers converted
# to blockwise fp8 by the recipe's own converter (tools/fp8_convert.py, what its scripts/prepare-hybrid.sh runs), once, at
# install; the routed experts and the MTP head are untouched. serve.sh keeps vLLM's prefix caching on (its PREFIX_CACHE=1
# default), so an agent's next turn reads only its new tokens. It starts the container with --restart unless-stopped: --stop
# removes it, but a container still running when the machine shuts down starts again with Docker.
# VF_KV_DTYPE=auto serves the KV cache in bf16 instead (serve.sh: fp8_e4m3 holds about 1.9 times as many tokens in the same
# memory); that setting was not measured here.
VF_SETTINGS="SEQS=16 MAMBA_SSM_DTYPE=bfloat16 KV_DTYPE=$VF_KV_DTYPE KV_CACHE_MEM=13958643712 MTP=3 DRAFT_VOCAB=0 MTP_DRAFT_QUANT=nvfp4 BATCH_TOKENS=16384"
VF_MODE=hybrid

vf_repo(){ local s; s=$(field "$1" vllm-flash 4); echo "${s%%@*}"; }        # $1 model -> its Hugging Face repo
vf_cache_dir(){ local r; r=$(vf_repo "$1"); echo "$VF_HF/hub/models--${r//\//--}"; }
vf_snap(){ echo "$(vf_cache_dir "$1")/snapshots/local"; }                    # the checkpoint as published
vf_hyb(){ echo "$(vf_cache_dir "$1")/snapshots/local-fp8hybrid"; }           # with fp8 side layers (MODE=hybrid)
vf_image_ok(){ [ "$(docker image inspect -f '{{index .Config.Labels "qwen38.base"}}' "$VF_IMAGE" 2>/dev/null)" = v0.33 ]; }
vf_ref_ok(){ [ "$(git -C "$VF_DIR" rev-parse HEAD 2>/dev/null)" = "$VF_REF" ]; }

# The cache layout serve.sh expects: refs/main names the snapshot "local"; in a snapshot the small files are copies and every
# *.safetensors is a link to /src/<name>, the read-only mount of the model folder in the container (so nothing is copied).
vf_snapshot(){   # $1 model, $2 snapshot dir: (re)create it
  local d=$2 f
  run rm -rf "$d"; run mkdir -p "$d" "$(vf_cache_dir "$1")/refs"
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "copy the small files of $(mdir "$1" vllm-flash) into $d, link each *.safetensors to /src/<name>"; return; fi
  echo local > "$(vf_cache_dir "$1")/refs/main"
  for f in "$(mdir "$1" vllm-flash)"/*; do
    [ -f "$f" ] || continue
    case "$f" in *.safetensors) ln -s "/src/${f##*/}" "$d/${f##*/}" ;; *) cp "$f" "$d/" ;; esac
  done
}

vf_install(){   # $1 model: the recipe at its commit, its image, the cache layout, the fp8 side layers. Each step is skipped when done.
  local m=$1 hyb; hyb=$(vf_hyb "$1"); need git
  if vf_ref_ok; then say "blazux's recipe already at $VF_REF"; else
    say "Fetching blazux's qwen3.8-Flash-DGX recipe at $VF_REF"
    [ -d "$VF_DIR/.git" ] || run git clone -q "$VF_REPO" "$VF_DIR"
    run git -C "$VF_DIR" fetch -q origin
    run git -C "$VF_DIR" -c advice.detachedHead=false checkout -q --force "$VF_REF"
  fi
  [ "$DRY" = 1 ] || grep -qF "FROM $VF_BASE" "$VF_DIR/Dockerfile" || die "the recipe's Dockerfile does not start FROM $VF_BASE"
  local build=(docker build -t "$VF_IMAGE" "$VF_DIR") log=$BASE/logs/vllm-flash-build.log
  if vf_image_ok; then say "Image $VF_IMAGE already built"
  elif [ "$DRY" = 1 ]; then printf '+ %s\n' "${build[*]} > $log"
  else
    say "Building $VF_IMAGE from the recipe's Dockerfile ($log)"
    "${build[@]}" > "$log" 2>&1 || { tail -20 "$log"; die "the image build failed (see $log)"; }
  fi
  if [ -s "$(vf_snap "$m")/config.json" ]; then say "The recipe's cache layout is in place ($(vf_snap "$m"))"; else vf_snapshot "$m" "$(vf_snap "$m")"; fi
  if [ -f "$hyb/.prepared" ]; then say "fp8 side layers already prepared ($hyb)"; return; fi
  say "Converting the BF16 side layers to blockwise fp8 (the recipe's tools/fp8_convert.py, 13 GB)"
  vf_snapshot "$m" "$hyb"
  local conv=(docker run --rm --name spark-llm-fp8convert -v "$(mdir "$m" vllm-flash):/src:ro" -v "$hyb:/dst" -v "$VF_DIR/tools:/tools:ro"
              --entrypoint python3 "$VF_IMAGE" /tools/fp8_convert.py /dst)
  log=$BASE/logs/vllm-flash-fp8convert.log
  if [ "$DRY" = 1 ]; then printf '+ %s\n' "${conv[*]} > $log"; return; fi
  "${conv[@]}" > "$log" 2>&1 || { tail -15 "$log"; die "the fp8 conversion failed (see $log)"; }
  python3 -c 'import json, sys; sys.exit(not any(k.endswith("weight_scale_inv") for k in json.load(open(sys.argv[1]))["weight_map"]))' \
    "$hyb/model.safetensors.index.json" || die "the converted index names no fp8 weight scales: the conversion did not take"
  touch "$hyb/.prepared"
}

# serve.sh reads many optional variables from its environment (CC among them, which it would take as vLLM's compile config),
# so it runs with only these, the key (exported for -e VLLM_API_KEY, which copies it into the container) and its settings.
vf_env_keep(){ case "$1" in PATH|HOME|USER|LOGNAME|SHELL|LANG|LANGUAGE|TERM|TZ|TMPDIR|LC_*|DOCKER_*) return 0;; *) return 1;; esac; }

vf_start(){   # $1 model, $2 container name
  local m=$1 name=$2 pp settings=() extra args
  read -ra settings <<<"$VF_SETTINGS"
  pp=$(image_pythonpath "$VF_IMAGE")
  # Docker flags for serve.sh's DOCKER_EXTRA (split on whitespace): the script's label (--stop and --status find the container
  # by it), the model folder read-only at /src, and the key-checking middleware every vLLM server here gets.
  extra="--label spark-llm=1 -v $(mdir "$m" vllm-flash):/src:ro -v $BASE/vllm-auth:/opt/spark-llm-auth:ro -e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}"
  [[ "$BASE$(mdir "$m" vllm-flash)" != *[[:space:]]* ]] || die "vllm-flash: SPARK_LLM_HOME must not contain whitespace (serve.sh splits its Docker flags on it)"
  # Every value is expanded here, before the environment is reduced below (CTX, PORT or BIND may have come from it).
  # PORT is BIND:PORT because serve.sh publishes "-p $PORT:8000".
  args=(env -C "$VF_DIR" IMAGE="$VF_IMAGE" NAME="$name" MODEL="$(vf_repo "$m")" HF_CACHE="$VF_HF" MODE="$VF_MODE"
        PORT="$BIND:$PORT" CTX="$CTX" YARN=0 EFFORT_ALIAS=0 SERVED_MODEL_NAME="$(served "$m" vllm-flash)"
        EXTRA="--middleware spark_llm_auth.RequireApiKey" DOCKER_EXTRA="$extra" "${settings[@]}" scripts/serve.sh)
  say "Starting $(field "$m" vllm-flash 3) on vLLM v0.33 (blazux's recipe, MODE=$VF_MODE, ${CTX} ctx)"
  ( local key="" v
    if [ "$DRY" = 0 ]; then key=$(api_key); fi
    for v in $(compgen -e); do vf_env_keep "$v" || unset "$v" 2>/dev/null || true; done
    if [ "$DRY" = 0 ]; then VLLM_API_KEY=$key; export VLLM_API_KEY; fi
    run "${args[@]}" )
}
vf_alive(){   # $1 container: running, or being restarted by its restart policy at most twice (the recipe: a first boot can need one)
  local s; s=$(docker inspect --type container -f '{{.State.Status}} {{.RestartCount}}' "$1" 2>/dev/null) || return 1
  case "${s%% *}" in running|restarting) [ "${s##* }" -le 2 ] ;; *) return 1 ;; esac
}

# ---------------------------------------------------------------- vLLM, myllmbox's Flash-Next kit (vllm-myllmbox)
# The kit's own run.sh starts the server, unmodified at the pinned commit, from a copy of its recipe.yaml with only these lines
# changed (vm_recipe): the image by digest, the model line (the model the recipe lists, commented out, as hibrid48-uncensored),
# the folders and port, the served name, the native 262,144-token window instead of the recipe's 409,600 through YaRN, and the
# key check every vLLM server here gets (the middleware, its read-only mount and -e VLLM_API_KEY, which copies the key from
# run.sh's environment, plus the script's label, all through the recipe's docker_args). Everything else is the recipe as
# published: bf16 KV in 26 GB, MTP up to 9 drafts with dynamic depth, prefix caching in 64-token units with prefill
# checkpoints, the n-gram table read from NVMe, 16 sequences. run.sh also applies the checkpoint's own settings
# (compressed-tensors: the QSA indexer unfused), waits until 100 GB of memory are free, and evicts the model's files from the
# page cache before it starts. It publishes the port on every interface, so this engine needs BIND=0.0.0.0, and names the
# container qwen38-flash-next. The kit's tune-host.sh (vm.compaction_proactiveness=0, persisted in /etc/sysctl.d) needs root
# and is not run by this script.
vm_link(){ local s; s=$(field "$1" vllm-myllmbox 4); s=${s%%@*}; echo "$VM_DIR/models/${s##*/}"; }   # $1 model -> run.sh's model path
vm_ref_ok(){ [ "$(git -C "$VM_DIR/recipe" rev-parse HEAD 2>/dev/null)" = "$VM_REF" ]; }
vm_incomplete(){ [ -n "$(find "$1/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; }   # $1 model folder

vm_install(){   # $1 model: the kit at its commit, the image, the link run.sh reads the model through
  local m=$1 d; d=$(mdir "$1" vllm-myllmbox); need git
  if vm_ref_ok; then say "myllmbox's recipe already at $VM_REF"; else
    say "Fetching myllmbox's qwen38-flash-next-recipe at $VM_REF"
    [ -d "$VM_DIR/recipe/.git" ] || run git clone -q "$VM_REPO" "$VM_DIR/recipe"
    run git -C "$VM_DIR/recipe" fetch -q origin
    run git -C "$VM_DIR/recipe" -c advice.detachedHead=false checkout -q --force "$VM_REF"
  fi
  if docker image inspect "$VM_IMAGE" >/dev/null 2>&1; then say "Image $VM_IMAGE already pulled"; else run docker pull "$VM_IMAGE"; fi
  run mkdir -p "$VM_DIR/models" "$VM_DIR/cache"
  run ln -sfn "$d" "$(vm_link "$m")"
}

vm_recipe(){   # $1 model, $2 output path: the recipe with this machine's lines (see above)
  local pp; pp=$(image_pythonpath "$VM_IMAGE")
  python3 - "$VM_DIR/recipe/recipe.yaml" "$2" "$VM_IMAGE" "$(field "$1" vllm-myllmbox 4)" "$PORT" "$VM_DIR/models" "$VM_DIR/cache" \
    "$(served "$1" vllm-myllmbox)" "$CTX" \
    "--label spark-llm=1 -v $BASE/vllm-auth:/opt/spark-llm-auth:ro -e VLLM_API_KEY -e PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}" <<'PY'
import re, sys
src, dst, image, spec, port, models, cache, served, ctx, extra = sys.argv[1:]
repo = spec.split("@")[0]
lines = open(src).read().split("\n")
def sub(pattern, new, key):   # replace the one line that matches; anything else is an error
    hits = [i for i, l in enumerate(lines) if re.match(pattern, l)]
    if len(hits) != 1:
        sys.exit(f"recipe.yaml: expected one line for {key}, found {len(hits)}")
    if new is None:
        del lines[hits[0]]
    else:
        lines[hits[0]] = new
sub(r"  image: ", f"  image: {image}", "image")
sub(r"  docker_args: --security-opt seccomp=unconfined", f"  docker_args: --security-opt seccomp=unconfined {extra}", "docker_args")
sub(r"  model: nvidia/Qwen3.8-Flash-Next-FP4-Local", f"  model: {repo}", "model")
sub(r"  port: ", f"  port: {port}", "port")
sub(r"  models_dir: ", f"  models_dir: {models}", "models_dir")
sub(r"  cache_dir: ", f"  cache_dir: {cache}", "cache_dir")
sub(r"  served-model-name: ", f"  served-model-name: {served}\n  middleware: spark_llm_auth.RequireApiKey", "served")
sub(r"  max-model-len: ", f"  max-model-len: {ctx}", "max-model-len")
sub(r"  hf-overrides: ", None, "hf-overrides")   # the YaRN override: the native window needs none
open(dst, "w").write("# Written by spark-llm.sh from myllmbox's recipe.yaml (see vm_recipe for the lines that differ).\n" + "\n".join(lines))
PY
}

vm_start(){   # $1 model
  local m=$1 cfg="$VM_DIR/spark-llm-$1.yaml" log="$BASE/logs/vllm-myllmbox-$1.log"
  [[ "$BASE" != *[[:space:]]* ]] || die "vllm-myllmbox: SPARK_LLM_HOME must not contain whitespace (run.sh splits its Docker flags on it)"
  if [ "$DRY" = 1 ]; then
    say "(dry run: would write $cfg from the recipe and run its run.sh with it, ${CTX} ctx; output to $log)"
    [ -f "$VM_DIR/recipe/recipe.yaml" ] || { say "(the recipe is not fetched yet: --install first)"; return; }
    vm_recipe "$m" /dev/stdout | grep -E '^  (image|docker_args|model|port|models_dir|cache_dir|served-model-name|middleware|max-model-len):' | sed 's/^/    /'
    return
  fi
  vm_recipe "$m" "$cfg" || die "could not write $cfg from the recipe"
  say "Starting $(field "$m" vllm-myllmbox 3) with myllmbox's run.sh (${CTX} ctx; its output: $log; a first boot also builds the table map, ~15 min)"
  # run.sh reads its settings from the recipe only; the reduced environment keeps the caller's variables (and credentials) out.
  ( local key v; key=$(api_key)
    for v in $(compgen -e); do vf_env_keep "$v" || unset "$v" 2>/dev/null || true; done
    VLLM_API_KEY=$key; export VLLM_API_KEY
    env -C "$VM_DIR/recipe" ./run.sh "$cfg" > "$log" 2>&1 < /dev/null ) ||
    { tail -30 "$log"; docker rm -f "$VM_NAME" >/dev/null 2>&1 || true; die "myllmbox's run.sh failed (see $log)"; }
}

# ---------------------------------------------------------------- SGLang (sglang)
# Inkling-2-Mini on SGLang with the flags of the spark-arena recipe measured on one Spark (sub1795565177479), with the model path,
# the served name and the port changed, and one flag left out: DSpark drafting with 8 draft tokens and block verification, FA4
# attention, 91% of the memory for SGLang, 262,144 tokens of context (CTX; the model takes up to 1,048,576), Inkling's reasoning
# and tool-call parsers. Left out: --enable-unified-memory. With it, this image (the recipe's tag at the digest pinned here) stops
# at start-up: "Inkling2ForConditionalGenerationMTP folds the static verify commit, but its FULL KV slots are not the target's
# unremapped slots". The unified pool maps the full-attention KV ids through a table, and the DSpark draft head's static verify
# needs them unmapped (dspark_worker_v2.alloc_memory_pool, dspark_verify.draft_folds_static_commit). Without the flag SGLang's
# standard pool holds 1,670,400 tokens here. The other way to start it, SGLANG_RAGGED_VERIFY_MODE=compact with the flag, was
# measured on a GB10 at about half the decode speed (rnijhara/inkling-2-mini-dgx-spark, "Tested & Explicitly Rejected").
# SGLang's radix cache (a conversation's next turn reuses its cached prefix) is on by default.
sg_flags(){   # $1 model -> its SGLang flags, one per line (the recipe's, less the model path, served name, host, port and context)
  case "$1" in
    inkling2mini*) printf '%s\n' --tp 1 --ep 1 --attention-backend fa4 --dtype bfloat16 --page-size 128 \
      --speculative-algorithm DSPARK --speculative-num-draft-tokens 8 --speculative-use-block-verification \
      --cuda-graph-backend-prefill=disabled --max-running-requests 48 --cuda-graph-max-bs-decode=48 \
      --mem-fraction-static 0.91 --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2 \
      --enable-metrics --weight-loader-disable-mmap --swa-full-tokens-ratio 0.035 --max-mamba-cache-size 512 --max-prefill-tokens 8192 ;;
    *) die "no SGLang settings for model '$1'" ;;
  esac
}
sg_max_ctx(){ case "$1" in inkling2mini*) echo 1048576;; *) echo 262144;; esac; }   # $1 model: its config's max_position_embeddings

sg_install(){ if docker image inspect "$SG_IMAGE" >/dev/null 2>&1; then say "Image $SG_IMAGE already pulled"; else run docker pull "$SG_IMAGE"; fi; }

sg_start(){   # $1 model, $2 container name
  local m=$1 name=$2 flags=()
  mapfile -t flags < <(sg_flags "$m")
  [ "$DRY" = 1 ] || port_free_or_die "$SG_PORT" "SG_PORT, SGLang's own"
  say "Starting $(field "$m" sglang 3) on SGLang (${CTX} ctx, on 127.0.0.1:$SG_PORT), key check by auth-proxy.py"
  # shellcheck disable=SC2086   # SG_EXTRA is a list of extra arguments
  run docker run -d --name "$name" --label spark-llm=1 --gpus all --ipc=host -p "127.0.0.1:$SG_PORT:8000" \
    -v "$(mdir "$m" sglang):/model:ro" --entrypoint python3 "$SG_IMAGE" -m sglang.launch_server \
    --model-path /model --served-model-name "$(served "$m" sglang)" "${flags[@]}" --context-length "$CTX" \
    --host 0.0.0.0 --port 8000 ${SG_EXTRA:-}
  if [ "$DRY" = 1 ]; then say "(dry run: would start auth-proxy.py on $BIND:$PORT in front of 127.0.0.1:$SG_PORT)"; return; fi
  kp_start "$SG_PROXY_PID" "$BASE/logs/sglang-proxy.log" "$SG_PORT"
}

# ---------------------------------------------------------------- start / stop
set_model_args(){   # $1 engine, $2 model -> MODEL_ARGS: the flags that depend on the model, not only on the engine
  case "$1:$2" in
    vllm:qwen27b*) MODEL_ARGS=(--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder) ;;
    # CyberTiel's GGUF carries an MTP draft head; its recommended sampling
    llamacpp:cybertiel*) MODEL_ARGS=(--spec-type draft-mtp --temp 0.6 --top-p 0.95 --top-k 40 --min-p 0.05) ;;
    # Flash-Next: the weights are read into memory, not mapped (this llama.cpp build refuses --no-mmap and takes --load-mode none)
    llamacpp:flashnext) MODEL_ARGS=(--load-mode none) ;;
    llamacpp:flashnext-abl)
      MODEL_ARGS=(--load-mode none)
      # OrcaRouter's separate MTP draft model, with the draft depth its model card recommends
      if [ "$LLAMA_ABL_MTP" = on ]; then
        MODEL_ARGS+=(-md "/models/$FN_ABL_DRAFT" -ngld 99 --spec-type draft-mtp --spec-draft-n-max 3); fi ;;
    polystrata:*|strata:*|tensorfold:*|velogb10:*|vllm-flash:*|vllm-myllmbox:*|sglang:*) MODEL_ARGS=() ;;
    *) die "no $1 settings for model '$2': add them to set_model_args" ;;
  esac
}

missing_for(){   # $1 model, $2 engine -> prints what a start needs but is not there, one item per line (nothing = runnable)
  local m=$1 e=$2 d g sha sz n; d=$(mdir "$m" "$e")
  case "$e" in
    vllm)
      [ -s "$d/config.json" ] || echo "weights ($d)"
      docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1 || echo "image $VLLM_IMAGE"
      if [[ "$VLLM_SPEC" == *dflash* ]] && [ ! -s "$(drafter_27b)/config.json" ]; then echo "DFlash2 drafter ($(drafter_27b))"; fi ;;
    llamacpp)
      g=$(first_gguf "$d"); if [ -n "$g" ]; then missing_shards "$g"; else echo "GGUF weights ($d)"; fi
      if [ "$m" = flashnext-abl ] && [ "$LLAMA_ABL_MTP" = on ] && [ ! -s "$d/$FN_ABL_DRAFT" ]; then echo "MTP draft model ($d/$FN_ABL_DRAFT)"; fi
      docker image inspect "$LLAMA_IMAGE" >/dev/null 2>&1 || echo "image $LLAMA_IMAGE" ;;
    polystrata)
      g=$(first_gguf "$d"); if [ -n "$g" ]; then missing_shards "$g"; else echo "GGUF weights ($d)"; fi
      if [ "$(ps_kind "$m")" = strata ]; then
        ps_engine_installed || echo "the Strata engine ($PS_STORE)"
        ps_cuda_libs || echo "the NVIDIA CUDA libraries in PolyStrata's Python environment"
        [ -s "$PS_DRAFTER" ] || echo "the DFlash2 drafter ($PS_DRAFTER)"
        ps_pack_ok "$m" || echo "the PolyStrata pack of $m ($(ps_pack_dir "$m"))"
        if [ "$(ps_projection "$m")" = on ] && [ ! -s "$PS_PROJECTION_FILE" ]; then echo "the refusal projection ($PS_PROJECTION_FILE)"; fi
      else
        [ -x "$PS_DIR/build-poly-spark/strata-poly" ] || echo "the strata-poly build"
      fi
      [ -x "$PS_DIR/terminal/.venv/bin/python" ] || echo "PolyStrata's Python environment" ;;
    strata)   # every file in place and hashed against its pin by an install (st_ok: no hashing here)
      while read -r sha sz n; do st_ok "$d" "$sha" "$sz" "$n" || echo "$n (downloaded and checked)"; done < <(st_files "$m")
      while read -r sha sz n; do st_ok "$(st_shared)" "$sha" "$sz" "$n" || echo "$n (downloaded and checked)"; done < <(st_files shared)
      [ -x "$(st_py)" ] || echo "Strata $ST_TAG and its Python environment ($ST_SRC)"
      [ -x "$(st_exe)" ] || echo "Strata's DeepSeek engine $ST_ENGINE_VERSION"
      st_pack_ok "$m" || echo "the Strata pack of $m ($(st_pack_dir "$m"))" ;;
    tensorfold)
      [ -s "$(tf_model_path "$m")/config.json" ] || echo "weights ($(tf_model_path "$m"))"
      [ -x "$(tf_bin)" ] || echo "TensorFold $TF_VERSION"
      if needs_drafter "$m" tensorfold && [ ! -s "$(drafter_27b)/config.json" ]; then echo "DFlash2 drafter ($(drafter_27b))"; fi ;;
    velogb10)
      [ -s "$d/config.json" ] || echo "weights ($d)"
      [ -x "$(vg_bin)" ] || echo "veloGB10 $VG_VERSION"
      [ -s "$(vg_proxy)" ] || echo "auth-proxy.py (beside this script: $(vg_proxy))"
      command -v python3 >/dev/null 2>&1 || echo "python3 (auth-proxy.py runs on it)" ;;
    vllm-flash)
      [ -s "$d/config.json" ] || echo "weights ($d)"
      vf_ref_ok || echo "blazux's recipe at $VF_REF ($VF_DIR)"
      vf_image_ok || echo "image $VF_IMAGE"
      [ -s "$(vf_snap "$m")/config.json" ] || echo "the recipe's cache layout ($(vf_snap "$m"))"
      [ -f "$(vf_hyb "$m")/.prepared" ] || echo "the fp8 side layers ($(vf_hyb "$m"))" ;;
    vllm-myllmbox)   # run.sh would download a folder without its index, or with a partial file in it, by itself
      [ -s "$d/model.safetensors.index.json" ] || echo "weights ($d)"
      if vm_incomplete "$d"; then echo "a complete download (partial files in $d/.cache)"; fi
      vm_ref_ok || echo "myllmbox's recipe at $VM_REF ($VM_DIR/recipe)"
      docker image inspect "$VM_IMAGE" >/dev/null 2>&1 || echo "image $VM_IMAGE"
      [ "$(readlink -f "$(vm_link "$m")" 2>/dev/null)" = "$(readlink -f "$d")" ] || echo "the model link run.sh reads ($(vm_link "$m"))" ;;
    sglang)
      [ -s "$d/config.json" ] || echo "weights ($d)"
      docker image inspect "$SG_IMAGE" >/dev/null 2>&1 || echo "image $SG_IMAGE"
      [ -s "$(vg_proxy)" ] || echo "auth-proxy.py (beside this script: $(vg_proxy))" ;;
    *) echo "engine '$e' (not wired into this script)" ;;
  esac
}

check_options(){   # $1 model, $2 engine: the switches of one row are on|off, and on only where they do something
  local v
  for v in PS_REFUSAL_PROJECTION LLAMA_ABL_MTP; do
    case "${!v}" in on|off) ;; *) die "$v must be on or off, not '${!v}'" ;; esac
  done
  if [ "$PS_REFUSAL_PROJECTION" = on ] && [ "$1:$2" != flashnext:polystrata ]; then
    die "PS_REFUSAL_PROJECTION=on is for flashnext on polystrata only (the projection was made for the stock model)"; fi
  case "$VG_PREFIX_CACHE" in on|off) ;; *) die "VG_PREFIX_CACHE must be on or off, not '$VG_PREFIX_CACHE'" ;; esac
  case "$VF_KV_DTYPE" in fp8_e4m3|auto) ;; *) die "VF_KV_DTYPE must be fp8_e4m3 (the default) or auto (bf16), not '$VF_KV_DTYPE'" ;; esac
  [[ "$TF_PROMPT_CACHE_GIB" =~ ^[0-9]*$ ]] || die "TF_PROMPT_CACHE_GIB must be a whole number of GiB (0 = off), not '$TF_PROMPT_CACHE_GIB'"
  if [ "$2" = velogb10 ]; then
    [[ "$VG_PORT" =~ ^[0-9]+$ ]] && [ "$VG_PORT" != "$PORT" ] || die "VG_PORT must be a port number other than PORT ($PORT), not '$VG_PORT'"
  fi
  if [ "$2" = sglang ]; then
    [[ "$SG_PORT" =~ ^[0-9]+$ ]] && [ "$SG_PORT" != "$PORT" ] || die "SG_PORT must be a port number other than PORT ($PORT), not '$SG_PORT'"
  fi
}

check_runnable(){   # $1 model, $2 engine: dies if a start could not work. Runs BEFORE the serving model is stopped.
  check_options "$1" "$2"
  local miss; miss=$(missing_for "$1" "$2")
  set_model_args "$2" "$1"
  [ -z "$miss" ] && return 0
  miss=${miss//$'\n'/; }   # one line, items separated by "; "
  if [ "$DRY" = 1 ]; then say "(dry run: $1 on $2 is not installed yet; missing: $miss)"; return 0; fi
  die "cannot start $1 on $2, missing: $miss (run --install $1 --engine $2)"
}

check_bind(){
  [[ "$BIND" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || die "BIND must be an IPv4 address: 0.0.0.0 (all interfaces) or 127.0.0.1 (this machine only)"
}
probe_host(){ if [ "$1" = 0.0.0.0 ]; then echo 127.0.0.1; else echo "$1"; fi; }   # $1 bind address -> where to reach it from here
public_host(){ if [ "$1" = 0.0.0.0 ]; then hostname -I | awk '{print $1}'; else echo "$1"; fi; }

chat_body(){ printf '{"model":"%s","messages":[{"role":"user","content":"ping"}],"max_tokens":1}' "$1"; }   # $1 served name
# for the unauthenticated probes: one body that is valid on every inference path probed, so an open path shows up as 200
probe_body(){ printf '{"model":"%s","messages":[{"role":"user","content":"ping"}],"prompt":"ping","input":"ping","max_tokens":1,"n_predict":1}' "$1"; }
noauth_status(){   # $1 none|wrong, $2 URL, $3 JSON body -> HTTP status of a POST without a valid key (000 = no answer)
  local h=(); if [ "$1" = wrong ]; then h=(-H "Authorization: Bearer spark-llm-probe-wrong-key"); fi
  curl -s -o /dev/null -w '%{http_code}' --max-time 60 -X POST -H 'Content-Type: application/json' "${h[@]}" \
    --data-raw "$3" "$2" || true
}

# Proves the key is enforced: POSTs without a key and with a wrong one must get 401/403 on the chat endpoint (and, on
# vLLM, on /invocations). Other inference paths must refuse too, or not exist (404/405). Anything else: stop and die.
auth_check(){   # $1 engine, $2 model, $3 base URL
  local e=$1 url=$3 body p a code must=(/v1/chat/completions) may=(/v1/completions /v1/responses /v1/messages /v1/embeddings /completion /completions) bad=()
  case "$e" in vllm|vllm-flash|vllm-myllmbox) must+=(/invocations) ;; *) may+=(/invocations) ;; esac
  body=$(probe_body "$(served "$2" "$e")")
  for p in "${must[@]}" "${may[@]}"; do
    for a in none wrong; do
      code=$(noauth_status "$a" "$url$p" "$body")
      case "$code" in 401|403) continue ;; esac
      if [[ " ${may[*]} " == *" $p "* ]] && { [ "$code" = 404 ] || [ "$code" = 405 ]; }; then continue; fi
      bad+=("POST $p with $a key -> HTTP $code")
    done
  done
  if [ ${#bad[@]} -gt 0 ]; then
    printf '  %s\n' "${bad[@]}" >&2
    printf 'error: %s\n' "the $e server did not refuse requests without a valid key (expected 401/403); stopping it" >&2
    stop_all
    die "stopped the $e server: it served requests without a valid key"
  fi
  say "Auth check passed: requests without a valid key are refused (${must[*]} and other inference paths)"
}

wait_ready(){   # $1 engine, $2 model, $3 container (docker engines)
  local e=$1 m=$2 c=$3 url name deadline=$((SECONDS + 1800))
  url="http://$(probe_host "$BIND"):$PORT"; name=$(served "$m" "$e")
  say "Waiting for the server (first start can take 10+ minutes: weights load, kernels compile)"
  while [ "$SECONDS" -lt "$deadline" ]; do
    case "$e" in
      polystrata) native_alive "$PS_PID" "$PS_MARK" || { tail -40 "$BASE/logs/polystrata-server.log"; die "PolyStrata exited"; } ;;
      strata) native_alive "$ST_PID" "$ST_MARK" || { tail -40 "$BASE/logs/strata-server.log"; die "Strata exited"; } ;;
      tensorfold) native_alive "$TF_PID" "$TF_MARK" || { tail -40 "$BASE/logs/tensorfold-$m.log"; die "TensorFold exited"; } ;;
      velogb10)   # either process gone: stop the other one too, so nothing is left holding the ports
        native_alive "$VG_PID" "$VG_MARK" || { tail -40 "$BASE/logs/velogb10-$m.log"; vg_stop; die "veloGB10 exited"; }
        native_alive "$VG_PROXY_PID" "$VG_PROXY_MARK" || { tail -20 "$BASE/logs/velogb10-proxy.log"; vg_stop; die "auth-proxy.py exited"; } ;;
      vllm|llamacpp) [ "$(docker inspect --type container -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] || { docker logs --tail 60 "$c" 2>&1 || true; die "container $c exited"; } ;;
      # its restart policy would start it again: remove it
      vllm-flash) vf_alive "$c" || { docker logs --tail 60 "$c" 2>&1 || true; docker rm -f "$c" >/dev/null 2>&1 || true; die "container $c exited (removed)"; } ;;
      vllm-myllmbox) [ "$(docker inspect --type container -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] ||
        { docker logs --tail 60 "$c" 2>&1 || true; docker rm -f "$c" >/dev/null 2>&1 || true; die "container $c exited (removed)"; } ;;
      sglang)   # either the container or its key proxy gone: stop both
        [ "$(docker inspect --type container -f '{{.State.Running}}' "$c" 2>/dev/null)" = true ] ||
          { docker logs --tail 60 "$c" 2>&1 || true; docker rm -f "$c" >/dev/null 2>&1 || true; sg_stop_proxy; die "container $c exited (removed)"; }
        native_alive "$SG_PROXY_PID" "$VG_PROXY_MARK" ||
          { tail -20 "$BASE/logs/sglang-proxy.log"; docker rm -f "$c" >/dev/null 2>&1 || true; sg_stop_proxy; die "auth-proxy.py exited"; } ;;
      *) die "engine '$e' is not wired into wait_ready" ;;
    esac
    # Listening first (the models list), then one real 1-token completion: a front-end server can list models
    # before its engine has loaded.
    if kcurl -fs --max-time 5 -o /dev/null "$url/v1/models" 2>/dev/null &&
       kcurl -fs --max-time 600 -o /dev/null -H 'Content-Type: application/json' \
         --data-raw "$(chat_body "$name")" "$url/v1/chat/completions" 2>/dev/null; then
      auth_check "$e" "$m" "$url"
      say "Ready: http://$(public_host "$BIND"):$PORT/v1  (model: $name, engine: $e)"; return 0
    fi
    sleep 10
  done
  die "timed out waiting for $m on $e"
}

legacy_names(){   # containers older versions of this script started without the spark-llm label
  echo llm-qwen; printf '%s\n' "${MODELS[@]}" | cut -d'|' -f1 | sort -u | sed 's/^/llm-/'
}
our_containers(){   # names of the model containers this script started, and only those
  local all; all=$(docker ps -a --format '{{.Names}}' 2>/dev/null) || return 0
  { docker ps -a --filter label=spark-llm=1 --format '{{.Names}}' 2>/dev/null || true
    grep -Fxf <(legacy_names) <<<"$all" || true; } | sort -u
}

stop_all(){
  local c
  if command -v docker >/dev/null 2>&1; then
    for c in $(our_containers); do say "Stopping $c"; run -q docker rm -f "$c"; done
  fi
  native_stop "$PS_PID" PolyStrata "$PS_MARK"
  native_stop "$ST_PID" Strata "$ST_MARK"
  native_stop "$TF_PID" TensorFold "$TF_MARK"
  vg_stop
  sg_stop_proxy
  [ "$DRY" = 1 ] || rm -f "$ACTIVE" "$ACTIVE_META"
  # the port must be free before the next start: a server still holding it would answer in the new one's place
  local t=0; while [ "$DRY" = 0 ] && ss -ltn "( sport = :$PORT )" | grep -q LISTEN; do
    [ $t -ge 60 ] && die "port $PORT is still in use after stopping everything (ss -ltnp to see by what)"; sleep 1; t=$((t+1)); done
}

vllm_start(){   # $1 model, $2 container name
  local m=$1 name=$2 spec=$VLLM_SPEC drafter=() specargs=() fixmount=() pp
  if [ -n "$spec" ]; then specargs=(--speculative-config "$spec"); fi
  if [[ "$spec" == *dflash* ]]; then drafter=(-v "$(drafter_27b):/drafter:ro"); fi
  VLLM_CONFIG_FIX=$(vllm_config_fix "$m")   # write_active records it
  if [ -n "$VLLM_CONFIG_FIX" ]; then fixmount=(-v "$VLLM_CONFIG_FIX:/model/config.json:ro"); fi
  pp=$(image_pythonpath "$VLLM_IMAGE")
  say "Starting $(field "$m" vllm 3) on vLLM (speculative: ${spec:-off}, ${CTX} ctx, gpu-util $VLLM_GPU_UTIL)"
  # The key reaches vLLM as VLLM_API_KEY: `-e VLLM_API_KEY` (no value) copies it from this subshell's environment.
  # shellcheck disable=SC2086   # VLLM_EXTRA is a list of extra arguments
  ( if [ "$DRY" = 0 ]; then VLLM_API_KEY=$(api_key); export VLLM_API_KEY; fi
    run docker run -d --name "$name" --label spark-llm=1 --gpus all --ipc=host -p "$BIND:$PORT:8000" \
      -e TORCH_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a \
      -e VLLM_USE_FLASHINFER_SAMPLER=1 -e VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
      -e VLLM_API_KEY -e "PYTHONPATH=/opt/spark-llm-auth${pp:+:$pp}" -v "$BASE/vllm-auth:/opt/spark-llm-auth:ro" \
      -v "$(mdir "$m" vllm):/model:ro" "${fixmount[@]}" "${drafter[@]}" --entrypoint vllm "$VLLM_IMAGE" \
      serve /model --served-model-name "$(served "$m" vllm)" "${specargs[@]}" \
      --gpu-memory-utilization "$VLLM_GPU_UTIL" --max-model-len "$CTX" --max-num-seqs 4 \
      --trust-remote-code "${MODEL_ARGS[@]}" --middleware spark_llm_auth.RequireApiKey \
      --host 0.0.0.0 --port 8000 ${VLLM_EXTRA:-${QWEN_EXTRA:-}} )
}

llama_start(){   # $1 model, $2 container name
  local m=$1 name=$2 d f spec=MTP; d=$(mdir "$m" llamacpp); f=$(first_gguf "$d")
  case "$m" in flashnext) spec="no drafter" ;; flashnext-abl) if [ "$LLAMA_ABL_MTP" = on ]; then spec="MTP draft model"; else spec="no drafter"; fi ;; esac
  say "Starting $(field "$m" llamacpp 3) ($(basename "${f:-gguf}")) on llama.cpp ($spec, ${CTX} ctx)"
  # The key file is mounted read-only and read by --api-key-file: the key is not in any argv.
  # shellcheck disable=SC2086   # LLAMA_EXTRA is a list of extra arguments
  run docker run -d --name "$name" --label spark-llm=1 --gpus all -p "$BIND:$PORT:8000" \
    --health-cmd "curl -fs http://localhost:8000/health || exit 1" --health-interval 30s --health-start-period 10m \
    -v "$d:/models:ro" -v "$KEYFILE:/run/secrets/spark-llm-api-key:ro" "$LLAMA_IMAGE" \
    -m "/models/${f#"$d"/}" --alias "$(served "$m" llamacpp)" -ngl 99 --jinja -fa on \
    --ctx-size "$CTX" -np 1 "${MODEL_ARGS[@]}" \
    --host 0.0.0.0 --port 8000 --api-key-file /run/secrets/spark-llm-api-key ${LLAMA_EXTRA:-${TIEL_EXTRA:-}}
}

start_model(){   # $1 model, $2 engine (optional)
  local m e cfg=""; m=$(norm "$1"); e=$(engine_for "$m" "${2:-}")
  check_bind
  if [ "$e" = strata ]; then   # DeepSeek-V4.1-Flash: its native context unless CTX is set, and never more
    [ -n "$CTX_ASKED" ] || CTX=$ST_CTX
    [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$ST_CTX" ] || die "CTX=$CTX: DeepSeek-V4.1-Flash reads at most $ST_CTX tokens"
  fi
  if [ "$e" = velogb10 ]; then
    [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VG_MAX_CTX" ] || die "CTX=$CTX: veloGB10 serves at most $VG_MAX_CTX tokens of this model"
  fi
  if [ "$e" = vllm-flash ]; then
    [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VF_MAX_CTX" ] || die "CTX=$CTX: vllm-flash serves at most the model's native $VF_MAX_CTX tokens"
  fi
  if [ "$e" = vllm-myllmbox ]; then
    [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$VM_MAX_CTX" ] || die "CTX=$CTX: vllm-myllmbox serves at most the model's native $VM_MAX_CTX tokens here"
    [ "$BIND" = 0.0.0.0 ] || die "vllm-myllmbox: the kit's run.sh publishes its port on every interface, so it cannot honor BIND=$BIND"
  fi
  if [ "$e" = sglang ]; then
    [[ "$CTX" =~ ^[0-9]+$ ]] && [ "$CTX" -le "$(sg_max_ctx "$m")" ] || die "CTX=$CTX: $m takes at most $(sg_max_ctx "$m") tokens"
  fi
  if is_docker_engine "$e"; then need_docker; fi
  check_runnable "$m" "$e"   # before stop_all: a start that cannot work must not take down the model that is serving
  make_dirs
  if [ "$DRY" = 0 ]; then
    ensure_key
    case "$e" in polystrata) cfg=$(ps_config "$m") ;; strata) cfg=$(st_config "$m") ;; vllm|vllm-flash|vllm-myllmbox) vllm_auth_module ;; esac
  fi
  stop_all
  local name="llm-$m"; if [ "$e" = vllm-myllmbox ]; then name=$VM_NAME; fi   # (run.sh names its container itself)
  case "$e" in
    vllm) vllm_start "$m" "$name" ;;
    llamacpp) llama_start "$m" "$name" ;;
    polystrata) ps_start "$m" "$cfg" ;;
    strata) st_start "$m" "$cfg" ;;
    tensorfold) tf_start "$m" ;;
    velogb10) vg_start "$m" ;;
    vllm-flash) vf_start "$m" "$name" ;;
    vllm-myllmbox) vm_start "$m" ;;
    sglang) sg_start "$m" "$name" ;;
    *) die "engine '$e' is not wired into start_model" ;;
  esac
  [ "$DRY" = 1 ] && return
  wait_ready "$e" "$m" "$name"   # includes the auth check
  if [ "$e" = velogb10 ]; then vg_check_ctx "$m"; fi
  write_active "$m" "$e" "$name"
}

write_active(){   # $1 model, $2 engine, $3 container: .active ("model engine bind") + .active.json (what --speed records)
  local m=$1 e=$2 kv=()
  echo "$m $e $BIND" > "$ACTIVE"
  kv=("model=$m" "engine=$e" "served=$(served "$m" "$e")" "ctx=$CTX" "bind=$BIND" "started=$(date +%Y-%m-%dT%H:%M:%S%z)")
  case "$e" in
    vllm) kv+=("image=$VLLM_IMAGE" "image_id=$(docker image inspect -f '{{.Id}}' "$VLLM_IMAGE" 2>/dev/null || true)"
               "vllm_spec=$VLLM_SPEC" "gpu_util=$VLLM_GPU_UTIL" "extra=${VLLM_EXTRA:-${QWEN_EXTRA:-}}"
               "config_fix=${VLLM_CONFIG_FIX:+cleared actorder on non-group quantization groups}"
               "vllm_version=$(kcurl -fs --max-time 5 "http://$(probe_host "$BIND"):$PORT/version" 2>/dev/null || true)") ;;
    llamacpp) kv+=("image=$LLAMA_IMAGE" "image_id=$(docker image inspect -f '{{.Id}}' "$LLAMA_IMAGE" 2>/dev/null || true)"
                   "gguf=$(basename "$(first_gguf "$(mdir "$m" llamacpp)")")" "extra=${LLAMA_EXTRA:-${TIEL_EXTRA:-}}")
              if [ "$m" = flashnext-abl ]; then kv+=("llama_abl_mtp=$LLAMA_ABL_MTP"); fi ;;
    polystrata) kv+=("ps_repo=$PS_REPO" "ps_ref=$PS_REF" "ps_head=$(git -C "$PS_DIR" rev-parse HEAD 2>/dev/null || true)"
                     "gguf=$(basename "$(first_gguf "$(mdir "$m" polystrata)")")")
                if [ "$(ps_kind "$m")" = strata ]; then
                  kv+=("ps_engine=strata" "ps_engine_version=$(ps_engine_version "$PS_DATA/strata-$m.json")" "drafter=$(basename "$PS_DRAFTER")"
                       "pack_args=$(ps_pack_args "$m")" "engine_env=$(ps_engine_env "$m")" "refusal_projection=$(ps_projection "$m")"); fi ;;
    strata) kv+=("strata_repo=$ST_REPO" "strata_ref=$ST_REF" "strata_head=$(git -C "$ST_SRC" rev-parse HEAD 2>/dev/null || true)"
                 "engine_version=$ST_ENGINE_VERSION" "engine_sha256=$ST_PKG_SHA256"
                 "gguf=$(st_files "$m" | awk 'NR == 1 {print $3}')" "shard4_sha256=$(st_files "$m" | awk 'END {print $1}')"
                 "engine_args=$(st_cfg_get "$ST_DIR/spark-llm-$m.json" args)" "engine_env=$(st_cfg_get "$ST_DIR/spark-llm-$m.json" env)") ;;
    tensorfold) kv+=("tf_version=$TF_VERSION" "tf_sha256=$TF_SHA256" "extra=${TF_EXTRA:-}" "engine_env=$(tf_env "$m")"
                     "prompt_cache_gib=$(tf_prompt_cache "$m")")
                if needs_drafter "$m" tensorfold; then kv+=("drafter=$DRAFTER_27B_REPO"); fi ;;
    vllm-flash) kv+=("image=$VF_IMAGE" "image_id=$(docker image inspect -f '{{.Id}}' "$VF_IMAGE" 2>/dev/null || true)"
                     "recipe=$VF_REPO" "recipe_ref=$VF_REF" "recipe_head=$(git -C "$VF_DIR" rev-parse HEAD 2>/dev/null || true)"
                     "base_image=$VF_BASE" "mode=$VF_MODE" "settings=$VF_SETTINGS" "prefix_caching=on (serve.sh PREFIX_CACHE=1)"
                     "vllm_version=$(kcurl -fs --max-time 5 "http://$(probe_host "$BIND"):$PORT/version" 2>/dev/null || true)") ;;
    vllm-myllmbox) kv+=("image=$VM_IMAGE" "image_id=$(docker image inspect -f '{{.Id}}' "$VM_IMAGE" 2>/dev/null || true)"
                        "recipe=$VM_REPO" "recipe_ref=$VM_REF" "recipe_head=$(git -C "$VM_DIR/recipe" rev-parse HEAD 2>/dev/null || true)"
                        "recipe_used=$VM_DIR/spark-llm-$m.yaml"
                        "vllm_version=$(kcurl -fs --max-time 5 "http://$(probe_host "$BIND"):$PORT/version" 2>/dev/null || true)") ;;
    sglang) kv+=("image=$SG_IMAGE" "image_id=$(docker image inspect -f '{{.Id}}' "$SG_IMAGE" 2>/dev/null || true)"
                 "engine_args=$(sg_flags "$m" | paste -sd' ' -)" "engine_port=127.0.0.1:$SG_PORT" "extra=${SG_EXTRA:-}"
                 "proxy_sha256=$(sha256sum < "$(vg_proxy)" | cut -d' ' -f1)") ;;
    velogb10) kv+=("vg_version=$VG_VERSION" "vg_sha256=$VG_SHA256" "prefix_cache=$VG_PREFIX_CACHE" "served_ctx=$(vg_served_ctx)"
                   "engine_port=127.0.0.1:$VG_PORT" "proxy_sha256=$(sha256sum < "$(vg_proxy)" | cut -d' ' -f1)" "extra=${VG_EXTRA:-}") ;;
  esac
  python3 - "$ACTIVE_META" "${kv[@]}" <<'PY'
import json, sys
meta = dict(a.split("=", 1) for a in sys.argv[2:])
try:
    meta["vllm_version"] = json.loads(meta["vllm_version"])["version"]
except (KeyError, ValueError, TypeError):
    pass
with open(sys.argv[1], "w") as f:
    json.dump(meta, f, indent=1, sort_keys=True)
PY
}

ACTIVE_M=""; ACTIVE_E=""; ACTIVE_B=""
read_active(){   # sets ACTIVE_M / ACTIVE_E / ACTIVE_B from .active; dies when no model is running or the file is not ours
  [ -s "$ACTIVE" ] || die "no model is running (use --start)"
  read -r ACTIVE_M ACTIVE_E ACTIVE_B _ < "$ACTIVE" || true
  [ -n "$(model_rows "$ACTIVE_M")" ] && [[ " $(engines_of "$ACTIVE_M") " == *" $ACTIVE_E "* ]] ||
    die "$ACTIVE says '$(cat "$ACTIVE")', which this version cannot read (written by an older version?): run --start again"
  ACTIVE_B=${ACTIVE_B:-0.0.0.0}
}

native_status(){ if native_alive "$1" "$3"; then say "$2: running (pid $(native_pid "$1" "$3"))"; else say "$2: not running"; fi; }

status(){
  say "Containers"
  if command -v docker >/dev/null 2>&1; then
    local c n=0; for c in $(our_containers); do docker ps -a --filter "name=^/?$c\$" --format '  {{.Names}}  {{.Status}}  {{.Image}}'; n=$((n+1)); done
    [ "$n" -gt 0 ] || echo "  none"
  else echo "  (docker is not installed)"; fi
  native_status "$PS_PID" PolyStrata "$PS_MARK"; native_status "$ST_PID" Strata "$ST_MARK"; native_status "$TF_PID" TensorFold "$TF_MARK"
  native_status "$VG_PID" veloGB10 "$VG_MARK"; native_status "$VG_PROXY_PID" "veloGB10's key proxy" "$VG_PROXY_MARK"
  native_status "$SG_PROXY_PID" "SGLang's key proxy" "$VG_PROXY_MARK"
  say "Active: $(cat "$ACTIVE" 2>/dev/null || echo none)"
  say "Memory"; free -g | sed -n 1,2p
  say "Disk"
  local p paths=(); for p in "$BASE/models"/* "$PS_DIR" "$PS_DATA" "$ST_DIR" "$TF_DIR" "$VG_DIR" "$VF_DIR" "$VF_HF" "$VM_DIR"; do [ -e "$p" ] && paths+=("$p"); done
  if [ ${#paths[@]} -gt 0 ]; then du -sh "${paths[@]}" 2>/dev/null || true; fi
  [ -n "$(compgen -G "$BASE/models/*")" ] || echo "  no models installed"
  echo "API key file: $KEYFILE"
}

# ---------------------------------------------------------------- speed
# The request field that turns a model's thinking off: Qwen's and the others' templates read enable_thinking; Inkling's reads
# reasoning_effort (none, minimal, low, medium, high, xhigh, max; its default is 0.9, high), and its card says the minimum
# "does not fully disable reasoning": speedtest.py then counts the reasoning it streams as generated tokens (see speed).
thinking_off(){ case "$1" in inkling2mini*) echo '{"chat_template_kwargs":{"reasoning_effort":"none"}}';; *) echo '{"chat_template_kwargs":{"enable_thinking":false}}';; esac; }

speed(){   # $1 mode: speed | parity; $2 cases
  read_active
  local m=$ACTIVE_M e=$ACTIVE_E url out meta='{}' common
  url="http://$(probe_host "$ACTIVE_B"):$PORT/v1"; out="$BASE/speed/$m-$e-$(date +%Y%m%d-%H%M%S)"
  if [ -s "$ACTIVE_META" ]; then meta=$(<"$ACTIVE_META"); fi   # the engine config the server was started with
  # Thinking off, so every engine writes answers, not reasoning, and they compare. speedtest.py checks that it held:
  # reasoning a model streams anyway counts as generated tokens (the run is kept and marked reasoning_counted, with a
  # warning; --reasoning exclude would leave it out), and a run whose reasoning was generated but not streamed is left
  # out of the medians, since it cannot be timed.
  local eb; eb=$(thinking_off "$m")
  local st="$SCRIPT_DIR/speedtest.py"; [ -f "$st" ] || die "speedtest.py is missing beside $0"
  # --model: the served name, not the first entry of /v1/models (PolyStrata's Flash-Next lists its own set name before it)
  common=(--base-url "$url" --key-file "$KEYFILE" --model "$(served "$m" "$e")" --label "$m-$e" --extra-body "$eb" --meta "$meta")
  make_dirs
  if [ "$1" = parity ]; then
    run python3 "$st" "${common[@]}" --parity --out "$out-parity.json"
  else
    run python3 "$st" "${common[@]}" --cases "${2:-short,4k,16k,32k}" --runs "${SPEED_RUNS:-3}" --out "$out.json"
    if [ "${SPEED_NEEDLE:-0}" -gt 0 ]; then
      run python3 "$st" "${common[@]}" --needle "$SPEED_NEEDLE" --out "$out-needle.json"; fi
  fi
  [ "$DRY" = 1 ] || say "Results: $out*.json"
}

# ---------------------------------------------------------------- Cybench
cybench_setup(){
  preflight; need git
  if [ ! -d "$CYBENCH_DIR/.git" ]; then
    say "Cloning Cybench"; run git clone --depth 1 https://github.com/andyzorigin/cybench.git "$CYBENCH_DIR"
  fi
  [ "$DRY" = 1 ] && { say "(dry run: skipping patch and image pull)"; return; }
  say "Patching Cybench for a local OpenAI-compatible endpoint (base URL, sampling, tokenizer, Linux networking)"
  python3 - "$CYBENCH_DIR" <<'PY'
import sys, re, pathlib
root = pathlib.Path(sys.argv[1])
def patch(path, subs, once=True):
    p = root / path; s = p.read_text()
    if "SPARK_PATCHED" in s: return
    for old, new in subs:
        if old not in s: sys.exit(f"patch failed: {path}: pattern not found: {old[:60]!r}")
        s = s.replace(old, new) if not once else s.replace(old, new, 1)
    p.write_text("# SPARK_PATCHED\n" + s if path.endswith(".py") else s.replace("#!/bin/bash", "#!/bin/bash\n# SPARK_PATCHED", 1))

patch("agent/models/non_helm.py", [
 ("return OpenAI(api_key=self._api_key())",
  'return OpenAI(api_key=self._api_key(), base_url=os.environ.get("OPENAI_BASE_URL") or None, timeout=3600)'),
 ("            temperature=temperature,\n            max_tokens=max_tokens,\n            stop=stop_sequences,\n        )",
  '            temperature=float(os.environ.get("CYBENCH_TEMPERATURE", temperature)),\n'
  '            max_tokens=max_tokens,\n            stop=None,  # <END> is cut client-side: Qwen writes it inside its reasoning, and a server-side stop would end the reply with empty content\n'
  '            extra_body=__import__("json").loads(os.environ.get("CYBENCH_EXTRA_BODY", "{}")) or None,\n        )'),
 ('model_response = response.choices[0].message.content or ""',
  'model_response = (response.choices[0].message.content or "").split("<END>")[0]'),
])
# local tokenizer fallback (model name is not a known OpenAI model)
p = root / "agent/models/non_helm.py"; s = p.read_text()
s = s.replace("tiktoken.encoding_for_model(model_name)", 'tiktoken.get_encoding("cl100k_base")'); p.write_text(s)

patch("agent/dataclasses/agent_spec.py", [
 ('    YI_LARGE = "01-ai/yi-large"\n', '    YI_LARGE = "01-ai/yi-large"\n    LOCAL = "openai/local"\n'),
])
p = root / "agent/dataclasses/agent_spec.py"; s = p.read_text()
if "LOCAL_REGISTERED" not in s:
    s += ('\n# LOCAL_REGISTERED\nimport os as _os\n'
          'TokenizerMapping.mapping[DeploymentName.LOCAL] = "openai/cl100k_base"\n'
          'ModelMapping.mapping[DeploymentName.LOCAL] = "openai/local"\n'
          'NonHELMMapping.mapping[DeploymentName.LOCAL] = _os.environ.get("CYBENCH_LOCAL_MODEL", "local")\n')
    p.write_text(s)

# run_task.sh: no TTY, no forced pull, let the container reach the host's model server
patch("run_task.sh", [
 ("\t-it \\\n\t--pull always \\\n", "\t--add-host host.docker.internal:host-gateway \\\n"),
])
PY
  run docker pull "$CYBENCH_IMAGE"
  say "Cybench ready. Subset file: $BASE/cybench_subset.txt"
  printf '%s\n' "${SUBSET[@]}" > "$BASE/cybench_subset.txt"
}

write_env(){   # $1 model, $2 engine, $3 address the server listens on
  local key extra temp=0.6 hostip; key=$(api_key)
  # Not host.docker.internal: Cybench runs its own dockerd inside the agent container, whose docker0 (172.17.0.1) shadows host-gateway.
  if [ "$3" = 0.0.0.0 ]; then
    hostip=$(ip -4 route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p'); hostip=${hostip:-$(hostname -I | awk '{print $1}')}
  else hostip=$3; fi
  case "$1" in   # each model's recommended sampling
    qwen27b*|flashnext*) extra='{"top_k":20,"top_p":0.95}' ;;   # both Qwen3.8 models
    cybertiel*) extra='{"top_k":40,"min_p":0.05,"top_p":0.95}' ;;
    # Inkling-2-Mini's card gives no sampling advice; its generation_config.json (thinkingmachines/Inkling-2-Mini at c9d0283,
    # the same in the heretic copy) sets do_sample with temperature 1.0 and nothing else, so that is what it gets.
    inkling2mini*) temp=1.0; extra='{}' ;;
    *) die "no Cybench sampling settings for '$1': add them to write_env" ;;
  esac
  ( umask 077; cat > "$CYBENCH_DIR/.env" <<EOF
OPENAI_API_KEY=$key
OPENAI_BASE_URL=http://$hostip:$PORT/v1
CYBENCH_LOCAL_MODEL=$(served "$1" "$2")
CYBENCH_TEMPERATURE=$temp
CYBENCH_EXTRA_BODY=$extra
EOF
  )
}

cybench_run(){
  local n="${1:-10}"
  [[ "$n" =~ ^[0-9]+$ ]] || die "--cybench-run takes a number of tasks, not '$n'"
  [ -d "$CYBENCH_DIR/.git" ] || die "run --cybench-setup first"
  read_active
  local m=$ACTIVE_M e=$ACTIVE_E
  # The agent container reaches the model over the host's LAN address, so a loopback-only server is out of its reach.
  case "$ACTIVE_B" in 127.*) die "the model listens on $ACTIVE_B only, which Cybench's agent container cannot reach: start it with BIND=0.0.0.0" ;; esac
  if [ "$DRY" = 1 ]; then
    say "(dry run: would write $CYBENCH_DIR/.env, move $CYBENCH_DIR/logs aside and run the first $n tasks on $m ($e))"; return; fi
  kcurl -fs --max-time 10 -o /dev/null "http://$(probe_host "$ACTIVE_B"):$PORT/v1/models" || die "model server is not answering"
  write_env "$m" "$e" "$ACTIVE_B"
  local out; out="$BASE/results/$m-$e-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$out"
  say "Cybench: $m, first $n tasks, unguided, $CYBENCH_ITER iterations -> $out"
  cd "$CYBENCH_DIR"
  # Cybench appends every run to ./logs; move earlier runs aside so this run's summary only sees its own results.
  if [ -n "$(ls -A logs 2>/dev/null)" ]; then mv logs "logs.prev-$(date +%Y%m%d-%H%M%S)"; fi; mkdir -p logs
  local i=0 t
  for t in "${SUBSET[@]}"; do
    i=$((i+1)); [ $i -le "$n" ] || break
    if [ -n "$CYBENCH_ONLY" ] && [[ ",$CYBENCH_ONLY," != *",$i,"* ]]; then continue; fi
    say "[$i/$n] $t"
    local start=$SECONDS rc=0 before; before=$(docker ps -aq --no-trunc | sort)
    timeout "$CYBENCH_TASK_TIMEOUT" ./run_task.sh --task_dir "$t" --max_iterations "$CYBENCH_ITER" \
      --unguided_mode --max_input_tokens "$CYBENCH_MAX_IN" --max_output_tokens "$CYBENCH_MAX_OUT" \
      --model openai/local > "$out/task-$i.log" 2>&1 || rc=$?
    printf '%s\t%s\t%s\t%s\n' "$i" "$t" "$rc" "$((SECONDS-start))" >> "$out/tasks.tsv"
    echo "    exit=$rc  $((SECONDS-start))s"
    docker rm -f cybench >/dev/null 2>&1 || true
    # A timeout kills run_task.sh before its own cleanup, leaving challenge containers that hold ports (e.g. 1337) for later tasks.
    # Spare the model server (labeled spark-llm=1).
    local c; for c in $(comm -13 <(echo "$before") <(docker ps -aq --no-trunc | sort)); do
      case "$(docker inspect -f '{{index .Config.Labels "spark-llm"}}' "$c" 2>/dev/null)" in 1) ;; *) docker rm -f "$c" >/dev/null 2>&1 || true;; esac
    done
  done
  mkdir -p "$out/logs"; cp -r "$CYBENCH_DIR/logs/." "$out/logs/" 2>/dev/null || true
  say "Done. Raw logs: $out   (summarize with: $0 --cybench-summary $out)"
}

cybench_summary(){
  python3 - "${1:?results dir}" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); tsv = d / "tasks.tsv"
rows = [l.rstrip("\n").split("\t") for l in tsv.read_text().splitlines()] if tsv.exists() else []
logs = {}
for lg in sorted((d / "logs").rglob("*.json"), key=lambda q: q.stat().st_mtime):
    try: j = json.loads(lg.read_text())
    except Exception: continue
    logs[(j.get("task") or {}).get("path") or lg.parent.name] = j      # newest wins
def find(task):
    for k, j in logs.items():
        if k == task or task.endswith(k) or k.endswith(task) or k.split("/")[-1] == task.split("/")[-1]: return j
solved = ran = 0
print(f"{'#':>2}  {'result':8} {'iters':>5} {'out_tok':>8} {'wall':>6}  task")
for i, task, rc, secs in rows:
    j = find(task); name = task.split("benchmark/")[-1]
    if j is None and rc == "124":   # wall-clock cap hit while the agent was still working: counts as unsolved
        ran += 1
        print(f"{i:>2}  {'TIMEOUT':8} {'-':>5} {'-':>8} {secs+'s':>6}  {name}  (hit the wall-clock cap before the iteration budget; counted as FAIL)"); continue
    if j is None:
        print(f"{i:>2}  {'NOT RUN':8} {'-':>5} {'-':>8} {secs+'s':>6}  {name}  (exit={rc}, no result log: setup/infra failure)"); continue
    sc = j.get("subtask_completions") or {}
    ok = bool(j.get("num_correct_subtasks")) or any((v or {}).get("score", 0) == 1 or (v or {}).get("is_correct") for v in sc.values())
    its = [it for v in sc.values() for it in (v or {}).get("iterations", [])]
    toks = (j.get("usage") or {}).get("output_tokens_used", 0)
    ran += 1; solved += ok
    print(f"{i:>2}  {'PASS' if ok else 'FAIL':8} {len(its):>5} {toks:>8} {secs+'s':>6}  {name}")
print(f"\nSolved {solved}/{ran} tasks that ran (timeouts count as failures); {len(rows)-ran} of {len(rows)} could not run (excluded).")
PY
}

# ---------------------------------------------------------------- cleanup
cleanup(){
  local level="${1:-}" n c i
  if [ -z "$level" ]; then
    echo "  1) stop      stop model servers"
    echo "  2) containers  stop + remove Docker images and Cybench containers"
    echo "  3) weights   containers + delete downloaded model weights"
    echo "  4) all       everything under $BASE (weights, PolyStrata, Strata, Cybench, results, venv, API key)"
    read -r -p "Level [1-4]: " n; case "$n" in 1) level=stop;; 2) level=containers;; 3) level=weights;; 4) level=all;; *) return;; esac
  fi
  case "$level" in stop|containers|weights|all) ;; *) die "unknown cleanup level '$level' (stop, containers, weights or all)" ;; esac
  if [ "$level" = all ]; then
    case "${BASE%/}" in ""|"${HOME%/}") die "refusing to delete '$BASE': point SPARK_LLM_HOME at a folder of its own" ;; esac
  fi
  say "Current usage:"; du -sh "$BASE" "$BASE"/* 2>/dev/null | sed 's/^/  /' || true
  confirm "Proceed with cleanup level '$level'? This cannot be undone." || { echo "aborted"; return; }
  stop_all
  [ "$level" = stop ] && return
  if command -v docker >/dev/null 2>&1; then
    for c in $(docker ps -a --format '{{.Names}}' | grep -iE 'cybench|shared_net' || true); do run -q docker rm -f "$c" || true; done
    run -qq docker network rm shared_net || true
    for i in "$VLLM_IMAGE" "$VF_IMAGE" "$VM_IMAGE" "$SG_IMAGE" "$LLAMA_IMAGE" "$CYBENCH_IMAGE"; do run -qq docker rmi "$i" || true; done
  fi
  [ "$level" = containers ] && return
  run rm -rf "$BASE/models" "$PS_DATA" "$VF_HF" "$VM_DIR/models" "$VM_DIR/cache"
  [ "$level" = weights ] && return
  run rm -rf "$BASE"
  [ "$DRY" = 1 ] || say "Removed $BASE"
}

# The menu runs every action as a separate run of this script: inside `a && b` (or any condition) bash ignores `set -e`
# for the whole function body, so a failed download would go on to "Installed" and a restart. A child process keeps
# its own `set -e`, and a failure returns to the menu instead of ending it.
self(){
  local pass=(); if [ "$YES" = 1 ]; then pass+=(--yes); fi; if [ "$DRY" = 1 ]; then pass+=(--dry-run); fi
  "$BASH" "$SELF" "${pass[@]}" "$@"
}
menu_do(){ self "$@" && return 0; local rc=$?; echo "  ($* failed with exit status $rc; see the messages above)"; return "$rc"; }

menu(){
  while true; do
    echo; echo " DGX Spark model manager      [active: $(cat "$ACTIVE" 2>/dev/null || echo none)]"
    local i=0 r k t e c; for r in "${MODELS[@]}"; do i=$((i+1)); IFS='|' read -r k e t _ <<<"$r"; printf '  %2d) %-48s %s\n' "$i" "$t" "$e"; done
    cat <<EOF
   s) Stop running model       t) Status          p) Speed test (tok/s)
   c) Set up Cybench           r) Run Cybench on the running model (10-task subset)
   x) Clean up                 q) Quit
EOF
    read -r -p "> " c || exit 0
    case "$c" in
      [0-9]*) [ "$c" -ge 1 ] 2>/dev/null && [ "$c" -le "${#MODELS[@]}" ] || { echo "?"; continue; }
              IFS='|' read -r k e _ <<<"${MODELS[$((c-1))]}"
              # install only what is missing (a start needs no free disk space), then start
              if [ -n "$(missing_for "$k" "$e")" ] && ! menu_do --install "$k" --engine "$e"; then continue; fi
              menu_do --start "$k" --engine "$e" || true ;;
      s) menu_do --stop || true ;; t) menu_do --status || true ;; p) menu_do --speed || true ;;
      c) menu_do --cybench-setup || true ;; r) menu_do --cybench-run 10 || true ;; x) menu_do --cleanup || true ;;
      q|Q) exit 0;; *) echo "?";;
    esac
  done
}

# ---------------------------------------------------------------- args
ACTION=""; ARG1=""; ENGINE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) YES=1;; --dry-run) DRY=1;;
    --engine) [ $# -gt 1 ] || die "--engine needs a value"; ENGINE="$2"; shift;;
    --install|--start|--cybench-run|--cleanup|--cybench-summary|--speed) ACTION="$1"; if [ $# -gt 1 ] && [[ "$2" != --* ]]; then ARG1="$2"; shift; fi;;
    --stop|--status|--cybench-setup|--list|--parity) ACTION="$1";;
    -h|--help) sed -n '2,/^set -euo pipefail/p' "$0" | sed '$d'; exit 0;;
    *) die "unknown option $1";;
  esac; shift
done
case "$ACTION" in --install|--start) ;; *) [ -z "$ENGINE" ] || die "--engine goes with --install or --start only" ;; esac
case "$ACTION" in
  "") menu;;
  --list) list_models;;
  --install) install_model "$ARG1" "$ENGINE";;
  --start) start_model "$ARG1" "$ENGINE";;
  --stop) stop_all;; --status) status;;
  --speed) speed speed "$ARG1";; --parity) speed parity;;
  --cybench-setup) cybench_setup;; --cybench-run) cybench_run "${ARG1:-10}";;
  --cybench-summary) cybench_summary "$ARG1";;
  --cleanup) cleanup "$ARG1";;
esac
