#!/usr/bin/env bash
# bootstrap_envs.sh - Automated isolated uv environment & lightweight evaluation-asset installer for WorldShell.
# Usage: bash scripts/bootstrap_envs.sh <all|vllm|ladder|libero|calvin|robocasa|dexarena>
set -euo pipefail

SUITE="${1:-all}"
WS="${WORLDSHELL_WORKSPACE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party}"
mkdir -p "${WS}"

need_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: 'uv' is required for isolated env setup. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
  fi
}

setup_vllm() {
  need_uv
  echo "=== [setup] vLLM (${WS}/vllm_venv) ==="
  [ -x "${WS}/vllm_venv/bin/python" ] || uv venv --python python3 "${WS}/vllm_venv"
  VIRTUAL_ENV="${WS}/vllm_venv" uv pip install -U vllm tiktoken openai pillow scipy pyyaml \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly
}

setup_ladder() {
  echo "=== [setup] LADDER (${WS}/ladder) ==="
  [ -d "${WS}/ladder/.git" ] || git clone --depth 1 https://github.com/insait-institute/ladder.git "${WS}/ladder"
}

setup_libero() {
  need_uv
  echo "=== [setup] LIBERO-Long (${WS}/libero_venv, robosuite==1.4.1) ==="
  [ -d "${WS}/LIBERO/.git" ] || git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "${WS}/LIBERO"
  [ -x "${WS}/libero_venv/bin/python" ] || uv venv --python 3.10 "${WS}/libero_venv"
  uv pip install --python "${WS}/libero_venv/bin/python" \
    "numpy<2" scipy "mujoco==3.1.6" "robosuite==1.4.1" bddl easydict cloudpickle gym \
    opencv-python-headless pillow openai pyyaml imageio imageio-ffmpeg h5py matplotlib tqdm future termcolor
  uv pip install --python "${WS}/libero_venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch
  uv pip install --python "${WS}/libero_venv/bin/python" --no-deps -e "${WS}/LIBERO"
  local site_dir
  site_dir=$("${WS}/libero_venv/bin/python" -c "import site; print(site.getsitepackages()[0])")
  echo "${WS}/LIBERO" > "${site_dir}/libero_root.pth"
  # Patch PyTorch 2.6+ weights_only=True default for LIBERO official numpy init_states
  sed -i.bak 's/torch.load(init_states_path)/torch.load(init_states_path, weights_only=False)/g' \
    "${WS}/LIBERO/libero/libero/benchmark/__init__.py" || true
  mkdir -p "${HOME}/.libero" "${WS}/LIBERO/datasets"
  cat > "${HOME}/.libero/config.yaml" << YAML
benchmark_root: ${WS}/LIBERO/libero/libero
bddl_files: ${WS}/LIBERO/libero/libero/bddl_files
init_states: ${WS}/LIBERO/libero/libero/init_files
datasets: ${WS}/LIBERO/datasets
assets: ${WS}/LIBERO/libero/libero/assets
YAML
}

setup_calvin() {
  need_uv
  echo "=== [setup] CALVIN (${WS}/calvin_venv, PyBullet + sparse eval sequences) ==="
  [ -d "${WS}/calvin_env/.git" ] || git clone --depth 1 https://github.com/mees/calvin_env.git "${WS}/calvin_env"
  if [ ! -d "${WS}/calvin_eval/.git" ]; then
    git clone --depth 1 --filter=blob:none --sparse https://github.com/mees/calvin.git "${WS}/calvin_eval"
    git -C "${WS}/calvin_eval" sparse-checkout set calvin_models/calvin_agent/evaluation calvin_models/conf
  fi
  [ -x "${WS}/calvin_venv/bin/python" ] || uv venv --python 3.10 "${WS}/calvin_venv"
  uv pip install --python "${WS}/calvin_venv/bin/python" \
    "numpy<2" scipy pybullet omegaconf hydra-core "networkx<3.3" trimesh \
    pillow openai opencv-python-headless imageio imageio-ffmpeg pyyaml \
    fnvhash termcolor tqdm gym gitpython numpy-quaternion einops
  uv pip install --python "${WS}/calvin_venv/bin/python" --no-deps -e "${WS}/calvin_env"
  local site_dir
  site_dir=$("${WS}/calvin_venv/bin/python" -c "import site; print(site.getsitepackages()[0])")
  cat > "${site_dir}/pyhash.py" << 'PY'
"""Pure-Python exact FNV-1 32-bit shim for CALVIN multistep_sequences.py."""
import fnvhash
class _FNV1_32:
    def __call__(self, data):
        return fnvhash.fnv1_32(data.encode("utf-8") if isinstance(data, str) else data)
def fnv1_32():
    return _FNV1_32()
PY
}

setup_robocasa() {
  need_uv
  echo "=== [setup] RoboCasa365 (${WS}/robocasa_venv, robosuite>=1.5 + kitchen assets) ==="
  [ -d "${WS}/robosuite_rc/.git" ] || git clone --depth 1 https://github.com/ARISE-Initiative/robosuite.git "${WS}/robosuite_rc"
  [ -d "${WS}/robosuite_models/.git" ] || git clone --depth 1 https://github.com/ARISE-Initiative/robosuite_models.git "${WS}/robosuite_models"
  [ -d "${WS}/robocasa/.git" ] || git clone --depth 1 https://github.com/robocasa/robocasa.git "${WS}/robocasa"
  [ -x "${WS}/robocasa_venv/bin/python" ] || uv venv --python 3.10 "${WS}/robocasa_venv"
  uv pip install --python "${WS}/robocasa_venv/bin/python" \
    "numpy<2" scipy mujoco gymnasium opencv-python-headless pillow openai \
    pyyaml imageio imageio-ffmpeg h5py termcolor tqdm numba xmltodict
  uv pip install --python "${WS}/robocasa_venv/bin/python" -e "${WS}/robosuite_rc"
  uv pip install --python "${WS}/robocasa_venv/bin/python" --no-deps -e "${WS}/robosuite_models"
  uv pip install --python "${WS}/robocasa_venv/bin/python" -e "${WS}/robocasa"
  (
    cd /tmp
    "${WS}/robocasa_venv/bin/python" "${WS}/robosuite_rc/robosuite/scripts/setup_macros.py" || true
    "${WS}/robocasa_venv/bin/python" -m robocasa.scripts.setup_macros || true
    for pack in tex tex_generative fixtures_lw objs_lw objs_objaverse; do
      yes | "${WS}/robocasa_venv/bin/python" -m robocasa.scripts.download_kitchen_assets --type "${pack}" || true
    done
  )
}

setup_dexarena() {
  need_uv
  echo "=== [setup] DexArena (${WS}/dex_venv, ManiSkill3 / SAPIEN) ==="
  [ -d "${WS}/DexArena/.git" ] || git clone --depth 1 https://github.com/SIPAIR-Elastic/DexArena.git "${WS}/DexArena"
  [ -x "${WS}/dex_venv/bin/python" ] || uv venv --python 3.10 "${WS}/dex_venv"
  uv pip install --python "${WS}/dex_venv/bin/python" -e "${WS}/DexArena" openai pillow scipy imageio imageio-ffmpeg
}

case "${SUITE}" in
  vllm) setup_vllm ;;
  ladder) setup_ladder ;;
  libero) setup_libero ;;
  calvin) setup_calvin ;;
  robocasa) setup_robocasa ;;
  dexarena) setup_dexarena ;;
  all)
    setup_ladder
    setup_libero
    setup_calvin
    setup_robocasa
    ;;
  *)
    echo "Unknown suite: ${SUITE}" >&2
    exit 2
    ;;
esac
echo "=== [setup] DONE (${SUITE}) ==="
