#!/usr/bin/env python3
"""Bootstrap Magistral Small 1.2 as a single-GPU Cloudera Application."""
from __future__ import annotations

import fcntl
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import venv


IN_NOTEBOOK = "__file__" not in globals()
ROOT = Path.cwd().resolve() if IN_NOTEBOOK else Path(__file__).resolve().parent
VERSION = "0.34.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu129"
DEFAULT_MODEL = "mistralai/Magistral-Small-2509"
DEFAULT_ALIAS = "magistral-small-1.2-24b"

# context, active sequences, tokens per batch, eager, CPU offload in GiB
PROFILES = {
    "a100-40": (8192, 1, 2048, True, 20),
    "a100-80": (16384, 2, 4096, True, 0),
    "h100": (32768, 8, 8192, False, 0),
}


def log(message: str) -> None:
    print(f"[magistral-app] {message}", flush=True)


def integer(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def boolean(name: str, default: bool) -> bool:
    val = os.getenv(name, str(default)).strip().lower()
    if val not in {"true", "false", "1", "0"}:
        raise ValueError(f"{name} must be true or false")
    return val in {"true", "1"}


def serving_environment() -> dict[str, str]:
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PIP_PREFIX", "PIP_TARGET"):
        env.pop(name, None)
    env.update(PIP_USER="false", PYTHONNOUSERSITE="1")
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # The landing page uses Python ASGI middleware.
    env["VLLM_USE_RUST_FRONTEND"] = "0"
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.setdefault("VLLM_USE_DEEP_GEMM", "0")
    env.setdefault("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "0")
    return env


def run(command: list[str], env: dict[str, str], **kwargs):
    return subprocess.run(command, env=env, cwd=ROOT, check=True, **kwargs)


def install(env: dict[str, str]) -> Path:
    version = os.getenv("VLLM_VERSION", VERSION)
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("VLLM_VERSION debe tener el formato X.Y.Z.")
    wheel = os.getenv("VLLM_WHEEL_URL", "").strip()
    index = os.getenv("PYTORCH_INDEX_URL", TORCH_INDEX)
    download_kernels = boolean("MISTRAL_DOWNLOAD_KERNELS", False)
    environment = ROOT / f".venv-magistral-py{sys.version_info.major}{sys.version_info.minor}-vllm{version}-cu129"
    python = environment / "bin" / "python"
    stamp = environment / ".magistral-install.json"
    expected = {"version": version, "wheel": wheel, "torch_index": index,
                "download_kernels": download_kernels}
    force = boolean("MISTRAL_FORCE_REINSTALL", False)
    with (ROOT / ".magistral-install.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not python.is_file():
            venv.EnvBuilder(with_pip=True).create(environment)
        try:
            current = json.loads(stamp.read_text())
        except (OSError, ValueError):
            current = None
        if current != expected or force:
            stamp.unlink(missing_ok=True)
            package = wheel or f"vllm=={version}"
            command = [str(python), "-I", "-m", "pip", "install", "--upgrade",
                       "--progress-bar", "off",
                       "--only-binary=vllm", "--extra-index-url", index, package,
                       "mistral-common>=1.8.5"]
            if force:
                command.append("--force-reinstall")
            log(f"Instalando vLLM {version} y mistral-common")
            run(command, env)
            run([str(python), "-I", "-m", "pip", "check"], env)
            if download_kernels:
                run([str(python), "-I", str(environment / "bin" / "vllm"), "download-kernels"], env)
            stamp.write_text(json.dumps(expected))
        else:
            log(f"Reutilizando {environment.name}")
        # Resolve site-packages with the same isolated interpreter as the server.
        site = run([str(python), "-I", "-c",
                    "import sysconfig; print(sysconfig.get_path('purelib'))"],
                   env, capture_output=True, text=True).stdout.strip()
        for filename in ("magistral_home.py", "magistral_home.html"):
            shutil.copyfile(ROOT / filename, Path(site) / filename)
    return python


def detect_gpu(python: Path, env: dict[str, str]) -> dict:
    probe = """
import importlib.metadata
import json
import os
import sys
import torch

cuda_available = torch.cuda.is_available()
count = torch.cuda.device_count()
if not cuda_available or count != 1:
    sys.exit(
        'Selecciona un Runtime NVIDIA GPU Edition y asigna exactamente 1 GPU a la '
        'Application. Comprueba nvidia-smi dentro del mismo Runtime. '
        f'CUDA disponible: {cuda_available}; GPUs visibles: {count}; '
        f'CUDA en PyTorch: {torch.version.cuda}; '
        f'CUDA_VISIBLE_DEVICES: {os.getenv("CUDA_VISIBLE_DEVICES", "<sin definir>")!r}.'
    )
gpu = torch.cuda.get_device_properties(0)
try:
    import vllm._C
except (ImportError, OSError) as exc:
    sys.exit(f'CUDA detectada, pero vllm._C no carga: {exc}')
print(json.dumps(dict(name=gpu.name, sm=[gpu.major, gpu.minor], bytes=gpu.total_memory,
                      cuda=torch.version.cuda, vllm=importlib.metadata.version('vllm'))))
"""
    log("Comprobando GPU, CUDA y vllm._C")
    try:
        result = run([str(python), "-I", "-c", probe], env, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = "\n".join(output.strip() for output in (exc.stdout, exc.stderr) if output)
        if not detail:
            detail = f"El proceso de comprobación terminó con código {exc.returncode}."
        raise RuntimeError(f"Falló la comprobación de GPU/CUDA:\n{detail}") from None
    return json.loads(result.stdout.splitlines()[-1])


def select_profile(gpu: dict, requested: str) -> str:
    name = gpu["name"].upper()
    memory = gpu["bytes"] / 1024**3
    if "MIG" not in name and "A100" in name and gpu["sm"] == [8, 0] and memory >= 37:
        detected = "a100-80" if memory >= 75 else "a100-40"
    elif "MIG" not in name and "H100" in name and gpu["sm"] == [9, 0] and memory >= 75:
        detected = "h100"
    else:
        raise ValueError(f"GPU no compatible: {gpu['name']} ({memory:.1f} GiB). Usa una A100 o H100 completa.")
    if requested not in {"auto", "a100", "a100-40", "a100-80", "h100"}:
        raise ValueError("MISTRAL_GPU_PROFILE debe ser auto, a100, a100-40, a100-80 o h100.")
    if requested == "auto" or (requested == "a100" and detected.startswith("a100-")):
        return detected
    if requested != detected:
        raise ValueError(f"Perfil {requested} incompatible con la GPU detectada ({detected}).")
    return detected


def server_command(python: Path, port: int, profile: str, env: dict[str, str]) -> list[str]:
    context, sequences, batch, eager, offload = PROFILES[profile]
    context = integer("MISTRAL_MAX_MODEL_LEN", context, 2048, 131072)
    sequences = integer("MISTRAL_MAX_NUM_SEQS", sequences, 1, 64)
    batch = integer("MISTRAL_MAX_BATCHED_TOKENS", batch, 1024, 65536)
    offload = integer("MISTRAL_CPU_OFFLOAD_GB", offload, 0, 64)
    model = os.getenv("MISTRAL_MODEL_ID", DEFAULT_MODEL)
    alias = os.getenv("MISTRAL_SERVED_MODEL_NAME", DEFAULT_ALIAS)
    env.update(MAGISTRAL_ACTIVE_PROFILE=profile, MAGISTRAL_ACTIVE_CONTEXT=str(context),
               MAGISTRAL_ACTIVE_MODEL=alias)
    cmd = [
        str(python), "-u", "-I", str(python.with_name("vllm")), "serve", model,
        "--host", "127.0.0.1", "--port", str(port),
        "--middleware", "magistral_home.HomePageMiddleware",
        "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
        "--reasoning-parser", "mistral", "--tool-call-parser", "mistral",
        "--enable-auto-tool-choice",
        "--served-model-name", alias, "--tensor-parallel-size", "1", "--dtype", "bfloat16",
        "--max-model-len", str(context), "--max-num-seqs", str(sequences),
        "--max-num-batched-tokens", str(batch), "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--attention-backend", os.getenv("MISTRAL_ATTENTION_BACKEND", "FLASH_ATTN"),
        "--limit-mm-per-prompt", '{"image":1,"video":0}',
    ]
    if boolean("MISTRAL_ENFORCE_EAGER", eager):
        cmd.append("--enforce-eager")
    if offload:
        cmd.extend(["--cpu-offload-gb", str(offload)])
    if value := os.getenv("MISTRAL_GPU_MEMORY_UTILIZATION"):
        utilization = float(value)
        if not 0 < utilization <= 1:
            raise ValueError("MISTRAL_GPU_MEMORY_UTILIZATION debe estar entre 0 y 1.")
        cmd.extend(["--gpu-memory-utilization", str(utilization)])
    if key := os.getenv("MISTRAL_API_KEY"):
        env["VLLM_API_KEY"] = key
    domains = [item.strip() for item in os.getenv("MISTRAL_ALLOWED_MEDIA_DOMAINS", "").split(",")
               if item.strip()]
    if domains:
        cmd.extend(["--allowed-media-domains", *domains])
    log(f"Perfil {profile}, modelo {model}, contexto {context}, secuencias {sequences}, offload {offload} GiB")
    return cmd


def main() -> None:
    if sys.platform != "linux" or not (3, 11) <= sys.version_info[:2] < (3, 15):
        raise RuntimeError("Usa Linux con Python 3.11–3.14 y un Runtime NVIDIA en Cloudera.")
    if not os.getenv("CDSW_APP_PORT"):
        raise RuntimeError("CDSW_APP_PORT no está definido. Ejecuta app.py como Application de Cloudera.")
    port = integer("CDSW_APP_PORT", 0, 1, 65535)
    env = serving_environment()
    python = install(env)
    env["PATH"] = f"{python.parent}:{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(python.parent.parent)
    gpu = detect_gpu(python, env)
    expected_version = os.getenv("VLLM_VERSION", VERSION)
    if gpu["vllm"].split("+")[0] != expected_version or gpu["cuda"] != "12.9":
        raise RuntimeError(f"Se esperaba vLLM {expected_version} con CUDA 12.9. "
                           f"Se encontró vLLM {gpu['vllm']} con CUDA {gpu['cuda']}.")
    profile = select_profile(gpu, os.getenv("MISTRAL_GPU_PROFILE", "auto").strip().lower())
    log(f"GPU: {gpu['name']}, {gpu['bytes'] / 1024**3:.1f} GiB, vLLM {gpu['vllm']}, CUDA {gpu['cuda']}")
    command = server_command(python, port, profile, env)
    log(f"Arrancando vLLM en 127.0.0.1:{port}")
    if IN_NOTEBOOK:
        run(command, env)
    else:
        os.chdir(ROOT)
        os.execve(str(python), command, env)


if __name__ == "__main__":
    main()
