#!/usr/bin/env python
"""Build and smoke-test llama-cpp-python with CUDA for RTX 5060 Ti.

Run from remote_server venv:
    python build_llama_cpp_cuda.py

Useful options:
    python build_llama_cpp_cuda.py --conservative
    python build_llama_cpp_cuda.py --skip-install
    python build_llama_cpp_cuda.py --model-path VieNeu-TTS-v2/VieNeu-TTS-v2-Q4-K-M.gguf
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "VieNeu-TTS-v2" / "VieNeu-TTS-v2-Q4-K-M.gguf"
DEFAULT_ARCH = "120"


def print_step(message: str) -> None:
    print(f"\n[>] {message}", flush=True)


def print_ok(message: str) -> None:
    print(f"[+] {message}", flush=True)


def print_warn(message: str) -> None:
    print(f"[!] {message}", flush=True)


def print_fail(message: str) -> None:
    print(f"[x] {message}", flush=True)


def run_command(command: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"    $ {' '.join(command)}", flush=True)
    result = subprocess.run(command, cwd=SCRIPT_DIR, env=env, text=True)
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result


def run_python(args: Iterable[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run_command([sys.executable, *args], env=env, check=check)


def tool_exists(name: str) -> bool:
    return shutil.which(name) is not None


def check_prerequisites(require_cuda: bool = True, require_msvc: bool = True) -> None:
    print_step("Kiem tra cong cu build")
    print_ok(f"Python: {sys.executable}")
    print_ok(f"Working dir: {SCRIPT_DIR}")

    if tool_exists("cmake"):
        run_command(["cmake", "--version"], check=False)
    else:
        print_warn("Chua thay cmake trong PATH. Script se cai package cmake bang pip, nhung CMake system van tot hon.")

    if tool_exists("ninja"):
        run_command(["ninja", "--version"], check=False)
    else:
        print_warn("Chua thay ninja trong PATH. Script se cai package ninja bang pip.")

    if tool_exists("cl"):
        print_ok("Da thay MSVC cl.exe trong PATH.")
    else:
        message = (
            "Khong thay MSVC cl.exe trong PATH. CMake se bao loi 'No CMAKE_C_COMPILER/CMAKE_CXX_COMPILER'.\n"
            "Hay mo 'x64 Native Tools Command Prompt for VS 2022', sau do chay:\n"
            "  cd /d E:\\AI\\voice\\remote_server\n"
            "  venv\\Scripts\\activate\n"
            "  python build_llama_cpp_cuda.py\n"
            "Neu chua cai Build Tools: cai Visual Studio Build Tools 2022 va chon workload 'Desktop development with C++'."
        )
        if require_msvc:
            raise SystemExit(message)
        print_warn(message)

    if require_cuda:
        if tool_exists("nvcc"):
            run_command(["nvcc", "--version"], check=False)
        else:
            print_warn("Khong thay nvcc. Can cai CUDA Toolkit va them CUDA bin vao PATH de build CUDA.")

        if tool_exists("nvidia-smi"):
            run_command(["nvidia-smi"], check=False)
        else:
            print_warn("Khong thay nvidia-smi trong PATH.")


def uninstall_existing() -> None:
    print_step("Go llama-cpp-python hien tai va xoa pip cache")
    run_python(["-m", "pip", "uninstall", "-y", "llama-cpp-python", "llama_cpp_python", "llama-cpp"], check=False)
    run_python(["-m", "pip", "cache", "purge"], check=False)


def install_build_dependencies() -> None:
    print_step("Cai/cap nhat build dependencies")
    run_python(["-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", "scikit-build-core", "cmake", "ninja"])


def build_llama_cpp_cuda(arch: str, conservative: bool = False) -> None:
    print_step(f"Build llama-cpp-python CUDA tu source voi CMAKE_CUDA_ARCHITECTURES={arch}")
    cmake_flags = [
        "-DGGML_CUDA=on",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        "-DGGML_NATIVE=off",
    ]
    if conservative:
        cmake_flags.extend([
            "-DGGML_AVX=on",
            "-DGGML_AVX2=off",
            "-DGGML_FMA=off",
        ])

    env = os.environ.copy()
    env["CMAKE_ARGS"] = " ".join(cmake_flags)
    env["FORCE_CMAKE"] = "1"
    env.setdefault("CMAKE_GENERATOR", "Ninja")

    print_ok(f"CMAKE_ARGS={env['CMAKE_ARGS']}")
    print_ok(f"CMAKE_GENERATOR={env.get('CMAKE_GENERATOR', '')}")

    run_python([
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--force-reinstall",
        "--no-binary",
        "llama-cpp-python",
        "llama-cpp-python",
    ], env=env)


def check_import() -> None:
    print_step("Kiem tra import llama_cpp")
    spec = importlib.util.find_spec("llama_cpp")
    if spec is None:
        raise SystemExit("Khong import duoc llama_cpp sau khi cai dat.")
    import llama_cpp  # type: ignore

    print_ok("llama_cpp import OK")
    print_ok(f"llama_cpp path: {getattr(llama_cpp, '__file__', 'unknown')}")
    version = getattr(llama_cpp, "__version__", None)
    if version:
        print_ok(f"llama_cpp version: {version}")


def smoke_test(model_path: Path, n_ctx: int, n_gpu_layers: int, verbose: bool) -> None:
    print_step("Smoke test load GGUF bang llama_cpp")
    if not model_path.is_file():
        raise SystemExit(f"Khong tim thay model: {model_path}")

    from llama_cpp import Llama  # type: ignore

    print_ok(f"Model: {model_path}")
    print_ok(f"n_ctx={n_ctx}, n_gpu_layers={n_gpu_layers}, verbose={verbose}")
    model = Llama(
        model_path=str(model_path),
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
        verbose=verbose,
    )
    print_ok("GGUF CUDA load OK" if n_gpu_layers != 0 else "GGUF CPU load OK")

    print_step("Test decode ngan")
    output = model("Xin chao", max_tokens=8, temperature=0.7)
    print_ok("Decode test OK")
    print(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build llama-cpp-python CUDA for RTX 5060 Ti and smoke-test GGUF.")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help="CMAKE_CUDA_ARCHITECTURES value. Default: 120")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Path to GGUF model for smoke test.")
    parser.add_argument("--n-ctx", type=int, default=1024, help="Context size for smoke test.")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers for smoke test. Use 0 for CPU test.")
    parser.add_argument("--conservative", action="store_true", help="Disable AVX2/FMA CPU flags while keeping CUDA enabled.")
    parser.add_argument("--skip-uninstall", action="store_true", help="Do not uninstall existing llama-cpp-python.")
    parser.add_argument("--skip-install", action="store_true", help="Skip build/install and only run import/smoke test.")
    parser.add_argument("--skip-smoke-test", action="store_true", help="Only build/install, do not load GGUF.")
    parser.add_argument("--quiet-llama", action="store_true", help="Set llama.cpp verbose=False during smoke test.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = SCRIPT_DIR / model_path

    print("=" * 72)
    print(" llama-cpp-python CUDA builder for RTX 5060 Ti / sm_120")
    print("=" * 72)

    try:
        check_prerequisites(require_cuda=args.n_gpu_layers != 0, require_msvc=not args.skip_install)
        if not args.skip_install:
            if not args.skip_uninstall:
                uninstall_existing()
            install_build_dependencies()
            build_llama_cpp_cuda(args.arch, conservative=args.conservative)
        check_import()
        if not args.skip_smoke_test:
            smoke_test(model_path, args.n_ctx, args.n_gpu_layers, verbose=not args.quiet_llama)
        print_ok("Hoan tat.")
        return 0
    except KeyboardInterrupt:
        print_fail("Da huy bo boi nguoi dung.")
        return 130
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if not isinstance(exc.code, int) and exc.code:
            print_fail(str(exc.code))
        return code
    except Exception as exc:
        print_fail(f"Loi: {exc}")
        print_warn("Neu loi lien quan MSVC, hay chay trong 'x64 Native Tools Command Prompt for VS 2022'.")
        print_warn("Neu loi lien quan CUDA, hay kiem tra nvcc --version va CUDA Toolkit PATH.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
