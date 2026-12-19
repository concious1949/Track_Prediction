#!/usr/bin/env python3
"""Prepare the optional tracker environment, model repositories and weights.

Run from the repository root with the project virtualenv Python:

    .\\.venv\\Scripts\\python.exe scripts\\setup_models.py

The script pins the model repositories and verifies downloaded weight hashes.
"""

import argparse
import hashlib
import os
import shutil
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COTRACKER_COMMIT = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
TAPNET_COMMIT = "ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b"

WEIGHTS = [
    (
        [
            "https://hf-mirror.com/facebook/cotracker3/resolve/main/scaled_online.pth",
            "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth",
        ],
        "weights/cotracker/scaled_online.pth",
        "205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218",
    ),
    (
        [
            "https://hf-mirror.com/facebook/cotracker3/resolve/main/scaled_offline.pth",
            "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth",
        ],
        "weights/cotracker/scaled_offline.pth",
        "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834",
    ),
    (
        ["https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz"],
        "weights/tapnext/bootstapnext_ckpt.npz",
        "19de6b1495555c2afb4b56e823a3f3c2fd7236eea05c53d98feab3cccd1b4a28",
    ),
    (
        ["https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"],
        "weights/yolo/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
]


def run(command, cwd=None):
    print("+", " ".join(str(item) for item in command), flush=True)
    subprocess.run([str(item) for item in command], cwd=cwd, check=True)


def pip(*arguments):
    run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
         "--no-input", *arguments])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_repo(url, destination, commit):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not (destination / ".git").exists():
        if destination.exists() and any(destination.iterdir()):
            raise SystemExit(f"{destination} 已存在且不是 Git 仓库，请先处理该目录。")
        created = not destination.exists()
        try:
            run(["git", "clone", "--filter=blob:none", url, destination])
        except subprocess.CalledProcessError:
            if created and destination.exists():
                shutil.rmtree(destination)
            if os.name != "nt":
                raise
            print("Windows Schannel 克隆失败，改用 OpenSSL 后端重试。", flush=True)
            run(["git", "-c", "http.sslBackend=openssl", "clone",
                 "--filter=blob:none", url, destination])
    head = subprocess.run(
        ["git", "-C", str(destination), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if head != commit:
        try:
            run(["git", "-C", destination, "checkout", "--detach", commit])
        except subprocess.CalledProcessError:
            run(["git", "-C", destination, "fetch", "--depth", "1", "origin", commit])
            run(["git", "-C", destination, "checkout", "--detach", commit])
    print(f"模型仓库 {destination} 使用提交 {commit}", flush=True)


def download(urls, destination, expected_sha256, *, insecure=False):
    destination = Path(destination)
    if destination.is_file():
        if sha256(destination) == expected_sha256:
            print(f"权重已存在且校验通过：{destination}", flush=True)
            return
        print(f"权重校验失败，将重新下载：{destination}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    context = ssl._create_unverified_context() if insecure else ssl.create_default_context()
    temporary = destination.with_suffix(destination.suffix + ".part")
    for url in urls:
        try:
            print(f"下载 {url}", flush=True)
            request = urllib.request.Request(
                url, headers={"User-Agent": "track-prediction-setup/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120, context=context) as response:
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if sha256(temporary) != expected_sha256:
                temporary.unlink(missing_ok=True)
                print(f"哈希不匹配：{url}", flush=True)
                continue
            temporary.replace(destination)
            print(f"已下载并校验：{destination}", flush=True)
            return
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            print(f"下载失败：{url}（{type(exc).__name__}: {exc}）", flush=True)
    raise SystemExit(f"无法获取权重 {destination}，请检查网络或手动下载到该路径。")


def main():
    # Nested pip calls made by setuptools must never wait for interaction.
    os.environ.setdefault("PIP_NO_INPUT", "1")
    os.environ.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    parser = argparse.ArgumentParser(description="准备 track_prediction 的模型推理环境")
    parser.add_argument("--torch-index-url", default="https://download.pytorch.org/whl/cu128")
    parser.add_argument("--torch-version", default="2.11.0")
    parser.add_argument("--torchvision-version", default="0.26.0")
    parser.add_argument("--skip-torch", action="store_true", help="跳过 PyTorch 安装")
    parser.add_argument("--skip-weights", action="store_true", help="跳过权重下载与校验")
    parser.add_argument("--repos-dir", type=Path, default=ROOT.parent,
                        help="co-tracker 与 tapnet 源码目录的父目录，默认项目同级目录")
    parser.add_argument("--insecure-downloads", action="store_true",
                        help="仅在证书链有问题时使用，不校验证书")
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        print("提示：当前不是虚拟环境，仍将把依赖安装到当前 Python。", flush=True)

    # torch 2.11 needs setuptools < 82. Keep the build backend present in the
    # virtualenv so editable installs do not depend on an isolated build env.
    pip("setuptools>=68,<82", "wheel")
    pip("--no-build-isolation", "-e", f"{ROOT}[video]")
    if not args.skip_torch:
        pip(f"torch=={args.torch_version}", f"torchvision=={args.torchvision_version}",
            "--index-url", args.torch_index_url)
    pip("einops>=0.8", "ultralytics>=8.3", "lap>=0.5.12")

    repositories = args.repos_dir.expanduser().resolve()
    cotracker = repositories / "co-tracker"
    tapnet = repositories / "tapnet"
    ensure_repo("https://github.com/facebookresearch/co-tracker.git",
                cotracker, COTRACKER_COMMIT)
    ensure_repo("https://github.com/google-deepmind/tapnet.git",
                tapnet, TAPNET_COMMIT)
    pip("--no-build-isolation", "--no-deps", "-e", cotracker)
    pip("--no-build-isolation", "--no-deps", "-e", tapnet)

    if not args.skip_weights:
        for urls, relative, digest in WEIGHTS:
            download(urls, ROOT / relative, digest, insecure=args.insecure_downloads)

    print("\n校验导入：", flush=True)
    run([
        sys.executable, "-c",
        "import torch, torchvision, einops, ultralytics, cotracker, tapnet; "
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); "
        "print('ultralytics', ultralytics.__version__)",
    ])
    print("模型环境准备完成。")


if __name__ == "__main__":
    main()
