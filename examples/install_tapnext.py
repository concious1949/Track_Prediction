"""Install the Apache-licensed PyTorch inference subset from a local TAPNet checkout."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def install(source):
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if len(revision) != 40 or not all(ch in "0123456789abcdef" for ch in revision):
        raise ValueError("无法核对 TAPNet 版本。")
    # Upstream's complete distribution pulls in the JAX training and notebook stack.
    # Package only the unmodified inference modules, including the upstream license.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sub = Path("tapnet/tapnext")
        (root/sub).mkdir(parents=True)
        for name in ("tapnext_torch.py", "tapnext_torch_utils.py", "tapnext_lru_modules.py", "pscan.py"):
            shutil.copyfile(source/sub/name, root/sub/name)
        shutil.copyfile(source/"LICENSE", root/"LICENSE")
        (root/"pyproject.toml").write_text(f"""[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "tapnext-torch-inference"
version = "0.1+{revision[:12]}"
license = "Apache-2.0"
license-files = ["LICENSE"]
dependencies = ["torch", "torchvision", "einops", "numpy"]

[tool.setuptools.packages.find]
include = ["tapnet*"]
""", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation",
                        "--no-index", "--disable-pip-version-check", str(root)], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="Google DeepMind TAPNet Git checkout")
    install(cli.parse_args().source)
