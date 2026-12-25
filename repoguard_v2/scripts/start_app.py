"""One-command launcher: ensures bugfix_dqn.pt exists, builds frontend, and serves on one port."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2_SRC = ROOT / "repoguard_v2" / "src"
FRONTEND = ROOT / "frontend"


def main() -> None:
    env = {**os.environ, "PYTHONPATH": str(V2_SRC)}
    print("[1/3] Checking BugFix DQN checkpoint...")
    subprocess.run(
        [sys.executable, str(ROOT / "repoguard_v2" / "scripts" / "ensure_bugfix_checkpoint.py")],
        cwd=str(ROOT),
        env=env,
        check=True,
    )

    print("[2/3] Building frontend...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    subprocess.run([npm_cmd, "run", "build"], cwd=str(FRONTEND), check=True)

    host = os.getenv("RG_HOST", "127.0.0.1")
    port = os.getenv("RG_PORT", "8000")
    gen_mode = os.getenv("RG_GENERATOR", "simulated")
    print(f"[3/3] Starting RepoGuard ({gen_mode} host) at http://{host}:{port}/app/")
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "repoguard_v2.web:app", "--host", host, "--port", port],
        cwd=str(ROOT),
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
