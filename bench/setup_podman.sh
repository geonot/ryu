#!/usr/bin/env bash
# Provision a Docker-compatible container runtime for SWE-bench grading,
# without installing Docker.
#
# WHY PODMAN: SWE-bench's official harness builds and runs one container per
# instance and talks to the daemon through docker-py. docker-py's
# `docker.from_env()` honours $DOCKER_HOST, and Podman ships a
# Docker-compatible API socket — so the official harness runs unmodified
# against rootless Podman. No daemon, no root, no dockerd.
#
# Verified on this machine: Arch, kernel unprivileged_userns_clone=1,
# max_user_namespaces=63343, passwordless sudo available.
set -euo pipefail

echo "==> checking for an existing runtime"
if command -v docker >/dev/null 2>&1 && docker ps >/dev/null 2>&1; then
    echo "docker present and working — nothing to do"; exit 0
fi

if ! command -v podman >/dev/null 2>&1; then
    echo "==> installing podman"
    if command -v pacman >/dev/null 2>&1; then
        sudo pacman -Sy --noconfirm podman
    elif command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update && sudo apt-get install -y podman
    elif command -v dnf >/dev/null 2>&1; then
        sudo dnf install -y podman
    else
        echo "unsupported distro — install podman manually"; exit 1
    fi
fi

echo "==> enabling rootless podman API socket"
systemctl --user enable --now podman.socket || {
    echo "user socket failed; falling back to a foreground listener"
    (podman system service --time=0 unix://"$XDG_RUNTIME_DIR"/podman/podman.sock &) 
    sleep 2
}

SOCK="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/podman/podman.sock"
echo "==> socket: $SOCK"
test -S "$SOCK" || { echo "socket not found"; exit 1; }

echo "==> smoke test through the docker-compatible API"
export DOCKER_HOST="unix://$SOCK"
python3 - <<'PY'
import os, docker
c = docker.from_env()
print("  server version:", c.version().get("Version"))
print("  DOCKER_HOST   :", os.environ.get("DOCKER_HOST"))
PY

cat <<EOF

==> READY. Export this in the shell that runs the grader:

    export DOCKER_HOST="unix://$SOCK"

Then grade:

    python -m swebench.harness.run_evaluation \\
        --dataset_name princeton-nlp/SWE-bench_Verified \\
        --predictions_path bench/results/<run_id>/predictions.jsonl \\
        --run_id <run_id> --max_workers 4

NOTE ON DISK: SWE-bench builds a per-repo environment image. Expect
~15-60GB depending on how many distinct repos your slice touches, and
tens of minutes for first-time image builds. Use --repo to pin a slice
to ONE repo while iterating; that keeps it to a single image.
EOF
