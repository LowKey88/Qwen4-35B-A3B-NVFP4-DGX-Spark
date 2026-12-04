#!/usr/bin/env bash
# Stop and remove the Qwen4 container. Model weights and the kernel cache stay on disk.
NAME="${NAME:-qwen4}"
docker rm -f "$NAME" >/dev/null 2>&1 && echo "Stopped $NAME" || echo "$NAME is not running"
