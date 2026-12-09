#!/usr/bin/env bash
# Environment variables for this repository.
# Sourced automatically by pixi on activation (`pixi run ...`, `pixi shell`), see [activation] in pixi.toml.
# You can also source it manually: `source env.sh`.

# Repository root: the folder of this file. Not PIXI_PROJECT_ROOT, which may belong to another active pixi project.
export POSE_ESTIMATION_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Configuration setup to load from config/<SETUP_NAME>/ (copied from config/Default if missing).
# Choose it with SETUP_NAME (e.g. `SETUP_NAME=my_lab pixi run ...`); a SETUP_NAME already in your shell is ignored.
export SETUP_NAME="${SETUP_NAME:-Default}"

# Package folders.
export OPE_DIR="$POSE_ESTIMATION_PATH/ope"
export SAM6D_DIR="$POSE_ESTIMATION_PATH/sam6d"

# Folder with the object models (<name>/<name>.ply, <name>_info.yaml, ...).
export CAD_DIR="${CAD_DIR:-$POSE_ESTIMATION_PATH/assets/models}"

# ROS 2 middleware and domain. Every node that talks to the service must use the same values.
# A value already set in your shell, or given inline (`ROS_DOMAIN_ID=0 pixi run ...`), takes precedence.
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
