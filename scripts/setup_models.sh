#!/usr/bin/env bash
# Download the third-party code and model checkpoints used by this repo.
#
# Usage:  pixi run setup [component ...]        (default component: sam3)
#         bash scripts/setup_models.sh [component ...]
#
# Components:
#   sam3     SAM3 text-prompted segmentation      -> SAM-6D (patched) + DINOv2 + SAM3 code
#            (the SAM3 weights need access approval on Hugging Face: download them manually, see README.md, Quick start)
#   pose     SAM-6D pose estimation model (PEM)   -> SAM-6D (patched) + PEM + MAE checkpoints + pointnet2 (compiled in ope-sam6)
#   all      everything above
#
# The script is idempotent: existing clones and checkpoints are kept.
set -euo pipefail

ROOT="${PIXI_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SAM6D_DIR="$ROOT/sam6d"
PATCH_DIR="$SAM6D_DIR/assets"

# Pinned upstream versions
SAM6D_REPO="https://github.com/JiehongLin/SAM-6D.git"
SAM6D_COMMIT="1c2543b3b6faa1f1d81b3c7291f8b371d71e50c2"
SAM3_REPO="https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT="99d02f28c8d34610ab35559b72642b01f10fdb1e"

SAM6D_SRC="$SAM6D_DIR/SAM-6D/SAM-6D"
ISM_DIR="$SAM6D_SRC/Instance_Segmentation_Model"
PEM_DIR="$SAM6D_SRC/Pose_Estimation_Model"
SAM3_DIR="$SAM6D_DIR/sam3"
SAM3_WEIGHTS="$SAM6D_DIR/checkpoints/sam3.pt"

log() { printf '\033[96m==> %s\033[0m\n' "$*"; }

# clone <repo> <commit> <dest>
clone() {
    local repo="$1" commit="$2" dest="$3"
    if [ -d "$dest/.git" ]; then
        log "$(basename "$dest") already cloned ($(git -C "$dest" rev-parse --short HEAD)), skipping"
        return
    fi
    log "Cloning $repo @ ${commit:0:7} into $dest"
    git clone --quiet "$repo" "$dest"
    git -C "$dest" -c advice.detachedHead=false checkout --quiet "$commit"
}

# download <url> <file>   (plain HTTP)
download() {
    local url="$1" out="$2"
    if [ -s "$out" ]; then log "$(basename "$out") already present, skipping"; return; fi
    log "Downloading $(basename "$out")"
    mkdir -p "$(dirname "$out")"
    wget -q --show-progress -O "$out.part" "$url" && mv "$out.part" "$out"
}

# gdrive <file_id> <file>   (Google Drive, via gdown)
gdrive() {
    local id="$1" out="$2"
    if [ -s "$out" ]; then log "$(basename "$out") already present, skipping"; return; fi
    log "Downloading $(basename "$out") from Google Drive"
    mkdir -p "$(dirname "$out")"
    gdown --quiet -O "$out" "$id"
}

setup_sam6d() {
    [ -n "${_SAM6D_DONE:-}" ] && return
    clone "$SAM6D_REPO" "$SAM6D_COMMIT" "$SAM6D_DIR/SAM-6D"
    # SAM-6D is not a ROS package: keep colcon from crawling it.
    touch "$SAM6D_DIR/SAM-6D/COLCON_IGNORE"

    log "Applying patches from sam6d/assets"
    cp "$PATCH_DIR/detector.py" "$ISM_DIR/model/detector.py"
    cp "$PATCH_DIR/dinov2.py"   "$ISM_DIR/model/dinov2.py"

    # DINOv2 descriptor: loaded by the instance segmentation model.
    download "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth" \
             "$ISM_DIR/checkpoints/dinov2/dinov2_vitl14_pretrain.pth"
    _SAM6D_DONE=1
}

setup_sam3() {
    setup_sam6d
    clone "$SAM3_REPO" "$SAM3_COMMIT" "$SAM3_DIR"
    touch "$SAM3_DIR/COLCON_IGNORE"
    # The SAM3 weights are gated on Hugging Face (access must be requested): they are downloaded manually
    # into sam6d/checkpoints/ (tracked, outside the clone), see README.md.
    if [ -s "$SAM3_WEIGHTS" ]; then
        log "sam3.pt present"
    else
        _SAM3_WEIGHTS_MISSING=1
    fi
}

setup_pose() {
    setup_sam6d
    log "Adding packaging files to pointnet2"
    local pn2="$PEM_DIR/model/pointnet2"
    cp "$PATCH_DIR/setup.py"       "$pn2/setup.py"
    cp "$PATCH_DIR/pyproject.toml" "$pn2/pyproject.toml"
    mkdir -p "$pn2/pointnet2" && cp "$PATCH_DIR/pointnet2/__init__.py" "$pn2/pointnet2/__init__.py"

    gdrive "1joW9IvwsaRJYxoUmGo68dBVg-HcFNyI7" "$PEM_DIR/checkpoints/sam-6d-pem-base.pth"
    download "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth" \
             "$PEM_DIR/checkpoints/mae_pretrain_vit_base.pth"
    # pointnet2 is a CUDA extension compiled against torch: build it in the ope-sam6 environment (installs it if needed).
    # ope-ros gets it through `build_ros`, which depends on build_pointnet2.
    log "Compiling pointnet2 in the ope-sam6 environment"
    "${PIXI_EXE:-pixi}" run --manifest-path "$ROOT/pixi.toml" -e ope-sam6 build_pointnet2
}

components=("$@")
[ ${#components[@]} -eq 0 ] && components=(sam3)
for c in "${components[@]}"; do
    case "$c" in
        sam3)    setup_sam3 ;;
        pose)    setup_pose ;;
        all)     setup_sam3; setup_pose ;;
        *) echo "Unknown component '$c' (expected: sam3, pose, all)" >&2; exit 1 ;;
    esac
done
if [ -n "${_SAM3_WEIGHTS_MISSING:-}" ]; then
    printf '\033[91mERROR: SAM3 weights missing: %s\nThey require access approval on Hugging Face: see README.md, Quick start.\033[0m\n' \
        "${SAM3_WEIGHTS#$ROOT/}" >&2
    exit 1
fi
log "Done: ${components[*]}"
