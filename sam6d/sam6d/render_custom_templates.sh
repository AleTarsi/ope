#!/usr/bin/env bash
# Usage: render_custom_templates.sh <object_name>
# Renders templates for $CAD_DIR/<object_name>/<object_name>.ply.
# Needs SAM6D_DIR and CAD_DIR (set by pixi activation or `source env.sh`).

[ -n "$SAM6D_DIR" ] || { echo "Error: SAM6D_DIR is not set: run through pixi or source env.sh" >&2; exit 1; }
[ -n "$CAD_DIR" ] || { echo "Error: CAD_DIR is not set: run through pixi or source env.sh" >&2; exit 1; }
[ -n "$1" ] || { echo "Usage: $0 <object_name>" >&2; exit 1; }

[ -d "$SAM6D_DIR" ] || { echo "Error: $SAM6D_DIR does not exist" >&2; exit 1; }
[ -f "$CAD_DIR/$1/$1.ply" ] || { echo "Error: CAD file $CAD_DIR/$1/$1.ply does not exist" >&2; exit 1; }

cd "$SAM6D_DIR"
blenderproc run "$SAM6D_DIR/sam6d/render_custom_templates.py" --cad_path "$CAD_DIR/$1/$1.ply" --sam6d_dir "$SAM6D_DIR"
