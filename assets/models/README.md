# Object models

Each object has a folder `<name>/`, where `<name>` is the label you use to ask for the object (see the main
[README](../../README.md#add-your-own-object)). Pose estimation only reads `<name>/<name>.ply`, in millimeters.
The other files are for simulation.

```
<name>/
├── <name>.ply / .obj / .stl     the mesh in millimeters, centered on its center of mass
├── <name>_backup.<ext>          the original mesh, before alignment and centering
├── <name>_info.yaml             size, mass and symmetries, in meters and kilograms
├── <name>_collision.obj         all convex parts in one file, colored (for viewing)
├── collision_parts/part_<i>.obj convex parts used as collision meshes
└── <name>.urdf                  visual mesh, collision parts and inertia
```

## Add a new object

1. Put the mesh in a new folder as `assets/models/<name>/<name>.<ext>`, with `<ext>` = `stl`, `ply` or `obj`.
   Meshes in meters are scaled to millimeters automatically.
2. Run:

   ```bash
   pixi run -e ope-sam6 add_object <name>
   ```

   This script ([utils.py](utils.py)):
   1. aligns the mesh with its principal axes of inertia and moves its center of mass to the origin, so the poses
      are given in this frame. Add `--no-preprocess` to keep the mesh's own frame.
   2. scales it to millimeters if it is in meters,
   3. writes the two other formats,
   4. writes `<name>_info.yaml`. It checks rotations every 30° about x, y and z for symmetries.
   5. splits the mesh into at most 16 convex parts with CoACD and writes `<name>.urdf`.

   You can list several objects: `add_object mug earmuffs`.

3. Check the result: open `<name>.ply` and `<name>_collision.obj` in a mesh viewer (e.g. MeshLab), and
   check the symmetries in `<name>_info.yaml`.

### Notes

- **Running again:** after the first run, the folder has all three formats. Use `--ext` to choose which one is the
  source, e.g. `add_object <name> --ext ply`. The other two formats are overwritten from it.
- **Colors:** template matching works better with a colored or textured `.ply`. If your mesh has colors, start from
  that file. A `.stl` has no colors, so the `.ply` made from it has none either.
- **Mass and inertia** use a uniform density of 5000 kg/m³. Edit `DENSITY` in [utils.py](utils.py) to change it.
- **Templates:** if you change the mesh of an object that was already used, delete
  `sam6d/local_data/templates/<name>/` so the templates are rendered again.
