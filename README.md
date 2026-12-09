# OPE: Object Pose Estimation

Estimate the 6D pose of known objects from a single RGB-D image. Requires a prompt and the object's 3D mesh.
OPE combines [SAM3](https://github.com/facebookresearch/sam3) text-prompted segmentation with
[SAM-6D](https://github.com/JiehongLin/SAM-6D) pose estimation, and can run as a ROS 2 service.

![Input RGB image, SAM3 segmentation of "mug", and the estimated 6D pose](assets/teaser.png)
<p align="center"><em>Input image · segmentation from the prompt "mug" · estimated 6D pose (box and model points)</em></p>

- **Text-prompted**: leverage SAM3 to segment the object.
- **Pose estimation**: leverage SAM-6D for pose detection.


## Quick start

You need Linux x86-64, an NVIDIA GPU (8 GB or more) with a CUDA 12 driver, [pixi](https://pixi.sh), `git` and `wget`.

**1. Get the SAM3 weights.** Request access at <https://huggingface.co/facebook/sam3> (approval can take a
while). Once approved, download `sam3.pt` (~3.4 GB) from the **Files and versions** tab.

**2. Clone the repository:**

```bash
git clone https://github.com/AleTarsi/ope
cd ope
```

**3. Move the SAM3 weights into the repository:**

```bash
mv <sam3.pt> sam6d/checkpoints/
```

> [!IMPORTANT]
> Move the weights into `sam6d/checkpoints/sam3.pt`.

**4. Download the other models and compile the pose extension** (~1.8 GB, plus the `ope-sam6` environment):

```bash
pixi run setup all
```

**5. Segment the example mug:**

```bash
pixi run -e ope-sam3 test_sam3
```

**6. Estimate its pose:**

```bash
pixi run -e ope-sam6 test_pose
```

The first `test_pose` renders the mug's templates with BlenderProc, which downloads Blender (once) and takes a few
minutes. Later runs reuse the templates.

## How it works

1. **Segmentation.** SAM3 segments every instance that matches the object's name in the RGB image.
2. **Matching.** DINOv2 features (SAM-6D's instance segmentation model) compare each mask with templates rendered
   from the mesh, and filter out wrong detections.
3. **Pose estimation.** SAM-6D's pose estimation model matches the masked depth points to the mesh and returns
   `camera_H_object` (meters) with a confidence score.

## Use it from Python

Run inside the `ope-sam6` environment (`pixi shell -e ope-sam6`):

```python
import cv2
from ope.config import get_camera_params
from sam6d.sam6d import SAM6D

TARGET_OBJECTS = ["mug"]  # the objects to detect can be a list

ope = SAM6D(TARGET_OBJECTS, segment_model="sam3", segm_score_thresh=0.1, pose_score_thresh=0.1)

cam = get_camera_params()  # camera from config/<setup>/cameras.yaml
camera_info = {"camera_matrix": cam["camera_matrix"].tolist(),
               "dist_coeffs": cam["dist_coeffs"].tolist(),
               "depth_scale": cam["depth_scale"]}

rgb = cv2.imread("assets/rgbd/mug/rgb.png")
depth = cv2.imread("assets/rgbd/mug/depth.png", cv2.IMREAD_ANYDEPTH)  # millimeters × depth_scale

c_H_objs, labels, scores, pose_img, segm_img = ope.pose_inference(rgb, depth, TARGET_OBJECTS, camera_info)
```

[sam6d/tests/test_pose.py](sam6d/tests/test_pose.py) is the complete example.

## ROS 2

The `ope-ros` environment adds ROS 2 Humble and a service node:

```bash
pixi run build_ros          # colcon build of pose_interfaces, ope and sam6d (compiles pointnet2 first if needed)
pixi run run_ope            # ros2 launch ope ope.launch.py
```

[ope/launch/ope.launch.py](ope/launch/ope.launch.py) starts `srv_ope.py`, which provides `/pose_estimation`,
`/segment`, `/ope/load_model` and `/ope/unload_model`. The service types are in [pose_interfaces/](pose_interfaces/).

With the service running, call it from another terminal with [scripts/ope_client.py](scripts/ope_client.py):

```bash
pixi run call_ope                       # /pose_estimation on the example mug
pixi run call_ope --service segment     # /segment on the example mug
```

[env.sh](env.sh) sets `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` and `ROS_DOMAIN_ID=42`. A node outside pixi (camera
driver, robot, a `ros2` CLI in another terminal) sees the services only if it uses the same values, e.g.
`export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. To use another domain, set it in your shell or
inline: `ROS_DOMAIN_ID=0 pixi run run_ope`.


## Add your own object

1. **Add the mesh** as `assets/models/<name>/<name>.ply`, **in millimeters**. A textured or vertex-colored mesh
   gives better template matching. To keep the models elsewhere, set `CAD_DIR=/path/to/models`.
2. **Choose the prompt.** By default `<name>` itself is the SAM3 prompt. If the folder name is not a good
   description, map it to one in [sam6d/config/label2prompt_map.yaml](sam6d/config/label2prompt_map.yaml),
   e.g. `toblerone: 'triangular box'`. The label `toblerone` then selects the prompt "triangular box" for
   segmentation, and the mesh `assets/models/toblerone/toblerone.ply` for pose estimation.
3. **Run it.** Templates are rendered into `sam6d/local_data/templates/<name>/` the first time the object is used.
   If you change the mesh, delete that folder. To try your own images:

   ```bash
   pixi run -e ope-sam6 test_pose --target_object <name> --rgb my_rgb.png --depth my_depth.png
   ```

   Set your camera in `config/<setup>/cameras.yaml` (see [Configuration](#configuration)).

`assets/models/` ships two examples, `mug` and `earmuffs`. The pipeline only reads the `.ply`; the other files
(URDF, collision parts, `_info.yaml`) are there for simulation. To generate them for a new mesh, run
`pixi run -e ope-sam6 add_object <name>` (see [assets/models/README.md](assets/models/README.md)).




## Reference

### Environments

All environments share one solve group, so they have the same torch and library versions.

| Environment | Contents | Tasks |
|---|---|---|
| `default` | download tools | `setup` |
| `ope-sam3` | SAM3 segmentation | `test_sam3` |
| `ope-sam6` | `ope-sam3` + SAM-6D pose estimation | `build_pointnet2`, `test_pose` |
| `ope-ros` | `ope-sam6` + ROS 2 Humble | `build_pointnet2`, `build_ros`, `run_ope`, `clean_ros` |

The `ope` and `sam6d` packages are installed in editable mode, so code changes apply without reinstalling.

### Configuration

`env.sh` is sourced by every pixi environment:

| Variable | Default | Meaning |
|---|---|---|
| `SETUP_NAME` | `Default` | which `config/<setup>/` to load. Choose it with `SETUP_NAME=<name>`; a missing folder is created as a copy of `config/Default` |
| `CAD_DIR` | `assets/models` | folder with the object meshes |
| `POSE_ESTIMATION_PATH` | repository root | base for every path in [ope/ope/paths.py](ope/ope/paths.py) |
| `OPE_DIR`, `SAM6D_DIR` | `ope/`, `sam6d/` | package folders |

- `config/<setup>/app_params.yaml`: camera, target objects, segmentation model and score thresholds.
- `config/<setup>/cameras.yaml`: camera intrinsics, depth scale and extrinsics.

### Repository layout

| Path | Content |
|---|---|
| `ope/` | `ope` Python package (paths, configuration, utilities) and the ROS launch file |
| `sam6d/sam6d/` | `sam6d` Python package: segmentation (`segment.py`), pose estimation (`pose.py`), pipeline (`sam6d.py`) |
| `sam6d/scripts/srv_ope.py` | ROS 2 service node |
| `sam6d/tests/` | `test_sam3.py`, `test_pose.py` |
| `sam6d/assets/` | patches applied to SAM-6D by the setup script |
| `pose_interfaces/` | ROS 2 service definitions |
| `assets/` | example meshes (`models/`), RGB-D images (`rgbd/`), and the teaser |
| `config/Default/` | application and camera parameters |
| `scripts/setup_models.sh` | the `setup` task |

## Acknowledgements

OPE builds on [SAM-6D](https://github.com/JiehongLin/SAM-6D), [SAM3](https://github.com/facebookresearch/sam3)
and [DINOv2](https://github.com/facebookresearch/dinov2); their code and weights keep their own licenses.

## License

The code of this repository is released under the [Apache License 2.0](LICENSE).
A few files adapted from SAM-6D keep their MIT license, and the models downloaded by `pixi run setup`
(SAM3, SAM-6D, DINOv2) are under their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
In particular, SAM3 is under the SAM License, which restricts some uses and requires acknowledging SAM3 in publications.
