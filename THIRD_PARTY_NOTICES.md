# Third-party notices

The code of this repository is licensed under the Apache License 2.0 (see `LICENSE`),
except for the files listed below, which keep their original license.

## Files included in this repository

### SAM-6D Instance Segmentation Model (based on CNOS): MIT License

Files: `sam6d/assets/detector.py`, `sam6d/assets/dinov2.py` (modified),
`sam6d/config/cam_poses_level0.npy`, `cam_poses_level1.npy`, `cam_poses_level2.npy`.
Source: https://github.com/JiehongLin/SAM-6D, `SAM-6D/Instance_Segmentation_Model/`.

```
MIT License

Copyright (c) 2023 Van Nguyen Nguyen


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### PointNet++ CUDA extension build script: MIT License

File: `sam6d/assets/setup.py` (modified).
Source: https://github.com/JiehongLin/SAM-6D, `SAM-6D/Pose_Estimation_Model/model/pointnet2/`.

```
MIT License

Copyright (c) Facebook, Inc. and its affiliates.


Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Software downloaded by `scripts/setup_models.sh` (not included)

These are fetched from their original sources and are not redistributed by this repository.
Their own licenses apply when you download and use them.

- **SAM3** (https://github.com/facebookresearch/sam3), code and weights: SAM License (Meta).
  It restricts some uses (e.g. military, weapons) and requires acknowledging SAM3 in publications.
  The weights are gated on Hugging Face: you accept the license when you request access.
- **SAM-6D** (https://github.com/JiehongLin/SAM-6D) and its checkpoints: see that repository.
  Its Instance Segmentation Model is MIT; the rest has no license file.
- **DINOv2** (https://github.com/facebookresearch/dinov2): Apache License 2.0.
