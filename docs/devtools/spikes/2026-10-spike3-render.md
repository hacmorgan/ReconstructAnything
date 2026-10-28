# Spike 3: headless rendering on enzo

Date: 2026-10-23. Host: `enzo` (GTX 980, driver 580.159.04, desktop session on the same GPU).
Script: `scripts/spikes/render_headless.py`. Inputs: the Spike 0 `mini6` run (mesh, dense cloud
and its own SfM poses), so mesh and cameras come from the same reconstruction.

## Decision

**moderngl 5.13.0 on a standalone EGL context**, with our own small shaders. Pinned in
`pyproject.toml` (`moderngl==5.13.0`, plus `numpy`, `pillow` and `trimesh` for I/O; `uv.lock`
has `glcontext 3.1.0`, `numpy 2.5.4`, `pillow 13.0.0`, `trimesh 5.1.1`).

Why:

- It works over plain SSH with no display: `create_standalone_context(backend="egl")` picks the
  NVIDIA GPU (GL 3.3 core) in about 0.1 s.
- The camera model goes into the vertex shader. That means the AliceVision pose, the intrinsics
  and the `radialk3` distortion are applied exactly as AliceVision applies them. Renders line up
  with the raw photos, and nothing has to be undistorted.
- One context and one framebuffer serve every camera. The geometry is uploaded once. A render
  writes colour (RGBA8) and camera-space depth (R32F) together, and the depth gives a silhouette
  mask (`depth > 0`).
- It is fast: 1.5 ms per mesh render at 1008x756, including the readback.
- The same code runs on Mesa llvmpipe (software) through the same EGL backend, so no second code
  path is needed. The software masks were pixel-identical to the GPU masks.

## Environment (enzo)

| Package | Version | Notes |
|---|---|---|
| `libglvnd` | 1.7.0 | EGL vendors: `10_nvidia.json`, `50_mesa.json` |
| `nvidia-580xx-utils` | 580.159.04 | NVIDIA EGL; headless EGL works with no `DISPLAY` |
| `mesa` | 26.1.6 | llvmpipe through EGL. **No OSMesa**: `libOSMesa` is absent (Mesa 25.1 dropped it) |
| `egl-gbm`, `egl-wayland`, `egl-x11` | | present, not needed |

Nothing was installed system-wide. Software EGL needs both
`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json` and
`LIBGL_ALWAYS_SOFTWARE=1`. With the vendor file alone, Mesa tries the NVIDIA card as a DRI device
and `eglInitialize` fails (`0x3001`).

## Candidates

| Candidate | Result |
|---|---|
| **moderngl 5.13.0, EGL** | Works on the GPU and on llvmpipe. Chosen. |
| pyrender 0.1.45 + PyOpenGL 3.1.0 + trimesh, `PYOPENGL_PLATFORM=egl` | Works. A test sphere rendered headless with numpy 2.5.4, so the known numpy/PyOpenGL breakage did not show up. Not chosen: pyrender has had no release since 2022 and pins `PyOpenGL==3.1.0`. It has no lens distortion, and its scene graph gets in the way of fast per-camera batch rendering. |
| open3d 0.20.0 `OffscreenRenderer` | Not tried. cp312 manylinux wheels exist, but they are about 400 MB and the Filament headless path adds a dependency we do not need. |
| pyrender + OSMesa | Not possible: there is no `libOSMesa` on enzo. |
| trimesh ray casting / numpy z-buffer | Not tried. It would be orders of magnitude slower than llvmpipe, which already covers the software case. |

## Camera convention: AliceVision to renderer

This was checked numerically against the committed fixture `tests/fixtures/sample_sfm/sfm.json`.
All 4,125 landmarks were reprojected into their observations. With the mapping below, the median
error is **0.77 px** (p90 1.66 px). Without distortion it is 7.4 px. With the rotation
untransposed it is thousands of px.

From the SfM JSON (every value is a string):

- **Rotation:** `pose.transform.rotation` holds 9 values. Read them **row-major** into `M`. `M`
  is **camera-to-world**, so world-to-camera is `R = M.T`. (Eigen writes column-major, so the
  9 values are `R` column by column.)
- **Centre:** `pose.transform.center` is the camera centre `C` in world coordinates.
  `X_cam = R @ (X_world - C)`.
- **Camera axes** are OpenCV axes: x right, y down, z forward (into the scene). Synthetic cameras
  (for contact sheets) use the same rule: the rows of `R` are right, down and forward in world
  coordinates.
- **Focal length** is in mm: `fx = focalLength / sensorWidth * width` px, and
  `fy = fx / pixelRatio`. pixelRatio is 1 here, so its direction (fx/fy or fy/fx) is untested.
  *2026-10-28:* the sensor is stored landscape, so for a portrait image (height > width) swap
  sensorWidth and sensorHeight first, as Meshroom does (`meshroom/ui/reconstruction.py`); without
  the swap, overlays on portrait Pixel photos came out about 0.75x too small.
- **Principal point** is an offset in pixels from the image centre: `cx = width/2 + pp[0]`,
  `cy = height/2 + pp[1]`.
- **Distortion** `radialk3` acts on normalised coordinates `(x, y) = X_cam.xy / X_cam.z`:
  `(x, y) *= 1 + k1 r² + k2 r⁴ + k3 r⁶`, with `r² = x² + y²`. Then `u = fx x + cx` and
  `v = fy y + cy`.
- **Image frame:** pixel coordinates refer to the **stored** pixel grid, not the EXIF-rotated
  one. The iPhone photos are 4032x3024 on disk with `Orientation=6`, and the SfM agrees
  (`width=4032`). Load photos **without** `exif_transpose`. They then look rotated 90° in a
  viewer, but that is the frame the poses use.
- **Mesh frame:** the Meshing, MeshFiltering and Texturing OBJs are **not** in the SfM frame.
  They are turned 180° about x: `X_obj = (x, -y, -z)`. Flip y and z back before rendering. It is
  a proper rotation, so triangle winding is kept. The dense cloud from `densePointCloud.abc`
  and all poses are in the SfM frame. (Found on this run: the OBJ projected entirely off-screen
  until it was flipped. The OBJ's bounds are the negated y and z of `Meshing/boundingBox.txt`.)
- **To GL (in the vertex shader):** project to `(u, v)` as above, at full resolution. Then
  `ndc = (2(u + 0.5)/W - 1, 1 - 2(v + 0.5)/H)`, which makes the render size independent of the
  intrinsics. Emit `gl_Position = (ndc · z, zclip, z)`, so clipping and perspective-correct
  interpolation still work. Read the framebuffer back and flip the rows. The `+0.5` assumes
  AliceVision puts pixel centres at integer coordinates. That is unverified, and at quarter
  resolution it is worth 1/8 px.
- **Distortion past the image:** `r²` is clamped at `(1.5 · diag/fx)²`, because the k3
  polynomial folds back at large radii. Distortion is per vertex, so long triangle edges stay
  straight. That is fine for these dense meshes (238k vertices). Over all 6 views, switching
  distortion off changed 0.5–1.1 % of the mask pixels.

## Results

The mesh, overlaid on its photo from camera 0 (view `278063275`, `IMG_1024.JPG`), at 50 % alpha
with the silhouette in magenta. The ridges, the knot hole and the spike at the top line up. The
silhouette follows the trunk outline along the top edge.

![mesh over photo, view 0](img/spike3-overlay-view0.png)

View 5 (`IMG_1040.JPG`). The branch stub and the hollow line up, and the magenta outline inside
the hollow marks a real hole in the mesh:

![mesh over photo, view 5](img/spike3-overlay-view5.png)

| Mesh shading | Dense cloud (238k points, 2 px, coloured by depth) | Silhouette mask |
|---|---|---|
| ![mesh](img/spike3-mesh-view0.png) | ![points](img/spike3-points-view0.png) | ![mask](img/spike3-mask-view0.png) |

Mesh shading is a flat headlight (normal from screen derivatives). Front faces are light grey
and back faces orange, so a hole or a thin wall shows orange where the inside is visible. On
this mesh the winding faces outward: almost everything is grey, with orange only at the open
bottom edge. Meshing's dense cloud carries **no colour** (all points are white), so the script
colours an uncoloured cloud by depth. Sparse SfM landmarks have real RGB.

### Timings (GTX 980, mesh of 476k faces, cloud of 238k points)

| Step | Time |
|---|---|
| Load OBJ (20 MB) + PLY (9.5 MB) with trimesh | 1.25 s |
| EGL context + shaders + upload | 0.1 s |
| Mesh render at 1008x756, batch over 6 cameras x 5 | **1.5 ms/render** (draw + colour and depth readback) |
| Points render at 1008x756 | 1.2 ms GPU; 7 ms with the per-camera numpy depth-range percentile |
| Mesh render at 4032x3024 (full) | 34 ms/render |
| llvmpipe (software), mesh at 1008x756 | 67 ms/render |

So 300 cameras at 1008x756 take about 0.5 s on the GPU, or about 20 s in software. Saving PNGs
costs far more than rendering: Pillow takes about 215 ms to encode a 1008x756 photo overlay at
its default compression.

### Verify

```sh
ssh enzo 'cd ~/src/personal/ReconstructAnything && uv run python scripts/spikes/render_headless.py --out /tmp/r.png'
```

This writes `/tmp/r.png` (the overlay) and `/tmp/r_mesh.png`, `/tmp/r_points.png` and
`/tmp/r_mask.png`. The mesh covers 72.0 % of the frame. The script exits non-zero if the mesh
render is blank.

The default `--points` is a PLY that was converted once from the Alembic dense cloud:

```sh
AV=~/opt/meshroom-2025.1.0/aliceVision
LD_LIBRARY_PATH=$AV/lib ALICEVISION_ROOT=$AV $AV/bin/aliceVision_convertSfMFormat \
  --input <cache>/Meshing/<uid>/densePointCloud.abc \
  --output ~/.local/share/reconstruct-anything/spikes/spike3/densePointCloud.ply \
  --describerTypes unknown
```

## Gotchas

- **The OBJ frame is flipped** relative to the SfM frame: `(x, -y, -z)`. See the camera section.
  Every mesh render needs this flip.
- **The rotation is camera-to-world** when read row-major. Transpose it for world-to-camera.
- **Do not EXIF-rotate** the photos. Poses and intrinsics use the stored pixel grid.
- Calling `aliceVision_*` binaries directly (not through `meshroom_compute`) needs
  `LD_LIBRARY_PATH=<engine>/aliceVision/lib` and `ALICEVISION_ROOT=<engine>/aliceVision`.
  Without them it fails, first on boost and then on the OCIO config.
- `convertSfMFormat` drops the dense points unless you pass `--describerTypes unknown`. The
  default (`dspsift`) exports only the 6 camera centres. Its PLY output appends the camera
  centres as pure green points.
- Meshing's dense cloud has no colour.
- The desktop shares the GPU (about 2 GiB of 4 GiB in use). These renders need a few tens of MB.
  Check `nvidia-smi --query-compute-apps` before running them next to DepthMap.

## Recommendations

- **Task 21 (contact sheets):** reuse `HeadlessRenderer` with synthetic pinhole cameras
  (`radial_k3 = 0`) on a ring or sphere around the object box, with `R` built look-at style
  (rows right, down, forward). One context, one render size, and tiles assembled in numpy.
  Colour sparse points by RGB and dense points by depth. Point size is a uniform.
- **Task 22 (per-camera reprojection):** render every solved camera at quarter resolution with
  distortion on. Use `Render.mask` for the silhouette and `Render.depth` for depth tests, and
  keep it all in memory. Encode PNGs only for the few images the agent is shown. Budget about
  2 ms per camera on the GPU. Region "in the photo, missing in the model" needs a photo-side
  foreground mask, which this spike does not provide.
- **Task 24 (annotated renders):** draw the 3D box as `GL_LINES` through the same `project()`
  GLSL, with distortion included, so the box lines up with the photo.
- Turn the script into a module (`render/`): `load_cameras`, the OBJ frame flip and the GLSL
  camera block are the parts to keep. Add tests that run the camera mapping against the fixture
  reprojection (0.77 px median) without a GPU. Use llvmpipe (env vars above) for any GPU-marked
  test that has to run without NVIDIA.
- Handle the camera models we do not support yet (fisheye, `radialk1`, `brown`): currently the
  loader raises on them.
