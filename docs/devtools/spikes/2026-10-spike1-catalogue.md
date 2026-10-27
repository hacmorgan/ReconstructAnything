# Spike 1: engine catalogue source

Date: 2026-10-23. Host: `enzo`. Engine: Meshroom 2025.1.0 (AliceVision 3.3.0), see Spike 0.

## Summary

The catalogue comes from **the installed node definition `.py` files, imported against
`meshroom.core.desc` taken from the Meshroom `v2025.1.0` source tag**. The dump has **103 nodes**
and no import failures. It is committed as `src/reconstruct_anything/engine/catalogues/2025.1.0.json`.

## Sources tried

1. **The bundle's own `meshroom` package: not usable.** `lib/meshroom/core/desc/*` ships only as
   `.pyc` for Python 3.11. The project venv is Python 3.12, which cannot load 3.11 bytecode. The
   bundle has no standalone interpreter (the entry points are frozen cx_Freeze executables).
2. **Installed node `.py` files + `desc` from the source tag: worked (chosen).** The node
   files are plain `.py` under `aliceVision/share/meshroom/{aliceVision,blender}/` and
   `plugins/*/meshroom/*/`. They only need `meshroom.core.desc`, `meshroom.core.utils` and
   `meshroom.multiview`, which are pure Python in the source tag. The tag is cloned at
   `~/opt/meshroom-src-2025.1.0` (`git clone --depth 1 --branch v2025.1.0
   https://github.com/alicevision/Meshroom`). The script puts it on `sys.path` and imports the real
   `meshroom` package, so no `desc` is stubbed. Two tiny shims cover Python 3.12 (no
   `distutils`) and `psutil`, which the source imports at module level but the catalogue never uses.
3. **AliceVision CLI `--help` output: not needed.** It would give flags without ranges, groups or
   invalidation behaviour.

The installed `Publish` node is shipped only as bytecode (`lib/meshroom/nodes/general/Publish.pyc`),
so its definition is taken from the source tag. The mrSegmentation plugin's six node files import
cleanly (they do not import torch at module level), and nothing from the 13 GB plugin env is
loaded.

## Regenerate

On enzo, in the working copy:

```
uv run python scripts/spikes/dump_catalogue.py --out /tmp/cat.json
# defaults: --meshroom-root ~/opt/meshroom-2025.1.0 --desc-source ~/opt/meshroom-src-2025.1.0
```

Standard library only. Output is key-sorted and host paths are replaced by
`<meshroom-root>` / `<meshroom-src>`, so the file diffs cleanly (two runs are byte-identical).
Copy it back to `src/reconstruct_anything/engine/catalogues/2025.1.0.json`.

## What the JSON holds

Top level: `engine`, `version`, `alicevision_version`, `source`, `node_count`, `import_failures`,
`nodes`. Per node: `category`, `documentation`, `version` (module `__version__`), `base`, `package`,
`source_file`, `cpu`/`gpu`/`ram` levels, `size`, `parallelization`, `command_line`,
`command_line_range`, and three attribute lists: `inputs`, `outputs` (each flagged
`"output": true`) and `internal_inputs` (`invalidation`, `comment`, `label`, `color`).

Per attribute: `name`, `label`, `kind`, `description`, `advanced`, `group`, `enabled`, `visible`,
`exposed`, `semantic`, plus:

- scalar kinds: `default`, `default_dynamic`;
- `IntParam`/`FloatParam`: `range` `{min, max, step}`;
- `ChoiceParam`: `values`, `exclusive`, `join_char`;
- `ListAttribute`: `element` (its element descriptor); `GroupAttribute`: `children`;
- `invalidate`: whether changing the value invalidates the node's cache (not emitted for groups,
  whose children carry their own).

`group` is Meshroom's UI grouping (`allParams` or `""`), not the parameter group; nested parameters
are `GroupAttribute` children. A param is "advanced" when `advanced` is true.

## Photogrammetry pipeline nodes

The `photogrammetry.mg` template contains exactly: CameraInit, FeatureExtraction, ImageMatching,
FeatureMatching, StructureFromMotion, PrepareDenseScene, DepthMap, DepthMapFilter, Meshing,
MeshFiltering, Texturing, Publish. All 12 are in the dump. "Inputs" counts every input attribute
entry, including group containers and list-element descriptors.

| Node | Inputs | Outputs | GPU level |
|---|---|---|---|
| CameraInit | 50 | 1 | NONE |
| FeatureExtraction | 15 | 1 | NONE |
| ImageMatching | 11 | 1 | NONE |
| FeatureMatching | 20 | 1 | NONE |
| StructureFromMotion | 38 | 3 | NONE |
| PrepareDenseScene | 11 | 2 | NONE |
| DepthMap | 67 | 7 | INTENSIVE |
| DepthMapFilter | 12 | 4 | NORMAL |
| Meshing | 58 | 2 | NONE |
| MeshFiltering | 12 | 1 | NONE |
| Texturing | 40 | 4 | NONE |
| Publish | 4 | 0 | NONE |

Node packages in the dump: `aliceVision` 95, `imageSegmentation` (plugin) 6, `blender` 1,
`general` (Publish) 1.

## Notable parameters

Exact names are as in the dump. Nested parameters are written `group.name`; the graph attribute
path is the same. Format: default, range (min..max, step), flags.

**DepthMap**
- `downscale`: ChoiceParam, default `2`, values `[1, 2, 4, 8, 16]`. This is the image downscale
  for the whole node.
- `tiling.tileBufferWidth` / `tiling.tileBufferHeight`: Int, default `1024`, -1..2000 step 10.
- `tiling.tilePadding`: Int, default `64`, 0..500.
- `tiling.autoAdjustSmallImage`: Bool, default `true`, advanced.
- `chooseTCamsPerTile` (Bool, `true`, advanced), `maxTCams` (Int, `10`, 1..20).
- `minViewAngle` Float `2.0` (0..10, advanced), `maxViewAngle` Float `70.0` (10..120, advanced).
- SGM: `sgm.sgmScale` Int `2` (-1..10), `sgm.sgmStepXY` Int `2` (-1..10), `sgm.sgmStepZ` Int `-1`
  (-1..10), `sgm.sgmMaxTCamsPerTile` Int `4`, `sgm.sgmWSH` Int `4` (1..20, advanced, the patch
  half-size: width is `wsh*2+1`), `sgm.sgmMaxDepths` Int `1500` (advanced).
- Refine: `refine.refineEnabled` Bool `true`, `refine.refineScale` Int `1`, `refine.refineStepXY`
  Int `1`, `refine.refineMaxTCamsPerTile` Int `4`, `refine.refineWSH` Int `3` (1..20, advanced),
  `refine.refineHalfNbDepths` Int `15` (advanced), `refine.refineSubsampling` Int `10`
  (advanced).
- `colorOptimization.colorOptimizationEnabled` Bool `true`.
- `nbGPUs` Int `0` (0..5, advanced, `invalidate: false`).
- Parallelization: block size 12, size follows input `input` (DynamicNodeSize).

**DepthMapFilter**
- `minNumOfConsistentCams` Int `3` (0..10), `minNumOfConsistentCamsWithLowSimilarity` Int `4`
  (0..10). Both are non-advanced.
- `nNearestCams` Int `10` (0..20, advanced), `minViewAngle` `2.0`, `maxViewAngle` `70.0`,
  `pixToleranceFactor` Float `2.0` (0.001..10, advanced), `pixSizeBall` Int `0`,
  `pixSizeBallWithLowSimilarity` Int `0` (both advanced).

**Meshing**
- `useBoundingBox` Bool `false`, with `boundingBox.bboxTranslation.{x,y,z}` (Float, `0.0`,
  -20..20 step 0.01), `boundingBox.bboxRotation.{x,y,z}` (Float, `0.0`; x -90..90, y and z
  -180..180) and `boundingBox.bboxScale.{x,y,z}` (Float, `1.0`, 0..20).
- `estimateSpaceFromSfM` Bool `true` (advanced), `maxInputPoints` Int `50000000`,
  `maxPoints` Int `5000000` (100000..10000000), `outputMeshFileType` Choice `obj`
  (`gltf`, `obj`, `fbx`, `stl`), `colorizeOutput` Bool `false`.

**MeshFiltering**: `keepLargestMeshOnly` Bool `false`, `smoothingIterations` Int `5` (0..50),
`filterLargeTrianglesFactor` Float `60.0` (0..100), `outputMeshFileType` Choice `obj`.

**Texturing**
- `textureSide` Choice `8192` (`1024, 2048, 4096, 8192, 16384`), `downscale` Choice `2`
  (`1, 2, 4, 8`), `outputMeshFileType` Choice `obj` (`obj, gltf, fbx, stl`).
- Texture image type: `colorMapping.colorMappingFileType` Choice `exr` (`exr, png, tiff, jpg`).
  Related: `bumpMapping.normalFileType` `exr` (same values), `bumpMapping.heightFileType` `exr`
  (`exr` only), `displacementMapping.displacementMappingFileType` `exr` (`exr` only).
- `useUDIM` Bool `true`, `unwrapMethod` Choice `Basic` (`Basic, LSCM, ABF`), `fillHoles` Bool
  `false`, `padding` Int `5`, `outputColorSpace` Choice `AUTO`.
- `colorMapping.enable`, `bumpMapping.enable`, `displacementMapping.enable`: Bool `true`, with
  `invalidate: false`.

## Known gaps

- **Dynamic callables are not evaluated.** 187 `enabled`/`invalidate` flags are Python lambdas
  (for example "enabled only when X is set"). They are emitted as the string `"dynamic"`. The
  dependency between parameters is therefore not captured. No default is dynamic in this version
  (`default_dynamic` is false everywhere), but the flag stays for other versions.
- **`invalidate` of a group is not emitted**, and a list takes its element's value; read the
  children.
- **`desc` comes from the source tag, not the frozen bytecode.** The tag and the release both say
  2025.1.0, but the bytecode was not compared with the tag. A diff in `desc` behaviour would not
  show in the dump. The node files are the installed ones.
- **Node `size` for dynamic nodes** is recorded as the driving input name only; `commandLine`
  strings are stored as written (template placeholders like `{allParams}` are not expanded).
- **Ranges are UI hints.** The script records them as declared. The `desc` source states that
  `ChoiceParam` accepts values outside `values`; whether the engine enforces numeric ranges was
  not checked.
- **Not captured:** `validValue`/`errorMessage` callbacks, UI semantics beyond the `semantic`
  string, node `documentation` markdown rendering, and the `.mg` template defaults (templates can
  override node defaults, for example Meshing and DepthMap settings in the draft pipelines).
- **Import failures: none.** Two shims were needed on Python 3.12 (`distutils` and `psutil`);
  before the `distutils.dir_util` shim, `ExtractMetadata` and `Publish` failed to import, and
  `PanoramaPostProcessing` failed only because it has a 2-element `range` (handled).
