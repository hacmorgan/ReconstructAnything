"""Pipeline Configuration: one concrete, validated, fingerprinted engine graph (spec 3.3).

A configuration is the photogrammetry pipeline cut at a target stage, with settings layered in
increasing precedence:

1. `stages.BASE_SETTINGS`, the project's choices for every stage;
2. the composed recipes, in order (`RecipeLibrary.compose`);
3. the target stage's resolution bounds (`stages.STAGE_SETTINGS`): the S2 preview takes the
   coarser of its bound and the value so far, so an S2 preview of a recipe differs from its S3
   only in resolution (spec 4.3 rule 2);
4. one-off overrides, the agent's explicit choices (at S2, no finer than the bound).

Images, an optional Mask Set and an optional Object Frame are wired into the graph by the
pipeline itself; overrides cannot touch those inputs. A recipe requirement whose consuming node
is not in the target graph (an Object Frame at S1, which only exists after S1) is recorded as
deferred, like a recipe change for a later stage.

**Dense engine** (Task 32): `dense_engine` is `meshroom` (the default) or, for S3 and S4,
`openmvs`. An OpenMVS configuration keeps Meshroom's sparse nodes and PrepareDenseScene, and
runs OpenMVS's tools instead of Meshroom's dense nodes (`stages.OPENMVS_PIPELINE`). Its options
are `openmvs_settings`: `stages.OPENMVS_BASE_SETTINGS`, then overrides whose path names an
OpenMVS tool (`DensifyPointCloud.resolution-level`), validated against the OpenMVS catalogue of
the pinned build. Recipes are Meshroom parameter sets: their dense changes stay deferred.

Fingerprints (`fingerprint.py`) are recomputed whenever a configuration is validated, so a
stored record whose fingerprints disagree with its settings does not load.

Error text is written for an LLM agent: paths appear exactly as they must be typed.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..capture.curation import (
    load_selection,
    load_working_copies,
    working_copy_changed,
    working_copy_path,
)
from ..job import NAME_PATTERN, Job
from .catalogue import Catalogue, CatalogueError, load_catalogue
from .fingerprint import (
    FINGERPRINT_SCHEME,
    configuration_fingerprint,
    node_fingerprints,
    openmvs_node_fingerprints,
    plain_value,
)
from .openmvs.catalogue import (
    DEFAULT_VERSION as DEFAULT_OPENMVS_VERSION,
)
from .openmvs.catalogue import (
    OpenMVSCatalogue,
    load_openmvs_catalogue,
)
from .recipes import RECIPE_REQUIREMENTS, ComposedRecipes, RecipeRef
from .stages import (
    BASE_SETTINGS,
    BOUNDING_BOX_NODE,
    DENSE_ENGINES,
    MASKS_FOLDERS,
    NODES,
    OPENMVS_BASE_SETTINGS,
    OPENMVS_TYPES,
    PIPELINE,
    SETTABLE_TYPES,
    STAGE_SETTINGS,
    VIEWPOINTS,
    DenseEngine,
    Stage,
    first_stage_with,
    nodes_for,
    openmvs_nodes_for,
    stage_of,
)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_DIGEST = re.compile(r"[0-9a-f]{64}")

SettingSource = Literal["pipeline", "recipe", "stage", "override", "object-frame"]
Vector3 = tuple[float, float, float]

# Which node consumes each recipe requirement, and so the first stage it can be met at.
_REQUIREMENT_CONSUMERS = {"object-frame": BOUNDING_BOX_NODE, "mask-set": MASKS_FOLDERS[0]}


class PipelineConfigError(ValueError):
    """A configuration the pipeline does not accept; the message lists every problem."""


def _frozen(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return tuple(_frozen(v) for v in value)
    return value


def _not_blank(value: str, what: str) -> str:
    if not value.strip():
        raise ValueError(f"{what} must not be blank")
    return value


class Override(BaseModel):
    """A one-off parameter change by the agent, e.g. `DepthMap.downscale` = 4."""

    model_config = _MODEL_CONFIG

    path: str
    value: Any
    reason: str
    allow_out_of_range: bool = False

    @field_validator("reason")
    @classmethod
    def _reason_given(cls, reason: str) -> str:
        return _not_blank(reason, "an override reason")


# --- Mask Sets ------------------------------------------------------------------------------


def mask_set_digest(folder: Path) -> str:
    """The content identity of a mask folder: its files' relative paths and bytes.

    Anything other than regular files (a link, a socket) is refused, since its content could
    change without the folder changing.
    """
    entries = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"{path} is not a regular file or folder")
        if path.is_file():
            relative = path.relative_to(folder).as_posix()
            entries.append(f"{relative}\0{_file_sha256(path)}")
    if not entries:
        raise ValueError(f"mask folder {folder} holds no masks")
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def mask_set_problem(mask_set: MaskSetInput) -> str | None:
    """Why `mask_set`'s folder no longer holds its masks, or None if it does.

    The runner must re-check before a launch (`PipelineConfiguration.verify` does), since the
    engine would otherwise reuse dense outputs made from different masks at the same path.
    """
    folder = Path(mask_set.folder)
    problem = _fixed_path_problem(folder, "mask set folder", file=False)
    if problem:
        return problem
    try:
        digest = mask_set_digest(folder)
    except ValueError as err:
        return f"mask set '{mask_set.name}': {err}"
    if digest != mask_set.digest:
        return (
            f"mask set folder {folder} no longer holds the masks of digest {mask_set.digest}; "
            "mask set folders are write-once, so a refined mask set needs a new folder"
        )
    return None


def mask_set_folder(job: Job, name: str, digest: str) -> Path:
    """Where a Mask Set's masks live: `<job>/masks/<name>/<content digest>`.

    The contract for writers (Masking): masks are written to a temporary folder, its
    `mask_set_digest` is taken, and it is renamed to this path. The folder is then never
    modified. The engine hashes the folder path, not the masks, so changing masks in place would
    let it reuse dense outputs made from the old masks; a refined Mask Set is a new folder.
    """
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            f"mask set name {name!r} must be 1-64 lowercase letters, digits or inner '-'"
        )
    if not _DIGEST.fullmatch(digest):
        raise ValueError(f"mask set digest {digest!r} must be 64 lowercase hex characters")
    return job.paths.mask_sets_dir / name / digest


class MaskSetInput(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    digest: str
    # Absolute, ending `<name>/<digest>`, so the digest is part of the engine's cache uids.
    folder: str

    @model_validator(mode="after")
    def _folder_names_its_identity(self) -> Self:
        if not NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"mask set name {self.name!r} is not a valid name")
        if not _DIGEST.fullmatch(self.digest):
            raise ValueError(f"mask set digest {self.digest!r} must be 64 lowercase hex")
        folder = Path(self.folder)
        if (folder.parent.name, folder.name) != (self.name, self.digest):
            raise ValueError(
                f"mask set folder {self.folder} must end in '{self.name}/{self.digest}'"
            )
        return self


def mask_set_input(job: Job, name: str, digest: str) -> MaskSetInput:
    return MaskSetInput(name=name, digest=digest, folder=str(mask_set_folder(job, name, digest)))


# --- Object Frame ---------------------------------------------------------------------------


class ObjectFrameBounds(BaseModel):
    """An Object Frame as Meshing's bounding box, in Meshing's own convention.

    Translation is in SfM units, rotation in degrees as Meshing applies it, scale the box's
    half-extents. Converting an Object Frame into this form is the Object Frame's job.
    """

    model_config = _MODEL_CONFIG

    # Which Object Frame (and version) this came from.
    frame: str
    translation: Vector3
    rotation: Vector3
    scale: Vector3

    @field_validator("frame")
    @classmethod
    def _frame_named(cls, frame: str) -> str:
        return _not_blank(frame, "frame")

    @field_validator("translation", "rotation", "scale")
    @classmethod
    def _finite(cls, vector: Vector3) -> Vector3:
        if not all(math.isfinite(v) for v in vector):
            raise ValueError(f"{list(vector)} must be finite")
        return vector

    @field_validator("scale")
    @classmethod
    def _positive(cls, scale: Vector3) -> Vector3:
        if not all(v > 0 for v in scale):
            raise ValueError(f"scale {list(scale)} must be positive")
        return scale

    def settings(self) -> dict[str, Any]:
        out: dict[str, Any] = {"Meshing.useBoundingBox": True}
        for group, vector in (
            ("bboxTranslation", self.translation),
            ("bboxRotation", self.rotation),
            ("bboxScale", self.scale),
        ):
            for axis, value in zip("xyz", vector, strict=True):
                out[f"Meshing.boundingBox.{group}.{axis}"] = value
        return out


# --- the configuration ----------------------------------------------------------------------


class Setting(BaseModel):
    """The effective value of one parameter and where it came from."""

    model_config = _MODEL_CONFIG

    path: str
    value: Any
    source: SettingSource
    reason: str
    recipes: tuple[RecipeRef, ...] = ()
    # Lower-precedence values this one replaced, e.g. "recipe thin-structures v1: 1".
    superseded: tuple[str, ...] = ()

    @field_validator("value")
    @classmethod
    def _freeze(cls, value: Any) -> Any:
        return _frozen(value)

    @property
    def node_type(self) -> str:
        return self.path.split(".", 1)[0]

    def describe(self) -> str:
        if self.source == "recipe":
            label = ", ".join(f"{r.id} v{r.version}" for r in self.recipes)
            return f"recipe {label}: {plain_value(self.value)}"
        return f"{self.source}: {plain_value(self.value)}"


class DeferredChange(BaseModel):
    """A recipe change for a node the target stage does not run; it applies from `stage`."""

    model_config = _MODEL_CONFIG

    path: str
    value: Any
    recipes: tuple[str, ...]
    stage: Stage

    @field_validator("value")
    @classmethod
    def _freeze(cls, value: Any) -> Any:
        return _frozen(value)


class DeferredRequirement(BaseModel):
    """A recipe requirement whose consumer runs only from `stage`; it must be met there."""

    model_config = _MODEL_CONFIG

    requirement: str
    consumer: str
    stage: Stage


class PipelineConfiguration(BaseModel):
    model_config = _MODEL_CONFIG

    engine_version: str
    stage: Stage
    recipes: tuple[RecipeRef, ...]
    requires: tuple[str, ...]
    selection: str | None = None
    images: tuple[str, ...] = Field(min_length=1)
    mask_set: MaskSetInput | None = None
    object_frame: ObjectFrameBounds | None = None
    settings: tuple[Setting, ...]
    deferred: tuple[DeferredChange, ...] = ()
    deferred_requirements: tuple[DeferredRequirement, ...] = ()
    # `(node name, fingerprint)` in pipeline order, OpenMVS nodes after Meshroom's; see
    # `fingerprint.py`.
    node_fingerprints: tuple[tuple[str, str], ...]
    # The effective graph only: see `fingerprint.configuration_fingerprint`.
    fingerprint: str
    fingerprint_scheme: int = FINGERPRINT_SCHEME
    dense_engine: DenseEngine = "meshroom"
    # The OpenMVS catalogue (pinned build) its options were validated against.
    openmvs_version: str | None = None
    openmvs_settings: tuple[Setting, ...] = ()

    @model_validator(mode="after")
    def _engine_consistent(self) -> Self:
        if self.dense_engine == "openmvs":
            if self.stage not in (Stage.S3, Stage.S4):
                raise ValueError(f"OpenMVS runs S3 and S4 only, not {self.stage}")
            if self.openmvs_version is None:
                raise ValueError("an OpenMVS configuration names its OpenMVS catalogue version")
        elif self.openmvs_version is not None or self.openmvs_settings:
            raise ValueError("only an OpenMVS configuration has OpenMVS options")
        return self

    @model_validator(mode="after")
    def _fingerprints_match(self) -> Self:
        # Only records this code can recompute are checked on load, so a later scheme or a
        # retired catalogue never makes old records unreadable; `verify()` refuses those.
        if self._verification_blocker() is None:
            mismatch = self._fingerprint_mismatch()
            if mismatch:
                raise ValueError(mismatch)
        return self

    def _verification_blocker(self) -> str | None:
        if self.fingerprint_scheme != FINGERPRINT_SCHEME:
            return (
                f"its fingerprints use scheme {self.fingerprint_scheme}, this code computes "
                f"scheme {FINGERPRINT_SCHEME}; configure it again"
            )
        try:
            load_catalogue(self.engine_version)
            if self.openmvs_version is not None:
                load_openmvs_catalogue(self.openmvs_version)
        except CatalogueError as err:
            return str(err)
        return None

    def _fingerprint_mismatch(self) -> str | None:
        nodes, fingerprint = _fingerprints(
            self.stage,
            self.settings,
            self.images,
            self.mask_set,
            load_catalogue(self.engine_version),
            self.dense_engine,
            self.openmvs_settings,
            load_openmvs_catalogue(self.openmvs_version) if self.openmvs_version else None,
        )
        if self.node_fingerprints != nodes or self.fingerprint != fingerprint:
            return (
                "node_fingerprints and fingerprint do not match the configuration's nodes and "
                "settings; the record was edited or made by other code"
            )
        return None

    @property
    def verified(self) -> bool:
        """Whether this code could check the fingerprints (they matched, or loading failed)."""
        return self._verification_blocker() is None

    def verify(self) -> None:
        """Raise PipelineConfigError unless this configuration is safe to hand to the engine.

        The runner calls this before every launch: it needs fingerprints this code can
        recompute, and re-checks that the mask set folder still holds its masks.
        """
        problem = self._verification_blocker() or self._fingerprint_mismatch()
        if problem is None and self.mask_set is not None:
            problem = mask_set_problem(self.mask_set)
        if problem:
            raise PipelineConfigError(
                f"Configuration {self.fingerprint[:12]} cannot run: {problem}."
            )

    @property
    def nodes(self) -> tuple[str, ...]:
        """Every node, Meshroom's then OpenMVS's."""
        return tuple(name for name, _ in self.node_fingerprints)

    @property
    def meshroom_nodes(self) -> tuple[str, ...]:
        """The nodes of the Meshroom graph, the ones `meshroom_compute` runs."""
        return tuple(n.name for n in nodes_for(self.stage, self.dense_engine))

    @property
    def openmvs_nodes(self) -> tuple[str, ...]:
        return tuple(n.name for n in openmvs_nodes_for(self.stage, self.dense_engine))

    @property
    def openmvs_catalogue(self) -> OpenMVSCatalogue | None:
        return load_openmvs_catalogue(self.openmvs_version) if self.openmvs_version else None

    @property
    def fingerprints_by_node(self) -> dict[str, str]:
        return dict(self.node_fingerprints)

    def settings_for(self, node_type: str) -> tuple[Setting, ...]:
        return tuple(s for s in self.settings if s.node_type == node_type)


def _fingerprints(
    stage: Stage,
    settings: Sequence[Setting],
    images: Sequence[str],
    mask_set: MaskSetInput | None,
    catalogue: Catalogue,
    engine: DenseEngine = "meshroom",
    openmvs_settings: Sequence[Setting] = (),
    openmvs_catalogue: OpenMVSCatalogue | None = None,
) -> tuple[tuple[tuple[str, str], ...], str]:
    values = {s.path: s.value for s in settings}
    mask = (mask_set.folder, mask_set.digest) if mask_set else None
    nodes = node_fingerprints(stage, values, images, mask, catalogue, engine)
    if engine != "openmvs" or openmvs_catalogue is None:
        return nodes, configuration_fingerprint(stage, values, nodes, catalogue)
    openmvs_values = {s.path: s.value for s in openmvs_settings}
    nodes = nodes + openmvs_node_fingerprints(stage, openmvs_values, dict(nodes), openmvs_catalogue)
    return nodes, configuration_fingerprint(
        stage, values, nodes, catalogue, (openmvs_values, openmvs_catalogue)
    )


def configure_for_job(
    job: Job,
    stage: Stage | str,
    composed: ComposedRecipes,
    *,
    selection: str,
    overrides: Sequence[Override] = (),
    mask_set: MaskSetInput | None = None,
    object_frame: ObjectFrameBounds | None = None,
    catalogue: Catalogue | None = None,
    dense_engine: DenseEngine = "meshroom",
    openmvs_catalogue: OpenMVSCatalogue | None = None,
) -> PipelineConfiguration:
    """A configuration over the job's working copies of `selection`'s images.

    The images are the working copies at their fixed paths (`JobPaths.images_dir`), never the
    sources: those paths are part of every engine cache uid. Missing or changed working copies
    are an error; this check compares size and mtime only, so the runner rehashes before a run.
    A mask set must be one of this job's (`mask_set_input`).

    Call while holding `job.locked()`, so the selection and working copies cannot change while
    they are read. The lock is not taken here because it is not re-entrant, and the caller
    (recording an experiment) holds it across the whole operation.
    """
    job.require_lock("configure_for_job")
    chosen = load_selection(job, selection)
    copies = load_working_copies(job).copies
    missing = [i for i in chosen.included if i not in copies]
    changed = [i for i in chosen.included if i in copies and working_copy_changed(job, copies[i])]
    problems = []
    if missing:
        problems.append(f"no working copies for {missing}; prepare working copies first")
    if changed:
        problems.append(f"working copies missing or changed since they were made: {changed}")
    if mask_set is not None:
        expected = mask_set_folder(job, mask_set.name, mask_set.digest)
        if Path(mask_set.folder) != expected:
            problems.append(
                f"mask set folder {mask_set.folder} is not this job's; expected {expected}"
            )
    if problems:
        raise PipelineConfigError("Invalid pipeline configuration: " + "; ".join(problems) + ".")
    return configure_pipeline(
        stage,
        composed,
        [working_copy_path(job, i) for i in chosen.included],
        overrides=overrides,
        mask_set=mask_set,
        object_frame=object_frame,
        selection=selection,
        catalogue=catalogue,
        dense_engine=dense_engine,
        openmvs_catalogue=openmvs_catalogue,
    )


def configure_pipeline(
    stage: Stage | str,
    composed: ComposedRecipes,
    images: Sequence[Path],
    *,
    overrides: Sequence[Override] = (),
    mask_set: MaskSetInput | None = None,
    object_frame: ObjectFrameBounds | None = None,
    selection: str | None = None,
    catalogue: Catalogue | None = None,
    dense_engine: DenseEngine | str = "meshroom",
    openmvs_catalogue: OpenMVSCatalogue | None = None,
) -> PipelineConfiguration:
    """Compose and validate a configuration, or raise PipelineConfigError listing every problem.

    `images` are the exact paths the engine will read and hash, in view order.
    """
    catalogue = catalogue or load_catalogue()
    try:
        target = Stage(stage)
    except ValueError:
        raise PipelineConfigError(
            f"Unknown stage {stage!r}; the engine stages are {', '.join(Stage)} (S0 runs no "
            "engine nodes)."
        ) from None
    if dense_engine not in DENSE_ENGINES:
        raise PipelineConfigError(
            f"Unknown dense engine {dense_engine!r}; choose one of {', '.join(DENSE_ENGINES)}."
        )
    engine: DenseEngine = "openmvs" if dense_engine == "openmvs" else "meshroom"
    if engine == "openmvs" and target not in (Stage.S3, Stage.S4):
        raise PipelineConfigError(
            f"Invalid pipeline configuration: OpenMVS runs S3 and S4 only, not {target}; "
            "preview (S2) with the Meshroom dense engine."
        )
    if engine == "openmvs":
        openmvs_catalogue = openmvs_catalogue or load_openmvs_catalogue(DEFAULT_OPENMVS_VERSION)
    builder = _Builder(target, catalogue, engine, openmvs_catalogue)
    overrides, openmvs_overrides = _split_overrides(overrides, openmvs_catalogue)
    if composed.engine_version != catalogue.version:
        builder.problems.append(
            f"the recipes were composed for engine {composed.engine_version}, the catalogue is "
            f"for {catalogue.version}"
        )
    builder.check_images(images)
    builder.check_requirements(composed, mask_set, object_frame)
    if mask_set is not None:
        builder.check_mask_set(mask_set)
    builder.layer_base()
    builder.layer_recipes(composed)
    builder.layer_stage()
    if object_frame is not None:
        builder.layer_object_frame(object_frame)
    builder.layer_overrides(overrides)
    builder.layer_openmvs(openmvs_overrides)
    if builder.problems:
        raise PipelineConfigError(
            "Invalid pipeline configuration: " + "; ".join(builder.problems) + "."
        )
    image_paths = tuple(str(p) for p in images)
    settings = tuple(builder.settings.values())
    openmvs_settings = tuple(builder.openmvs_settings.values())
    nodes, fingerprint = _fingerprints(
        target,
        settings,
        image_paths,
        mask_set,
        catalogue,
        engine,
        openmvs_settings,
        openmvs_catalogue if engine == "openmvs" else None,
    )
    return PipelineConfiguration(
        engine_version=catalogue.version,
        stage=target,
        recipes=composed.recipes,
        requires=composed.requires,
        selection=selection,
        images=image_paths,
        mask_set=mask_set,
        object_frame=object_frame,
        settings=settings,
        deferred=tuple(builder.deferred),
        deferred_requirements=tuple(builder.deferred_requirements),
        node_fingerprints=nodes,
        fingerprint=fingerprint,
        dense_engine=engine,
        openmvs_version=openmvs_catalogue.version
        if engine == "openmvs" and openmvs_catalogue
        else None,
        openmvs_settings=openmvs_settings,
    )


def _split_overrides(
    overrides: Sequence[Override], openmvs_catalogue: OpenMVSCatalogue | None
) -> tuple[list[Override], list[Override]]:
    """Meshroom overrides and OpenMVS ones (their path names an OpenMVS tool)."""
    tools = set(OPENMVS_TYPES) | set(openmvs_catalogue.tools if openmvs_catalogue else ())
    meshroom, openmvs = [], []
    for override in overrides:
        (openmvs if override.path.split(".", 1)[0] in tools else meshroom).append(override)
    return meshroom, openmvs


def _wired_paths() -> dict[str, str]:
    """Type-level paths of inputs the pipeline sets, with what sets them."""
    wired: dict[str, str] = {}
    for node in PIPELINE:
        for attribute in (*node.links, *node.values):
            wired[f"{node.type}.{attribute}"] = "a link or fixed value"
    wired[f"{NODES[VIEWPOINTS[0]].type}.{VIEWPOINTS[1]}"] = "the configuration's images"
    wired[f"{NODES[MASKS_FOLDERS[0]].type}.{MASKS_FOLDERS[1]}"] = "the configuration's mask set"
    return wired


_WIRED = _wired_paths()


class _Builder:
    def __init__(
        self,
        stage: Stage,
        catalogue: Catalogue,
        engine: DenseEngine = "meshroom",
        openmvs_catalogue: OpenMVSCatalogue | None = None,
    ) -> None:
        self.stage = stage
        self.catalogue = catalogue
        self.engine = engine
        self.openmvs_catalogue = openmvs_catalogue
        self.node_names = {n.name for n in nodes_for(stage, engine)}
        self.in_graph = {n.type for n in nodes_for(stage, engine)}
        self.openmvs_in_graph = {n.type for n in openmvs_nodes_for(stage, engine)}
        self.settings: dict[str, Setting] = {}
        self.openmvs_settings: dict[str, Setting] = {}
        self.deferred: list[DeferredChange] = []
        self.deferred_requirements: list[DeferredRequirement] = []
        self.problems: list[str] = []
        self.frame_paths: set[str] = set()

    def put(self, setting: Setting) -> None:
        previous = self.settings.get(setting.path)
        if previous is not None:
            setting = setting.model_copy(
                update={"superseded": (*previous.superseded, previous.describe())}
            )
        self.settings[setting.path] = setting

    def validate(self, path: str, value: Any, *, allow_out_of_range: bool = False) -> Any:
        """The catalogue-normalised value; non-exclusive choices sorted, as the engine hashes."""
        normalised = self.catalogue.validate(
            path, plain_value(value), allow_out_of_range=allow_out_of_range
        )
        info = self.catalogue.parameter(path)
        if info.kind == "ChoiceParam" and not info.exclusive:
            normalised = sorted(normalised, key=str)
        return _frozen(normalised)

    def current(self, path: str) -> Any:
        setting = self.settings.get(path)
        return setting.value if setting else self.catalogue.parameter(path).default

    def check_images(self, images: Sequence[Path]) -> None:
        if not images:
            self.problems.append("a configuration needs at least one image")
        seen: set[str] = set()
        for image in images:
            text = str(image)
            if text in seen:
                self.problems.append(f"image {text} is given more than once")
            seen.add(text)
            problem = _fixed_path_problem(Path(image), "image", file=True)
            if problem:
                self.problems.append(problem)

    def check_mask_set(self, mask_set: MaskSetInput) -> None:
        consumer = NODES[MASKS_FOLDERS[0]].type
        if MASKS_FOLDERS[0] not in self.node_names:
            self.problems.append(
                f"mask set '{mask_set.name}' feeds {consumer}, which runs from "
                f"{first_stage_with(consumer)}; target {self.stage} does not use it"
            )
        problem = mask_set_problem(mask_set)
        if problem:
            self.problems.append(problem)

    def check_requirements(
        self,
        composed: ComposedRecipes,
        mask_set: MaskSetInput | None,
        object_frame: ObjectFrameBounds | None,
    ) -> None:
        provided = {"object-frame": object_frame is not None, "mask-set": mask_set is not None}
        recipes = ", ".join(f"'{r.id}'" for r in composed.recipes) or "none"
        for requirement in composed.requires:
            if requirement not in provided:
                self.problems.append(f"requirement '{requirement}' is not supported")
                continue
            consumer_name = _REQUIREMENT_CONSUMERS[requirement]
            consumer = NODES[consumer_name].type
            if consumer_name not in self.node_names:
                # An input supplied without its consumer is reported by check_mask_set or
                # layer_object_frame.
                if not provided[requirement]:
                    self.deferred_requirements.append(
                        DeferredRequirement(
                            requirement=requirement,
                            consumer=consumer,
                            stage=first_stage_with(consumer),
                        )
                    )
            elif not provided[requirement]:
                self.problems.append(
                    f"the recipes ({recipes}) require '{requirement}' "
                    f"({RECIPE_REQUIREMENTS[requirement].rstrip('.')}), but none was given; "
                    f"{consumer} uses it from {first_stage_with(consumer)}"
                )

    def layer_base(self) -> None:
        for path, value in BASE_SETTINGS.items():
            if path.split(".", 1)[0] in self.in_graph:
                self.put(
                    Setting(
                        path=path,
                        value=self.validate(path, value),
                        source="pipeline",
                        reason="Project default for every configuration.",
                    )
                )

    def layer_recipes(self, composed: ComposedRecipes) -> None:
        for change in composed.changes:
            node_type = change.path.split(".", 1)[0]
            recipe_ids = tuple(s.recipe for s in change.sources)
            problem = self._unsettable(change.path, node_type)
            if problem:
                self.problems.append(f"recipes {list(recipe_ids)}: {problem}")
                continue
            try:
                value = self.validate(
                    change.path, change.value, allow_out_of_range=change.allow_out_of_range
                )
            except CatalogueError as err:
                self.problems.append(f"recipes {list(recipe_ids)}: {str(err).rstrip('.')}")
                continue
            if node_type not in self.in_graph:
                self.deferred.append(
                    DeferredChange(
                        path=change.path,
                        value=value,
                        recipes=recipe_ids,
                        stage=first_stage_with(node_type),
                    )
                )
                continue
            refs = {(s.recipe, s.version) for s in change.sources}
            self.put(
                Setting(
                    path=change.path,
                    value=value,
                    source="recipe",
                    reason=" | ".join(f"{s.recipe}: {s.reason.strip()}" for s in change.sources),
                    recipes=tuple(RecipeRef(id=i, version=v) for i, v in sorted(refs)),
                )
            )

    def layer_stage(self) -> None:
        for path, bound in STAGE_SETTINGS.get(self.stage, {}).items():
            current = self.current(path)
            coarsest = bound.coarsest(current)
            if coarsest != current:
                self.put(
                    Setting(
                        path=path,
                        value=self.validate(path, coarsest),
                        source="stage",
                        reason=f"{self.stage} ({self.stage.title}) runs no finer than "
                        f"{bound.value}.",
                    )
                )

    def layer_object_frame(self, frame: ObjectFrameBounds) -> None:
        if self.engine == "openmvs":
            self.problems.append(
                f"object frame '{frame.frame}' bounds Meshroom's Meshing, which an OpenMVS run "
                "does not use; leave it out, or use the Meshroom dense engine"
            )
            return
        if BOUNDING_BOX_NODE not in self.node_names:
            self.problems.append(
                f"object frame '{frame.frame}' bounds Meshing, which runs from "
                f"{first_stage_with('Meshing')}; target {self.stage} does not use it"
            )
            return
        for path, value in frame.settings().items():
            self.frame_paths.add(path)
            self.put(
                Setting(
                    # Ranges are UI hints, and a scene's box is not chosen in a UI.
                    path=path,
                    value=self.validate(path, value, allow_out_of_range=True),
                    source="object-frame",
                    reason=f"Bounds meshing to object frame '{frame.frame}'.",
                )
            )

    def layer_overrides(self, overrides: Sequence[Override]) -> None:
        counts: dict[str, int] = {}
        for override in overrides:
            counts[override.path] = counts.get(override.path, 0) + 1
        for path in sorted(p for p, n in counts.items() if n > 1):
            self.problems.append(f"override '{path}' is given more than once")
        bounds = STAGE_SETTINGS.get(self.stage, {})
        for override in overrides:
            node_type = override.path.split(".", 1)[0]
            problem = self._unsettable(override.path, node_type)
            if problem is None and node_type not in self.in_graph and self.engine == "openmvs":
                problem = (
                    f"'{override.path}' is a Meshroom {node_type} parameter; with the OpenMVS "
                    "dense engine Meshroom's dense nodes do not run"
                )
            if problem is None and node_type not in self.in_graph:
                problem = (
                    f"'{override.path}' is a {node_type} parameter; {node_type} runs from "
                    f"{first_stage_with(node_type)}, not in a {self.stage} graph"
                )
            if problem is None and override.path in self.frame_paths:
                problem = f"'{override.path}' is set by the object frame; adjust the frame instead"
            if problem:
                self.problems.append(problem)
                continue
            try:
                value = self.validate(
                    override.path, override.value, allow_out_of_range=override.allow_out_of_range
                )
            except CatalogueError as err:
                self.problems.append(str(err).rstrip("."))
                continue
            bound = bounds.get(override.path)
            if bound is not None and not bound.allows(value):
                self.problems.append(
                    f"'{override.path}' = {value} is finer than a {self.stage} "
                    f"({self.stage.title}) allows: it must be {bound.value} or "
                    f"{bound.coarser}; target S3 for full resolution"
                )
                continue
            self.put(
                Setting(path=override.path, value=value, source="override", reason=override.reason)
            )

    def layer_openmvs(self, overrides: Sequence[Override]) -> None:
        if self.engine == "openmvs" and self.openmvs_catalogue is not None:
            for path, value in OPENMVS_BASE_SETTINGS.items():
                if path.split(".", 1)[0] in self.openmvs_in_graph:
                    self.openmvs_settings[path] = Setting(
                        path=path,
                        value=self.openmvs_catalogue.validate(path, value),
                        source="pipeline",
                        reason="Project default for every OpenMVS run.",
                    )
        counts: dict[str, int] = {}
        for override in overrides:
            counts[override.path] = counts.get(override.path, 0) + 1
        for path in sorted(p for p, n in counts.items() if n > 1):
            self.problems.append(f"override '{path}' is given more than once")
        for override in overrides:
            tool = override.path.split(".", 1)[0]
            if self.engine != "openmvs" or self.openmvs_catalogue is None:
                self.problems.append(
                    f"'{override.path}' is an OpenMVS option; it needs the OpenMVS dense engine "
                    "(dense_engine 'openmvs', S3 or S4)"
                )
                continue
            if tool not in OPENMVS_TYPES:
                self.problems.append(
                    f"'{override.path}': {tool} is not one of the OpenMVS steps; settable tools "
                    f"are {', '.join(sorted(OPENMVS_TYPES - {'OpenMVSExport'}))}"
                )
                continue
            if tool not in self.openmvs_in_graph:
                self.problems.append(
                    f"'{override.path}' is a {tool} option; {tool} runs from S4, not in a "
                    f"{self.stage} graph"
                )
                continue
            try:
                value = self.openmvs_catalogue.validate(override.path, override.value)
            except CatalogueError as err:
                self.problems.append(str(err).rstrip("."))
                continue
            previous = self.openmvs_settings.get(override.path)
            self.openmvs_settings[override.path] = Setting(
                path=override.path,
                value=value,
                source="override",
                reason=override.reason,
                superseded=(previous.describe(),) if previous else (),
            )

    def _unsettable(self, path: str, node_type: str) -> str | None:
        if node_type not in SETTABLE_TYPES:
            if node_type == "ConvertSfMFormat":
                return f"'{path}' is fixed by the pipeline (the sparse result converts)"
            return (
                f"'{path}': {node_type} is not part of the pipeline; settable nodes are "
                f"{', '.join(SETTABLE_TYPES)}"
            )
        if path in _WIRED:
            return f"'{path}' is fixed by the pipeline ({_WIRED[path]})"
        return None


def _fixed_path_problem(path: Path, what: str, *, file: bool) -> str | None:
    if not path.is_absolute():
        return f"{what} {path} must be an absolute path"
    if ".." in path.parts:
        return f"{what} {path} is not a canonical path (it contains '..'); give its real path"
    if not path.exists():
        return f"{what} {path} does not exist"
    if path.resolve() != path:
        # The engine hashes the path string, so a link would tie the cache to the link.
        return f"{what} {path} is or passes through a symlink; give its real path"
    if file and not path.is_file():
        return f"{what} {path} is not a file"
    if not file and not path.is_dir():
        return f"{what} {path} is not a folder"
    return None


def invalidated_nodes(
    parent: PipelineConfiguration, child: PipelineConfiguration
) -> tuple[str, ...]:
    """Nodes of `child` that the engine cannot reuse from `parent`'s run, in pipeline order."""
    before = parent.fingerprints_by_node
    return tuple(name for name, fp in child.node_fingerprints if before.get(name) != fp)


def invalidated_stages(
    parent: PipelineConfiguration, child: PipelineConfiguration
) -> tuple[Stage, ...]:
    """Stages of `child` with work to re-run, given `parent`'s run is in the cache."""
    stages = {stage_of(name, child.stage) for name in invalidated_nodes(parent, child)}
    return tuple(s for s in Stage if s in stages)
