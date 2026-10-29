import base64
import io
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from mcp_client import McpClient, images_of, parsed, text_of
from PIL import Image
from runs import ENGINE_UID
from synthetic_scene import synthetic_scene
from synthetic_solve import write_sfm

from reconstruct_anything.capture.segmenter import DeviceGrant, SegmenterChoice, SegmenterInfo
from reconstruct_anything.evaluation.object_frame import (
    CameraRays,
    ObjectFrame,
    SfmIdentity,
    accept_object_frame,
    derive_object_frame,
    record_object_frame,
)
from reconstruct_anything.evaluation.outputs import SFM_JSON_NODE
from reconstruct_anything.experiments import get_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server, tools_capture

SFM_NODE = "ConvertSfMFormat"


def _job(jobs_root: Path, job_id: str) -> Job:
    return Job.open(jobs_root, job_id)


def _actions(job: Job) -> list[tuple[str, str, str]]:
    return [(e.action, e.actor, e.reason) for e in job.ledger.entries()]


def test_inspect_capture_reports_findings_and_records_nothing_new_for_the_same_photos(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    before = len(_job(jobs_root, job_id).ledger.entries())

    report = client.ok("inspect_capture", job_id=job_id, reason="what is in the capture?")

    assert report["inspection_version"] == 1
    assert report["images"] == 4
    assert report["image_ids"] == ["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg", "IMG_3.jpg"]
    assert {"findings", "attention", "lens_groups", "scene_traits"} <= set(report)
    assert "thin-structures" in report["scene_traits"]
    assert len(_job(jobs_root, job_id).ledger.entries()) == before


def test_sampling_returns_one_image_and_reports_the_budget(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    result = client.call(
        "sample_images", job_id=job_id, image_ids=["IMG_1.jpg"], reason="check exposure"
    )

    assert not result.is_error
    (image,) = images_of(result)
    assert image.mime_type == "image/jpeg"
    with Image.open(io.BytesIO(base64.b64decode(image.data))) as shown:
        assert shown.size == (64, 48)
    details = parsed(text_of(result))
    assert details["shows"] == ["IMG_1.jpg"]
    assert (details["images_used"], details["image_budget"], details["images_remaining"]) == (
        1,
        3,
        2,
    )
    assert details["over_budget"] is False
    assert _actions(_job(jobs_root, job_id))[-1] == ("usage.recorded", "server", "check exposure")


def test_a_contact_sheet_is_one_image_and_an_exhausted_budget_is_reported_not_enforced(
    client: McpClient, make_job
) -> None:
    job_id = make_job(image_budget=1)
    ids = ["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"]

    first = client.call("sample_images", job_id=job_id, image_ids=ids, reason="overview")
    second = client.call("sample_images", job_id=job_id, image_ids=ids[:2], reason="again")

    assert len(images_of(first)) == 1 and len(images_of(second)) == 1
    assert parsed(text_of(first))["kind"] == "contact sheet"
    over = parsed(text_of(second))
    assert (over["images_used"], over["images_remaining"], over["over_budget"]) == (2, -1, True)


def test_sampling_an_unknown_image_names_the_problem(client: McpClient, job_id: str) -> None:
    text = client.error("sample_images", job_id=job_id, image_ids=["IMG_9.jpg"], reason="r")

    assert "images not in the image set: ['IMG_9.jpg']" in text


def test_scene_assessment_is_recorded_with_its_reason_and_checked_against_the_evidence(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    claim = {
        "trait": "thin-structures",
        "confidence": "medium",
        "rationale": "the stripes are two pixels wide",
        "images": ["IMG_0.jpg"],
    }
    recorded = client.ok(
        "record_scene_assessment",
        job_id=job_id,
        traits=[claim],
        doubts=["are the stripes painted or raised?"],
        reason="first look at the contact sheet",
    )

    assert recorded["version"] == 1 and recorded["traits"] == {"thin-structures": "medium"}
    assert _actions(_job(jobs_root, job_id))[-1] == (
        "scene_assessment.recorded",
        "agent",
        "first look at the contact sheet",
    )
    unknown_trait = client.error(
        "record_scene_assessment",
        job_id=job_id,
        traits=[{**claim, "trait": "shiny"}],
        reason="r",
    )
    assert "unknown scene trait 'shiny'" in unknown_trait and "reflective" in unknown_trait
    bad_image = client.error(
        "record_scene_assessment",
        job_id=job_id,
        traits=[{**claim, "images": ["IMG_00.jpg"]}],
        reason="r",
    )
    assert "did you mean" in bad_image and "IMG_0.jpg" in bad_image


def test_create_selection_records_exclusions_with_reasons(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    created = client.ok(
        "create_selection",
        job_id=job_id,
        name="sharp",
        exclude={"IMG_3.jpg": "blurred"},
        reason="drop the blurred photo",
    )

    assert created == {"selection": "sharp", "included": 3, "excluded": {"IMG_3.jpg": "blurred"}}
    assert _actions(_job(jobs_root, job_id))[-1] == (
        "selection.created",
        "agent",
        "drop the blurred photo",
    )
    assert "must be 1-64 lowercase" in client.error(
        "create_selection", job_id=job_id, name="Sharp Ones", reason="r"
    )
    assert "images not in the image set" in client.error(
        "create_selection", job_id=job_id, name="other", include=["IMG_7.jpg"], reason="r"
    )


# --- mask sets ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scene():
    return synthetic_scene(cameras=6)


def _solve_in_cache(job: Job, scene, tmp_path: Path, folder: Path | None = None) -> Path:
    """A solve's sfm.json in the job cache: in `folder`, or a folder no configuration uses."""
    folder = folder or job.paths.cache_dir / SFM_NODE / ("c" * 40)
    sfm_json = folder / "sfm.json"
    sfm_json.parent.mkdir(parents=True)
    write_sfm(sfm_json, scene.cameras, scene.points, tmp_path / "solve-photos")
    return sfm_json


def _frame(job: Job, scene, sfm_json: Path, *, accept: bool = True) -> ObjectFrame:
    frame = record_object_frame(
        job,
        derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras)),
        sfm=SfmIdentity.of_file(sfm_json),
        derived_from="a synthetic solve",
        actor="agent",
        reason="test",
    )
    if accept:
        accept_object_frame(job, frame.version, reason="test")
    return frame


def test_a_mask_set_needs_an_accepted_frame_or_a_named_one(
    client: McpClient, job_id: str, jobs_root: Path, scene, tmp_path: Path
) -> None:
    text = client.error("create_mask_set", job_id=job_id, name="m", reason="r")
    assert "no object frame has been accepted" in text and "recorded object frames: none" in text

    job = _job(jobs_root, job_id)
    _frame(job, scene, _solve_in_cache(job, scene, tmp_path), accept=False)
    text = client.error("create_mask_set", job_id=job_id, name="m", frame_version=4, reason="r")
    assert "no object frame 4; recorded object frames: 1" in text


def _s2_solve_folder(services: Services, job: Job) -> Path:
    """Where an S2 configuration of the job's images finds its solve."""
    configuration = services.experiments.configure(job, "S2")
    return services.experiments.node_folders(job, configuration)[SFM_JSON_NODE]


def test_create_mask_set_projects_the_frame_and_shows_a_spot_check(
    make_services, make_job, jobs_root: Path, scene, tmp_path: Path
) -> None:
    services = make_services(uid_length=ENGINE_UID)
    client = McpClient(build_server(services))
    job_id = make_job(image_budget=3)
    job = _job(jobs_root, job_id)
    frame = _frame(
        job, scene, _solve_in_cache(job, scene, tmp_path, _s2_solve_folder(services, job))
    )

    result = client.call(
        "create_mask_set",
        job_id=job_id,
        name="coarse",
        spot_check_views=2,
        reason="keep the background out of the dense stage",
    )

    assert not result.is_error, text_of(result)
    details = parsed(text_of(result))
    mask_set = details["mask_set"]
    assert (mask_set["version"], mask_set["method"], mask_set["frame_version"]) == (
        1,
        "projection",
        frame.version,
    )
    assert mask_set["views"] == 6 and 0 < mask_set["coverage"]["mean"] < 1
    assert len(details["shows"]) == 2 and len(images_of(result)) == 1
    assert (details["images_used"], details["images_remaining"]) == (1, 2)
    assert "mask_set=1" in details["use"]
    actions = _actions(_job(jobs_root, job_id))
    assert ("mask_set.created", "agent", "keep the background out of the dense stage") in actions
    assert actions[-1][0] == "usage.recorded"

    proposed = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        mask_set=1,
        change="mask the background",
        expectation="no floor in the dense cloud",
        reason="use the masks",
    )
    configuration = get_experiment(
        _job(jobs_root, job_id), proposed["experiment"]
    ).record.configuration
    assert configuration.mask_set is not None
    assert (configuration.mask_set.name, configuration.mask_set.digest) == (
        "coarse",
        mask_set["digest"],
    )
    assert proposed["mask_set"] == "coarse"


def test_a_mask_set_from_another_solve_is_refused(
    client: McpClient, job_id: str, jobs_root: Path, scene, tmp_path: Path
) -> None:
    job = _job(jobs_root, job_id)
    _frame(job, scene, _solve_in_cache(job, scene, tmp_path))
    client.ok("create_mask_set", job_id=job_id, name="other", reason="r", spot_check_views=1)
    before = len(_job(jobs_root, job_id).ledger.entries())

    text = client.error(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        mask_set=1,
        change="mask",
        expectation="no floor",
        reason="r",
    )

    assert "mask set 1 ('other') was projected through the SfM output" in text
    assert f"{SFM_NODE}/{'c' * 40}" in text
    assert "Make a mask set from a frame of this solve" in text
    assert len(_job(jobs_root, job_id).ledger.entries()) == before


def test_a_failed_spot_check_still_reports_the_recorded_mask_set(
    client: McpClient, job_id: str, jobs_root: Path, scene, tmp_path: Path, monkeypatch
) -> None:
    job = _job(jobs_root, job_id)
    _frame(job, scene, _solve_in_cache(job, scene, tmp_path))

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tools_capture, "mask_set_spot_check", broken)
    result = client.call("create_mask_set", job_id=job_id, name="coarse", reason="r")

    assert not result.is_error and images_of(result) == []
    details = parsed(text_of(result))
    assert details["mask_set"]["version"] == 1
    assert "disk full" in details["spot_check"]


def test_refined_masks_use_the_servers_segmenter_or_say_there_is_none(
    client: McpClient, services: Services, job_id: str, jobs_root: Path, scene, tmp_path: Path
) -> None:
    job = _job(jobs_root, job_id)
    _frame(job, scene, _solve_in_cache(job, scene, tmp_path))
    text = client.error("create_mask_set", job_id=job_id, name="r", method="refined", reason="r")
    assert "none is installed" in text and "'projection'" in text

    class Whole:
        """Segments every photo as all object."""

        info = SegmenterInfo(method="fake", model="whole", device="cpu", device_reason="test")

        def segment(self, image: np.ndarray, prompts) -> list[np.ndarray]:
            return [np.ones((1, *image.shape[:2]), dtype=bool) for _ in prompts]

        def close(self) -> None:
            pass

    asked: list[str] = []

    def factory(device):
        asked.append(device)

        def build(grant: DeviceGrant) -> Whole:
            return Whole()

        return SegmenterChoice(build=build, vram_bytes=0, device=device)

    with_segmenter = McpClient(build_server(replace(services, segmenter=factory)))
    refined = with_segmenter.ok(
        "create_mask_set",
        job_id=job_id,
        name="refined",
        method="refined",
        device="cpu",
        reason="tighter masks",
    )

    assert asked == ["cpu"]
    assert refined["mask_set"]["method"] == "refined"
    assert refined["mask_set"]["segmenter"]["model"] == "whole"


def test_inspect_capture_ledgers_what_it_remakes_with_its_reason(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    job = _job(jobs_root, job_id)
    (job.paths.images_dir / "IMG_2.jpg").unlink()

    client.ok("inspect_capture", job_id=job_id, reason="a working copy went missing")

    assert _actions(_job(jobs_root, job_id))[-1] == (
        "working_copies.prepared",
        "agent",
        "a working copy went missing",
    )
