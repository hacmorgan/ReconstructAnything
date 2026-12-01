"""The Object Frame: an oriented box around the object, from the sparse reconstruction (spec 3.5.1).

- `derive`: centre, floor, clusters and box from sparse points and solved cameras (pure).
- `store`: versions on the Job, adjustments in object-relative terms, acceptance, proposals.
- `sheet`: the one annotated render sheet a proposal shows.
- `meshing`: the frame as Meshing's bounding box.

Frame axes follow the view framing (`views.OrientedBox`): `x` out of the front face, `z` up
the floor normal, `y = z × x`. Faces are named as seen from the front: right is `+y`.
"""

from .dense_check import FaceCheck, FrameCheck, check_frame
from .derive import adjust_geometry, converge, derive_object_frame, fit_floor, voxel_components
from .meshing import euler_yxz_degrees, meshing_bounds, rotation_from_euler_yxz
from .model import (
    FACES,
    REGION_KIND,
    Adjustment,
    CameraRays,
    Cluster,
    Convergence,
    FaceAdjustment,
    FloorPlane,
    FrameGeometry,
    FrameParams,
    IncludeNeighbour,
    Neighbour,
    Note,
    ObjectFrame,
    ObjectFrameError,
    ReachFloor,
    SfmIdentity,
    Target,
    and_list,
    frame_version_from_name,
)
from .sheet import SHEET_VIEW_SET, context_frame, object_frame_sheet, point_roles
from .store import (
    ACCEPTED_ACTION,
    OBJECT_FRAMES,
    ObjectFrameProposal,
    accept_object_frame,
    accepted_frame_for,
    accepted_object_frame,
    adjust_object_frame,
    propose_grown_frame,
    propose_object_frame,
    record_object_frame,
)

__all__ = [
    "ACCEPTED_ACTION",
    "FACES",
    "OBJECT_FRAMES",
    "REGION_KIND",
    "SHEET_VIEW_SET",
    "Adjustment",
    "CameraRays",
    "Cluster",
    "Convergence",
    "FaceAdjustment",
    "FaceCheck",
    "FloorPlane",
    "FrameCheck",
    "FrameGeometry",
    "FrameParams",
    "IncludeNeighbour",
    "Neighbour",
    "Note",
    "ObjectFrame",
    "ObjectFrameError",
    "ObjectFrameProposal",
    "ReachFloor",
    "SfmIdentity",
    "Target",
    "accept_object_frame",
    "accepted_frame_for",
    "accepted_object_frame",
    "adjust_geometry",
    "adjust_object_frame",
    "and_list",
    "check_frame",
    "context_frame",
    "converge",
    "derive_object_frame",
    "euler_yxz_degrees",
    "fit_floor",
    "frame_version_from_name",
    "meshing_bounds",
    "object_frame_sheet",
    "point_roles",
    "propose_grown_frame",
    "propose_object_frame",
    "record_object_frame",
    "rotation_from_euler_yxz",
    "voxel_components",
]
