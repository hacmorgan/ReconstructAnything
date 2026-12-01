# Object Frame: loose parts and a dense-cloud check

Status: approved by the user, 2026-12-01. A small change to spec 3.5.1.

## Intent

On the euphonium job, the Object Frame box stops at z = 0.392 but the instrument reaches 0.443.
Meshroom's Meshing is bounded by the box, so it never meshes the top of the bow. Deliverables are
cut to the box too, so the top would be lost from any engine's result.

The cause: the box covers one connected cluster of sparse points. The shiny bow breaks the sparse
cloud, and its top survives as a 22-point fragment 3.1 voxel links above the main cluster. That is
below the 30-point cluster minimum, so derivation drops it silently, with no note to the agent.
Reflective and thin parts will do this on other objects too. Even with the fragment, the sparse
cloud stops at 0.432, short of the true top.

## Goals

- Derivation takes in small fragments that are evidently part of the object (A).
- After a dense run, the tool checks the box against the dense cloud and proposes a larger frame
  when the cloud runs out through a face (B). This catches surfaces with no sparse points at all.
- The agent always hears about either, and decides.

## Non-goals

- Shrinking boxes from dense evidence.
- Changing the frame without the agent's acceptance.
- Re-running anything automatically.

## Anti-goals

- A box that swallows neighbouring objects or floor clutter.
- A frame that changes silently between versions.

## Approaches

- A alone: cheap, at derivation time, but limited to what the sparse cloud saw (about 0.46 here).
- B alone: sees the true extent (about 0.48 here), but only after a dense run, costing one more
  Meshing run for Meshroom.
- Both, chosen by the user (2026-11-30): A fixes the common case early; B is the backstop.

## A: loose parts during derivation

A cluster smaller than the cluster minimum joins the object's own points when all hold:

- it has at least the existing `aim_points` (5) points;
- at least the existing `support_share` (0.8) of its points lie within the object's footprint
  (in plan view), grown by one link;
- it touches or overlaps the object's padded box.

Joined points shape the box like the object's own points, with the same trimming and padding.
The frame records the loose parts it took in (count, points, extent) and adds a note, such as
"took in 1 small fragment at the top face (22 points): a shiny or thin part?". Frame documents
written before this change still load. This mirrors the existing rule for supports below the
object.

## B: the dense-cloud check

When evidence is collected for a dense run, the tool compares the run's dense cloud with the frame
the run was bounded by:

- Meshroom: the tool's fused cloud; OpenMVS: its dense cloud.
- For each face except the floor face, count the cloud's points just beyond the face and within
  the box's extent along the other two axes.
- When a face has a real share of points beyond it, the tool computes a grown box: that face
  moved out to the 99.9th percentile of those points, plus the usual padding.
- It records the grown box as a new proposed frame version through the existing versioning, and
  the evidence and the tool's reply say which faces it would move and by how much. The agent
  accepts or adjusts it with the existing tools; nothing is accepted automatically.
- A run that was not bounded (OpenMVS without a crop) is still checked, because deliverables are
  cut to the frame.

## Test scenarios

- A: a synthetic sparse cloud with a main cluster and a 20-point fragment above it, inside the
  footprint and touching the padded box: the box reaches the fragment and a note is recorded.
- A: the same fragment offset outside the footprint (a neighbour's clutter): it is not taken in.
- A: a fragment far above the box: not taken in.
- A: an old frame document without loose parts loads.
- B: a synthetic dense cloud running 20% beyond the top face: a grown frame version is proposed,
  only the top face moves, and the evidence reply names it.
- B: a cloud wholly inside the box, or a floor-band beyond the bottom face: no proposal.
- On the euphonium job's sparse data, read-only: A gives a top of about 0.46.

## My calls (for the user to check)

- B proposes a new frame version; it never accepts one.
- B skips the floor face; the floor model already sets the bottom.
- "A real share" for B is 2% of the points within one box-depth band inside that face, and at
  least 50 points; the builder may tune it on synthetic data, and the value is recorded in the
  proposal.
- B runs during evidence collection, with no new tool.

## Left to the builder

Where the check lives, the exact band widths, the note wording, and the test fixtures.
