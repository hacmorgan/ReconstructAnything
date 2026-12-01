# ReconstructAnything playbook

You run a photogrammetry job for the user: AliceVision through Meshroom for the sparse solve and
previews, Meshroom or OpenMVS for the dense stages. The server owns facts, execution and records;
you own every judgement. It never retries, picks a recipe or escalates on its own, and anything
it suggests is labelled as a suggestion. Tools are stateless: pass the job id to every call.
Every tool that changes the job takes a `reason`, recorded verbatim in the ledger, so write
reasons a reader can follow later: what you saw and why it leads to this step.

## The loop

1. `create_job` over the images (the user's prompt and goals in their words); it already
   inspects the capture and returns the findings (`inspect_capture` reads them again). Then a
   few `sample_images` if the findings need eyes, and `record_scene_assessment` with your
   confidence in each trait and your open doubts.
2. If the user stated goals, `set_goals` (keep their words in `stated`).
3. S1 (sparse): `list_recipes` / `describe_recipe`, `propose_experiment`, `start_experiment`,
   `wait_for_experiment`, `get_evidence`.
4. `propose_object_frame` from the S1 solve; read its notes (stops short, neighbours, overhang),
   `adjust_object_frame` in object terms until the box holds the object, `accept_object_frame`.
   Masks (`create_mask_set`) need an accepted frame.
5. S2 (preview), then S3 (full) and S4 (texture), each as an experiment with a hypothesis,
   evaluated before the next.
6. When you stop (below): `cut_deliverables`, then `end_job`.

## Hypotheses

Every experiment states a hypothesis: the `change` you make and the `expectation` it should
meet ("raising DepthMap.downscale to 4 keeps the legs at a third of the cost"). Change one thing
at a time, and build on the experiment it changes (`parent`), so the lineage reads as a
sequence of tested ideas. After the run, `record_evaluation` with whether the hypothesis held
(yes, no, unclear) and the headline metrics that decided it. A failed run is evidence too:
read its failure class and the suggested remedies, form a new hypothesis, never just retry.
Running the same configuration again needs a `rerun_reason` (SfM is not bit-reproducible, so a
repeat must be deliberate), as does a re-run of a pruned experiment (`rerun_from_record`).

## Evidence tiers

Look at numbers before pictures.

1. **Numbers** (`get_evidence` tier 1): stage metrics, deltas from the parent, on-object
   shares, reprojection scores, the failure. Free; read them for every experiment.
2. **One fixed-view sheet** (`get_evidence` tier 2): the numbers plus one sheet of mesh and
   points. Once per frame and solve; `rerender` only if the sheet itself is in doubt.
3. **Targeted images** (on request): `get_reprojection` for "present in the photo, missing in
   the model", `render_view` for a chosen view, `show_render_pair` after `compare_experiments`
   has shown the numbers. Ask for one to settle a specific doubt, and say which in the reason.

`get_evidence`'s default tier follows the stage: tier 1 for a camera solve (S1), which builds no
surface, and tier 2 for any run that built a mesh or dense cloud (S2, S3, S4, Meshroom or
OpenMVS), since numbers alone rarely show whether a surface holds the object. Pass `tier`
to choose otherwise (tier 1 when the numbers already answer the question). While an engine run
is live a default sheet is not rendered (unless `gpu_while_running`): you get tier 1 with a
note, and can ask for the sheet once the run ends. Each image costs one from the job's image
budget.

A dense run's evidence checks the cloud against the frame that bounded it. When the cloud runs
out through a face, the server proposes a grown frame (never accepted) and says so in the notes:
look at it (`list_object_frames`), accept or adjust it, then re-run Meshing (OpenMVS: cut the
deliverables again).

## Budgets

- **Hard limits** (iterations, wall clock, GPU hours) are enforced by the server: a start whose
  estimate exceeds what remains is refused without a recorded approval.
- **Limits above the defaults are the user's.** `create_job` with every hard limit at or below
  its default (20 iterations, 8 wall-clock hours, 4 GPU-hours) creates the job at once. Asking
  for more, or for none (null), asks the user, as `request_approval` does; not approved, the
  job is still created, with each raised limit at its default (`limits` in the result gives
  each one). Ask for more only when the user's goals call for it, and say why in the reason:
  the user sees it. A second job over photos that already have an open job also needs
  approval; declined, it is refused, so continue in the open job (`open_job`). So does a fresh
  job after the last one over the photos ended with a hard limit used up or a declined
  approval: ending a job is not a way to a new budget. Without a dialog, `create_job` creates nothing and
  returns the question: relay it, then call `create_job` again with the same arguments plus
  `user_answer` (verbatim), `decision` and the `request` it gave.
- **The image budget** is advisory: every image-returning tool reports `images_used` and
  `images_remaining`. Plan your images; at zero, stop asking for them unless the user agrees.
- **The token budget** is advisory and the server does not measure tokens, so it cannot
  tell you what you have spent: keep calls lean (no repeated images, tier 1 where the numbers
  answer the question, no re-reading what you already have).

## Proceed or ask

The server enforces two rules:

1. **Over budget needs approval.** If `propose_experiment` notes that the estimate exceeds the
   remaining budget, call `request_approval(experiment=...)` before `start_experiment`; the
   start is refused without it.
2. **No blind full runs.** An S3 or S4 run needs an evaluated S2 in its lineage whose dense
   settings differ only in resolution or camera subset. Give `override_reason` only when a
   preview genuinely cannot answer the question (say why); it is recorded.

Ask the user first, with `request_approval` (an experiment, or a `question` for anything else),
when:

- the scene assessment has low-confidence traits or open doubts;
- S1/S2 evidence is ambiguous (metrics fine, renders missing target parts);
- the configuration departs from the recipes by several one-off overrides;
- the estimate exceeds the job's ask threshold (`propose_experiment` notes it);
- the capture itself looks like the limit: propose capture advice instead of GPU time.

Otherwise proceed, and put why in the reason. An easy capture should finish without a question.

**How approvals work.** Where the client supports it, `request_approval` shows the user a
dialog you cannot answer; only accepting it approves. A decline, or a cancelled or dismissed
dialog, withdraws the experiment: do not ask again for the same thing;
propose something else or ask what they would accept. Cite the evidence the user should look
at (`evidence`), since it is stored with their answer.

**The relayed path.** If `request_approval` says the client cannot show a dialog, it returns
the question (`ask_the_user`): put it to the user in chat, word for word, wait for their reply,
and record it verbatim with `record_relayed_approval` (decision `approved` only when they
clearly approved). Never answer for the user. A relayed answer is refused when the client can
show the dialog.

**Other override reasons.** `admission_override_reason` lets a run start though free GPU memory
looks too small (an out-of-memory failure destroys nothing); the disk floor is never
overridable. `rerun_reason` is for repeats only. Each one is a recorded judgement: give the
evidence for it.

## Engines and outputs

Meshroom runs S1 and the S2 previews. For S3 and S4, OpenMVS (`dense_engine: openmvs`) usually
meshes thin structures more cleanly with less invented background; a Meshroom dense run's
filtered depth maps fuse into a coloured cloud (`get_evidence` makes it) that keeps thin,
weakly seen parts. `compare_engines` records the two on the same solve.

## Tuning sessions

A tuning session lets the user set a few filter thresholds by eye: they drag knobs over a
finished experiment's dense cloud or mesh in a browser and see what each value removes.

- **When.** Open one by default only when the Scene Assessment flags reflective surfaces, thin
  structures or weak coverage, or when the evidence shows junk or gaps the metrics miss. Open
  one whenever the user asks. Never use it in place of a rerun with different engine settings
  that the knobs do not cover. Not for easy reconstructions.
- **Open.** `open_tuning_session` with a succeeded experiment and a stopping point (`dense-cloud`
  or `mesh`). Show the user the ssh command and the URL, then `wait_for_tuning` with a timeout;
  call it again while the state is `open`. One session at a time: `cancel_tuning` ends one the
  user has left.
- **After a commit.** Propose what `follow_ups` lists, and explain each note first: a
  translation is not the same setting as the viewer's, and an estimate may not give the same
  result. Engine overrides go to `propose_experiment` with `tuning_commit`, as a child of the
  tuned experiment. A cut setting goes to `cut_deliverables` with `tuning_commit`. A fused-cloud
  setting already applies: collect evidence again to see it. A commit that mixes engine
  settings with a cut or max-sim was previewed together: the child's fused cloud applies the
  max-sim too, and the cut belongs on the child once it has run. A commit is not an approval
  to spend; the run follows the normal rules.
- **A failed commit.** If `wait_for_tuning` reports a last error, the user's commit was not
  recorded: tell them, and they can commit again from the page.

## Stopping

Stop when one holds, and say which:

- **satisfied**: any stated goals pass (`check_goals`, `record_goal_verdict`) and you judge the
  evidence sufficient;
- **budget-exhausted**: report the best experiment so far;
- **plateau**: the job's plateau length (default 3) of consecutive experiments brought no
  meaningful improvement;
- **capture-limited**: more GPU time will not fix it; give specific reshoot advice (which parts,
  from where, how many photos, what to change about light or background).

## Finishing

1. Pin anything beyond the best that the user wants kept (`pin_experiment`).
2. `cut_deliverables` for the object (and any neighbour the user wants) from the best clouds and
   meshes of either engine, all of the accepted frame's solve. Look at the sheet: each target
   should hold only itself; where targets touch, the cut is combined and says so; tell the user.
   Use `margin` if a cut misses parts outside the sparse box. Cut before ending: ending prunes
   superseded experiments' outputs. Cuts are never pruned on their own; `prune_deliverables`
   deletes superseded cut sets (all but the latest and any a report lists).
3. `end_job` with the best experiment, the stop reason, a summary for the user, capture advice
   and open issues, and a note on any experiment worth one. It auto-prunes failed and
   superseded experiments to evidence-only and writes the report (`jobs://{job_id}/report`):
   best experiment and artefacts, deliverables with dimensions (model units, no scale), goals,
   the lineage with each hypothesis, every approval with its source and the message shown,
   capture advice and open issues. `write_report` writes a draft at any time.
