# Historical documentation

These original guides, fix notes and status records describe the repository
at its [previous revision](https://github.com/docxology/active_torchference/tree/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4).
Their paths and examples refer to that layout.

- [Original quick start](QUICKSTART.md) and [architecture guide](ARCHITECTURE.md)
  document the setup and runtime at that revision.
- [Original method reference](METHOD_REFERENCE.md) and [fix notes](FINAL_FIXES_AND_IMPROVEMENTS.md)
  record the methods and implementation work documented at the time.
- [August 2026 manuscript status](manuscript-status-2026-08-29.md) records the
  earlier inventory. The [current methods note](../manuscript/README.md) and
  [pinned build guide](../manuscript-build.md) describe the authored note and its reader.

The [current documentation](../README.md) links the maintained CPU quick
start, method references, and numerical verification instructions.

## 2026-12-20: Scope of the archived output guide

The [original output guide](OUTPUT_STRUCTURE.md) shows an example layout from
the earlier implementation. The
[historical logger](https://github.com/docxology/active_torchference/blob/fc13dc2e11214136a597c9d6609bc03a0a5bfdc4/active_torchference/orchestrators/logger.py#L138-L150)
used `.pkl` checkpoint names. `experiment_info.json` illustrates the metadata category. The
tracked legacy runs retain selected configurations, episode files and figures.
The file inventory lacks that example metadata file and the historical
checkpoints. Use the retained samples to inspect recorded values. Reproducing
a run also requires the generating source, runtime, and settings.

See the [maintained output guide](../OUTPUT_STRUCTURE.md) for the current
`.pt` checkpoint paths, `metadata/run.json`, and the saved-run verification
and replay commands.

## 2026-12-20: Archived method reference link

The table of contents now points to the existing
[ActiveInferenceAgent section](METHOD_REFERENCE.md#activeinferenceagent).
