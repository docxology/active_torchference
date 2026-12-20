# Build the Active Torchference methods note

Install Git, uv, Pandoc 3.14 with pandoc-crossref 0.3.26b, and XeLaTeX with the
[required TeX packages](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/usage/output-formats.md).
Use Template revision `87704feae0a4490ef7dad9c931d268e8c30273c2` for both routes.

## Prepare a disposable checkout

From the project root:

```sh
set -e
project_root="$(pwd -P)"
renderer="$(mktemp -d)/template"
git clone https://github.com/docxology/template.git "$renderer"
git -C "$renderer" checkout --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
mkdir -p "$renderer/projects/working"
project_copy="$renderer/projects/working/active_torchference"
git clone --no-hardlinks "$project_root" "$project_copy"
git -C "$project_copy" checkout --detach "$(git -C "$project_root" rev-parse HEAD)"
cd "$project_copy"
```

## Choose the figure inputs

For a **render-only preview**, use the tracked
[VFE plot](../validation/outputs/vfe_validation.png) and
[EFE plot](../validation/outputs/efe_validation.png). This checks the layout
and figure references using prior artifacts. It does not run the numerical
validators or require a Torch environment.

```sh
figure_source="$project_copy/validation/outputs"
```

For **fresh evidence**, follow the [CPU setup](QUICKSTART.md) in the disposable
project checkout, or set `PROJECT_PYTHON` to an absolute path to an interpreter
with CPU Torch, the test dependencies, and this exact project revision
installed. Run the tests and both numerical validators. The validators write
the new plots outside the tracked output directories.

```sh
project_python="${PROJECT_PYTHON:-$project_copy/.venv/bin/python}"
case "$project_python" in
  /*) ;;
  *) printf '%s\n' 'PROJECT_PYTHON must be an absolute path.' >&2; exit 1 ;;
esac
if [ ! -f "$project_python" ] || [ ! -x "$project_python" ]; then
  printf 'Python interpreter must be an executable file: %s\n' "$project_python" >&2
  exit 1
fi
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
validation_run="$(mktemp -d)"
make test validate PYTHON="$project_python" PYTEST_ARGS=-q VALIDATION_DIR="$validation_run"
figure_source="$validation_run/validation/outputs"
```

## Stage the figures, render, and validate

For either route, copy the selected PNGs and the
[figure registry](manuscript/figure_registry.json) to `output/figures/`
in the disposable checkout. The manuscript's figure references and the
renderer use this staged directory.

```sh
cd "$project_copy"
mkdir -p output/figures
cp "$figure_source/vfe_validation.png" "$figure_source/efe_validation.png" output/figures/
cp docs/manuscript/figure_registry.json output/figures/figure_registry.json

cd "$renderer"
uv sync --locked --no-dev
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/active_torchference
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/active_torchference
```

Inspect `output/pdf/active_torchference_combined.pdf` and
`output/web/index.html` in the disposable project copy. Confirm that both
figures display and that the HTML full-size figure links open. Stage 04
writes the validation report and rendered provenance under `output/reports/`.
Record which figure inputs you used. The pinned renderer lock covers the
render environment, and the project's CPU environment resolves dependencies
separately.

The [numerical evidence](manuscript/03_evidence.md) also describes data from a
separately [archived episode](../output/simple_navigation/data/episode_0000.json).

### Verify the archived episode claims

Use the [episode at the audited revision](https://github.com/docxology/active_torchference/blob/94bb80835db7acb0c0657d2e3ffb5dc3415a2a63/output/simple_navigation/data/episode_0000.json).
Its SHA-256 is `1b5f175e22d085388ad253e36aacd3dcd96cbe2d03dbef93ac5b59961b32ab9c`.
The episode JSON has no recorded run date.

These checks map the [claim ledger](../data/claim_ledger.yaml) to the
[numerical evidence table](manuscript/03_evidence.md#numerical-evidence).
The [archived runner](https://github.com/docxology/active_torchference/blob/575e373dc816fcdd460010aedb7e85221b13746b/active_torchference/orchestrators/runner.py#L107-L135)
defines the step count and the divisors used for both means.

- `archived-navigation-steps` reads `steps` from the single saved episode.
- `archived-navigation-mean-vfe` rounds `avg_vfe` to four decimal places. The runner computes it as `total_vfe / steps`.
- `archived-navigation-mean-efe` rounds `avg_efe` to four decimal places. The runner computes it as `total_efe / steps`.
