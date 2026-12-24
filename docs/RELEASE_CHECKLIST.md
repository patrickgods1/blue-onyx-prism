# Release checklist

Releases are built by `.github/workflows/release.yml` (Windows, Linux, macOS archives plus the
native installers: MSI, deb, rpm and pkg, with a `.sha256` each) and published by hand from the
draft it creates. Each build job installs, checks and uninstalls its installers on the runner
(`packaging/smoke-test-installers.sh`). On Linux and macOS it then does the same with the service from the
archive it uploads (`packaging/release/archive-smoke-test.sh`). On Windows it tests the archive's install
scripts with this build's programs, not the `.zip` itself (`packaging/windows/zip-smoke-test.ps1`). A failed
smoke test fails the release.

## Keeping dependencies current

The service never fetches "latest": every download is a pin (URL, size, SHA-256) in
`src/resources/catalog/`, and the Python environments install hashed locks. Updates reach users as
reviewed pin bumps in a release; an existing install sees the new version as an update (a loaded
runtime is swapped in at the next start). Two weekly jobs (`.github/workflows/check-urls.yml`) say
when a bump is due, each in one issue kept current:

- **Upstream updates available** (`scripts/ci/check_deps.py upstream`): catalog runtimes, uv, VC++
  runtime and the Python pins with a release that is due: newer than the pin, from before the day two
  weeks ago (what a lock cutoff of that day admits) and, for Python, one that installs on the
  environments' Python 3.13 and fits what the other pins declare (Requires-Dist, e.g. rfdetr's
  `train` extra caps torchmetrics, hotcoco and vernier); torch and torchvision, which the CUDA train
  locks take from download.pytorch.org, also need a cp313 wheel on every lane of those locks (`cu126`,
  `cu130`, read from their file names) for each platform the lane's locks cover, so a release built only for
  newer CUDA (torch 2.15) waits, while a patch that ships for the lanes is due. Newer releases that are not due yet are listed
  with the reason and the day they become due, and do not keep the issue open. Pins held back on
  purpose (`HOLDS`: ONNX Runtime 1.24.x for DirectML, cuDNN < 9.11 for Pascal, the VC++ runtime at
  14.44 until 14.5x is checked on Windows) are listed apart.
- **Dependency advisories**: `cargo deny check advisories` on `main` and OSV advisories against every
  Python lock (`check_deps.py audit`).

Bumping a pin:

1. Catalog download: take URL, size and SHA-256 from the upstream file itself (download it, hash
   it), never from a web page alone; update every platform's part together. Run
   `cargo run -- list-resources --check-urls` and `cargo test resources`. OpenVINO: bump the
   Dockerfile's `openvino/ubuntu24_runtime` tag and digest in the same commit (CI checks the tag).
   A `.0` release lives in Intel's `packages/<year>.<minor>/` folder, a patch in
   `packages/<year>.<minor>.<patch>/`. Read the release notes for GPU generations dropped (the
   UHD 630 is Gen9.5) and Linux build changes, check that the Linux x86_64 archive's libraries need
   no newer `GLIBC_` / `GLIBCXX_` than the catalog comment says, and that the Windows archive still
   has every file the extract whitelist keeps (`extract/openvino.rs`); then run the Intel iGPU check
   below on the bump's branch, not only before tagging.
2. Python: change the `==` pin in `scripts/requirements-model-export.txt` / `-train.txt`, regenerate
   the locks with the pinned uv (`scripts/model-export/gen_locks.sh`, `gen_train_locks.sh`, a cutoff at
   least two weeks old; `gen_train_locks.sh` first runs `check_deps.py conflicts`, since uv never sees
   the ranges of rfdetr's hand-listed `train` extra), and for ultralytics / transformers the catalog
   constants too, plus an `EARLIER_EXPORTERS` entry (`catalog/models.rs`) when the new exporter writes
   the same model, or every user's existing export of that recipe stops loading until exported again
   (`check_deps.py consistency` in CI checks the pins, locks and constants agree; a catalog test that
   `EARLIER_EXPORTERS` names the current exporter). Run a model export and a short training on one
   platform before merging.
3. Rust toolchain: `rust-toolchain.toml`, `Cargo.toml` `rust-version` and every workflow
   `toolchain:` line together (CI checks they agree).

## Before tagging

1. CI is green on `main` (build-test on all three OSes, including the OpenVINO CPU, ONNX Runtime CPU, macOS
   CoreML smoke tests; the Windows DirectML smoke test is informational until it is made required).
   `release.yml` checks this itself. Its first job (`ci-green`, `packaging/release/wait-ci-green.sh`)
   refuses to build unless a push to `main` ran `ci.yml` on the tagged commit and every check, and the
   latest run of every other workflow that ran on it, passed; a cancelled run did not pass. A pull
   request's run does not count: it tests the merge, not the commit. It waits up to 100 minutes for
   running ones. Tag only a commit whose workflows already finished green, or the release waits for them and
   refuses if one does not pass in time.
2. Update `version` in `Cargo.toml` (and `Cargo.lock`) and merge to `main`. The tag must equal that
   version, or the release workflow fails.
3. Manual NVIDIA check (CUDA/TensorRT cannot run on hosted runners). The pinned CUDA build of ONNX
   Runtime (1.32.0, `catalog::ORT_CUDA_BUILDS`) has kernels for compute capability 6.1, 7.5, 8.6, 8.9 and
   12.0 on Windows (6.0-12.0 without 10.0 on Linux), so the GTX 1070 Ti (Pascal, 6.1) is the Windows
   check; TensorRT needs Turing or newer. When bumping the pin, re-check the shipped provider library's
   fatbinaries (see the catalog comments) and that the cuDNN pin stays below 9.11 while Pascal is listed.
   With the release build and `setup-onnxruntime --flavor cuda` installed (plus CUDA 12 / cuDNN 9, or
   `fetch --resource nvidia-cuda-libs`):

   <a id="reports-for-a-release"></a>**Reports for a release are public**, so they use the built-in image
   sets only: a report names its image sets, its models and their paths, and the default sets include
   *Your cameras*, whose results are broken down by camera name. Both options below are needed:
   `--dataset` picks the sets, and `--no-save` keeps earlier runs out (without it the report also shows
   the models already in `benchmark.json`, with the sets they ran on). Run it with a config that lists
   only catalog models, such as a freshly extracted archive's, never a model trained on your own frames.

   ```sh
   # Linux
   ./blue-onyx-prism list-devices | grep -F 'ort:cuda'            # must be listed as runnable
   # Two GPU devices are refused without --confirm-gpus.
   ./blue-onyx-prism benchmark --all-devices --confirm-gpus --no-save \
     --dataset coco-cctv --dataset bmd45-cctv --dataset exdark-night --report cuda.html
   grep -qF 'ort:cuda' cuda.html || { echo "FAIL: no ort:cuda row, CUDA was not exercised"; exit 1; }
   ! grep -qF 'Your cameras' cuda.html || { echo "FAIL: the report names your cameras, do not publish it"; exit 1; }
   ```

   ```powershell
   # Windows (Turing or newer)
   .\blue-onyx-prism.exe list-devices
   # Two GPU devices are refused without --confirm-gpus.
   .\blue-onyx-prism.exe benchmark --all-devices --confirm-gpus --no-save `
     --dataset coco-cctv --dataset bmd45-cctv --dataset exdark-night --report cuda.html
   if (-not (Select-String -Path cuda.html -SimpleMatch 'ort:cuda' -Quiet)) { throw "FAIL: no ort:cuda row, CUDA was not exercised" }
   if (Select-String -Path cuda.html -SimpleMatch 'Your cameras' -Quiet) { throw "FAIL: the report names your cameras, do not publish it" }
   ```

   The step fails, and the release waits, when the report has no `ort:cuda` row with results:
   DirectML or OpenVINO rows alone do not count. Open `cuda.html` and confirm that every device's
   agreement with the CPU reference is `ok` (`ort:tensorrt` too when its libraries are
   installed). Keep the report for the release (step 8).
4. Manual Intel iGPU check (the primary target; hosted runners have no Intel GPU, so CI only
   covers the CPU fallback). On the Windows 11 i5-8500 (UHD 630) box, with the release archive
   (it bundles OpenVINO):

   ```powershell
   .\blue-onyx-prism.exe list-devices                     # openvino:gpu runnable, and the auto pick
   # openvino:gpu and ort:directml count as two GPU devices, refused without --confirm-gpus.
   .\blue-onyx-prism.exe benchmark --all-devices --confirm-gpus --no-save `
     --dataset coco-cctv --dataset bmd45-cctv --dataset exdark-night --report igpu.html
   if (-not (Select-String -Path igpu.html -SimpleMatch 'openvino:gpu' -Quiet)) { throw "FAIL: no openvino:gpu row" }
   if (Select-String -Path igpu.html -SimpleMatch 'Your cameras' -Quiet) { throw "FAIL: the report names your cameras, do not publish it" }
   ```

   This box serves the cameras, so its own config is the wrong one here:
   [reports for a release are public](#reports-for-a-release).

   Confirm the `openvino:gpu` rows agree with the CPU reference (`ok`) and are faster than
   `openvino:cpu`, and that a second start loads from `cache/` in seconds. Keep `igpu.html` for
   step 8.

   Also check readiness: `curl -fsS http://127.0.0.1:32168/v1/status` returns 200 with
   `"ready": true` once the models are loaded (503 with `"status": "initializing"` while they
   compile), and the Docker image reports `healthy`.

   Then the service on that box, from the MSI (over the installed version, as users upgrade): since
   S1d it runs as its virtual account `NT SERVICE\BlueOnyxPrismService`, not LocalService, and
   hosted runners have no GPU to show that the account can still use it. After the upgrade,
   `Get-CimInstance Win32_Service -Filter "Name='BlueOnyxPrismService'" | Select StartName` names
   that account, and the default model's device in `/v1/status` (and on Home) is `openvino:gpu`,
   not a CPU fallback; the service log names no GPU load failure. A CPU fallback there stops the
   release: GPU access under the virtual account has to be fixed first (the archive's
   `install_service.ps1 -Account LocalSystem` is the user's way out, never the MSI's default).
5. YOLO26 (manual: its weights are AGPL-3.0, so CI never exports them and the YOLO26 parts of the
   integration tests are skipped there). Export `yolo26n` and `yolo26s` to IR with the Python env
   (`scripts/export_model.py --name yolo26n yolo26s --out-dir <root>/models`) and run the real-model
   tests against them:
   `BLUE_ONYX_TEST_ROOT=<root> cargo test --release -- --ignored --skip measure_ --test-threads=1`
   (`<root>` also holds `openvino/`, `onnxruntime/` and, in `models/`, IPcam-general and `rt-detrv2-s`).
   `families_http` and `multi_model_http` must report the YOLO26 parts as run, not "not present: skipping".

## When a CI job fails with no failed step

The hosted macOS runners sometimes have no capacity. It looks like this:

- `build-test (macos-latest)` shows **no failed step, in fact no steps at all**: `gh run view <id>
  --json jobs` gives it `"conclusion": "cancelled"` and an empty `steps` list, while the run as a
  whole is `failure`.
- The job's annotation says `The job was not acquired by Runner of type hosted even after
  multiple attempts`, usually with `Due to capacity constraints, jobs targeting macOS arm64
  runners may experience longer queue times.` (seen in runs 41888292694, 41893062111, 41898876784).

That is GitHub's, not this repository's: `gh run rerun <id> --failed` is the right answer **for this
case only**. A job with a failed step is a real failure until shown otherwise. Do not rerun it to
see whether it goes away: read the step's log, reproduce it, and fix the cause.

`The hosted runner lost communication with the server` is a different case: the annotation says a
workflow can cause it by killing or starving the runner, so it is not GitHub's until shown otherwise.
It leaves no step log, so look at what the step could do to the machine first (RR-T11 in
`docs/history/PRODUCTION_REVIEW.md`).

A run that is itself `cancelled` (not `failure`) is told apart by its annotation, shown on the run's page:

- `Canceling since a higher priority waiting request for ... exists`: a newer push to the pull request
  replaced the run. Look at the newer run; do not rerun the old one.
- `The job has exceeded the maximum execution time of ...`: the job hit its own `timeout-minutes`. That
  is a failure like a step's time limit (below), even when a newer run happens to exist.

A step that reports it timed out hit its `timeout-minutes` in `ci.yml`, at least twice that
step's slowest green run. Treat it as a hang: the `has been running for over 60 seconds` lines of
the log name the test.

## Tagging

6. `git tag X.Y.Z && git push origin X.Y.Z` (plain `X.Y.Z`, no `v` prefix). The workflow builds the
   archives and creates a **draft** release named after the version. `workflow_dispatch` does the
   same for the `Cargo.toml` version without a tag, and refuses to run once the tag `X.Y.Z` exists
   (it would build `main` HEAD, not the tagged commit). Any run refuses when release `X.Y.Z` is
   already published, so published archives and their `.sha256` files are never replaced; to redo
   a published release, bump the version. Only the `attest` job (OIDC token, attestation write)
   and the final `release` job (contents write) get more than a read token; the build jobs run
   read-only. The build stamps the binaries with the commit (`BLUE_ONYX_PRISM_GIT_SHA`, 12 hex
   digits) and the UTC build date (`BLUE_ONYX_PRISM_BUILD_DATE`): `blue-onyx-prism --version` and
   the `build_info` metric show them.
7. Check the draft: three archives and their `.sha256` files are attached, each archive contains
   `LICENSE` and `THIRD_PARTY_LICENSES.md` (plus the runtimes' own license files under
   `openvino/` and `onnxruntime/`), the `attest` job succeeded, and the generated release notes
   are sensible.

## Publishing

8. Open `cuda.html` and `igpu.html` and read the *Datasets* table and the model names: attach a report
   only when it lists nothing but the built-in sets and catalog models
   ([why](#reports-for-a-release)). A report made any other way is never attached, quoted or committed;
   a release without one is fine.
9. Edit the notes and publish the draft.

## Verifying a download (for users; link it from the release notes)

Each archive has a `.sha256` file and a signed build-provenance attestation that ties it to this
repository's release workflow and commit:

```sh
sha256sum -c blue-onyx-prism-X.Y.Z-linux-x86_64.tar.gz.sha256        # macOS: shasum -a 256 -c ...
gh attestation verify blue-onyx-prism-X.Y.Z-linux-x86_64.tar.gz --repo patrickgods1/blue-onyx-prism
```

```powershell
# Windows: compare the hash with the .sha256 file, then check the attestation (GitHub CLI)
(Get-FileHash blue-onyx-prism-X.Y.Z-windows-x86_64.zip -Algorithm SHA256).Hash.ToLower()
Get-Content blue-onyx-prism-X.Y.Z-windows-x86_64.zip.sha256
gh attestation verify blue-onyx-prism-X.Y.Z-windows-x86_64.zip --repo patrickgods1/blue-onyx-prism
```

`sha256sum -c` prints `OK`; `gh attestation verify` prints `Verification succeeded!`. Either
failing means the file is not the one the workflow built: do not run it.
