# QuACK CI

CI runs on self-hosted H100s (sm90 and an sm120-override leg), B200s (sm100),
Jetson Thor (sm110), and on Vast (RTX 5090). Thor uses a separate ARM64 image pin.
Triggered on every push to `main` and on PRs.

## Files

| File | Purpose |
|------|---------|
| `tools/ci/docker/Dockerfile` | image recipe (one CUDA 13 image) |
| `tools/ci/docker/build.sh` | `--image` / `--push` / `--sif` / `--sqsh`: build and publish the Docker image, or convert it for Apptainer or Enroot |
| `.github/workflows/ci.yml` | push and PR triggers, lint, change detection, GPU matrix, and **the pinned image tag** |
| `.github/workflows/vast-reaper.yml` | scheduled cleanup for Vast rentals |
| `.github/actions/gpu-test/action.yml` | composite action — fetches the image (Docker, sqsh, or SIF), runs parallel and distributed tests |

## Image

| Docker image (latest) | Notes |
|------------------------|-------|
| `tridao/quack-kernels:cu13.2-DATE` | PyTorch 2.16 cu132 wheels, cute-dsl[cu13] |
| `tridao/quack-kernels:cu13.2-DATE-arm64` | ARM64 CI image for Thor (`IMAGE_CU132_THOR`) |

The image is CUDA 13 only and bundles no forward-compatibility libcuda, so a
runner's driver must itself support CUDA 13. The `cu13.2` tag names torch's wheel
index.

The Dockerfile no longer builds a CUDA 12 image, and `ci.yml` no longer runs
`cu129` legs.

## Test matrix

`ci.yml` has the following GPU test legs:

| GPU | Arch override | cu132 |
|-----|----------------|-------|
| h100 | (none, sm90) | ✓ |
| h100 | sm120 | ✓ |
| Jetson Thor | (none, real sm110) | ✓ |
| B200 (up to 4, rootless Docker) | (none, real sm100) | ✓ |
| 2× RTX 5090 (4× then 1× fallback, Vast) | (none, real sm120) | ✓ |

The h100/sm120 job selects QuACK's SM120 implementations with `QUACK_ARCH=120`
but compiles and executes on H100 hardware.

## PR workflows

| PR source | `pull_request` (PR workflow) | `pull_request_target` (base workflow) |
|-----------|------------------------------|--------------------------------------|
| Same repo | Hosted lint and offline Vast controller tests, H100, B200, Thor | Vast 5090 |
| Fork | Hosted lint and offline Vast controller tests | H100, B200, Thor, Vast 5090 |

All Vast PR jobs require `vast-pr` approval. Their controller runs `main`'s
workflow; only the rental fetches the PR head SHA. Self-hosted fork and
non-maintainer PR jobs use the separate, secret-free `gpu-ci` environment. For
self-hosted fork tests under `pull_request_target`, the approved target job
checks out `main`'s CI harness (`.github/actions/gpu-test` and
`tools/docker/sqsh.env`) into `_ci/`, checks out the fork SHA into `repo/`
(without persisting checkout credentials), mounts `repo/` read-only into the
container (copying it without `.git` into container-local `/tmp`), and uses
disposable container-local home/cache directories rather than persistent caches.
Because the self-hosted runners are repo-level on a public repository, a fork
PR can still propose `.github/workflows/` edits on `pull_request` that target
self-hosted labels without declaring `gpu-ci`. Keep the repository's fork
workflow approval policy set to **Require approval for all outside
collaborators** (`all_external_contributors`), and always check
`.github/workflows/` before clicking "Approve and run", in addition to
reviewing diffs before approving `gpu-ci`. The two events have separate
concurrency groups so a new revision supersedes each independently.

## Runners

### B200

`quack-b200` listens for `[self-hosted, b200]` jobs in a container on the
`quack-ci` account's rootless Docker daemon. The daemon is a lingering systemd
user service; the listener restarts with `unless-stopped`. Its workspace is
mounted at the same path on host and listener (`/scratch/quack-ci/work`) so
the daemon can bind the checkout into each test container. The listener sets
`QUACK_CI_DOCKER_GPUS=0,1,2,3`. Tests see only these four devices via CDI and
never receive the Docker socket. Each eligible B200 runs two xdist workers and
16 async compile workers (8 and 64 total when all four GPUs are available).
PR approval and disposable fork caches follow
the same rules as Thor.

On the host, inspect the listener without connecting to system Docker:

```bash
sudo -Hu quack-ci env DOCKER_HOST="unix:///run/user/$(id -u quack-ci)/docker.sock" \
  docker logs --tail 20 quack-b200
```

### Jetson Thor

`quack-thor` listens on the office devkit as the non-sudo `ci` user. Route to
`[self-hosted, jetson-thor]`, just as H100 jobs use `[self-hosted, h100]`. The job uses the
runner's rootless Docker socket, GPU 0 via NVIDIA CDI, and `IMAGE_CU132_THOR`
from `ci.yml`. The single GPU shares system RAM: check `MemAvailable` when
`nvidia-smi` reports `[N/A]`, and cap the container at 100 GiB. Thor runs the
same full pytest command as the H100s but allows 55 minutes in the container
for GPU selection, setup and tests (a cold single-GPU run took 27m27s).

The H100 PR approval rule also applies to Thor. For fork PRs under
`pull_request_target`, `main`'s harness runs on the host and mounts only
`repo/` (read-only) and the read-only harness helpers into the container, with
disposable container-local home/cache storage (the persistent `quack-ci-cache`
volume is mounted only for `main` and same-repo PRs). Same-repo PRs run their
own workflow/action on the host as `ci` and share `quack-ci-cache`. Still
review diffs (and `.github/workflows/` before approving a fork workflow run)
before approving.

### B200 and RTX 5090 on Vast

`test-vast` in `ci.yml` runs on GitHub-hosted Ubuntu; the rentals are not
registered GitHub runners. **Only RTX 5090 is active.** To switch B200 back,
restore its `test-vast` matrix entry and remove its self-hosted `test` entry
in the same change (both use the same check name). The reaper stays enabled.

| Leg | Sizes in preference order | Shared acquisition deadline | Price cap | Pytest workers / total compile workers (in order) |
| --- | --- | --- | --- | --- |
| B200 (paused) | 1× → 2× | 15 min | $12/GPU-hour | 2 / 24 → 2 / 16 |
| RTX 5090 | 2× → 4× → 1× | 22½ min | $0.85/GPU-hour | 2 / 16 → 4 / 32 → 1 / 8 |

If no box passes admission (including no matching offers), `rent.py` confirms
cleanup before trying the next size. Config errors and unconfirmed cleanup stop
the job. Unused time carries forward; CI won't start another rental without a
full startup window plus cleanup reserve. The 2× B200 and 4× 5090 sizes run
without a spare; smaller sizes can race two hosts. This caps simultaneous
rentals at two B200 GPUs ($24/hour) or four 5090 GPUs ($3.40/hour).

The controller checks out the trusted `.github/vast` helpers, never the PR head.
`gpubox run` passes the public repo URL and exact SHA to the rental, which fetches
that commit and runs the full suite. Worker counts follow the actual rental,
including after handoff. Only a single B200 shares its GPU between workers. The
rental SSH key never goes to the test process. On reusable rentals each checkout
gets its own work directory, Python environment, home and temporary/cache directories.

**Optional reuse on main:** generate a Fernet key
(`python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())'`), put it in
the **`vast-main` environment only** as `VAST_HANDOFF_KEY`, then set the
**repository variable** `VAST_MAIN_REUSE=true`. Unset the variable to roll back.
No additional service or always-on runner is required. PR jobs never participate.

GitHub queues main jobs per GPU leg (`queue: max`), rather than canceling intermediate
pushes. If another job is pending when pytest passes (or when pytest reports
failed tests and a fresh CUDA process verifies a small computation on every rented GPU),
the controller shortens its lease to four minutes and saves **only authenticated
ciphertext** in the Actions cache, addressed to the pending job's unique check ID.
Treat the cache as public: fork jobs can read default-branch caches. The payload
binds the recipient, repo, image and matrix config, and expires after four minutes.
On receipt, `gpubox renew` checks SSH and renews the lease before running the new SHA.
Test failures still mark their commit red. No queue, cancellation, setup or infrastructure
failure, or failed CUDA check: destroy as usual. A lost cache,
canceled recipient, or config change costs at most the short remaining lease under
normal cleanup; the next job rents normally. Reuse trades parallelism for fewer
allocations: main bursts queue behind one box per leg.

**One-time setup:** put a scoped `VASTAI_API_KEY` environment secret in `vast-pr`
(required reviewers + selected branch `main` only; all Vast PR jobs) and
`vast-main` (selected branch `main` only; pushes and reaper). Pre-create both
environments before referencing them from a workflow — an auto-created
environment starts without protection rules. Prefer a CI-only Vast account;
`quack-ci` is a cleanup namespace, not an access restriction. Set
`GPUBOX_ACCOUNT_ID` as a GitHub variable to make gpubox reject a key for the
wrong account. The key needs offer search, instance read/write, and user read
for the account check. Never forward it to the rental. Keep `gpu-ci`
secret-free (self-hosted PR approval only) and do not set `VASTAI_API_KEY` at
the repo/org level: ordinary `pull_request` runs evaluate environment branch
policies against `refs/pull/N/merge` (rejected by the `main`-only rule), while
`pull_request_target` runs `main`'s workflow on `refs/heads/main` and waits for
`vast-pr` approval. The branch rule restricts refs rather than workflow names,
so any workflow merged to `main` can still reference `vast-main`/`vast-pr`.

Outside a successful handoff, `down` runs even after failed tests or provisioning. If the controller dies,
the Vast box has a 65-minute self-destruct timer. If the image never starts,
that timer cannot run: `.github/workflows/vast-reaper.yml` independently
destroys expired `quack-ci` rentals every half hour. To inspect without
destroying anything, run `gpubox reap --provider vast --namespace quack-ci`.

### H100 listeners

The `h100` runner lives on the cluster login node in
`~/actions-runner-quack`; `gpu-test` uses the explicit `slurm` backend
(Slurm + Pyxis) there and runs each job as `srun --gres=gpu:4 --container-image=<sqsh>`
on a compute node, so the login node only hosts the listener. The image is
imported once per tag into `$CI_WORK_DIR` (`~/quack-ci`, shared storage) as an
Enroot SquashFS. The action also supports an explicit `apptainer` backend for
trusted runs (refused for isolated fork runs).

A second listener in `~/actions-runner-quack-2` lets both legs
(or two runs) go at once; its `.env` sets `CI_WORK_DIR=~/quack-ci-2`, so it has
its own image copy and `container-home`. A login pod restart kills both
listeners. A login hook starts them again on the runner owner's next
interactive SSH login; to restart them without one, run
`bash ~/actions-runner-quack/start.sh` and `bash ~/actions-runner-quack-2/start.sh`
on the login node.

The kernel `.o` cache is not per runner: all Slurm runners of the
account share `~/quack-ci-kernel-cache` (set `CI_KERNEL_CACHE_DIR` in a runner's
`.env` to move it), so a leg is warm on whichever runner takes it. Concurrent
runs, of the same or different code, are safe there: entries live under a
fingerprint of the quack sources and are written atomically under a per-key
`flock`, which is coherent across nodes on the cluster's shared storage. Only
the `.o` files are shared: tuning results are written without those locks, by
renaming over existing files. Every H100 runner must run the same image and GPU
type, since the cache key does not include the physical GPU.

The listener runs as a cluster user on the login node. For fork PRs
(`pull_request_target`), `main`'s sparse-checked-out harness (`_ci/`) runs on
the login node, exports only an allowlist of env vars via `srun --export`, and
requests only the fork checkout (`repo/` at `/ci-src:ro`, with
`--no-container-mount-home`) in the Slurm container, using disposable `/tmp`
storage for home and kernel cache instead of `$CI_WORK_DIR/container-home` and
`~/quack-ci-kernel-cache` (note that site-configured Enroot mounts are still
controlled by the cluster). `main` and same-repo PRs mount those persistent
directories (and same-repo PRs run their own workflow/action on the login
node). The backend is explicit (`slurm`, never falling back to Apptainer), and
container stdout is wrapped in a random `stop-commands` marker. Still keep PR
runs behind `gpu-ci` approval (and check `.github/workflows/` before approving
fork workflow runs) — Slurm containers are not a full security sandbox. The
only `gpu-ci` exception is a same-repo PR whose author and original CI trigger
are both on the maintainer allowlist (`tridao`, `drisspg`).

Four GPUs is deliberate: wall time scales almost linearly with xdist workers
(warm cache 2.7 / 4.7 / 9.8 min and cold 8 / 16 / 32 min on 4 / 2 / 1 GPUs),
and several workers cannot share one GPU because the largest tests need most
of its memory.

## Test strategy

`gpu-test/action.yml` runs two phases in the same container and GPU allocation:

- **Parallel suite** (excluding distributed tests): `pytest tests/ -n $workers --dist worksteal --async-compile=$((8 * workers)) --async-compile-strict`.
  There is one xdist worker per selected GPU, or two on the self-hosted B200s.
  On Slurm runners the GPUs are the ones Slurm allocates. On Docker and Apptainer
  runners the action picks visible GPUs with at least 50,000 MiB free per worker, waiting up to 5 minutes and
  polling every 15 seconds when runner assignment races with transient GPU
  contention. Cold kernel-compile misses are shipped to a pool of 8 CPU
  workers per xdist worker (forkserver sidecar, GPU-blind) while the affected tests defer and
  retry once their `.o` lands; warm runs pay nothing. `--async-compile-strict`
  fails the leg if the pool did not compile a kernel it should have (the
  summary names the kernels, tests and cause). The
  persistent kernel cache (`QUACK_CACHE_DIR`) carries `.o` files across runs
  (and across runners, on Slurm; see Runners). CI prunes QuACK
  source-fingerprint cache directories unused for 7 days before each test run
  (every process that uses a fingerprint bumps its mtime), plus interrupted
  `.o.tmp.*` exports older than 1 day. It prunes only when no other run is
  using the cache: each run holds a shared `flock` on its `.lease` file, and a
  run prunes only if it can take that lock exclusively. Tuning results and
  Inductor/Triton caches are not persisted: each run builds them in a fresh
  directory on the container's local `/tmp`, with Inductor compiling in the
  test process (`TORCHINDUCTOR_COMPILE_THREADS=1`); the comment at the cache
  exports in `gpu-test/action.yml` says why.
- **Distributed suite** (`pytest -n 0`, five-minute timeout): native H100 runs
  dense all-gather GEMM; B200 runs dense and blockscaled. The tests launch
  `torchrun` with one rank per selected GPU after xdist releases its workers.
  B200 waits for at least two eligible GPUs instead of silently skipping the
  suite. The H100 SM120 override and single-GPU Thor do not run this phase.

## Image caching on runners

On Apptainer the action pulls `docker://$IMAGE` into `${CI_WORK_DIR:-$HOME}/<tagslug>.sif`
(`.sqsh` on Slurm runners) on first use, then reuses the cached file on
subsequent jobs with the same tag. Each cache hit refreshes the file's mtime.
During image setup, CI prunes other tags of the same repository and format
that have gone unused for at least seven days.

On Docker, the listener records last use per CI image tag under
`$HOME/.cache/quack-ci/docker-images`. It removes only previously used tags of
the same repository after seven idle days, never the current tag, listener
image, or cache volume.

`tools/docker/sqsh.env` sets zstd level 3 and 1 MiB blocks for Slurm CI cache
misses and manual `--sqsh` / `--sif` builds (Apptainer CI pulls do not source
it). Existing cached images are not repacked.

## Cutting a new image

The image tags are **pinned in `.github/workflows/ci.yml`**. CI installs the checkout with `--no-deps` and then runs
`pip check`, so a dependency that `pyproject.toml` requires and the image lacks
fails CI until a new image is cut. The install also uses `--no-build-isolation`,
so the image must provide the build requirements (`[build-system] requires`,
currently just `setuptools`; an editable install needs setuptools >= 64).
Three steps:

```bash
# 1. Build & push from a box that has docker (one-time Hub login: `docker login -u tridao`)
./tools/ci/docker/build.sh --image --push
# On a runner, add --sif to also pre-build the SIF the gpu-test action caches.
# On an Apptainer runner, pre-warm from the pushed image with:
#   DATE=YY.MM.DD ./tools/ci/docker/build.sh --sif
# unattended variant: DOCKERHUB_TOKEN=hub_xxx ./tools/ci/docker/build.sh --image --push
```

Thor's ARM64 image has its own pin, so the two dates may differ. A dependency
change still needs both images published before either pin moves. Build the
ARM64 one with `ARCH=arm64` (see [ARM64 images for Jetson Thor](#arm64-images-for-jetson-thor))
and test the pushed tag on Thor before bumping `IMAGE_CU132_THOR`: an ARM64
build alone does not test the Jetson driver or execute an SM110 kernel.

```yaml
# 2. Bump the corresponding pin(s) in .github/workflows/ci.yml:
env:
  IMAGE_CU132: tridao/quack-kernels:cu13.2-NEW_DATE
  IMAGE_CU132_THOR: tridao/quack-kernels:cu13.2-NEW_DATE-arm64
```

```bash
# 3. Commit and push.
git commit -am "Bump CI image to cu13.2-NEW_DATE"
git push
```

All three backends fetch the new image on the next run.

### ARM64 images for Jetson Thor

Both recipes accept `ARCH=arm64`. They publish **separate tags**:
`tridao/quack-kernels:cu13.2-DATE-arm64` and `tridao/quack-kernels-dev:DATE-arm64`.
The default is still amd64; building for Thor does not change existing runners' images.

Any x86 host with Docker Buildx can build them; no GPU is needed. Run the following
from the checkout, with Docker Hub push credentials. The `docker-container` builder
supplies QEMU for ARM64 `RUN` steps on x86; no privileged host binfmt installation
is needed.

```bash
export BUILDX_BUILDER=thor-$$ ARCH=arm64 DATE=$(date +%y.%m.%d)
docker buildx create --driver docker-container --name "$BUILDX_BUILDER"
tools/ci/docker/build.sh --push && tools/dev/docker/build.sh --push
docker buildx rm "$BUILDX_BUILDER"
```

Cross-building checks CPU-side imports, not GPU execution. On the Thor runner,
check that the host driver can load the image's CUDA code and run a numerical test
(Thor's Docker exposes the GPU through CDI; `--gpus` fails there):

```bash
docker run --rm --device nvidia.com/gpu=all -v "$PWD:/src:ro" -w /src \
  "tridao/quack-kernels:cu13.2-${DATE}-arm64" \
  python3 -m pytest -xq tests/test_rmsnorm.py::test_rmsnorm_forward_backward -k 'False-199-1024'
```

### ROCm dev image (AMD gfx942 / gfx950)

`tools/dev/docker/Dockerfile.rocm` is the dev image's AMD counterpart, for MI300X/MI325X
(gfx942) and MI350X/MI355X (gfx950): ROCm from TheRock's pip wheels with only those two
kernel packs, PyTorch, Triton, AITER, FlyDSL, TileLang, hipcc/rocprofv3/rocgdb, and the
same dev tooling. Its header explains the version choices and size cuts. It publishes a
separate tag, `tridao/quack-kernels-dev:DATE-rocm`; CI does not build or test it.

Any x86 host with Docker Buildx can build it; no GPU is needed. As with the ARM64 images,
push through a `docker-container` builder: a plain dockerd's built-in builder silently
pushes gzip layers instead of zstd (`build.sh` warns).

```bash
export BUILDX_BUILDER=rocm-$$ ROCM=1 DATE=$(date +%y.%m.%d)
docker buildx create --driver docker-container --name "$BUILDX_BUILDER"
tools/dev/docker/build.sh --push
docker buildx rm "$BUILDX_BUILDER"   # its cache holds another full copy of the image
```

Then pull it on an AMD GPU host and run the smoke test as yourself on one idle GPU (the
header of `tools/dev/docker/rocm/smoke.sh` has the full `docker run` line: `/dev/kfd`
and `/dev/dri`, the host's `video`/`render` GIDs, `ROCR_VISIBLE_DEVICES=N`). It exits
non-zero on any failure.

The host's amdgpu kernel driver must support the image's ROCm user space (AMD's
compatibility matrix). ROCm 10.2 passed on amdgpu 30.10.2, which AMD lists only up to
ROCm 10.1; on a newer driver this is not a concern.

## Manual / local SIF testing (off-CI)

For ad-hoc debugging on a runner, pull the same image CI uses:

```bash
apptainer pull ~/quack.sif docker://tridao/quack-kernels:cu13.2-DATE
apptainer exec --nv --writable-tmpfs ~/quack.sif bash
```

For private images, set `APPTAINER_DOCKER_USERNAME=tridao` and
`APPTAINER_DOCKER_PASSWORD=$DOCKERHUB_TOKEN` before running.

## Prebuild a SquashFS image for Slurm/Pyxis

Pyxis can use the registry tag directly. To avoid rebuilding the SquashFS on
each node, run `--sqsh` once per tag on a compute node and store it in shared
storage. From the repo checkout on the login node, submit the import as a CPU job:

```bash
# Replace DATE with the date of an already-pushed image.
DATE=26.09.12 SQSH_DIR="$HOME/quack-images" \
  sbatch --cpus-per-task=8 --mem=16G --time=30 \
  --wrap='bash tools/ci/docker/build.sh --sqsh'

# Once the import completes:
srun --gres=gpu:1 --time=10 \
  --container-image="$HOME/quack-images/tridao-quack-kernels-cu13.2-26.09.12.sqsh" \
  python3 -c 'import torch; print(torch.cuda.device_count())'
```

For the dev image, use `tools/dev/docker/build.sh --sqsh` instead with the
dev tag's date. It writes `kernel-dev-<date>.sqsh` under `$SQSH_DIR` (or `$HOME`
if unset). The `gpu-test` action does this import itself on first use of a tag.

## Public vs private image (Docker Hub)

The current `tridao/quack-kernels` repo is intended to be public, so CI needs no
Docker Hub secrets. If you flip it to private, add `DOCKERHUB_USERNAME` and
`DOCKERHUB_TOKEN` as repo secrets and prepend a login step before the
gpu-test action:

```yaml
- name: Log in to Docker Hub
  uses: docker/login-action@v3
  with:
    username: ${{ secrets.DOCKERHUB_USERNAME }}
    password: ${{ secrets.DOCKERHUB_TOKEN }}
```

Then export `APPTAINER_DOCKER_USERNAME` / `APPTAINER_DOCKER_PASSWORD` for the
apptainer pull step (or set them on the runner host).
