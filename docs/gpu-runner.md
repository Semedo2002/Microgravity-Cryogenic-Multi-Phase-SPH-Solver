# GPU tests on a self-hosted runner

The hosted runners in `ci.yml` have no GPU, so they only compile the CUDA
backend. `.github/workflows/gpu.yml` builds the CUDA backend and runs the full
test suite on a real NVIDIA GPU through a self-hosted runner.

It runs for every push to `main` and on demand (Actions → GPU → Run workflow).
It never runs for pull requests. A self-hosted runner on a public repository
would otherwise run code from any fork on the runner's machine. **Do not add a
`pull_request` or `pull_request_target` trigger to `gpu.yml`.** To test a pull
request on the GPU, review it, then check it out locally or run the workflow by
hand on a branch you pushed yourself.

## Setting up the runner (WSL Ubuntu)

1. Make sure the toolchain works in WSL. That means `nvidia-smi` sees the GPU,
   and the micromamba env (default `~/micromamba/envs/cryosph`) has nvcc ≥ 12,
   g++, cmake, ninja, GoogleTest and pybind11. pytest and numpy are optional;
   without them the Python tests are skipped with a warning.
2. On GitHub, open Settings → Actions → Runners → New self-hosted runner and
   choose Linux x64. Run the download and `config.sh` commands it shows inside
   WSL, as the user who owns the micromamba env, and add the `gpu` label:

   ```bash
   ./config.sh --url https://github.com/Semedo2002/Microgravity-Cryogenic-Multi-Phase-SPH-Solver \
               --token <token from the page> --labels gpu
   ```

3. Start it with `./run.sh`. The runner only takes jobs while this is running.
   If systemd is enabled in WSL, `sudo ./svc.sh install && sudo ./svc.sh start`
   runs it as a service instead.
4. Also set Settings → Actions → General → "Fork pull request workflows from
   outside collaborators" to "Require approval for all outside collaborators".

## Settings

These can be set as repository variables (Settings → Secrets and variables →
Actions → Variables) and fall back to the defaults below:

| Variable                | Default                        | Meaning                     |
|-------------------------|--------------------------------|-----------------------------|
| `CRYOSPH_ENV`           | `~/micromamba/envs/cryosph`    | toolchain env to activate   |
| `CRYOSPH_CUDA_ARCH`     | `61`                           | `CMAKE_CUDA_ARCHITECTURES`  |
| `CRYOSPH_GPU_BUILD_DIR` | `~/cryosph-ci-build/cuda`      | build tree, kept between runs for incremental builds |

The job stops early if the runner's disk has less than 2 GB free. In WSL that
disk lives on C:.

## What the job checks

- `cryosph_perf` must report a CUDA device (`… on <GPU> (sm_XY)`), so a build
  that silently fell back to the CPU backend fails.
- Every GoogleTest case passes under `ctest`.
- The Python tests pass, if pytest and numpy are available.
