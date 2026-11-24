from __future__ import annotations

import logging
import shlex
import time
from collections.abc import Callable
from contextlib import contextmanager
from subprocess import CompletedProcess

from ptq.infrastructure.backends import Backend
from ptq.repo_profiles import get_profile

log = logging.getLogger("ptq.venv")

ProgressCallback = Callable[[str], None]
PYTORCH_TEST_REQUIREMENTS = "pytest pytest-xdist"
TRANSFORMER_NUGGETS_PACKAGE = "transformer_nuggets"
TRANSFORMER_NUGGETS_REQUIREMENT = (
    "transformer_nuggets @ git+https://github.com/drisspg/transformer_nuggets.git"
)


def _noop_progress(_msg: str) -> None:
    pass


@contextmanager
def _timed(label: str, progress: ProgressCallback):
    t0 = time.monotonic()
    yield
    progress(f"  {label}: {time.monotonic() - t0:.1f}s")


def python_probe(python: str, code: str) -> str:
    """Return a shell command that runs ``code`` without the cwd on sys.path.

    ``-P`` keeps stray files in the working directory, such as a
    ``/tmp/types.py``, from shadowing stdlib modules or torch.
    """
    return f"{python} -P -c {shlex.quote(code)}"


def _chain_result(
    result: CompletedProcess[str],
    next_step: Callable[[], CompletedProcess[str]],
) -> CompletedProcess[str]:
    if result.returncode != 0:
        return result
    return next_step()


def install_transformer_nuggets(
    backend: Backend,
    python_executable: str,
    *,
    verbose: bool = False,
    progress: ProgressCallback = _noop_progress,
) -> bool:
    """Install transformer_nuggets only after the target venv can import torch."""
    torch_check = backend.run(
        f"{python_probe(python_executable, 'import torch')} 2>/dev/null",
        check=False,
    )
    if torch_check.returncode != 0:
        progress("Skipping transformer_nuggets install — torch is not importable yet.")
        return False

    progress("Installing transformer_nuggets...")
    with _timed("transformer_nuggets install", progress):
        result = backend.run(
            f"uv pip install --python {python_executable} "
            f"--reinstall-package {TRANSFORMER_NUGGETS_PACKAGE} "
            f"{shlex.quote(TRANSFORMER_NUGGETS_REQUIREMENT)}",
            check=False,
            stream=verbose,
        )
    if result.returncode != 0:
        progress("transformer_nuggets install failed — agent can install manually.")
        return False
    progress("transformer_nuggets install complete.")
    return True


def _setup_lightweight_venv(
    backend: Backend,
    job_dir: str,
    worktree_path: str,
    *,
    verbose: bool = False,
    progress: ProgressCallback = _noop_progress,
    repo: str = "torchtitan",
) -> None:
    """Set up venv for lightweight (pure-Python) repos like torchtitan.

    Clones the base workspace venv (which has torch built), then does
    an editable install of the target repo.
    """
    profile = get_profile(repo)
    workspace = backend.workspace
    base_venv = f"{workspace}/.venv"

    progress("Cloning base venv...")
    with _timed("venv clone", progress):
        for cp_flags in ("-al", "-a"):
            if (
                backend.run(
                    f"cp {cp_flags} {base_venv} {job_dir}/.venv", check=False
                ).returncode
                == 0
            ):
                break
            backend.run(f"rm -rf {job_dir}/.venv", check=False)
        else:
            progress("Venv clone failed, creating fresh venv...")
            backend.run(f"cd {job_dir} && uv venv --python 3.12")

    job_python = f"{job_dir}/.venv/bin/python"

    job_venv = f"{job_dir}/.venv"

    def _last_line(cmd: str) -> str:
        lines = backend.run(cmd, check=False).stdout.strip().splitlines()
        return lines[-1] if lines else ""

    resolved_venv = _last_line(f"realpath {job_venv}") or job_venv
    backend.run(
        f'sed -i "s|{base_venv}|{resolved_venv}|g" {job_venv}/bin/activate {job_venv}/bin/activate.csh {job_venv}/bin/activate.fish {job_venv}/bin/activate.nu 2>/dev/null',
        check=False,
    )
    backend.run(
        f"""sed -i "s|^VIRTUAL_ENV=.*|VIRTUAL_ENV='{resolved_venv}'|" {job_venv}/bin/activate 2>/dev/null""",
        check=False,
    )
    backend.run(
        f'sed -i "1s|#!{base_venv}/bin/python[0-9.]*|#!{resolved_venv}/bin/python|" {job_venv}/bin/* 2>/dev/null',
        check=False,
    )

    progress(f"Editable install ({profile.name})...")
    with _timed("editable install", progress):
        result = backend.run(
            f"cd {worktree_path} && uv pip install --python {job_python} -e .",
            check=False,
            stream=verbose,
        )
    if result.returncode != 0:
        progress("Editable install failed — agent can install manually.")
    else:
        progress("Editable install complete.")
    install_transformer_nuggets(
        backend,
        job_python,
        verbose=verbose,
        progress=progress,
    )


def _try_clone_base_venv(
    backend: Backend,
    job_dir: str,
    worktree_path: str,
    *,
    verbose: bool = False,
    progress: ProgressCallback = _noop_progress,
    repo: str = "pytorch",
) -> bool:
    """Clone base workspace venv + source artifacts instead of rebuilding.

    Copies the venv (hardlinks), rsyncs gitignored source artifacts
    (.so, generated .py) into the worktree, and rewrites editable-install
    paths.  Skips the cmake build dir — if the agent needs to rebuild C++,
    ccache handles it (~3 min with warm cache).
    Falls back to the slow editable-install if anything fails.
    """
    workspace = backend.workspace
    base_venv = f"{workspace}/.venv"

    def _last_line(cmd: str) -> str:
        lines = backend.run(cmd, check=False).stdout.strip().splitlines()
        return lines[-1] if lines else ""

    with _timed("path resolution", progress):
        old_src = _last_line(f"realpath {workspace}/pytorch")
        new_src = _last_line(f"realpath {worktree_path}")
    if not old_src or not new_src or old_src == new_src:
        log.info("fast-path skipped: path resolution failed or same path")
        return False

    with _timed("base torch check", progress):
        has_torch = backend.run(
            f"{python_probe(f'{base_venv}/bin/python', 'import torch')} 2>/dev/null",
            check=False,
        ).returncode
    if has_torch != 0:
        log.info("fast-path skipped: base venv has no torch")
        return False

    with _timed("base torch/source match", progress):
        base_torch_git = _last_line(
            python_probe(
                f"{base_venv}/bin/python",
                'import torch; print(torch.version.git_version or "")',
            )
            + " 2>/dev/null"
        )
        base_source_git = _last_line(f"cd {old_src} && git rev-parse HEAD")
    if not base_torch_git or base_torch_git != base_source_git:
        log.info(
            "fast-path skipped: base torch git %s != source git %s",
            base_torch_git,
            base_source_git,
        )
        return False

    log.info("fast-path clone: %s -> %s", old_src, new_src)
    progress("Cloning base venv (fast path)...")
    with _timed("venv clone", progress):
        for cp_flags in ("-al", "-a"):
            if (
                backend.run(
                    f"cp {cp_flags} {base_venv} {job_dir}/.venv", check=False
                ).returncode
                == 0
            ):
                break
            backend.run(f"rm -rf {job_dir}/.venv", check=False)
        else:
            return False

    def _bail() -> bool:
        backend.run(f"rm -rf {job_dir}/.venv", check=False)
        backend.run(f"cd {new_src} && git clean -fdx 2>/dev/null", check=False)
        return False

    progress("Syncing build artifacts into worktree...")
    with _timed("artifact sync", progress):
        r = backend.run(
            f"rsync -a --ignore-existing --exclude='.git' --exclude='build' "
            f"--exclude='__pycache__' --link-dest={old_src} {old_src}/ {new_src}/",
            check=False,
        )
        if r.returncode not in (0, 23):
            progress(f"fast-path bail: rsync failed (rc={r.returncode})")
            return _bail()
        # scikit-build-core editable installs map torch's native and generated
        # files into build/install/<wheel-tag>/, which the build exclude skips.
        # Copy rather than hardlink so a job rebuild's install step cannot write
        # through to the base workspace.
        r = backend.run(
            f"if [ -d {old_src}/build/install ]; then mkdir -p {new_src}/build && "
            f"rsync -a {old_src}/build/install/ {new_src}/build/install/; fi",
            check=False,
        )
        if r.returncode != 0:
            progress(f"fast-path bail: build/install sync failed (rc={r.returncode})")
            return _bail()

    # rsync --link-dest hardlinks copied artifacts to the base workspace. Later
    # rebuilds can mutate generated version metadata or leave stale native code,
    # so detach files that are expected to differ per checkout.
    backend.run(
        f"find {new_src}/torch "
        f"\\( -name '*.so' -o -path '{new_src}/torch/version.py' "
        f"-o -path '{new_src}/torch/headeronly/version.h' \\) "
        f"-links +1 -exec cp --remove-destination {{}} {{}}.tmp \\; "
        f"-exec mv -f {{}}.tmp {{}} \\;",
        check=False,
    )

    job_python = f"{job_dir}/.venv/bin/python"
    sp_dir = _last_line(
        f"{job_python} -c 'import sysconfig; print(sysconfig.get_path(\"purelib\"))'"
    )
    if not sp_dir:
        progress("fast-path bail: could not resolve site-packages dir")
        return _bail()

    progress("Rewriting venv paths...")
    with _timed("path rewrite", progress):
        job_venv = f"{job_dir}/.venv"
        resolved_venv = _last_line(f"realpath {job_venv}") or job_venv
        backend.run(
            f'sed -i "s|{base_venv}|{resolved_venv}|g" {job_venv}/bin/activate {job_venv}/bin/activate.csh {job_venv}/bin/activate.fish {job_venv}/bin/activate.nu 2>/dev/null',
            check=False,
        )
        backend.run(
            f"""sed -i "s|^VIRTUAL_ENV=.*|VIRTUAL_ENV='{resolved_venv}'|" {job_venv}/bin/activate 2>/dev/null""",
            check=False,
        )
        backend.run(
            f"""sed -i 's|^setenv VIRTUAL_ENV .*|setenv VIRTUAL_ENV "{resolved_venv}"|' {job_venv}/bin/activate.csh 2>/dev/null""",
            check=False,
        )
        backend.run(
            f"""sed -i 's|^set -gx VIRTUAL_ENV .*|set -gx VIRTUAL_ENV "{resolved_venv}"|' {job_venv}/bin/activate.fish 2>/dev/null""",
            check=False,
        )
        backend.run(
            f'sed -i "1s|#!{base_venv}/bin/python[0-9.]*|#!{resolved_venv}/bin/python|" {job_venv}/bin/* 2>/dev/null',
            check=False,
        )

        backend.run(
            f"for f in {sp_dir}/*editable*torch* {sp_dir}/torch*.dist-info/direct_url.json; do "
            f'[ -f "$f" ] && sed -i "s|{old_src}|{new_src}|g" "$f"; done',
            check=False,
        )
        backend.run(f"rm -f {sp_dir}/__pycache__/*editable*torch*.pyc", check=False)

    progress("Installing dev deps (build + test)...")
    with _timed("dev deps", progress):
        r = backend.run(
            f"cd {worktree_path} && "
            f"uv pip install --python {job_python} -r requirements.txt "
            f"{PYTORCH_TEST_REQUIREMENTS}",
            check=False,
            stream=verbose,
        )
        if r.returncode != 0:
            progress(f"fast-path bail: dev deps install failed (rc={r.returncode})")
            return _bail()

    progress("Verifying torch import...")
    with _timed("smoke test", progress):
        smoke = backend.run(
            python_probe(
                job_python,
                "import torch; print(torch.__file__, torch.__version__, torch.cuda.is_available())",
            ),
            check=False,
        )
    if smoke.returncode != 0 or new_src not in smoke.stdout:
        reason = (
            f"rc={smoke.returncode} got={smoke.stdout.strip()!r} "
            f"stderr={smoke.stderr.strip()!r} expected={new_src}"
        )
        progress(f"fast-path bail: smoke test failed: {reason}")
        progress(f"Clone verification failed: {reason}")
        progress("Falling back to full install.")
        return _bail()

    install_transformer_nuggets(
        backend,
        job_python,
        verbose=verbose,
        progress=progress,
    )

    log.info("fast-path complete: %s", smoke.stdout.strip())
    progress(f"Editable install complete (cloned) — {smoke.stdout.strip()}")
    return True


_FALSE_VALUES = {"0", "off", "false", "no", "n"}


def torch_lacks_cuda_on_gpu_host(
    backend: Backend, python: str, build_env_prefix: str = ""
) -> bool:
    """Return True when a GPU host built torch without CUDA or ROCm.

    CMake disables CUDA with only a warning when nvcc is missing, which
    silently yields a CPU-only torch.
    """
    for item in shlex.split(build_env_prefix):
        key, _, value = item.partition("=")
        if key == "USE_CUDA" and value.lower() in _FALSE_VALUES:
            return False
    if backend.run("nvidia-smi -L", check=False).returncode != 0:
        return False
    probe = backend.run(
        python_probe(
            python,
            "import torch, sys; sys.exit(0 if torch.version.cuda or torch.version.hip else 3)",
        ),
        check=False,
    )
    return probe.returncode == 3


def _setup_job_venv(
    backend: Backend,
    job_dir: str,
    worktree_path: str,
    *,
    verbose: bool = False,
    progress: ProgressCallback = _noop_progress,
    build_env_prefix: str = "USE_NINJA=1 ",
    repo: str = "pytorch",
) -> None:
    profile = get_profile(repo)

    if not profile.needs_cpp_build:
        _setup_lightweight_venv(
            backend,
            job_dir,
            worktree_path,
            verbose=verbose,
            progress=progress,
            repo=repo,
        )
        return

    if not _try_clone_base_venv(
        backend,
        job_dir,
        worktree_path,
        verbose=verbose,
        progress=progress,
        repo=repo,
    ):
        log.info("slow-path: full editable install for %s", job_dir)
        with _timed("venv creation", progress):
            backend.run(f"cd {job_dir} && uv venv --python 3.12")

        job_python = f"{job_dir}/.venv/bin/python"
        progress("Installing dev deps (build + test + Triton)...")
        with _timed("dev deps", progress):
            result = backend.run(
                f"cd {worktree_path} && "
                f"uv pip install --python {job_python} -r requirements.txt "
                f"{PYTORCH_TEST_REQUIREMENTS}",
                check=False,
                stream=verbose,
            )
            result = _chain_result(
                result,
                lambda: backend.run(
                    f"cd {worktree_path} && PATH={job_dir}/.venv/bin:$PATH make triton",
                    check=False,
                    stream=verbose,
                ),
            )
        if result.returncode != 0:
            progress("Dev dependency setup incomplete — agent can install manually.")
        pip_verbose = " -v" if verbose else ""
        pip_cmd = f"uv pip install --python {job_python} --no-build-isolation{pip_verbose} -e ."
        re_cc_cfg = f"{backend.workspace}/.re-cc-config"
        re_cc_check = backend.run(f"cat {re_cc_cfg}", check=False)
        if re_cc_check.returncode == 0 and re_cc_check.stdout.strip().isdigit():
            re_cc_jobs = re_cc_check.stdout.strip()
            pip_cmd = f"re-cc -- {pip_cmd}"
            build_env_prefix = f"MAX_JOBS={re_cc_jobs} {build_env_prefix}"
            progress(f"Using re-cc with MAX_JOBS={re_cc_jobs}")
        progress("Editable install (pytorch)... this takes a few minutes")
        with _timed("editable install", progress):
            result = backend.run(
                f"cd {worktree_path} && {build_env_prefix}{pip_cmd}",
                check=False,
                stream=verbose,
            )
        if result.returncode != 0:
            progress("Editable install failed — agent will need to build manually.")
        elif torch_lacks_cuda_on_gpu_host(backend, job_python, build_env_prefix):
            progress(
                "Editable install built torch WITHOUT CUDA — check CUDA_HOME/nvcc and rebuild."
            )
        else:
            progress("Editable install complete.")
        install_transformer_nuggets(
            backend,
            job_python,
            verbose=verbose,
            progress=progress,
        )
