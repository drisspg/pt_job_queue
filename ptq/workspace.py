from __future__ import annotations

import shlex
from collections.abc import Callable
from subprocess import CompletedProcess

from rich.console import Console

from ptq.application.venv_service import (
    PYTORCH_TEST_REQUIREMENTS,
    install_transformer_nuggets,
    python_probe,
    torch_lacks_cuda_on_gpu_host,
)
from ptq.infrastructure.backends import Backend
from ptq.repo_profiles import RepoProfile, available_repos, get_profile

console = Console()


def _chain_result(
    result: CompletedProcess[str],
    next_step: Callable[[], CompletedProcess[str]],
) -> CompletedProcess[str]:
    if result.returncode != 0:
        return result
    return next_step()


def setup_workspace(
    backend: Backend,
    *,
    build: bool = False,
    re_cc_jobs: int = 0,
    build_env_prefix: str = "USE_NINJA=1 ",
    extras: list[str] | None = None,
    target_ref: str = "origin/main",
) -> None:
    workspace = backend.workspace

    console.print(f"[bold]Setting up workspace at {workspace}[/bold]")

    console.print("Creating workspace directories...")
    backend.run(f"mkdir -p {workspace}/jobs {workspace}/scripts")

    _ensure_ccache_config(backend)

    # Always clone pytorch; clone extras only if requested
    extras_set = set(extras or [])
    for name in available_repos():
        if name != "pytorch" and name not in extras_set:
            continue
        profile = get_profile(name)
        repo_target_ref = target_ref if name == "pytorch" else "origin/main"
        reset_checkout = build or repo_target_ref != "origin/main"
        _clone_repo(
            backend,
            workspace,
            profile,
            reset=reset_checkout,
            target_ref=repo_target_ref,
        )

    console.print("Installing Python 3.12 via uv...")
    backend.run("uv python install 3.12", check=False)

    console.print("Creating venv...")
    backend.run(f"cd {workspace} && uv venv --python 3.12", check=False)

    console.print("Installing build dependencies...")
    result = backend.run(
        f"cd {workspace} && uv pip install --python .venv/bin/python "
        f"-r {workspace}/pytorch/requirements-build.txt {PYTORCH_TEST_REQUIREMENTS}",
        check=False,
        stream=True,
    )
    result = _chain_result(result, lambda: _install_triton(backend, workspace))

    if result.returncode != 0:
        raise SystemExit("Installing build dependencies failed.")

    if build:
        build_pytorch(backend, re_cc_jobs=re_cc_jobs, build_env_prefix=build_env_prefix)

    install_transformer_nuggets(
        backend,
        f"{workspace}/.venv/bin/python",
        verbose=True,
        progress=console.print,
    )

    console.print("Deploying helper scripts...")
    deploy_scripts(backend)

    console.print("[bold green]Workspace setup complete.[/bold green]")


def _clone_repo(
    backend: Backend,
    workspace: str,
    profile: RepoProfile,
    *,
    reset: bool,
    target_ref: str,
) -> None:
    repo_dir = f"{workspace}/{profile.dir_name}"
    existing = backend.run(f"test -d {repo_dir}/.git", check=False)

    if existing.returncode == 0:
        if not reset:
            console.print(f"{profile.name} checkout already exists, keeping it.")
            return

        console.print(
            f"{profile.name} checkout already exists, resetting to {target_ref}..."
        )
        _reset_checkout(backend, repo_dir, profile, target_ref)
        if profile.uses_custom_worktree_tool:
            backend.run(
                f"cd {repo_dir} && git submodule sync && git submodule update --init --recursive --progress",
                stream=True,
            )
        return

    console.print(f"Cloning {profile.name}...")
    backend.run(
        f"git clone --progress {profile.clone_url} {repo_dir}",
        stream=True,
    )
    if reset:
        _reset_checkout(backend, repo_dir, profile, target_ref)
    if profile.uses_custom_worktree_tool:
        backend.run(
            f"cd {repo_dir} && git submodule update --init --recursive --progress",
            stream=True,
        )


def _remote_for_target_ref(target_ref: str) -> str | None:
    """Identify remote-tracking refs that setup can fetch before reset."""
    if target_ref.startswith("origin/"):
        return "origin"
    if target_ref.startswith("upstream/"):
        return "upstream"
    return None


def _reset_checkout(
    backend: Backend, repo_dir: str, profile: RepoProfile, target_ref: str
) -> None:
    """Reset the seed checkout to a verified commit-ish before dependency setup."""
    remote = _remote_for_target_ref(target_ref)
    if remote == "upstream":
        remote_url = shlex.quote(profile.clone_url)
        backend.run(
            f"git -C {repo_dir} remote get-url upstream >/dev/null 2>&1 || "
            f"git -C {repo_dir} remote add upstream {remote_url}"
        )
    if remote is not None:
        backend.run(f"git -C {repo_dir} fetch {shlex.quote(remote)}", stream=True)
    else:
        backend.run(f"git -C {repo_dir} fetch origin", stream=True)

    target_commit = shlex.quote(f"{target_ref}^{{commit}}")
    target = shlex.quote(target_ref)
    exists = backend.run(
        f"git -C {repo_dir} rev-parse --verify {target_commit}", check=False
    )
    if exists.returncode != 0:
        raise SystemExit(f"Target ref not found: {target_ref}")
    backend.run(f"git -C {repo_dir} reset --hard {target}", stream=True)


def _install_triton(backend: Backend, workspace: str) -> CompletedProcess[str]:
    r = backend.run(
        f"cd {workspace}/pytorch && PATH={workspace}/.venv/bin:$PATH make triton",
        check=False,
        stream=True,
    )
    return r


def build_pytorch(
    backend: Backend, *, re_cc_jobs: int = 0, build_env_prefix: str = "USE_NINJA=1 "
) -> None:
    workspace = backend.workspace
    console.print(
        "[bold]Building PyTorch from source (this may take a while)...[/bold]"
    )

    # Full nuke before build: mirrors Driss's local workflow and avoids stale
    # build graphs after upstream renames/deletes. -ff also removes nested
    # repositories such as the FetchContent NCCL clone, so the build re-fetches
    # them at the current pin instead of reusing an old release.
    console.print("Nuking local PyTorch checkout artifacts before build...")
    backend.run(
        f"cd {workspace}/pytorch && git clean -ffdx && git submodule sync && git submodule update --init --recursive",
        check=False,
        stream=True,
    )

    # The previous editable install leaves a scikit-build-core import hook
    # (_editable_skbc_torch.pth) pointing at the build tree just deleted. Every
    # venv Python subprocess in pip's isolated build re-runs it with an empty
    # sys.path, which broke NCCL's version-header script ("No module named
    # 'subprocess'"). Remove it before rebuilding.
    backend.run(
        f"uv pip uninstall --python {workspace}/.venv/bin/python torch",
        check=False,
        stream=True,
    )

    pip_cmd = f"{workspace}/.venv/bin/pip install -v -e ."
    if re_cc_jobs > 0:
        pip_cmd = f"re-cc -- {workspace}/.venv/bin/pip install -v -e ."
        build_env_prefix = f"MAX_JOBS={re_cc_jobs} {build_env_prefix}"
        console.print(f"[bold]Using re-cc with MAX_JOBS={re_cc_jobs}[/bold]")
        backend.run(f"echo {re_cc_jobs} > {workspace}/.re-cc-config")

    # Scope PATH/VIRTUAL_ENV to the target venv so CMake subprojects
    # (notably NNPACK's FIND_PACKAGE(PythonInterp)) don't resolve `python`
    # from whatever env invoked us (e.g. `uv run` from pt_job_queue/.venv,
    # which lacks build deps like `six`).
    env_scope = f"env -u VIRTUAL_ENV PATH={workspace}/.venv/bin:$PATH "

    result = backend.run(
        f"cd {workspace}/pytorch && {build_env_prefix}{env_scope}{pip_cmd}",
        check=False,
        stream=True,
    )
    if result.returncode != 0:
        raise SystemExit("Build failed.")

    console.print("Running smoke test...")
    smoke = backend.run(
        python_probe(
            f"{workspace}/.venv/bin/python",
            "import torch; print(torch.__version__, torch.cuda.is_available())",
        ),
    )
    console.print(f"[green]Smoke test: {smoke.stdout.strip()}[/green]")
    # Every job clones this seed, so a CPU-only build must not pass silently.
    if torch_lacks_cuda_on_gpu_host(
        backend, f"{workspace}/.venv/bin/python", build_env_prefix
    ):
        raise SystemExit(
            "Built torch lacks CUDA on a GPU host; check CUDA_HOME and that nvcc exists."
        )
    console.print("[bold green]Build complete.[/bold green]")


def deploy_scripts(backend: Backend) -> None:
    from pathlib import Path

    from ptq.config import load_config

    workspace = backend.workspace
    scripts_dir = Path(__file__).parent.parent / "scripts"
    backend.run(f"mkdir -p {workspace}/scripts")

    import shutil

    dest_dir = Path(workspace.replace("~", str(Path.home()))) / "scripts"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for script in scripts_dir.glob("*.sh"):
        shutil.copy2(script, dest_dir / script.name)

    backend.run(f"chmod +x {workspace}/scripts/*.sh")

    cfg = load_config()
    if cfg.build_env:
        build_env_script = "\n".join(
            f"export {key}={value}" for key, value in cfg.build_env.items()
        )
        backend.run(
            f"cat > {workspace}/scripts/.build-env << 'BUILD_ENV_EOF'\n"
            f"{build_env_script}\n"
            f"BUILD_ENV_EOF"
        )


def _ensure_ccache_config(backend: Backend) -> None:
    """Make ccache hits portable across job worktrees under $HOME.

    `ccache --set-config` writes the file ccache actually reads, which is
    $CCACHE_DIR/ccache.conf when CCACHE_DIR is exported rather than
    ~/.config/ccache/ccache.conf.
    """
    result = backend.run("which ccache", check=False)
    if result.returncode != 0:
        console.print("[yellow]ccache not found, skipping config.[/yellow]")
        return

    home = backend.run("echo $HOME", check=False).stdout.strip()
    wanted = {"base_dir": home, "hash_dir": "false"}
    for key, value in wanted.items():
        current = backend.run(f"ccache --get-config {key}", check=False)
        if current.stdout.strip() == value:
            continue
        backend.run(f"ccache --set-config {key}={shlex.quote(value)}")
        console.print(f"Configured ccache {key}={value}")
