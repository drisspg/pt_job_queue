from __future__ import annotations

import shutil
from unittest.mock import MagicMock

import pytest

from ptq.application.venv_service import (
    PYTORCH_TEST_REQUIREMENTS,
    TRANSFORMER_NUGGETS_REQUIREMENT,
)
from ptq.infrastructure.backends import LocalBackend
from ptq.workspace import _ensure_ccache_config, build_pytorch, setup_workspace


def _setup_backend(
    workspace: str,
    existing_checkout: bool = True,
    *,
    has_gpu: bool = True,
    torch_has_cuda: bool = True,
) -> MagicMock:
    backend = MagicMock()
    backend.workspace = workspace

    def run_side(cmd: str, check: bool = True, **kw):
        if cmd == f"test -d {workspace}/pytorch/.git":
            return MagicMock(returncode=0 if existing_checkout else 1, stdout="")
        if cmd == "nvidia-smi -L":
            return MagicMock(returncode=0 if has_gpu else 1, stdout="")
        if "torch.version.cuda or torch.version.hip" in cmd:
            return MagicMock(returncode=0 if torch_has_cuda else 3, stdout="")
        return MagicMock(returncode=0, stdout="")

    backend.run = MagicMock(side_effect=run_side)
    return backend


class TestBuildPytorch:
    def test_cpu_only_torch_on_gpu_host_fails(self, tmp_path):
        backend = _setup_backend(str(tmp_path), torch_has_cuda=False)
        with pytest.raises(SystemExit, match="lacks CUDA"):
            build_pytorch(backend)

    def test_cuda_torch_on_gpu_host_succeeds(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        build_pytorch(backend)

    def test_cpu_only_torch_without_gpu_succeeds(self, tmp_path):
        backend = _setup_backend(str(tmp_path), has_gpu=False, torch_has_cuda=False)
        build_pytorch(backend)

    def test_cpu_only_torch_allowed_when_cuda_disabled(self, tmp_path):
        backend = _setup_backend(str(tmp_path), torch_has_cuda=False)
        build_pytorch(backend, build_env_prefix="USE_NINJA=1 USE_CUDA=OFF ")


class TestSetupWorkspace:
    def test_existing_checkout_is_not_reset_without_build(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend, build=False)

        cmds = [call.args[0] for call in backend.run.call_args_list]
        assert not any("git reset --hard origin/main" in cmd for cmd in cmds)

    def test_existing_checkout_is_reset_with_build(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend, build=True)

        cmds = [call.args[0] for call in backend.run.call_args_list]
        assert any("git -C" in cmd and "fetch origin" in cmd for cmd in cmds)
        assert any(
            "git -C" in cmd and "reset --hard origin/main" in cmd for cmd in cmds
        )

    def test_existing_checkout_can_reset_to_custom_ref(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend, build=True, target_ref="upstream/viable/strict")

        cmds = [call.args[0] for call in backend.run.call_args_list]
        assert any("remote add upstream" in cmd for cmd in cmds)
        assert any("git -C" in cmd and "fetch upstream" in cmd for cmd in cmds)
        assert any(
            "git -C" in cmd and "reset --hard upstream/viable/strict" in cmd
            for cmd in cmds
        )

    def test_build_removes_stale_editable_torch_before_install(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend, build=True)

        cmds = [call.args[0] for call in backend.run.call_args_list]
        uninstall = next(
            i
            for i, cmd in enumerate(cmds)
            if f"uv pip uninstall --python {tmp_path}/.venv/bin/python torch" in cmd
        )
        install = next(i for i, cmd in enumerate(cmds) if "pip install -v -e ." in cmd)
        clean = next(i for i, cmd in enumerate(cmds) if "git clean -ffdx" in cmd)
        assert clean < uninstall < install

    def test_installs_test_requirements_in_base_venv(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend)

        cmds = [call.args[0] for call in backend.run.call_args_list]
        assert any(PYTORCH_TEST_REQUIREMENTS in cmd for cmd in cmds)

    def test_installs_transformer_nuggets_when_torch_is_available(self, tmp_path):
        backend = _setup_backend(str(tmp_path))
        setup_workspace(backend, build=True)

        cmds = [call.args[0] for call in backend.run.call_args_list]
        assert any(TRANSFORMER_NUGGETS_REQUIREMENT in cmd for cmd in cmds)
        assert any(
            f"uv pip install --python {tmp_path}/.venv/bin/python" in cmd
            and "--reinstall-package transformer_nuggets" in cmd
            for cmd in cmds
        )


@pytest.mark.skipif(shutil.which("ccache") is None, reason="ccache not installed")
class TestCcacheConfig:
    def test_config_applies_when_ccache_dir_is_exported(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("CCACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("CCACHE_CONFIGPATH", raising=False)
        monkeypatch.delenv("CCACHE_BASEDIR", raising=False)
        monkeypatch.delenv("CCACHE_NOHASHDIR", raising=False)
        monkeypatch.delenv("CCACHE_HASHDIR", raising=False)
        backend = LocalBackend(workspace=str(tmp_path / "ws"))

        _ensure_ccache_config(backend)

        effective = backend.run("ccache --get-config base_dir; ccache --get-config hash_dir")
        assert effective.stdout.split() == [str(home), "false"]
