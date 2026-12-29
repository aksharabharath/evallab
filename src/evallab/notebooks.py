"""Optional notebook execution in Docker via papermill (Phase 4)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable


def build_papermill_docker_command(
    notebook_path: str | Path,
    output_path: str | Path,
    image: str = "quay.io/jupyter/scipy-notebook:latest",
    mount_dir: str | Path = ".",
    parameters: dict[str, Any] | None = None,
    kernel: str = "python3",
) -> list[str]:
    """Build a `docker run ... papermill` command for one notebook."""
    mount = Path(mount_dir).resolve()
    nb = Path(notebook_path).resolve()
    out = Path(output_path).resolve()
    try:
        nb_rel = nb.relative_to(mount)
    except ValueError as exc:
        raise ValueError(f"Notebook {nb} must be inside mount_dir {mount}") from exc
    try:
        out_rel = out.relative_to(mount)
    except ValueError as exc:
        raise ValueError(f"Output {out} must be inside mount_dir {mount}") from exc

    command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{mount}:/workspace",
        "-w",
        "/workspace",
        image,
        "papermill",
        str(nb_rel),
        str(out_rel),
        "-k",
        kernel,
    ]
    for key, value in (parameters or {}).items():
        command.extend(["-p", str(key), str(value)])
    return command


def run_notebooks_in_docker(
    notebook_paths: Iterable[str | Path],
    output_dir: str | Path,
    image: str = "quay.io/jupyter/scipy-notebook:latest",
    mount_dir: str | Path = ".",
    parameters: dict[str, Any] | None = None,
    timeout: int | None = None,
    dry_run: bool = False,
) -> list[list[str]]:
    """Execute notebooks in Docker via papermill. Returns commands used."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not dry_run and shutil.which("docker") is None:
        raise RuntimeError("Docker is not available. Install Docker or use --dry-run to print commands.")

    commands: list[list[str]] = []
    for notebook in notebook_paths:
        nb_path = Path(notebook)
        out_path = out_dir / f"{nb_path.stem}.executed.ipynb"
        command = build_papermill_docker_command(
            nb_path,
            out_path,
            image=image,
            mount_dir=mount_dir,
            parameters=parameters,
        )
        commands.append(command)
        if dry_run:
            print(" ".join(command))
        else:
            subprocess.run(command, check=True, timeout=timeout)
    return commands
