#!/usr/bin/env python3
"""Generate MkDocs examples navigation, index, pages, and media assets from registry/examples.toml.

Reads active entries from registry/examples.toml via scripts/registry_examples.py.
During an MkDocs build, docs-theme/gen_examples.py calls generate() through
mkdocs-gen-files to emit virtual Markdown pages, examples/.nav.yml, and copied
media assets without committing generated files under docs/examples/.

Usage:
  generate_examples_docs.py [--root <repo_root>] [--stdout]
"""

from __future__ import annotations

import argparse
import html
import json
import pathlib
import re
import sys
import tomllib
import urllib.parse
from typing import Any

try:
    import registry_examples
except ModuleNotFoundError:  # pragma: no cover - package import fallback
    from scripts import registry_examples

NAV_REL = "examples/.nav.yml"
INDEX_REL = "examples/index.md"
ASSETS_PREFIX = "examples/assets"
GENERATED_COMMENT = "<!-- Generated at MkDocs build time by scripts/generate_examples_docs.py. -->"

_PLAIN_YAML_SCALAR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]*\Z")
_BACKTICK_RUN_RE = re.compile(r"`+")


def _repo_name(repository: str) -> str:
    parsed = urllib.parse.urlsplit(repository)
    segments = [seg for seg in parsed.path.split("/") if seg]
    if segments:
        name = segments[-1]
        if name.endswith(".git") and len(name) > 4:
            name = name[:-4]
        return name
    return parsed.netloc or repository


def _md_link_text(text: str) -> str:
    return text.replace("[", "\\[").replace("]", "\\]")


def _pinned_repo_link(entry: dict[str, Any]) -> str:
    repo_url = entry["repository"]
    commit = entry["commit"]
    label = _md_link_text(f"{_repo_name(repo_url)}@{commit[:8]}")
    return f"[{label}]({repo_url}/tree/{commit})"


def _yaml_nav_title(title: str) -> str:
    if _PLAIN_YAML_SCALAR_RE.fullmatch(title):
        return title
    return json.dumps(title, ensure_ascii=False)


def _fence_for(text: str) -> str:
    longest = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    return "`" * max(3, longest + 1)


def _asset_suffix(rel_path: str) -> str:
    return pathlib.PurePosixPath(rel_path).suffix


def _caliper_min_phrase(caliper_min: str) -> str:
    if registry_examples.EXAMPLE_SEMVER_RE.fullmatch(caliper_min):
        return f"Caliper version `{caliper_min}` or later"
    return f"Caliper commit `{caliper_min}` or later"


def _blockquote(text: str) -> list[str]:
    return [f"> {line}" if line else ">" for line in text.splitlines()]


def render_nav(entries: list[dict[str, Any]]) -> str:
    """Render virtual examples/.nav.yml preserving registry order."""
    lines = [
        "# Generated at MkDocs build time by scripts/generate_examples_docs.py.",
        "nav:",
        "  - index.md",
        "  - MNIST: mnist.md",
    ]
    for entry in entries:
        title = _yaml_nav_title(entry["title"])
        lines.append(f"  - {title}: {entry['slug']}.md")
    return "\n".join(lines) + "\n"


def render_index(entries: list[dict[str, Any]]) -> str:
    """Render virtual examples/index.md with MNIST first, then external examples."""
    lines: list[str] = [
        "---",
        "kind: index",
        "---",
        "",
        GENERATED_COMMENT,
        "",
        "# Examples",
        "",
        (
            "This section documents runnable workflows built on Caliper Py. "
            "Install Caliper App and Caliper Py on [Installation](../introduction/installation.md) "
            "before you run an example. "
            "For the C++ instrument that trains the same network with LibTorch, "
            "see [MNIST Example](../instruments/mnist-example.md)."
        ),
        "",
        "## Example Catalog",
        "",
        "### MNIST",
        "",
        (
            "[MNIST](mnist.md) is the built-in PyTorch demo in Caliper App for live training, "
            "Caliper Web, notebook, and agent workflows. "
            "It tracks edge detectors, digit clusters, filter ablation, and Class Separation, which projects "
            "the 10-D softmax probabilities of MNIST test digits across steps."
        ),
    ]

    for entry in entries:
        title = entry["title"]
        link_title = _md_link_text(title)
        slug = entry["slug"]
        repo_link = _pinned_repo_link(entry)
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                f"[{link_title}]({slug}.md) tracks the pinned repository {repo_link}.",
                "",
                *_blockquote(entry["question"]),
                "",
                entry["summary"],
            ]
        )

    return "\n".join(lines) + "\n"


def render_example_page(
    entry: dict[str, Any],
    *,
    poster_name: str,
    video_name: str | None = None,
    playback_name: str | None = None,
) -> str:
    """Render one virtual examples/<slug>.md page for an active registry entry."""
    title = entry["title"]
    link_title = _md_link_text(title)
    repo_link = _pinned_repo_link(entry)
    caliper_min = _caliper_min_phrase(entry["caliper_min"])

    lines: list[str] = [
        GENERATED_COMMENT,
        "",
        f"# {title}",
        "",
        entry["summary"],
        "",
        (
            f"This example uses instrument ID `{entry['id']}` from {repo_link} "
            f"at commit `{entry['commit']}`. "
            f"It requires {caliper_min}. "
            "Install Caliper App and Caliper Py on [Installation](../introduction/installation.md) first."
        ),
        "",
        f"![{link_title}](assets/{poster_name})",
    ]

    if video_name:
        esc_poster = html.escape(f"../assets/{poster_name}", quote=True)
        esc_video = html.escape(f"../assets/{video_name}", quote=True)
        lines.extend(
            [
                "",
                f'<video controls preload="metadata" poster="{esc_poster}">',
                f'  <source src="{esc_video}">',
                "</video>",
            ]
        )

    lines.extend(
        [
            "",
            "## Research Question",
            "",
            entry["question"],
        ]
    )

    if playback_name:
        playback_ext = pathlib.PurePosixPath(playback_name).suffix.lower()
        lines.extend(["", "## Recorded Playback", ""])
        if playback_ext == ".calrec":
            esc_playback = html.escape(f"../assets/{playback_name}", quote=True)
            esc_poster = html.escape(f"../assets/{poster_name}", quote=True)
            lines.extend(
                [
                    (
                        f"This replay loads [{playback_name}](assets/{playback_name}) in Caliper Web with WebGPU. "
                        "A browser without WebGPU shows the poster image instead."
                    ),
                    "",
                    "<div>",
                    '<script type="module" src="../../assets/caliper-replay/caliper-replay.js"></script>',
                    "<caliper-replay",
                    f'  src="{esc_playback}"',
                    '  wasm-base="../../assets/caliper-replay/wasm/"',
                    f'  fallback="{esc_poster}"',
                    '  height="260"',
                    "></caliper-replay>",
                    "</div>",
                ]
            )
        else:
            lines.append(
                f"The recorded playback file [{playback_name}](assets/{playback_name}) "
                "stores a captured run for offline inspection."
            )

    lines.extend(
        [
            "",
            "## System Requirements",
            "",
            "This example needs an environment that meets these requirements:",
            "",
        ]
    )
    for req in entry["requirements"]:
        lines.append(f"- {req}")

    if entry["slug"] == "stable-diffusion":
        lines.extend([
            "", "## GB10 Capture and LoRA Training", "",
            "On Linux aarch64, the NVIDIA GB10 uses CUDA for capture and LoRA training.",
            "Caliper Web on the Mac shows image previews, activation maps and DAAM word maps during capture.",
            "During training, it shows samples, adapter norms and loss.",
            "",
            "**Model 3D** and **Word Attribution** still require a Mac producer.",
            "These instruments use Metal on the machine that runs the model.",
            "Linux support needs the producer changes in "
            "[#405](https://github.com/sternbild-org/caliper/pull/405), "
            "[#406](https://github.com/sternbild-org/caliper/pull/406) and "
            "[#407](https://github.com/sternbild-org/caliper/pull/407).",
            "The example must also allocate its live tensors on CUDA.",
            "",
            "On the GB10, activate the Python environment with CUDA-enabled PyTorch, Caliper Py and the pinned example.",
            "For a live capture, run this command.",
            "",
            "```sh",
            "CALIPER_SESSION=0 caliper-diffusion --live --with-daam --no-export \\",
            "  --wait-viewer 30 --hold-seconds 60",
            "```",
            "",
            "For a separate LoRA run, use a new output folder on the GB10.",
            "",
            "```sh",
            'run_dir=$(mktemp -d "$HOME/caliper-lora.XXXXXXXX")',
            'CALIPER_SESSION=0 CALIPER_RUN_ID=finetune-1 CALIPER_RUN_DIR="$run_dir" \\',
            '  CALIPER_RUN_LINK_FILE="$run_dir/link.txt" \\',
            "  python -m caliper_diffusion.finetune --steps 200 --sample-every 50",
            "```",
            "",
            "Each run prints a private HTTP link. In a Mac terminal, replace both instances of `PORT` with the port from that link.",
            "Replace `gb10` with the SSH host name.",
            "",
            "```sh",
            "ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:PORT:127.0.0.1:PORT gb10",
            "```",
            "",
            "With the tunnel open, paste the full link into a browser on the Mac.",
            "After the run, press Control-C in the Mac terminal to close the tunnel.",
            "",
            "## Mac Demo", "",
            "The commands below install the demo, open Caliper App and start a separate capture.",
            "You can also install the demo through **Settings > Demos**.",
            "Launch opens the workspace. The first capture downloads any missing model files.",
            "",
            "When the capture starts, return to Home and press `F4` to open **Sessions**.",
            "Select the local stream and choose **Attach**, or paste its URL and choose **Attach link**.",
            "Return to Home and launch **Stable Diffusion** again.",
            "**Model 3D** and **Word Attribution** share the same 51 U-Net evaluations.",
            "",
            "**Fine-Tune** compares two independent 200-step runs on 24 NOAA photos.",
            "Each run saves a sample every 50 steps. The current app does not support checkpoint forks.",
            "Use the tabs to inspect all three views. The optional `caliper-diffusion-demo` command stops on",
            "design warnings in **Word Attribution** with this pin.",
        ])
    elif entry["slug"] == "circuit-trace":
        lines.extend([
            "", "## Projects Row", "",
            "Home lists the Circuit Trace installation status under **Projects**.",
            "The pinned repository has no instrument manifests or managed producer script.",
            "Use the terminal commands below to start its view.",
        ])

    lines.extend(
        [
            "",
            "## Execution Steps",
            "",
            "Follow these steps to install and run the example from the pinned commit:",
        ]
    )
    for idx, step in enumerate(entry["run_steps"], start=1):
        fence = _fence_for(step["command"])
        lines.extend(
            [
                "",
                f"{idx}. {step['summary']}",
                "",
                f"    {fence}sh",
            ]
        )
        for cmd_line in step["command"].splitlines():
            lines.append(f"    {cmd_line}")
        lines.append(f"    {fence}")

    return "\n".join(lines) + "\n"


def generate(
    root: pathlib.Path,
) -> tuple[list[str], dict[str, str], dict[str, pathlib.Path]]:
    """Load registry/examples.toml and return (problems, rendered_files, binary_assets)."""
    root_path = pathlib.Path(root).resolve()
    try:
        entries = registry_examples.load_examples(root_path)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError) as exc:
        return [str(exc)], {}, {}

    rendered_files: dict[str, str] = {}
    binary_assets: dict[str, pathlib.Path] = {}

    rendered_files[NAV_REL] = render_nav(entries)
    rendered_files[INDEX_REL] = render_index(entries)

    for entry in entries:
        slug = entry["slug"]
        media = entry["media"]

        poster_rel = media["poster"]
        poster_suffix = _asset_suffix(poster_rel)
        poster_name = f"{slug}{poster_suffix}"
        poster_dest = f"{ASSETS_PREFIX}/{poster_name}"
        binary_assets[poster_dest] = root_path / poster_rel

        video_name: str | None = None
        video_rel = media.get("video", "")
        if video_rel:
            video_ext = _asset_suffix(video_rel)
            video_name = f"{slug}-video{video_ext}"
            video_dest = f"{ASSETS_PREFIX}/{video_name}"
            binary_assets[video_dest] = root_path / video_rel

        playback_name: str | None = None
        playback_rel = entry.get("playback", "")
        if playback_rel:
            playback_ext = _asset_suffix(playback_rel)
            playback_name = f"{slug}{playback_ext}"
            playback_dest = f"{ASSETS_PREFIX}/{playback_name}"
            if playback_dest in binary_assets:
                playback_name = f"{slug}-playback{playback_ext}"
                playback_dest = f"{ASSETS_PREFIX}/{playback_name}"
            binary_assets[playback_dest] = root_path / playback_rel

        rendered_files[f"examples/{slug}.md"] = render_example_page(
            entry,
            poster_name=poster_name,
            video_name=video_name,
            playback_name=playback_name,
        )

    return [], rendered_files, binary_assets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="print rendered virtual files to stdout",
    )
    args = parser.parse_args(argv)

    problems, rendered_files, binary_assets = generate(args.root.resolve())
    if problems:
        for problem in problems:
            print(problem)
        print(f"{len(problems)} problem(s) in examples documentation generator")
        return 1
    if args.stdout:
        for rel, content in rendered_files.items():
            sys.stdout.write(f"=== {rel} ===\n{content}\n")
    else:
        print(
            f"Examples documentation valid: {len(rendered_files)} virtual file(s), "
            f"{len(binary_assets)} binary asset(s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
