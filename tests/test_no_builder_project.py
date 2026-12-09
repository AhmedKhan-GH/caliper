"""Exercise project opening and reopen in a hidden app without the builder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def app_env(root, steps):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CALIPER_")}
    env.update(CALIPER_DATA_DIR=str(root / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(root / "user"),
               CALIPER_AGENT_OFFLINE="1", CALIPER_EXIT_AFTER="120",
               CALIPER_TEST_BLUEPRINT_UI=steps, CALIPER_TEST_BLUEPRINT_UI_SHOTS=str(root))
    return env


def run(app, root, steps, *args):
    result = subprocess.run([app, "--hidden", *args], env=app_env(root, steps), cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)
    if (
        result.returncode != 0
        and (
            "the Vulkan renderer could not start" in result.stdout
            or "the Metal renderer could not start" in result.stdout
        )
        and os.environ.get("CALIPER_REQUIRE_GPU") != "1"
    ):
        print("caliper_no_builder_project: run skipped: no GPU")
        sys.exit(0)
    assert result.returncode == 0 and "[ui] done" in result.stdout, result.stdout


def locked_recent(app_path, retry):
    import fcntl

    with tempfile.TemporaryDirectory(prefix="caliper-recent-lock-") as temporary:
        root = Path(temporary)
        for name in ("data", "user", "initial", "chosen"):
            (root / name).mkdir()
        chosen = root / "chosen"
        marker = root / "frame"
        released = root / "released"
        steps = f"wait 60; page landing; key f2; landing choose {chosen}; touch {marker}; "
        if retry:
            steps += f"wait-file {released}; landing recent chosen:OPEN,initial; "
        steps += "quit"
        log_path = root / "app.log"
        recent = root / "data/recent-projects.json"
        fd = os.open(root / "data", os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with log_path.open("w") as log, subprocess.Popen(
                [app_path, "--hidden", "--workspace", str(root / "initial")],
                env=app_env(root, steps), cwd=root, stdout=log, stderr=subprocess.STDOUT,
            ) as app:
                try:
                    end = time.monotonic() + 90
                    while not marker.exists() and app.poll() is None and time.monotonic() < end:
                        time.sleep(0.05)
                    assert marker.exists(), log_path.read_text(errors="replace")
                    assert not recent.exists()
                    if retry:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                        released.touch()
                    assert app.wait(timeout=120) == 0, log_path.read_text(errors="replace")
                    assert "[ui] done" in log_path.read_text(errors="replace")
                    if retry:
                        records = json.loads(recent.read_text())
                        assert any(Path(p["path"]) == chosen for p in records["projects"]), records
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    if app.poll() is None:
                        app.terminate()
                        app.wait(timeout=120)
        finally:
            os.close(fd)


def main():
    with tempfile.TemporaryDirectory(prefix="caliper-no-builder-") as temporary:
        root = Path(temporary)
        for name in ("data", "user", "initial", "chosen"):
            (root / name).mkdir()
        chosen = root / "chosen"
        run(sys.argv[1], root,
            f"wait 60; page landing; key f2; landing choose {chosen}; "
            "landing recent chosen:OPEN,initial; page landing; quit", "--workspace", str(root / "initial"))
        records = json.loads((root / "data/recent-projects.json").read_text())
        assert any(Path(p["path"]) == chosen for p in records["projects"]), records
        run(sys.argv[1], root, "wait 60; landing recent chosen:OPEN,initial; page landing; quit")

    if sys.platform == "darwin":
        locked_recent(sys.argv[1], retry=True)
        locked_recent(sys.argv[1], retry=False)


if __name__ == "__main__":
    main()
