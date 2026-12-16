"""Exercise project opening and reopen in a hidden app without the builder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def app_env(root, steps):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CALIPER_")}
    env.update(CALIPER_DATA_DIR=str(root / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(root / "user"),
               CALIPER_AGENT_OFFLINE="1",
               CALIPER_TEST_BLUEPRINT_UI=f"patience event; {steps}", CALIPER_TEST_BLUEPRINT_UI_SHOTS=str(root))
    return env


def run(app, root, steps, *args):
    with subprocess.Popen(
        [app, "--hidden", *args], env=app_env(root, steps), cwd=root, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as child:
        log = []
        for line in child.stdout:
            log.append(line)
            if line.startswith("[ui] stopped:"):
                child.terminate()
        status = child.wait()
    output = "".join(log)
    if (
        status != 0
        and (
            "the Vulkan renderer could not start" in output
            or "the Metal renderer could not start" in output
        )
        and os.environ.get("CALIPER_REQUIRE_GPU") != "1"
    ):
        print("caliper_no_builder_project: run skipped: no GPU")
        sys.exit(0)
    assert status == 0 and "[ui] done" in output, output


def locked_recent(app_path, retry):
    import fcntl

    with tempfile.TemporaryDirectory(prefix="caliper-recent-lock-") as temporary:
        root = Path(temporary)
        for name in ("data", "user", "initial", "chosen"):
            (root / name).mkdir()
        chosen = root / "chosen"
        marker = root / "frame"
        released = root / "released"
        steps = (f"page landing; landing section projects; click empty:open-project; "
                 f"landing choose {chosen}; touch {marker}; ")
        if retry:
            steps += f"wait-file {released}; landing recent chosen:OPEN,initial; "
        steps += "quit"
        recent = root / "data/recent-projects.json"
        fd = os.open(root / "data", os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with subprocess.Popen(
                [app_path, "--hidden", "--workspace", str(root / "initial")],
                env=app_env(root, steps), cwd=root, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as app:
                try:
                    log = []
                    for line in app.stdout:
                        log.append(line)
                        assert not line.startswith("[ui] stopped:"), "".join(log)
                        if line.rstrip() == "[ui] touch frame":
                            assert marker.exists(), "".join(log)
                            assert not recent.exists()
                            if retry:
                                fcntl.flock(fd, fcntl.LOCK_UN)
                                released.touch()
                    assert marker.exists(), "".join(log)
                    assert app.wait() == 0, "".join(log)
                    assert any(line.rstrip() == "[ui] done" for line in log), "".join(log)
                    # The app selects the workspace even if its Builder session is unavailable.
                    workspace = f"[session] workspace not opened: {chosen}: "
                    assert any(line.startswith(workspace) for line in log), "".join(log)
                    if retry:
                        records = json.loads(recent.read_text())
                        assert any(Path(p["path"]) == chosen for p in records["projects"]), records
                finally:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    if app.poll() is None:
                        app.terminate()
                        app.wait()
        finally:
            os.close(fd)


def main():
    with tempfile.TemporaryDirectory(prefix="caliper-no-builder-") as temporary:
        root = Path(temporary)
        for name in ("data", "user", "initial", "chosen"):
            (root / name).mkdir()
        chosen = root / "chosen"
        run(sys.argv[1], root,
            f"page landing; landing section projects; landing recent initial:OPEN; "
            f"click button:open-project; landing choose {chosen}; "
            "landing recent chosen:OPEN,initial; page landing; quit", "--workspace", str(root / "initial"))
        records = json.loads((root / "data/recent-projects.json").read_text())
        assert any(Path(p["path"]) == chosen for p in records["projects"]), records
        run(sys.argv[1], root, "landing recent chosen:OPEN,initial; page landing; quit")

    if sys.platform == "darwin":
        locked_recent(sys.argv[1], retry=True)
        locked_recent(sys.argv[1], retry=False)


if __name__ == "__main__":
    main()
