"""Exercise project opening and reopen in a hidden app without the builder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def run(app, root, steps, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CALIPER_")}
    env.update(CALIPER_DATA_DIR=str(root / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(root / "user"),
               CALIPER_AGENT_OFFLINE="1", CALIPER_EXIT_AFTER="120",
               CALIPER_TEST_BLUEPRINT_UI=steps, CALIPER_TEST_BLUEPRINT_UI_SHOTS=str(root))
    result = subprocess.run([app, "--hidden", *args], env=env, cwd=root, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)
    assert result.returncode == 0 and "[ui] done" in result.stdout, result.stdout


def main():
    with tempfile.TemporaryDirectory(prefix="caliper-no-builder-") as temporary:
        root = Path(temporary)
        for name in ("data", "user", "initial", "chosen"):
            (root / name).mkdir()
        chosen = root / "chosen"
        run(sys.argv[1], root,
            f"wait 60; setup dismiss; page landing; key f2; landing choose {chosen}; "
            "landing recent chosen:OPEN; page landing; quit", "--workspace", str(root / "initial"))
        records = json.loads((root / "data/recent-projects.json").read_text())
        assert any(Path(p["path"]) == chosen for p in records["projects"]), records
        run(sys.argv[1], root, "wait 60; setup dismiss; landing recent chosen:OPEN; page landing; quit")

    if sys.platform == "darwin":
        import fcntl
        with tempfile.TemporaryDirectory(prefix="caliper-recent-lock-") as temporary:
            root = Path(temporary)
            for name in ("data", "user", "initial", "chosen"):
                (root / name).mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("CALIPER_")}
            env.update(CALIPER_DATA_DIR=str(root / "data"), CALIPER_USER_INSTRUMENTS_DIR=str(root / "user"),
                       CALIPER_AGENT_OFFLINE="1", CALIPER_EXIT_AFTER="120",
                       CALIPER_TEST_BLUEPRINT_UI=f"wait 60; setup dismiss; page landing; key f2; "
                       f"landing choose {root / 'chosen'}; touch {root / 'frame'}; quit")
            fd = os.open(root / "data", os.O_RDONLY)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                with (root / "app.log").open("w+") as log:
                    app = subprocess.Popen([sys.argv[1], "--hidden", "--workspace", str(root / "initial")],
                                           env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
                    try:
                        end = time.monotonic() + 90
                        while time.monotonic() < end:
                            log.flush()
                            if "[ui] done" in (root / "app.log").read_text(errors="replace"):
                                break
                            assert app.poll() is None, "the app exited before the UI script completed"
                            time.sleep(0.05)
                        assert (root / "frame").exists(), "the frame stopped while the recent list was locked"
                        assert app.wait(timeout=120) == 0
                    finally:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                        if app.poll() is None:
                            app.terminate()
                            app.wait(timeout=120)
            finally:
                os.close(fd)


if __name__ == "__main__":
    main()
