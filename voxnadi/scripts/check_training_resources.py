"""Read the Mac's resource state and resumable study progress, without mutation."""

from __future__ import annotations

import json
from pathlib import Path

from local_resource_guard import reasons, snapshot


def main():
    project = Path(__file__).resolve().parents[1]
    state = snapshot()
    queues = {}
    for name, relative in {
        "mfcc_wavlm": "artifacts/experiments/language-10k-v1/continuation_status.json",
        "all_families": "artifacts/experiments/full-ser-32k-v1/status.json",
    }.items():
        path = project / relative
        if path.exists():
            queues[name] = json.loads(path.read_text())
    print(
        json.dumps(
            {
                "resources": state,
                "startup_blockers": reasons(state, startup=True),
                "queues": queues,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
