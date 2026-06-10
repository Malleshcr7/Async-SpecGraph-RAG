"""Flask web UI entrypoint."""

from __future__ import annotations

import yaml

from app import create_app


def main() -> None:
    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    web_cfg = config.get("web", {})

    app = create_app("config.yaml")
    app.run(
        host=web_cfg.get("host", "0.0.0.0"),
        port=web_cfg.get("port", 5000),
        debug=web_cfg.get("debug", True),
        threaded=True,
    )


if __name__ == "__main__":
    main()
