"""Flask application factory."""

from __future__ import annotations

from flask import Flask


def create_app(config_path: str = "config.yaml") -> Flask:
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config["PIPELINE_CONFIG"] = config_path

    from app.routes import bp

    app.register_blueprint(bp)
    return app
