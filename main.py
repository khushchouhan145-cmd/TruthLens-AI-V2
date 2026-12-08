"""Production/hosted WSGI entrypoint for TruthLens AI V2 (Embarko compatible)."""

import os
import shutil
from pathlib import Path


def _bootstrap_seed_data(base_dir: Path, data_dir: Path) -> None:
    """Copy bundled seed SQLite DB and RAG index into DATA_DIR on first boot."""
    data_dir.mkdir(parents=True, exist_ok=True)

    seed_db = base_dir / "seed_data" / "seed.sqlite"
    target_db = data_dir / "db.sqlite3"
    if seed_db.is_file() and not target_db.exists():
        shutil.copy2(seed_db, target_db)

    seed_index_dir = base_dir / "seed_data" / "rag_index"
    target_index_dir = data_dir / "rag_index"
    if seed_index_dir.is_dir():
        target_index_dir.mkdir(parents=True, exist_ok=True)
        for src in seed_index_dir.iterdir():
            if src.is_file():
                dst = target_index_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "truthlens.settings")
    if "PORT" in os.environ:
        os.environ.setdefault("DEBUG", "False")

    data_dir = os.environ.get("DATA_DIR")
    if data_dir:
        _bootstrap_seed_data(base_dir, Path(data_dir))

    import django
    from django.core.management import call_command

    django.setup()
    call_command("migrate", interactive=False)
    call_command("collectstatic", interactive=False, clear=False)

    from truthlens.wsgi import application

    port = int(os.environ.get("PORT", "8000"))
    try:
        from waitress import serve

        serve(application, host="0.0.0.0", port=port)
    except ImportError:
        from wsgiref.simple_server import make_server

        with make_server("0.0.0.0", port, application) as httpd:
            httpd.serve_forever()


if __name__ == "__main__":
    main()
