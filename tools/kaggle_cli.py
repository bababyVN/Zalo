"""Kaggle CLI with task-local OAuth storage; never print credentials.

The SDK currently ignores KAGGLE_CONFIG_DIR for OAuth refresh persistence.
Use the existing authorized login and keep renewed access tokens under the
ignored .publish directory rather than writing outside this workspace.
"""
import os
import shutil
from pathlib import Path


def main():
    from kagglesdk.kaggle_creds import KaggleCredentials
    root = Path(__file__).resolve().parents[1]
    directory = Path(os.environ.get("KAGGLE_CONFIG_DIR", root / ".publish" / "kaggle-auth")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "credentials.json"
    original = Path(KaggleCredentials.DEFAULT_CREDENTIALS_FILE).expanduser()
    if not destination.exists() and original.exists():
        shutil.copyfile(original, destination)
        try:
            os.chmod(destination, 0o600)
        except OSError:
            pass
    original_save = KaggleCredentials.save
    def save(self, file_path=None):
        return original_save(self, str(file_path or destination))
    KaggleCredentials.DEFAULT_CREDENTIALS_FILE = str(destination)
    KaggleCredentials.save = save
    os.environ["KAGGLE_CONFIG_DIR"] = str(directory)
    from kaggle.cli import main as cli_main
    cli_main()


if __name__ == "__main__":
    main()
