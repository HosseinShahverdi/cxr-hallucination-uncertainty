"""Save summary tables to results/ and push them. Refuses anything with patient-level rows."""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_PATIENT = re.compile(r"patient\d+", re.I)


def save_result(df, name, index=True):
    """Write results/<name>.csv. Only aggregate tables: CheXpert Plus rows must not be committed."""
    text = df.to_csv(index=index)
    if _PATIENT.search(text):
        raise ValueError(f"{name} contains patient IDs, not saved to the repo")
    path = REPO / "results" / f"{name}.csv"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    print("saved", path.relative_to(REPO))


def push(message, paths=("src", "results", "configs", "README.md", "requirements.txt")):
    """Commit the given paths and push to main."""
    def git(*args):
        r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(re.sub(r"//[^@/\s]+@", "//***@", r.stderr or r.stdout))
        return r.stdout.strip()

    git("config", "user.name", "Hossein Shahverdi")
    git("config", "user.email", "HosseinShahverdi@users.noreply.github.com")
    git("add", *paths)

    if git("status", "--porcelain", "--untracked-files=no"):
        git("commit", "-q", "-m", message)
    git("pull", "-q", "--rebase", "origin", "main")
    git("push", "-q", "origin", "HEAD:main")
    print("pushed:", git("log", "--oneline", "-1"))
