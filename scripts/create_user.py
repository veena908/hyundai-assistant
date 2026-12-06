"""Create a user account from the command line.

    python scripts/create_user.py someone@example.com
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException  # noqa: E402

from app.auth import create_user  # noqa: E402
from app.db import init_db  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/create_user.py <email>")
    init_db()
    full_name = input("Full name: ")
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    try:
        user_id = create_user(sys.argv[1], password, full_name)
    except HTTPException as exc:
        sys.exit(exc.detail)
    print(f"Created user {sys.argv[1]} (id {user_id}).")


if __name__ == "__main__":
    main()
