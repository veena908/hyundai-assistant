"""Set a new password for an existing account (passwords are stored hashed and can't be recovered).

    python scripts/reset_password.py someone@example.com
"""
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException  # noqa: E402

from app.auth import hash_password, normalize_email, validate_credentials  # noqa: E402
from app.db import connect, init_db  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/reset_password.py someone@example.com")
    init_db()
    email = normalize_email(sys.argv[1])
    with connect() as conn:
        if conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone() is None:
            sys.exit(f"No account with the email {email}.")
    password = getpass.getpass("New password: ")
    if password != getpass.getpass("Repeat new password: "):
        sys.exit("Passwords don't match.")
    try:
        validate_credentials(email, password)
    except HTTPException as exc:
        sys.exit(exc.detail)
    with connect() as conn:
        uid = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()[0]
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), uid))
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (uid,))  # sign out everywhere
    print(f"Password updated for {email}.")


if __name__ == "__main__":
    main()
