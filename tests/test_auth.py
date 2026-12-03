import pytest

from codecoach.inference import auth


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB_PATH", str(tmp_path / "users.db"))
    auth._failed.clear()
    auth.init_db()


def test_register_and_login_roundtrip():
    user = auth.register("Ann@Example.com", "correct horse", "Ann")
    assert user["email"] == "ann@example.com"
    assert auth.authenticate("ann@example.com", "correct horse")["id"] == user["id"]


def test_password_is_not_stored_in_plaintext():
    auth.register("a@b.co", "correct horse", "A")
    import sqlite3

    stored = sqlite3.connect(auth.DB_PATH).execute("SELECT password_hash FROM users").fetchone()[0]
    assert "correct horse" not in stored and stored.startswith("scrypt$")


@pytest.mark.parametrize(
    "email,password,name",
    [("bad-email", "longenough", "A"), ("a@b.co", "short", "A"), ("a@b.co", "longenough", "")],
)
def test_register_validation(email, password, name):
    with pytest.raises(auth.AuthError):
        auth.register(email, password, name)


def test_duplicate_email_rejected():
    auth.register("a@b.co", "longenough", "A")
    with pytest.raises(auth.AuthError) as exc:
        auth.register("A@B.co", "longenough", "B")
    assert exc.value.status == 409


def test_wrong_password_and_unknown_user_same_error():
    auth.register("a@b.co", "longenough", "A")
    for email, pw in [("a@b.co", "wrongwrong"), ("nobody@b.co", "whatever1")]:
        with pytest.raises(auth.AuthError) as exc:
            auth.authenticate(email, pw)
        assert exc.value.status == 401 and exc.value.message == "Invalid email or password."


def test_lockout_after_repeated_failures():
    auth.register("a@b.co", "longenough", "A")
    for _ in range(auth.MAX_FAILED_ATTEMPTS):
        with pytest.raises(auth.AuthError):
            auth.authenticate("a@b.co", "wrongwrong")
    with pytest.raises(auth.AuthError) as exc:
        auth.authenticate("a@b.co", "longenough")
    assert exc.value.status == 429


def test_session_lifecycle():
    user = auth.register("a@b.co", "longenough", "A")
    token = auth.create_session(user["id"])
    assert auth.user_for_token(token)["email"] == "a@b.co"
    auth.delete_session(token)
    assert auth.user_for_token(token) is None
    assert auth.user_for_token(None) is None


def test_expired_session_rejected(monkeypatch):
    user = auth.register("a@b.co", "longenough", "A")
    token = auth.create_session(user["id"])
    monkeypatch.setattr(auth.time, "time", lambda: 9e12)
    assert auth.user_for_token(token) is None
