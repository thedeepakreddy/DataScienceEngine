"""The person's profile: an age check (only the birth year is kept) and an optional phone number, per workspace."""
import datetime as dt

A = {"X-Engine-Tenant": "user-profile-a"}
B = {"X-Engine-Tenant": "user-profile-b"}


def years_ago(n: int, extra_days: int = 0) -> str:
    today = dt.date.today()
    try:
        d = today.replace(year=today.year - n)
    except ValueError:  # 29 February
        d = today.replace(year=today.year - n, day=28)
    return (d - dt.timedelta(days=extra_days)).isoformat()


def test_new_workspace_has_not_answered(client):
    p = client.get("/v2/tenant/profile", headers=A).json()
    assert p["answeredAt"] is None and p["ageConfirmed"] is None and p["minAge"] == 13


def test_keeps_only_the_birth_year_and_the_phone(client):
    born = years_ago(30)
    r = client.put("/v2/tenant/profile", headers=A, json={"birth_date": born, "phone": "+44 20 7946-0958"})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["ageConfirmed"] is True and p["birthYear"] == int(born[:4]) and p["phone"] == "+442079460958"
    assert born not in r.text  # the full date is never stored or returned
    # Another workspace sees nothing.
    assert client.get("/v2/tenant/profile", headers=B).json()["answeredAt"] is None


def test_under_thirteen_is_not_confirmed(client):
    p = client.put("/v2/tenant/profile", headers=B, json={"birth_date": years_ago(13, extra_days=-1)}).json()
    assert p["ageConfirmed"] is False
    p = client.put("/v2/tenant/profile", headers=B, json={"birth_date": years_ago(13)}).json()
    assert p["ageConfirmed"] is True


def test_bad_answers_get_plain_messages(client):
    future = (dt.date.today() + dt.timedelta(days=3)).isoformat()
    for body, code in [({"birth_date": future}, "bad_date"), ({"birth_date": "2001-02-30"}, "bad_date"), ({"phone": "call me"}, "bad_phone")]:
        r = client.put("/v2/tenant/profile", headers=A, json=body)
        assert r.status_code == 400 and r.json()["code"] == code, r.text


def test_skipping_and_clearing_the_phone(client):
    h = {"X-Engine-Tenant": "user-profile-c"}
    p = client.put("/v2/tenant/profile", headers=h, json={"skipped": True}).json()
    assert p["skipped"] is True and p["answeredAt"] and p["ageConfirmed"] is None
    client.put("/v2/tenant/profile", headers=h, json={"phone": "07700 900123"})
    assert client.get("/v2/tenant/profile", headers=h).json()["phone"] == "07700900123"
    assert client.put("/v2/tenant/profile", headers=h, json={"phone": "0044 7700 900123"}).json()["phone"] == "+447700900123"
    p = client.put("/v2/tenant/profile", headers=h, json={"phone": ""}).json()
    assert p["phone"] is None and p["skipped"] is False


def test_needs_a_workspace(client):
    assert client.put("/v2/tenant/profile", json={"skipped": True}).status_code == 400
