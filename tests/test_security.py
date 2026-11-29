import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.config import Settings
from tests.conftest import KEY_A


def test_there_is_no_default_api_key(tmp_path):
    assert Settings(_env_file=None).api_keys == []
    with pytest.raises(RuntimeError, match="API_KEYS"):
        create_app(Settings(_env_file=None, db_path=str(tmp_path / "x.db")))
    with pytest.raises(ValueError):
        Settings(_env_file=None, api_keys=["dev-key-change-in-production"])


def test_comma_separated_keys_are_accepted(monkeypatch):
    monkeypatch.setenv("API_KEYS", f"{KEY_A},another-key-123456789")
    assert len(Settings(_env_file=None).api_keys) == 2


@pytest.mark.parametrize("path", ["/documents", "/sessions", "/stats"])
def test_endpoints_need_a_key(app, path):
    assert TestClient(app).get(path).status_code == 401


def test_guessing_keys_is_throttled_even_when_the_key_changes(app, settings):
    http = TestClient(app)
    codes = [http.get("/sessions", headers={"X-API-Key": f"guess-{i}"}).status_code for i in range(15)]
    assert codes[: settings.auth_failures_per_minute] == [401] * settings.auth_failures_per_minute
    assert set(codes[settings.auth_failures_per_minute:]) == {429}


def test_request_rate_limit_per_key(app, settings, alice):
    settings.rate_limit_per_minute = 3
    assert [alice.get("/sessions").status_code for _ in range(4)] == [200, 200, 200, 429]


def test_another_key_cannot_see_or_change_my_data(alice, bob):
    doc_id = alice.upload().json()["document_id"]
    alice.ask(session="mine")
    assert bob.get("/sessions").json()["count"] == 0
    assert bob.get("/documents").json()["documents"] == []
    assert bob.get("/sessions/mine/history").status_code == 404
    assert bob.delete("/sessions/mine").status_code == 404
    assert bob.delete(f"/documents/{doc_id}").status_code == 404
    assert bob.ask(session="mine").status_code == 404
    assert bob.post("/chat/stream", json={"query": "hello there", "session_id": "mine"}).status_code == 404
    assert bob.ask().json()["status"] == "no_evidence"  # my documents are not searched for them
    assert alice.get("/sessions/mine/history").status_code == 200


def test_directory_ingest_ignores_any_path_from_the_caller(alice, tmp_path, settings):
    secret = tmp_path / "private"
    secret.mkdir()
    (secret / "salaries.txt").write_text("PRIVATE salary list", encoding="utf-8")
    response = alice.post("/ingest/directory", json={"directory_path": str(secret)})
    assert response.status_code == 200 and response.json()["results"] == []
    (tmp_path / "inbox" / "ok.txt").write_text("NOTES\n\nFrom the inbox.", encoding="utf-8")
    assert alice.post("/ingest/directory").json()["results"][0]["file"] == "ok.txt"


def test_upload_limits(alice):
    assert alice.upload("big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413
    assert alice.upload("run.exe", b"MZ").status_code == 400
    assert alice.upload("broken.pdf", b"not a pdf").status_code == 400
    assert alice.upload("../../evil.txt", b"NOTES\n\nhello").json()["file"] == "evil.txt"


def test_same_file_is_not_indexed_twice(alice):
    alice.upload()
    assert alice.upload("copy.txt").json()["status"] == "already_indexed"
    assert len(alice.get("/documents").json()["documents"]) == 1


def test_deleted_document_stops_being_searched(alice):
    doc_id = alice.upload().json()["document_id"]
    assert alice.post("/search", json={"query": "revenue"}).json()["results"]
    assert alice.delete(f"/documents/{doc_id}").status_code == 200
    assert alice.post("/search", json={"query": "revenue"}).json()["results"] == []


def test_empty_session_can_be_deleted(alice):
    session_id = alice.post("/sessions/new").json()["session_id"]
    assert alice.delete(f"/sessions/{session_id}").status_code == 200


def test_web_page_has_a_strict_content_security_policy(app):
    response = TestClient(app).get("/")
    assert response.status_code == 200 and "default-src 'self'" in response.headers["content-security-policy"]


def test_internal_errors_do_not_leak_details(app, alice):
    def explode(*_a, **_k):
        raise RuntimeError("secret path C:/private")

    app.state.db.list_documents = explode
    response = alice.get("/documents")
    assert response.status_code == 500 and "secret" not in response.text


def test_evaluation_without_a_judge_model_says_why(alice):
    sample = {"question": "q", "ground_truth": "a", "generated_answer": "a", "retrieved_contexts": ["a"]}
    response = alice.post("/evaluate", json={"samples": [sample]})
    assert response.status_code == 503 and "API_KEY" in response.json()["detail"]


def test_demo_visitors_can_chat_privately_but_change_nothing(settings, llm):
    from tests.conftest import FakeEmbedder, fake_reranker

    settings.demo_mode, settings.demo_chats_per_day = True, 3
    http = TestClient(create_app(settings, llm=llm, embedder=FakeEmbedder(), reranker=fake_reranker))
    ann, ben = {"X-Visitor-Id": "visitor-ann-000000"}, {"X-Visitor-Id": "visitor-ben-000000"}

    assert len(http.get("/documents", headers=ann).json()["documents"]) == 2  # samples are preloaded
    body = http.post("/chat", headers=ann, json={"query": "What was total revenue?", "session_id": "a1"}).json()
    assert body["docs_retrieved"] > 0
    assert http.get("/sessions", headers=ben).json()["count"] == 0
    assert http.get("/sessions/a1/history", headers=ben).status_code == 404

    doc_id = http.get("/documents", headers=ann).json()["documents"][0]["id"]
    upload = {"file": ("x.txt", b"NOTES\n\nx", "text/plain")}
    assert http.post("/ingest/file", headers=ann, files=upload).status_code == 403
    assert http.post("/ingest/samples", headers=ann).status_code == 403
    assert http.delete(f"/documents/{doc_id}", headers=ann).status_code == 403
    assert http.get("/stats", headers=ann).status_code == 403

    codes = [http.post("/chat", headers=ben, json={"query": f"Revenue question {i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]  # daily cap shared by all visitors


def test_visitor_header_is_ignored_outside_demo_mode(app):
    assert TestClient(app).get("/sessions", headers={"X-Visitor-Id": "visitor-ann-000000"}).status_code == 401


def test_demo_browsing_does_not_use_up_the_question_limit(settings, llm):
    from tests.conftest import FakeEmbedder, fake_reranker

    settings.demo_mode, settings.demo_chats_per_minute = True, 2
    http = TestClient(create_app(settings, llm=llm, embedder=FakeEmbedder(), reranker=fake_reranker))
    visitor = {"X-Visitor-Id": "visitor-ann-000000"}
    assert {http.get("/sessions", headers=visitor).status_code for _ in range(20)} == {200}
    codes = [http.post("/chat", headers=visitor, json={"query": f"Revenue {i}?"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_a_turn_is_never_saved_into_another_keys_session(app):
    app.state.db.create_session("owner-one", "shared-id")
    with pytest.raises(PermissionError):
        app.state.db.add_turn("owner-two", "shared-id", "q", "a", {})
    assert app.state.db.get_history("owner-one", "shared-id") == []
