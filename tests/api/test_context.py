"""Domain context endpoints: data dictionary mapping and image descriptions."""
import io

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from api.main import create_app
from api.sessions import SessionStore
from src.agent.fake_llm import ScriptedChatModel
from tests.api.test_dataset import upload

DICTIONARY_REPLY = '{"age": "Customer age in years", "ghost": "Not a real column"}'


@pytest.fixture
def scripted_llm():
    """Fast model answers with a dictionary mapping, vision model with an image description."""
    replies = {"fast": DICTIONARY_REPLY, "vision": "A bar chart"}
    return lambda task: ScriptedChatModel(messages=iter([AIMessage(content=replies[task])]))


def post_dictionary(client, sid, content=b"age: Customer age in years", name="dict.txt"):
    return client.post(f"/api/sessions/{sid}/context/dictionary",
                       files={"file": (name, io.BytesIO(content), "text/plain")})


def post_image(client, sid, name="chart.png"):
    return client.post(f"/api/sessions/{sid}/context/image",
                       files={"file": (name, io.BytesIO(b"\x89PNG fake"), "image/png")})


def test_dictionary_maps_columns_and_updates_profile(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = post_dictionary(client, sid)
    assert r.status_code == 200
    # Names the model invented are dropped from the response and never applied.
    assert r.json() == {"mapped": {"age": "Customer age in years"}}
    cols = {c["name"]: c for c in client.get(f"/api/sessions/{sid}/dataset").json()["columns"]}
    assert cols["age"]["description"] == "Customer age in years"
    assert cols["salary"]["description"] == "No domain context provided."


def test_dictionary_unparseable_reply_maps_nothing(sid, tmp_path, sample_csv):
    llm = lambda task: ScriptedChatModel(messages=iter([AIMessage(content="not json")]))
    app = create_app(SessionStore(str(tmp_path)), llm_factory=llm, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        new_sid = c.post("/api/sessions").json()["session_id"]
        upload(c, new_sid, sample_csv)
        assert post_dictionary(c, new_sid).json() == {"mapped": {}}


def test_dictionary_rejects_wrong_extension(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = post_dictionary(client, sid, name="dict.pdf")
    assert r.status_code == 422 and "Unsupported file type" in r.json()["error"]


def test_dictionary_rejects_non_utf8(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = post_dictionary(client, sid, content=b"\xff\xfe\x00bad")
    assert r.status_code == 422 and "UTF-8" in r.json()["error"]


def test_image_description_is_returned_and_attached(client, sid, sample_csv, tmp_path):
    upload(client, sid, sample_csv)
    r = post_image(client, sid, name="chart.png")
    assert r.status_code == 200
    assert r.json() == {"label": "chart.png", "description": "A bar chart"}
    session = client.app.state.store.get(sid)
    assert session.dco.external_context["images"] == [{"label": "chart.png", "description": "A bar chart"}]


def test_image_vision_failure_is_502(sid, tmp_path, sample_csv):
    def failing():
        raise RuntimeError("vision model unavailable")
        yield  # a generator: the error surfaces when the model is called

    llm = lambda task: ScriptedChatModel(messages=failing())
    app = create_app(SessionStore(str(tmp_path)), llm_factory=llm, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        new_sid = c.post("/api/sessions").json()["session_id"]
        upload(c, new_sid, sample_csv)
        r = post_image(c, new_sid)
    assert r.status_code == 502
    assert r.json() == {"error": "Image description failed: vision model unavailable"}


def test_image_is_stored_under_a_safe_fixed_name(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = post_image(client, sid, name="we'ird ../na me.PNG")
    assert r.status_code == 200
    session = client.app.state.store.get(sid)
    assert (session.dir / "image.png").is_file()
    assert r.json()["label"] == "na me.PNG"


def test_image_rejects_wrong_extension(client, sid, sample_csv):
    upload(client, sid, sample_csv)
    r = post_image(client, sid, name="chart.gif")
    assert r.status_code == 422 and "Unsupported file type" in r.json()["error"]


@pytest.mark.parametrize("post", [post_dictionary, post_image])
def test_context_requires_a_dataset(client, sid, post):
    r = post(client, sid)
    assert r.status_code == 404 and r.json() == {"error": "No dataset loaded"}


@pytest.mark.parametrize("post", [post_dictionary, post_image])
def test_context_needs_a_key_without_an_llm(post, tmp_path, sample_csv, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("EDA_FAKE_LLM", raising=False)
    app = create_app(SessionStore(str(tmp_path)), llm_factory=None, checkpointer=InMemorySaver())
    with TestClient(app) as c:
        sid = c.post("/api/sessions").json()["session_id"]
        upload(c, sid, sample_csv)
        r = post(c, sid)
    assert r.status_code == 422
    assert r.json() == {"error": "Needs a Groq API key: add your own in Settings"}
