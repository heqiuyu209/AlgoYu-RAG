"""Phase 3 tests: payload status sync, >500 role-filtered retrieval, chunk_type tagging,
metadata filtering, HOJ_RAG_MIN_SCORE, and PairedKnowledgeIndex synchronization.
"""

from __future__ import annotations

import json
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from learning_os.hoj.auth import RequestAuth, now_ms, signature
from learning_os.hoj.contracts import DocumentStatus, Ingest, Retrieve
from learning_os.hoj.dual_index import ContextIndex
from learning_os.hoj.index import KnowledgeIndex, classify_chunk_type, digest
from learning_os.hoj.paired_index import PairedKnowledgeIndex
from learning_os.hoj.service import create_app

KEY = "55" * 32


class FixtureEmbedder:
    dimension = 3

    def embed(self, texts):
        out = []
        for text in texts:
            if "LOW_SCORE" in text:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([1.0, 0.0, 0.0])
        return out

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FixtureReranker:
    def score(self, query, texts, deadline, inference, active=None):
        return [1.0 for _ in texts]


def _signed_post(client, path, body):
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    deadline = str(now_ms() + 60000)
    request_id = uuid.uuid4().hex
    headers = {
        "content-type": "application/json",
        "x-hoj-request-id": request_id,
        "x-hoj-deadline": deadline,
        "x-hoj-signature": signature(bytes.fromhex(KEY), path, request_id, deadline, raw),
    }
    return client.post(path, content=raw, headers=headers)


def _doc(doc_id, version=1, content="# 概念\n\n前缀和说明", **kwargs):
    return {
        "documentId": doc_id,
        "version": version,
        "contentHash": digest(content),
        "title": f"讲义-{doc_id[:6]}",
        "format": "markdown",
        "content": content,
    } | kwargs


@pytest.fixture
def rag_app(tmp_path):
    store = QdrantClient(location=":memory:")
    index = KnowledgeIndex(store, FixtureEmbedder(), tmp_path / "state.sqlite3")
    auth = RequestAuth(KEY, tmp_path / "state.sqlite3")
    with TestClient(create_app(index, auth), raise_server_exceptions=False) as client:
        yield client, index, store
    store.close()


def test_chunk_type_auto_tagging():
    assert classify_chunk_type("video", "00:00-01:00", "讲解") == "timeline"
    assert classify_chunk_type("markdown", "讲义 / 3. 多语言标准实现", "```cpp```") == "code_template"
    assert classify_chunk_type("markdown", "常见易错点与适用边界", "注意溢出") == "pitfall"
    assert classify_chunk_type("markdown", "关键讲解时间轴", "- [00:10] 入门") == "timeline"
    assert classify_chunk_type("markdown", "核心算法原理与推导", "状态转移") == "concept"
    assert classify_chunk_type("markdown", "附录", "补充") == "general"


def test_status_endpoint_requires_hmac_and_switches_active_version(rag_app):
    client, _index, _store = rag_app
    doc_id = "1" * 32
    path = f"/internal/v1/documents/{doc_id}/status"
    status_body = {"visibility": "PUBLIC", "docState": "ACTIVE", "activeVersion": 2}
    assert client.post(path, json=status_body).status_code == 401

    v1 = _doc(doc_id, version=1, content="# 概念\n\n第一版内容", visibility="PUBLIC", isActiveVersion=True)
    v2 = _doc(doc_id, version=2, content="# 概念\n\n第二版内容", visibility="ADMIN", isActiveVersion=False)
    assert _signed_post(client, "/internal/v1/ingest", v1).status_code == 200
    assert _signed_post(client, "/internal/v1/ingest", v2).status_code == 200

    res = _signed_post(client, path, {
        "visibility": "PUBLIC",
        "docState": "ACTIVE",
        "activeVersion": 2,
        "difficultyTier": "L2_CONTEST_BASIC",
        "topicTags": ["dijkstra", "shortest-path"],
        "canonicalTopicId": "graph.shortest_path.dijkstra",
    })
    assert res.status_code == 200 and res.json()["updated"] is True

    found = _signed_post(client, "/internal/v1/retrieve", {
        "query": "内容",
        "visibilityScope": "PUBLIC",
        "topK": 5,
    })
    assert found.status_code == 200
    items = found.json()["items"]
    assert len(items) == 1 and items[0]["version"] == 2

    assert _signed_post(client, path, {"visibility": "ADMIN", "docState": "ACTIVE", "activeVersion": None}).status_code == 200
    empty = _signed_post(client, "/internal/v1/retrieve", {"query": "内容", "visibilityScope": "PUBLIC", "topK": 5})
    assert empty.status_code == 200 and empty.json()["items"] == []
    retry_v2 = _signed_post(client, "/internal/v1/ingest", v2)
    assert retry_v2.status_code == 200 and retry_v2.json()["state"] == "INDEXED"


def test_exclude_code_template_and_metadata_filters(rag_app):
    client, _index, _store = rag_app
    doc_id = "2" * 32
    content = (
        "# 核心算法原理与推导\n\n"
        "Dijkstra 每次取距离最小的点进行松弛。\n\n"
        "# 3. 多语言标准实现\n\n"
        "```cpp\nint main() { /* FULL_AC_CODE */ }\n```\n\n"
        "# 5. 常见易错点与适用边界\n\n"
        "不能处理负权边。"
    )
    d = _doc(
        doc_id,
        content=content,
        visibility="PUBLIC",
        isActiveVersion=True,
        difficultyTier="L2_CONTEST_BASIC",
        topicTags=["dijkstra"],
        canonicalTopicId="graph.shortest_path.dijkstra",
    )
    assert _signed_post(client, "/internal/v1/ingest", d).status_code == 200

    res = _signed_post(client, "/internal/v1/retrieve", {
        "query": "Dijkstra",
        "visibilityScope": "PUBLIC",
        "topK": 10,
        "excludeChunkTypes": ["code_template"],
        "difficultyTiers": ["L2_CONTEST_BASIC"],
        "topicTags": ["dijkstra"],
        "canonicalTopicIds": ["graph.shortest_path.dijkstra"],
    })
    assert res.status_code == 200
    items = res.json()["items"]
    assert len(items) == 2
    assert all("FULL_AC_CODE" not in item["excerpt"] for item in items)
    assert set(items[0]) == {
        "documentId", "version", "contentHash", "chunkId", "chunkHash",
        "chunkIndex", "title", "excerpt", "headingPath", "score",
    }

    wrong_tier = _signed_post(client, "/internal/v1/retrieve", {
        "query": "Dijkstra",
        "visibilityScope": "PUBLIC",
        "topK": 5,
        "difficultyTiers": ["L3_ADVANCED"],
    })
    assert wrong_tier.status_code == 200 and wrong_tier.json()["items"] == []


def test_over_500_docs_role_filtered_retrieval_and_isolation(rag_app):
    client, index, _store = rag_app
    with patch.object(index, "client", index.client):
        for i in range(520):
            is_public = i < 510
            doc_id = f"{i + 1:032x}"
            d = _doc(
                doc_id,
                content=f"# 概念\n\n{'ADMIN_SECRET' if not is_public else 'PUBLIC_DOC'} #{i}",
                visibility="PUBLIC" if is_public else "ADMIN",
                isActiveVersion=True,
            )
            index.ingest(Ingest.model_validate(d), now_ms() + 60000)

    pub = _signed_post(client, "/internal/v1/retrieve", {
        "query": "公开文档",
        "visibilityScope": "PUBLIC",
        "topK": 10,
    })
    assert pub.status_code == 200
    items = pub.json()["items"]
    assert len(items) == 10
    assert all("ADMIN_SECRET" not in item["excerpt"] for item in items)

    admin_only = _signed_post(client, "/internal/v1/retrieve", {
        "query": "secret",
        "visibilityScope": "PUBLIC",
        "documentIds": [f"{515:032x}"],
        "topK": 5,
    })
    assert admin_only.status_code == 200 and admin_only.json()["items"] == []


def test_min_score_filters_low_relevance_candidates(tmp_path):
    store = QdrantClient(location=":memory:")
    index = KnowledgeIndex(store, FixtureEmbedder(), tmp_path / "state.sqlite3", min_score=0.5)
    try:
        good = _doc("a" * 32, content="# 概念\n\n高相关内容", visibility="PUBLIC", isActiveVersion=True)
        bad = _doc("b" * 32, content="# 概念\n\nLOW_SCORE 无关内容", visibility="PUBLIC", isActiveVersion=True)
        index.ingest(Ingest.model_validate(good), now_ms() + 60000)
        index.ingest(Ingest.model_validate(bad), now_ms() + 60000)
        res = index.retrieve(Retrieve.model_validate({
            "query": "查询",
            "visibilityScope": "PUBLIC",
            "topK": 5,
        }), now_ms() + 60000)
        assert len(res["items"]) == 1
        assert res["items"][0]["documentId"] == "a" * 32
    finally:
        store.close()


def test_paired_index_status_sync_keeps_raw_and_context_payloads_equal(tmp_path):
    store = QdrantClient(location=":memory:")
    embedder = FixtureEmbedder()
    context = ContextIndex(store, embedder, tmp_path / "context.sqlite3", collection="hoj_ctx_test")
    paired = PairedKnowledgeIndex(store, embedder, tmp_path / "raw.sqlite3", context=context, reranker=FixtureReranker())
    try:
        doc_id = "c" * 32
        d = _doc(doc_id, content="# 概念\n\n双索引测试", visibility="ADMIN", isActiveVersion=False)
        paired.ingest(Ingest.model_validate(d), now_ms() + 60000)
        status = DocumentStatus.model_validate({
            "visibility": "PUBLIC",
            "docState": "ACTIVE",
            "activeVersion": 1,
            "difficultyTier": "L1_COURSE",
            "canonicalTopicId": "basics.prefix_sum",
        })
        paired.update_document_status(doc_id, status, now_ms() + 60000)
        raw_pts = store.scroll("hoj_knowledge_v1", limit=10, with_payload=True)[0]
        ctx_pts = store.scroll("hoj_ctx_test", limit=10, with_payload=True)[0]
        assert len(raw_pts) == len(ctx_pts) == 1
        assert raw_pts[0].payload == ctx_pts[0].payload
        assert raw_pts[0].payload["visibility"] == "PUBLIC"
        assert raw_pts[0].payload["is_active_version"] is True
        assert raw_pts[0].payload["canonical_topic_id"] == "basics.prefix_sum"
        res = paired.retrieve(Retrieve.model_validate({
            "query": "双索引",
            "visibilityScope": "PUBLIC",
            "topK": 3,
        }), now_ms() + 60000)
        assert len(res["items"]) == 1
    finally:
        store.close()
