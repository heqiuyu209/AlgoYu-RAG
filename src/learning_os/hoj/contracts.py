"""Bounded internal wire contract. Identity and publication belong to HOJ."""

from __future__ import annotations

import json
import re
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, field_validator, model_validator
from learning_os.hoj.video_text import MAX_VIDEO_BYTES, MAX_VIDEO_MS, SLICE_MS
from learning_os.hoj.pdf_text import MAX_PDF_CHARACTERS

CHUNK_TYPES = frozenset({"concept", "pitfall", "code_template", "timeline", "general"})
DIFFICULTY_TIERS = frozenset({"L1_COURSE", "L2_CONTEST_BASIC", "L3_ADVANCED"})
CANONICAL_TOPIC_PATTERN = r"^[a-z][a-z0-9._-]{0,79}$"
DOC_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
CANONICAL_TOPIC_RE = re.compile(CANONICAL_TOPIC_PATTERN)


def _validate_tags(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    cleaned = []
    seen = set()
    for raw in values:
        tag = raw.strip()
        if not tag or len(tag) > 64 or "\x00" in tag:
            raise ValueError("Invalid topic tag")
        if tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VersionRef(Contract):
    documentId: StrictStr = Field(pattern=r"^[a-f0-9]{32}$")
    version: StrictInt = Field(ge=1, le=2147483647)
    contentHash: StrictStr = Field(pattern=r"^[a-f0-9]{64}$")

    def key(self) -> str:
        return f"{self.documentId}:{self.version}"


class Ingest(VersionRef):
    title: StrictStr = Field(min_length=1, max_length=200)
    format: StrictStr = Field(pattern=r"^(markdown|text|pdf|video)$")
    content: StrictStr = Field(min_length=1, max_length=MAX_PDF_CHARACTERS)
    visibility: StrictStr = Field(default="ADMIN", pattern=r"^(PUBLIC|ADMIN)$")
    isActiveVersion: StrictBool = False
    docState: StrictStr = Field(default="ACTIVE", pattern=r"^(ACTIVE|ARCHIVED|DELETED)$")
    difficultyTier: StrictStr | None = Field(default=None, pattern=r"^(L1_COURSE|L2_CONTEST_BASIC|L3_ADVANCED)$")
    topicTags: list[StrictStr] = Field(default_factory=list, max_length=20)
    canonicalTopicId: StrictStr | None = Field(default=None, pattern=CANONICAL_TOPIC_PATTERN)

    @model_validator(mode="after")
    def content_capacity(self):
        if self.format != "pdf" and len(self.content) > 200000:
            raise ValueError("Text and video retain the existing character limit")
        return self

    @field_validator("title", "content")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("blank text or NUL is not supported")
        return value

    @field_validator("topicTags")
    @classmethod
    def valid_topic_tags(cls, values: list[str]) -> list[str]:
        return _validate_tags(values) or []

    def immutable_identity_json(self) -> str:
        return json.dumps({
            "documentId": self.documentId,
            "version": self.version,
            "contentHash": self.contentHash,
            "title": self.title,
            "format": self.format,
            "content": self.content,
        }, ensure_ascii=False, separators=(",", ":"))


class DocumentStatus(Contract):
    visibility: StrictStr = Field(pattern=r"^(PUBLIC|ADMIN)$")
    docState: StrictStr = Field(pattern=r"^(ACTIVE|ARCHIVED|DELETED)$")
    activeVersion: StrictInt | None = Field(default=None, ge=1, le=2147483647)
    difficultyTier: StrictStr | None = Field(default=None, pattern=r"^(L1_COURSE|L2_CONTEST_BASIC|L3_ADVANCED)$")
    topicTags: list[StrictStr] | None = Field(default=None, max_length=20)
    canonicalTopicId: StrictStr | None = Field(default=None, pattern=CANONICAL_TOPIC_PATTERN)

    @field_validator("topicTags")
    @classmethod
    def valid_topic_tags(cls, values: list[str] | None) -> list[str] | None:
        return _validate_tags(values)


class Retrieve(Contract):
    query: StrictStr = Field(min_length=1, max_length=2000)
    allowedVersions: list[VersionRef] | None = Field(default=None, max_length=500)
    topK: StrictInt = Field(default=5, ge=1, le=10)
    visibilityScope: StrictStr | None = Field(default=None, pattern=r"^(PUBLIC|ALL)$")
    documentIds: list[StrictStr] | None = Field(default=None, max_length=100)
    excludeChunkTypes: list[StrictStr] | None = Field(default=None, max_length=10)
    difficultyTiers: list[StrictStr] | None = Field(default=None, max_length=3)
    topicTags: list[StrictStr] | None = Field(default=None, max_length=20)
    canonicalTopicIds: list[StrictStr] | None = Field(default=None, max_length=20)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError("blank query or NUL is not supported")
        return value

    @field_validator("documentIds")
    @classmethod
    def valid_doc_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        seen = set()
        for value in values:
            if not DOC_ID_PATTERN.fullmatch(value) or value in seen:
                raise ValueError("Invalid or duplicate documentId")
            seen.add(value)
        return values

    @field_validator("excludeChunkTypes")
    @classmethod
    def valid_chunk_types(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        for value in values:
            if value not in CHUNK_TYPES:
                raise ValueError("Invalid chunk type")
        return list(dict.fromkeys(values))

    @field_validator("difficultyTiers")
    @classmethod
    def valid_difficulty_tiers(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        for value in values:
            if value not in DIFFICULTY_TIERS:
                raise ValueError("Invalid difficulty tier")
        return list(dict.fromkeys(values))

    @field_validator("topicTags")
    @classmethod
    def valid_topic_tags(cls, values: list[str] | None) -> list[str] | None:
        return _validate_tags(values)

    @field_validator("canonicalTopicIds")
    @classmethod
    def valid_canonical_topics(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        for value in values:
            if not CANONICAL_TOPIC_RE.fullmatch(value):
                raise ValueError("Invalid canonicalTopicId")
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def require_scope(self):
        if self.allowedVersions is None and self.visibilityScope is None:
            raise ValueError("Either allowedVersions or visibilityScope is required")
        return self


class VideoAsset(Contract):
    assetId: StrictStr = Field(min_length=32, max_length=32, pattern=r"^[a-f0-9]{32}$")
    sourceHash: StrictStr = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
    byteLength: StrictInt = Field(ge=12, le=MAX_VIDEO_BYTES)


class VideoSlice(VideoAsset):
    startMs: StrictInt = Field(ge=0, lt=MAX_VIDEO_MS)
    endMs: StrictInt = Field(ge=1, le=MAX_VIDEO_MS)
    language: StrictStr = Field(default="auto", pattern=r"^(auto|zh|en)$")
    expectedModelHash: StrictStr | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def bounded_slice(self):
        if not 0 < self.endMs - self.startMs <= SLICE_MS:
            raise ValueError("Invalid video slice")
        return self


class ServiceError(Exception):
    def __init__(self, status: int, code: str):
        self.status = status
        self.code = code
        super().__init__(code)
