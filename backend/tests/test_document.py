import pytest
import faiss

from pathlib import Path

from app.document import DocumentChunk, chunk_pages, extract_pages
from app.rag import (
    EXTERNAL_NOTE,
    EXTERNAL_QUOTA_NOTE,
    EXTERNAL_UNVERIFIED_NOTE,
    AcademicAssistant,
    REFUSAL,
    _excerpt,
    _format_history,
)
from app.main import AskRequest
from app.vector_store import (
    LOCAL_EMBEDDING_VERSION,
    RegulationsIndex,
    _index_metadata_matches,
    _local_embed,
)


def test_chunk_pages_keeps_page_and_heading_metadata() -> None:
    pages = [(7, "## Attendance Requirements\n\nStudents must attend 75 percent of classes.")]

    chunks = chunk_pages(pages, chunk_size=80, overlap=10)

    assert chunks
    assert chunks[0].page == 7
    assert chunks[0].section == "Attendance Requirements"
    assert "75 percent" in chunks[0].text


def test_chunk_pages_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_pages([(1, "Academic rules")], chunk_size=10, overlap=10)


def test_excerpt_is_bounded_and_refusal_is_exact() -> None:
    assert len(_excerpt("word " * 100)) <= 240
    assert _excerpt(
        "General rules apply. 85% attendance is required for course promotion.",
        "Can I write exams with attendance?",
    ) == "85% attendance is required for course promotion."
    assert REFUSAL == (
        "I couldn't find this information in the official academic regulations document. "
        "Please consult the university administration for clarification."
    )


def test_chunks_do_not_cross_section_boundaries() -> None:
    pages = [(4, "## Attendance\nThe attendance rule.\n## Grading\nThe grading rule.")]

    chunks = chunk_pages(pages, chunk_size=200, overlap=20)

    assert [(chunk.section, chunk.text) for chunk in chunks] == [
        ("Attendance", "## Attendance\nThe attendance rule."),
        ("Grading", "## Grading\nThe grading rule."),
    ]


def test_local_embeddings_are_deterministic_without_external_vectorizer() -> None:
    first = _local_embed(["attendance requirement minimum", "minimum attendance requirement"])
    second = _local_embed(["attendance requirement minimum", "minimum attendance requirement"])

    assert first.shape == (2, 4096)
    assert (first == second).all()
    assert float(first[0] @ first[1]) == pytest.approx(1.0)


def test_legacy_local_index_is_rebuilt_after_embedding_algorithm_change() -> None:
    legacy_metadata = {
        "source_sha256": "source",
        "embedding_model": "gemini-embedding-001",
        "embedding_mode": "local",
    }
    current_metadata = {
        **legacy_metadata,
        "local_embedding_version": LOCAL_EMBEDDING_VERSION,
    }

    assert not _index_metadata_matches(
        legacy_metadata,
        "source",
        "gemini-embedding-001",
    )
    assert _index_metadata_matches(
        current_metadata,
        "source",
        "gemini-embedding-001",
    )


def test_local_retrieval_finds_absolute_relative_grading_passage() -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "data" / "KLH_Document.pdf"
    chunks = chunk_pages(extract_pages(pdf_path))
    regulations = RegulationsIndex(
        client=None,
        pdf_path=pdf_path,
        index_dir=pdf_path.parent / "index",
        embedding_model="gemini-embedding-001",
    )
    regulations.chunks = chunks
    regulations.embedding_mode = "local"
    vectors = _local_embed([chunk.text for chunk in chunks])
    regulations.index = faiss.IndexFlatIP(vectors.shape[1])
    regulations.index.add(vectors)

    results = regulations.retrieve(
        "absolute grading scales and relative grading applications",
    )

    assert results[0][0].page == 15
    assert results[0][0].section == "Grading Process"
    assert results[0][1] >= 0.20


def test_generation_tries_another_model_when_gemini_returns_unavailable() -> None:
    class ModelsStub:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate_content(self, *, model: str, contents: str, config: object):
            self.calls.append(model)
            if model == "gemini-primary":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return type("Response", (), {"text": "Generated"})()

    models = ModelsStub()
    assistant = AcademicAssistant(
        client=type("Client", (), {"models": models})(),
        model="gemini-primary",
        index=None,
    )

    response = assistant._generate(contents="question", config=object())

    assert response.text == "Generated"
    assert models.calls == ["gemini-primary", "gemini-2.5-flash"]


def test_conversation_history_is_bounded_and_validated() -> None:
    request = AskRequest(
        question="What about that rule?",
        history=[{"role": "user", "content": "What is the attendance rule?"}],
    )

    assert request.history[0].role == "user"
    with pytest.raises(ValueError):
        AskRequest(
            question="What about that rule?",
            history=[{"role": "user", "content": "Previous question"}] * 21,
        )


def test_history_formatter_keeps_only_the_most_recent_twenty_turns() -> None:
    history = [("user", f"Question {number}") for number in range(25)]

    formatted = _format_history(history)

    assert "Question 4" not in formatted
    assert "Question 5" in formatted
    assert "Question 24" in formatted


def test_document_answer_receives_recent_history_as_reference_context() -> None:
    class IndexStub:
        pdf_path = type("PdfPath", (), {"name": "KLH_Document.pdf"})()

        def retrieve(self, question: str) -> list[tuple[DocumentChunk, float]]:
            assert question == "What about that?"
            return [(DocumentChunk("Attendance requirement is 85%.", 11, "Attendance"), 0.8)]

    class ModelsStub:
        def __init__(self) -> None:
            self.contents: list[str] = []

        def generate_content(self, **kwargs: object):
            self.contents.append(kwargs["contents"])
            text = "85% attendance is required." if len(self.contents) == 1 else ""
            return type("Response", (), {"text": text})()

    models = ModelsStub()
    assistant = AcademicAssistant(
        client=type("Client", (), {"models": models})(),
        model="gemini-test",
        index=IndexStub(),
    )

    result = assistant.answer(
        "What about that?",
        history=[
            ("user", "What is the attendance requirement?"),
            ("assistant", "The regulation states 85%."),
        ],
    )

    assert result["answer_type"] == "document"
    assert "user: What is the attendance requirement?" in models.contents[0]
    assert "assistant: The regulation states 85%." in models.contents[0]
    assert result["sources"][0]["page"] == 11


def test_source_pdf_keeps_expected_policy_page_metadata() -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "data" / "KLH_Document.pdf"
    chunks = chunk_pages(extract_pages(pdf_path))
    attendance = [
        chunk for chunk in chunks
        if "85% attendance is required" in chunk.text
        and "medical emergencies" in chunk.text
    ]

    assert attendance
    assert attendance[0].page == 11
    assert attendance[0].section == "Attendance requirements leading to promotion"


def test_source_pdf_contains_all_hackathon_topic_passages() -> None:
    pdf_path = Path(__file__).resolve().parents[1] / "data" / "KLH_Document.pdf"
    chunks = chunk_pages(extract_pages(pdf_path))
    expected_topics = {
        "attendance requirement": ("85% attendance is required", 11),
        "medical attendance condonation": ("medical emergencies", 11),
        "semester evaluation distribution": ("60 percent of aggregate marks", 13),
        "absolute and relative grading": ("absolute/relative grading system", 15),
        "distinction and supplementary rules": ("not eligible for the award", 16),
        "betterment eligibility": ("CGPA is less than or equal to 6.75", 16),
        "semester credit maximum": ("maximum credit load per semester is 30", 5),
        "minor and double major": ("Double Major", 4),
        "malpractice penalties": ("Malpractice penalty policy", 20),
        "branch transfer": ("transfer to a different branch", 27),
    }

    for topic, (passage, expected_page) in expected_topics.items():
        sources = [chunk for chunk in chunks if passage.casefold() in chunk.text.casefold()]
        assert sources, f"Missing official-source passage for: {topic}"
        assert expected_page in {chunk.page for chunk in sources}, f"Incorrect page for: {topic}"


def test_missing_document_information_uses_external_search() -> None:
    class IndexStub:
        pdf_path = type("PdfPath", (), {"name": "KLH_Document.pdf"})()

        def retrieve(self, _question: str) -> list[tuple[DocumentChunk, float]]:
            assert _question
            return []

    assistant = AcademicAssistant(client=None, model="", index=IndexStub())

    class ModelsStub:
        def generate_content(self, *, model: str, contents: str, config: object):
            assert model
            assert "Google Search" in contents
            assert config.tools[0].google_search is not None
            return type(
                "Response",
                (),
                {
                    "text": "Universities set attendance requirements differently.",
                    "candidates": [],
                },
            )()

    assistant.client = type("ClientStub", (), {"models": ModelsStub()})()
    response = assistant.answer("What is the weather tomorrow?")

    assert response["answer"] == "Universities set attendance requirements differently."
    assert response["answer_type"] == "external_unverified"
    assert response["answer_note"] == EXTERNAL_UNVERIFIED_NOTE
    assert response["sources"] == []


def test_external_answer_includes_grounded_web_citations() -> None:
    class IndexStub:
        pdf_path = type("PdfPath", (), {"name": "KLH_Document.pdf"})()

        def retrieve(self, question: str) -> list[tuple[DocumentChunk, float]]:
            assert question
            return []

    web = type(
        "Web",
        (),
        {
            "uri": "https://example.edu/policies/attendance",
            "title": "University attendance policy",
            "domain": "example.edu",
        },
    )()
    response = type(
        "Response",
        (),
        {
            "text": "University attendance policies vary.",
            "candidates": [
                type(
                    "Candidate",
                    (),
                    {
                        "grounding_metadata": type(
                            "Metadata",
                            (),
                            {
                                "grounding_chunks": [
                                    type("GroundingChunk", (), {"web": web})()
                                ]
                            },
                        )()
                    },
                )()
            ],
        },
    )()

    class ModelsStub:
        def generate_content(self, **kwargs: object):
            assert kwargs["config"].tools[0].google_search is not None
            return response

    assistant = AcademicAssistant(
        client=type("ClientStub", (), {"models": ModelsStub()})(),
        model="gemini-test",
        index=IndexStub(),
    )

    result = assistant.answer("Compare attendance policies at universities.")

    assert result["answer_type"] == "external"
    assert result["answer_note"] == EXTERNAL_NOTE
    assert result["sources"] == [{
        "type": "web",
        "title": "University attendance policy",
        "url": "https://example.edu/policies/attendance",
        "domain": "example.edu",
    }]


def test_external_answer_falls_back_to_unverified_model_answer_on_search_quota() -> None:
    class IndexStub:
        pdf_path = type("PdfPath", (), {"name": "KLH_Document.pdf"})()

        def retrieve(self, question: str) -> list[tuple[DocumentChunk, float]]:
            assert question
            return []

    class ModelsStub:
        calls = 0

        def generate_content(self, **kwargs: object):
            self.calls += 1
            if kwargs["config"].tools:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            assert "Do not name specific institutions" in kwargs["config"].system_instruction
            return type(
                "Response",
                (),
                {
                    "text": "Institutions use different academic policies.",
                    "candidates": [],
                },
            )()

    models = ModelsStub()
    assistant = AcademicAssistant(
        client=type("ClientStub", (), {"models": models})(),
        model="gemini-test",
        index=IndexStub(),
    )

    result = assistant.answer("Compare academic rules at other universities.")

    assert models.calls == 2
    assert result["answer_type"] == "external_unverified"
    assert result["answer_note"] == EXTERNAL_QUOTA_NOTE
    assert result["sources"] == []


def test_document_refusal_falls_back_to_external_search() -> None:
    class IndexStub:
        pdf_path = type("PdfPath", (), {"name": "KLH_Document.pdf"})()

        def retrieve(self, question: str) -> list[tuple[DocumentChunk, float]]:
            assert question
            return [(DocumentChunk("Unrelated passage.", 1, "Overview"), 0.8)]

    responses = iter([
        type("Response", (), {"text": REFUSAL, "candidates": []})(),
        type("Response", (), {
            "text": "Universities publish different policies.",
            "candidates": [],
        })(),
    ])

    class ModelsStub:
        def generate_content(self, **kwargs: object):
            assert kwargs["model"]
            return next(responses)

    assistant = AcademicAssistant(
        client=type("ClientStub", (), {"models": ModelsStub()})(),
        model="gemini-test",
        index=IndexStub(),
    )

    result = assistant.answer("Compare academic rules at other universities.")

    assert result["answer"] == "Universities publish different policies."
    assert result["answer_type"] == "external_unverified"
