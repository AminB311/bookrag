"""Chunking: a financial table must never lose its column labels mid-split."""
from __future__ import annotations

import config
from utils.chunking import Chunk, _split_table, chunk_elements
from utils.parsing import Element

HEADER = "| Year | Revenue | Net income |"
SEP = "| --- | --- | --- |"


def _big_table(n_rows: int = 200) -> str:
    rows = [f"| 20{i:02d} | {i * 1000} | {i * 100} |" for i in range(n_rows)]
    return "\n".join([HEADER, SEP, *rows])


def test_split_table_repeats_header_on_every_piece():
    md = _big_table()
    pieces = _split_table(md)

    assert len(pieces) > 1, "a 200-row table should exceed TABLE_CHUNK_SIZE and split"
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[0] == HEADER, "every piece must start with the column labels"
        assert lines[1] == SEP
        assert len(lines) > 2, "a piece must carry data rows, not just a header"


def test_split_table_preserves_every_data_row():
    md = _big_table(120)
    pieces = _split_table(md)

    original_rows = [ln for ln in md.splitlines() if ln not in (HEADER, SEP)]
    split_rows = [ln for p in pieces for ln in p.splitlines() if ln not in (HEADER, SEP)]
    assert split_rows == original_rows, "row-splitting must not drop or reorder data"


def test_small_table_stays_whole():
    el = Element(text="\n".join([HEADER, SEP, "| 2023 | 100 | 10 |"]), element_type="table", page=7)
    chunks = chunk_elements([el], {"title": "Acme 10-K", "source": "sec_edgar"})

    assert len(chunks) == 1
    assert chunks[0].metadata["element_type"] == "table"
    assert chunks[0].metadata["page"] == 7
    assert chunks[0].text.startswith("Table from Acme 10-K (p.7):")


def test_oversized_table_chunks_all_carry_provenance_and_header():
    el = Element(text=_big_table(), element_type="table", page=3)
    chunks = chunk_elements([el], {"title": "Acme 10-K", "source": "sec_edgar"})

    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith("Table from Acme 10-K (p.3):")
        assert HEADER in c.text
        assert c.metadata["element_type"] == "table"


def test_text_element_drops_stray_fragments_but_keeps_prose():
    el = Element(text="ok\n\n" + "Diversification lowers portfolio risk. " * 40, element_type="text", page=1)
    chunks = chunk_elements([el], {"title": "Book", "source": "books"})

    assert chunks, "real prose must survive"
    assert all(len(c.text) >= 30 for c in chunks), "sub-30-char fragments are dropped"
    assert all(c.metadata["element_type"] == "text" for c in chunks)


def test_metadata_is_chroma_safe():
    el = Element(text="x" * 100, element_type="text", page=None)
    chunks = chunk_elements([el], {"title": "T", "source": "s", "url": None, "extra": ["a", "b"]})

    for value in chunks[0].metadata.values():
        assert isinstance(value, (str, int, float, bool)), "Chroma rejects nested/None metadata"
    assert chunks[0].metadata["url"] == ""          # None -> ""
    assert chunks[0].metadata["page"] == ""         # missing page -> ""


def test_chunk_size_config_is_respected():
    el = Element(text="Sentence about markets. " * 300, element_type="text", page=1)
    chunks = chunk_elements([el], {"title": "T", "source": "s"})

    assert len(chunks) > 1
    # RecursiveCharacterTextSplitter can overshoot slightly on separator boundaries.
    assert all(len(c.text) <= config.CHUNK_SIZE * 1.5 for c in chunks)


def test_chunk_dataclass_defaults():
    c = Chunk(text="hello")
    assert c.metadata == {}
