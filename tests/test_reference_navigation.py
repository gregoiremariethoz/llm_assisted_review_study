"""Report navigation: reciprocal links between reference rows and details."""

from papercheck.reference_navigation import (
    reference_anchors,
    reference_backlink,
    reference_detail_anchor,
    reference_table,
)


def test_reciprocal_links_target_each_actual_row_and_detail_and_escape_titles():
    rows = [
        {"Reference": f"R{i}", "Title": '<script>alert("unsafe")</script>', "Score": i} for i in range(1, 121)
    ]
    table = reference_table(rows, "run_one")
    assert "<script>" not in table and "&lt;script&gt;" in table
    for row in rows:
        row_id, detail_id = reference_anchors("run_one", row["Reference"])
        assert f'id="{row_id}"' in table and f'href="#{detail_id}"' in table
        assert f'id="{detail_id}"' in reference_detail_anchor("run_one", row["Reference"])
        assert f'href="#{row_id}"' in reference_backlink("run_one", row["Reference"])
        assert reference_anchors("run_two", row["Reference"]) != (row_id, detail_id)
