from forecast_vintage_review.retrieval import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_rewards_consensus() -> None:
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]


def test_reciprocal_rank_fusion_includes_items_from_each_ranking() -> None:
    assert set(reciprocal_rank_fusion([["a"], ["b"]])) == {"a", "b"}


def test_reciprocal_rank_fusion_ignores_duplicate_ids_within_one_ranking() -> None:
    duplicated = reciprocal_rank_fusion([["a", "b", "b", "b"], ["a", "c"]])
    deduplicated = reciprocal_rank_fusion([["a", "b"], ["a", "c"]])

    assert duplicated == deduplicated
    assert duplicated[0] == "a"
