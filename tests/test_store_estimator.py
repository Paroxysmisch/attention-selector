from sparsesel.store.estimator import bytes_per_trace, estimate_from_config


def test_bytes_per_trace_matches_hand_computation():
    result = bytes_per_trace(
        num_layers_sampled=2,
        num_positions_full=10,
        num_kv_positions=100,
        num_kv_heads=4,
        num_q_heads=8,
        head_dim=16,
        dtype_bytes=2,
    )
    expected_k = 2 * 100 * 4 * 16 * 2
    assert result["k_bytes"] == expected_k
    assert result["v_bytes"] == expected_k
    expected_q = 2 * 10 * 8 * 16 * 2
    assert result["q_bytes"] == expected_q
    expected_resid = 2 * 10 * (8 * 16) * 2
    assert result["residual_bytes"] == expected_resid
    assert result["total_bytes"] == expected_k * 2 + expected_q + expected_resid


def test_estimate_from_config_sums_datasets():
    config = {
        "model": {"name": "test-model", "num_kv_heads": 4, "num_q_heads": 8, "head_dim": 16},
        "layers_sampled": 2,
        "datasets": [
            {"name": "a", "num_items": 1, "approx_tokens": 800},
            {"name": "b", "num_items": 2, "approx_tokens": 1600},
        ],
    }
    result = estimate_from_config(config)
    assert result["model"] == "test-model"
    assert len(result["rows"]) == 2
    assert result["grand_total_gib"] > 0
    manual_total = sum(r["dataset_total_gib"] for r in result["rows"])
    assert abs(manual_total - result["grand_total_gib"]) < 1e-9
