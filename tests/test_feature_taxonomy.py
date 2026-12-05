"""Unit tests for device-network feature taxonomy and causal entity velocity."""

import unittest

from src.feature_taxonomy import (
    compute_causal_entity_velocity,
    select_feature_columns,
)


class TestFeatureTaxonomy(unittest.TestCase):
    def test_ablation_feature_selection_excludes_leakage_columns(self) -> None:
        cols = [
            "TransactionID",
            "TransactionDT",
            "isFraud",
            "TransactionAmt",
            "card1",
            "V12",
            "tx_card_velocity_24h",
            "tx_email_domain_mismatch",
            "DeviceType",
            "DeviceInfo",
            "id_31",
            "dn_identity_missing_count",
            "dn_device_velocity_24h",
        ]
        self.assertEqual(
            select_feature_columns(cols, "transaction_only"),
            [
                "TransactionAmt",
                "card1",
                "V12",
                "tx_card_velocity_24h",
                "tx_email_domain_mismatch",
            ],
        )
        self.assertEqual(
            select_feature_columns(cols, "device_network_only"),
            [
                "DeviceType",
                "DeviceInfo",
                "id_31",
                "dn_identity_missing_count",
                "dn_device_velocity_24h",
            ],
        )
        self.assertEqual(
            select_feature_columns(cols, "combined"),
            [
                "TransactionAmt",
                "card1",
                "V12",
                "tx_card_velocity_24h",
                "tx_email_domain_mismatch",
                "DeviceType",
                "DeviceInfo",
                "id_31",
                "dn_identity_missing_count",
                "dn_device_velocity_24h",
            ],
        )

    def test_causal_velocity_has_no_future_or_tie_leakage(self) -> None:
        timestamps = [300.0, 100.0, 100.0, 200.0, 1000.0]
        entities = ["devA", "devA", "devA", "devA", "devA"]
        counts = compute_causal_entity_velocity(
            timestamps, entities, lookback_seconds=500.0
        )
        # t=100 (two ties) -> both see 0 prior; t=200 -> sees 2; t=300 -> sees 3;
        # t=1000 with lookback 500 (cutoff=500) -> sees 0
        self.assertEqual(counts, [3, 0, 0, 2, 0])


if __name__ == "__main__":
    unittest.main()
