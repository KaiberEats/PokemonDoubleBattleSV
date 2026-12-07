"""Offline checks for the historical statistics used as observation priors."""
import json
from pathlib import Path
import unittest

from poke_env.data import GenData

from build_move_usage import DEFAULT_OUTPUT, FORMAT, build_dataset, team_species


class HistoricalMoveUsageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))

    def test_covers_all_fixed_teams_with_valid_top_ten(self):
        source_teams = team_species()
        expected = {name for team in source_teams.values() for name in team}
        self.assertEqual(expected, {entry["name"] for entry in self.data["pokemon"].values()})
        self.assertEqual(30, len(self.data["pokemon"]))
        move_data = GenData.from_gen(9).moves
        status_found = False
        for species, entry in self.data["pokemon"].items():
            with self.subTest(species=species):
                self.assertEqual(10, len(entry["moves"]))
                self.assertEqual(10, len({move["id"] for move in entry["moves"]}))
                rates = [move["usage_percent"] for move in entry["moves"]]
                self.assertEqual(sorted(rates, reverse=True), rates)
                self.assertTrue(all(0 < rate <= 100 for rate in rates))
                self.assertGreater(entry["published_percentages_checked"], 0)
                for move in entry["moves"]:
                    self.assertIn(move["id"], move_data)
                    self.assertEqual(move_data[move["id"]]["category"], move["category"])
                    status_found |= move["category"] == "Status"
        self.assertTrue(status_found, "Status moves must remain in the adoption prior")

    def test_source_period_and_independent_published_reference(self):
        source = self.data["source"]
        self.assertEqual("2024-08", source["month"])
        self.assertEqual(FORMAT, source["format"])
        self.assertEqual(0, source["rating_cutoff"])
        self.assertEqual(310689, source["number_of_battles"])
        self.assertEqual(282, source["published_percentages_checked"])
        flutter = self.data["pokemon"]["fluttermane"]
        self.assertEqual(137441, flutter["raw_count"])
        moonblast = flutter["moves"][0]
        self.assertEqual("moonblast", moonblast["id"])
        # 81.786% is independently displayed by the official moveset report.
        self.assertAlmostEqual(81.786, moonblast["usage_percent"], delta=0.000501)
        self.assertEqual(112408, moonblast["weighted_count"])

    def _weighted_fixture(self, published_moonblast=100):
        names = {name for team in team_species().values() for name in team}
        moves = ["moonblast", "protect", "shadowball", "icywind", "taunt",
                 "thunderwave", "mysticalfire", "trickroom", "thunderbolt", "dazzlinggleam"]
        entries = {
            name: {"Raw count": 20, "Abilities": {"a": 10}, "Items": {"i": 10},
                   "Moves": {move: 10 - index for index, move in enumerate(moves)}}
            for name in names
        }
        chaos = {"info": {"metagame": FORMAT, "cutoff": 0, "number of battles": 10}, "data": entries}
        text = "\n".join(
            f" | {name} |\n | Moves |\n | Moonblast {published_moonblast:.3f}% |\n +-----+\n"
            for name in names
        )
        return json.dumps(chaos).encode(), text.encode()

    def test_uses_weighted_individuals_instead_of_raw_count_or_total_moves(self):
        result = build_dataset(*self._weighted_fixture())
        self.assertFalse(result["source"]["raw_count_matches_denominator"])
        self.assertEqual(100, result["pokemon"]["fluttermane"]["moves"][0]["usage_percent"])

    def test_refuses_percentages_that_disagree_with_official_report(self):
        with self.assertRaisesRegex(ValueError, "Official percentage mismatch"):
            build_dataset(*self._weighted_fixture(published_moonblast=50))


if __name__ == "__main__":
    unittest.main()
