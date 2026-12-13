"""Own-team IV/nature extraction must never infer an opponent's private set."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from poke_env.player import RandomPlayer
from poke_env.stats import STATS_TO_IDX
from poke_env.teambuilder import ConstantTeambuilder, Teambuilder

from own_set_metadata import own_set_metadata


ROOT = Path(__file__).resolve().parent


class OwnSetMetadataTests(unittest.TestCase):
    def test_fixed_team_three_quiet_torkoal_retains_zero_speed_iv(self):
        team = ConstantTeambuilder((ROOT / "team3.txt").read_text(encoding="utf-8-sig"))
        result = own_set_metadata(team)
        self.assertEqual("Quiet", result["torkoal"]["nature"])
        self.assertEqual({"hp": 31, "atk": 0, "def": 31, "spa": 31, "spd": 31, "spe": 0},
                         result["torkoal"]["ivs"])
        self.assertEqual(6, len(result))

    def test_actual_evs_are_explicit_and_defaults_remain_zero(self):
        result = own_set_metadata(ConstantTeambuilder("Pikachu\nEVs: 4 HP / 252 SpA / 252 Spe\n- Thunderbolt"))
        self.assertEqual({"hp":4,"atk":0,"def":0,"spa":252,"spd":0,"spe":252},result["pikachu"]["evs"])
        defaults = own_set_metadata(ConstantTeambuilder("Pikachu\n- Thunderbolt"))
        self.assertEqual({stat:0 for stat in ("hp","atk","def","spa","spd","spe")},defaults["pikachu"]["evs"])

    def test_fixed_team_five_sassy_porygon2_retains_zero_ivs(self):
        team = ConstantTeambuilder((ROOT / "team5.txt").read_text(encoding="utf-8-sig"))
        result = own_set_metadata(SimpleNamespace(_team=team))
        self.assertEqual("Sassy", result["porygon2"]["nature"])
        self.assertEqual(0, result["porygon2"]["ivs"]["atk"])
        self.assertEqual(0, result["porygon2"]["ivs"]["spe"])
        self.assertEqual(31, result["porygon2"]["ivs"]["spd"])

    def test_iv_order_and_nicknamed_species(self):
        builder = ConstantTeambuilder("Buddy (Torkoal) @ Charcoal\nQuiet Nature\nIVs: 1 HP / 2 Atk / 3 Def / 4 SpA / 5 SpD / 0 Spe\n- Eruption")
        result = own_set_metadata(builder)
        self.assertEqual({"hp": 1, "atk": 2, "def": 3, "spa": 4, "spd": 5, "spe": 0},
                         result["torkoal"]["ivs"])
        for stat in ("hp", "atk", "def", "spa", "spd", "spe"):
            self.assertEqual(builder.team[0].ivs[STATS_TO_IDX[stat]], result["torkoal"]["ivs"][stat])
        self.assertNotIn("buddy", result)

    def test_omitted_nature_and_ivs_are_explicit_neutral_defaults(self):
        result = own_set_metadata(ConstantTeambuilder("Pikachu\n- Thunderbolt"))
        self.assertEqual("Serious", result["pikachu"]["nature"])
        self.assertEqual({stat: 31 for stat in ("hp", "atk", "def", "spa", "spd", "spe")},
                         result["pikachu"]["ivs"])

    def test_real_player_update_team_replaces_metadata_without_stale_cache(self):
        # update_team needs no initialized network client; use its actual method.
        player = object.__new__(RandomPlayer)
        player.update_team("Torkoal\nQuiet Nature\nIVs: 0 Spe\n- Eruption")
        self.assertIsInstance(player._team, ConstantTeambuilder)
        self.assertEqual(0, own_set_metadata(player)["torkoal"]["ivs"]["spe"])
        player.update_team("Porygon2\nSassy Nature\nIVs: 0 Atk / 0 Spe\n- Ice Beam")
        result = own_set_metadata(player)
        self.assertNotIn("torkoal", result)
        self.assertEqual("Sassy", result["porygon2"]["nature"])
        self.assertEqual(0, result["porygon2"]["ivs"]["spe"])

    def test_never_reads_other_player_global_files_or_opponent_attributes(self):
        builder = ConstantTeambuilder("Torkoal\nQuiet Nature\nIVs: 0 Spe\n- Eruption")
        class RestrictedOwnPlayer:
            _team = builder

            def __getattr__(self, name):
                raise AssertionError("Forbidden attribute read: " + name)

        with patch("builtins.open", side_effect=AssertionError("No files may be read")):
            result = own_set_metadata(RestrictedOwnPlayer())
        self.assertEqual({"torkoal"}, set(result))

    def test_mock_specs_none_and_dynamic_teambuilders_are_safe(self):
        class Dynamic(Teambuilder):
            def yield_team(self):
                raise AssertionError("Must never yield a private or future team")

        values = [None, SimpleNamespace(), Mock(), Mock(spec=ConstantTeambuilder),
                  SimpleNamespace(_team=Mock(spec=ConstantTeambuilder)),
                  SimpleNamespace(_team=Dynamic())]
        for value in values:
            with self.subTest(type=type(value)):
                self.assertEqual({}, own_set_metadata(value))


if __name__ == "__main__":
    unittest.main()
