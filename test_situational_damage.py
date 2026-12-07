import unittest
from unittest.mock import Mock
from poke_env.environment import Move, Pokemon, PokemonType
from max_damage_player import estimate_damage_score, situational_base_power
from test_max_damage_player import FakeBattle, FakeMove


class SituationalDamageTests(unittest.TestCase):
    def setUp(self):
        self.b = FakeBattle()
        self.a = self.b.active_pokemon[0]
        self.t = self.b.opponent_active_pokemon[0]
        self.a.level = self.t.level = 50
        self.a.max_hp = self.t.max_hp = 200

    def score(self, move):
        return estimate_damage_score(self.b,self.a,Move(move,gen=9),1)

    def test_half_hp_damage_ignores_resistance_and_stats(self):
        self.t.current_hp_fraction = .5
        self.t.damage_multiplier = lambda move: .25
        expected = self.score('superfang')
        self.assertAlmostEqual(expected,.45)  # 50 HP / 100 HP * .9 accuracy
        self.a.stats['atk'] = 500
        self.a.boosts['atk'] = 6
        self.t.damage_multiplier = lambda move: 2
        self.assertAlmostEqual(self.score('superfang'),expected)
        self.t.damage_multiplier = lambda move: 0
        self.assertEqual(self.score('superfang'),0)

    def test_level_numeric_and_hp_difference_damage(self):
        self.assertAlmostEqual(self.score('nightshade'),.25)
        self.assertAlmostEqual(self.score('seismictoss'),.25)
        self.assertAlmostEqual(self.score('dragonrage'),.2)
        self.a.current_hp_fraction = .25
        self.assertAlmostEqual(self.score('finalgambit'),.25)
        self.assertAlmostEqual(self.score('endeavor'),.75)
        self.a.current_hp_fraction = 1
        self.assertEqual(self.score('endeavor'),0)

    def test_real_mon_opponent_percent_hp_is_not_actual_hp(self):
        self.t = Pokemon(species='blissey',gen=9)
        self.t._level = 50
        self.t.set_hp_status('100/100')
        self.b.opponent_active_pokemon[0] = self.t
        self.assertAlmostEqual(self.score('superfang'), .45, places=2)
        self.assertLess(self.score('seismictoss'), .2)

    def test_weight_and_speed_power(self):
        self.a.weight, self.t.weight = 300,50
        power = lambda name:situational_base_power(self.b,self.a,self.t,Move(name,gen=9))
        self.assertEqual(power('heavyslam'),120)
        self.assertEqual(power('grassknot'),80)
        self.a.stats['spe'],self.t.stats['spe']=20,120
        self.assertEqual(power('gyroball'),150)
        self.a.current_hp_fraction=.5
        self.assertEqual(power('eruption'),75)
        self.a.status='brn'
        self.assertEqual(power('facade'),140)

    def test_superfang_prevents_spurious_zero_damage_switch(self):
        self.b.available_moves[0]=[Move('superfang',gen=9)]
        from max_damage_player import MaxDamageDoublesPlayer
        player=object.__new__(MaxDamageDoublesPlayer)
        player.record_training_error=Mock()
        order=player.choose_move(self.b)
        self.assertEqual(order.first_order.order.id,'superfang')

    def test_known_storm_drain_and_weather_ball(self):
        self.t.ability='stormdrain'
        self.t.damage_multiplier=lambda move:1
        self.b.weather={'raindance':1}
        self.assertEqual(self.score('weatherball'),0)
        self.t.ability=''
        self.assertGreater(self.score('weatherball'),0)


if __name__=='__main__':
    unittest.main()
