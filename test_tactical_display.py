import unittest
from tactical_display import format_tactical


class TacticalDisplayTests(unittest.TestCase):
    def report(self):
        own = [dict(species='landorustherian', present=True, active=True,
                    speed=[111, 143], speed_supported=[True, True], speed_rank_active=[1, 1]),
               dict(species='incineroar', present=True, active=False,
                    speed=[80, 112], speed_supported=[True, True], speed_rank_active=[0, 0])]
        enemy = [dict(species='rillaboom', present=True, active=True,
                      speed=[105, 137], speed_supported=[True, True], speed_rank_active=[2, 2])]
        targets = [dict(species='landorustherian', damage_hp=[20, 15, 30, 25], supported=[True]*4),
                   dict(species='incineroar', damage_hp=[40, 35, 50, 45], supported=[True]*4)]
        return dict(own=own, opponent=enemy,
                    outgoing=[[dict(move_id='earthquake', present=True, damaging=True, spread=True,
                                    priority=0, targets=[dict(species='rillaboom', damage_hp=[20, 15, 30, 25], supported=[True]*4)],
                                    spread_damage=dict(enemy_hp=[20, 15, 30, 25], ally_hp=[50, 45, 70, 65], net_hp=[-30, -30, -40, -40]))]],
                    incoming=[[dict(move_id='woodhammer', present=True, damaging=True,
                                    priority=0, usage_percent=72.123, targets=targets),
                               dict(move_id='protect', present=True, damaging=False,
                                    priority=4, usage_percent=8.765, targets=targets)]])

    def test_summary_shows_friendly_fire_cost_bench_and_usage_units(self):
        text = format_tactical(self.report())
        self.assertIn('[-30.0 / -30.0 / -40.0 / -40.0]', text)
        self.assertIn('incineroar', text)
        self.assertIn('72.123%', text)
        self.assertIn('採用率は技を持つ割合', text)
        self.assertIn('そのターンに技を選ぶ確率ではありません', text)
        self.assertIn('全10技', text)

    def test_detail_keeps_status_moves_and_every_defender(self):
        text = format_tactical(self.report(), detailed=True)
        self.assertIn('protect: 採用率8.765%', text)
        self.assertIn('優先度+4', text)
        self.assertIn('[40.0 / 35.0 / 50.0 / 45.0]', text)
        self.assertIn('同速は順不同', text)


if __name__ == '__main__':
    unittest.main()
