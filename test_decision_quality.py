"""Quality features are public soft evidence and preserve canonical actions."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import decision_quality as q
from quality_layout import QUALITY_INDEX as I, QUALITY_DIM, QUALITY_WIDTH
from test_action_tactics import battle, mon, move_action
from action_mapper import legal_action_mask, action_to_order


def value(record,slot,action,name):return float(record['features'][slot,action,I[name]])


class QualityTests(unittest.TestCase):
    def setUp(self):q._CACHE.clear()

    def test_schema_copy_cache_and_canonical_target_mapping(self):
        b=battle();before=legal_action_mask(b).copy();r=q.describe_quality(b)
        self.assertEqual(r['features'].shape,(2,27,16))
        self.assertEqual(q.quality_features(b).shape,(864,))
        self.assertFalse(r['features'].flags.writeable)
        f=q.quality_features(b);f[:]=9
        self.assertLessEqual(q.quality_features(b).max(),1)
        for action in np.flatnonzero(before):
            order=action_to_order(NS(),b,int(action),action_mask=before)
            for slot,(index,sent) in enumerate(zip(divmod(int(action),27),(order.first_order,order.second_order))):
                d=r['slot_mapping'][slot][index]
                if d['kind']=='move':
                    self.assertEqual(d['move_id'],sent.order.id)
                    self.assertEqual(d['target'],sent.move_target)
        np.testing.assert_array_equal(before,legal_action_mask(b))
        b.active_pokemon[0]._current_hp=40
        self.assertAlmostEqual(value(q.describe_quality(b),0,4,'actor_hp'),.4)

    def test_actual_322910_ice_beam_into_thick_fat_ally_is_harmful(self):
        b=battle([mon('porygon2',('icebeam','recover')),mon('hariyama',('closecombat',),ability='thickfat')])
        r=q.describe_quality(b)
        self.assertEqual(value(r,0,move_action(0,-2),'harmful_ally'),1)
        self.assertEqual(value(r,0,move_action(0,1),'harmful_ally'),0)
        self.assertEqual(value(r,0,move_action(0,-2),'target_ally'),1)
        self.assertEqual(value(r,0,move_action(0,-2),'special'),1)
        self.assertEqual(value(r,0,move_action(1,0),'known_failure'),0)

    def test_ally_heals_and_first_small_trigger_not_hard_risks(self):
        b=battle([mon('amoonguss',('pollenpuff',)),mon('hariyama',('closecombat',),hp=.5)])
        r=q.describe_quality(b)
        self.assertEqual(value(r,0,move_action(0,-2),'harmful_ally'),0)
        target=mon('mudsdale',('highhorsepower',),ability='stamina')
        attacker=mon('pikachu',('tackle',));board=q._Board(b,[attacker,target],b.opponent_active_pokemon)
        p=NS(fraction=.02,accuracy=1.,supported=True)
        risk,_=q._support_risk(board,attacker,target,attacker.moves['tackle'],[p])
        self.assertEqual(risk,0)
        target._boosts['def']=1
        self.assertEqual(q._support_risk(board,attacker,target,attacker.moves['tackle'],[p])[0],.7)
        target._boosts['def']=0
        self.assertEqual(q._support_risk(board,attacker,target,attacker.moves['tackle'],[NS(fraction=.2,accuracy=1.,supported=True)])[0],.9)

    def test_full_hp_heal_with_incoming_is_soft_and_not_known_failure(self):
        b=battle([mon('porygon2',('recover',)),mon('pikachu',('protect',))],
                 [mon('zacian',('closecombat',),ability='intrepidsword'),mon('pelipper',('hurricane',),ability='drizzle')])
        r=q.describe_quality(b);action=move_action(0,0)
        self.assertGreater(value(r,0,action,'wasted_heal'),0)
        self.assertLess(value(r,0,action,'wasted_heal'),.5)
        self.assertEqual(value(r,0,action,'known_failure'),0)
        for foe in b.opponent_active_pokemon:foe._current_hp=0;foe._status=None
        q._CACHE.clear()
        r=q.describe_quality(b)
        self.assertAlmostEqual(value(r,0,action,'wasted_heal'),.9)

    def test_first_turn_fake_out_grounded_priority_and_partial_spread(self):
        b=battle([mon('ironhands',('fakeout',)),mon('landorustherian',('earthquake',))],
                 [mon('pikachu'),mon('pelipper')])
        memory=NS(facts=lambda _:{'slots':({'fake_out_eligible':True},{})})
        a=move_action(0,1)
        self.assertEqual(value(q.describe_quality(b,memory=memory),0,a,'known_failure'),0)
        memory.facts=lambda _:{'slots':({'fake_out_eligible':False},{})}
        self.assertEqual(value(q.describe_quality(b,memory=memory),0,a,'known_failure'),1)
        memory.facts=lambda _:{'slots':({'fake_out_eligible':True},{})}
        b._fields={'psychicterrain':1}
        r=q.describe_quality(b,memory=memory)
        self.assertEqual(value(r,0,a,'known_failure'),1)
        self.assertEqual(value(r,0,move_action(0,2),'known_failure'),0)
        self.assertEqual(value(r,1,move_action(0,0),'known_failure'),0)

    def test_redundant_tailwind_and_doomed_offense_setup_soft(self):
        b=battle([mon('gholdengo',('nastyplot','irondefense'),hp=.1),mon('tornadus',('tailwind',))],
                 [mon('chienpao',('crunch',),ability='swordofruin'),mon('landorustherian',('earthquake',),ability='intimidate')])
        b._side_conditions={'tailwind':1};r=q.describe_quality(b)
        self.assertEqual(value(r,1,move_action(0,0),'known_failure'),1)
        offense=value(r,0,move_action(0,0),'doomed_setup')
        self.assertGreater(offense,0)
        self.assertLess(value(r,0,move_action(1,0),'doomed_setup'),offense)
        self.assertEqual(value(r,0,move_action(0,0),'known_failure'),0)

    def test_switch_available_order_mapped_by_species(self):
        b=battle();bench=[mon('amoonguss'),mon('fluttermane')]
        b._team.update({'p1: '+m.species:m for m in bench});b._available_switches=[bench[::-1],bench[::-1]]
        original=q.describe_strategy(b)
        mock=dict(original,switches=[dict(slot=0,candidate='fluttermane',legal=True,utility_vs_stay=.7),dict(slot=0,candidate='amoonguss',legal=True,utility_vs_stay=-.5)])
        with patch.object(q,'describe_strategy',return_value=mock):r=q.describe_quality(b)
        for action,d in enumerate(r['slot_mapping'][0]):
            if d['kind']=='switch' and d['valid']:
                expected=.7 if d['switch_species']=='fluttermane' else -.5
                self.assertAlmostEqual(value(r,0,action,'switch_utility'),np.tanh(expected),places=6)

    def test_forced_preview_no_bias_and_opponent_private_stats_ignored(self):
        b=battle();f=q.quality_features(b)
        b.opponent_active_pokemon[0]._stats={name:9999 for name in ('atk','def','spa','spd','spe')}
        q._CACHE.clear();np.testing.assert_array_equal(f,q.quality_features(b))
        b._force_switch=[True,False];self.assertFalse(q.quality_features(b).any())
        b._force_switch=[False,False];b._teampreview=True;self.assertFalse(q.quality_features(b).any())

    def test_endeavor_zero_is_conditional_and_group_heal_can_help_ally(self):
        b=battle([mon('pikachu',('endeavor','lifedew')),mon('hariyama',('closecombat',),hp=.2)],
                 [mon('pikachu',hp=.1),mon('pelipper',hp=.1)])
        r=q.describe_quality(b)
        self.assertEqual(value(r,0,move_action(0,1),'known_failure'),0)
        self.assertEqual(value(r,0,move_action(1,0),'wasted_heal'),0)

    def test_weakness_policy_used_stat_cap_and_unmodelled_trigger_uncertain(self):
        b=battle();actor=mon('pikachu',('shadowsneak',));target=mon('alakazam',('psychic',))
        target._item='weaknesspolicy';target._boosts['spa']=6
        p=NS(fraction=.02,accuracy=1.,supported=True)
        self.assertEqual(q._support_risk(b,actor,target,actor.moves['shadowsneak'],[p])[0],1)
        target._boosts['spa']=0
        self.assertEqual(q._support_risk(b,actor,target,actor.moves['shadowsneak'],[p])[0],0)
        target._item='unknown_item';target._ability='weakarmor'
        self.assertEqual(q._support_risk(b,actor,target,actor.moves['shadowsneak'],[p])[0],.7)

    def test_fixed_prior_batch_and_soft_safe_set_never_empty(self):
        values=np.zeros((2,27,QUALITY_WIDTH),np.float32);values[0,3,I['harmful_ally']]=1
        legal=np.zeros(729,bool);legal[27*3+2]=True
        # Choice-lock-like all-risk alternatives never empty safe set.
        np.testing.assert_array_equal(q.quality_constraint_mask(values,legal),legal)
        legal[27*4+2]=True;before=legal.copy()
        safe=q.quality_constraint_mask(values,legal)
        self.assertFalse(safe[27*3+2]);self.assertTrue(safe[27*4+2])
        np.testing.assert_array_equal(before,legal)
        p=q.quality_fixed_prior(values)
        batch=q.quality_fixed_prior(np.stack([values.reshape(QUALITY_DIM)]*2))
        np.testing.assert_array_equal(batch[0],p);self.assertLess(p[27*3],p[27*4])
        self.assertLessEqual(np.abs(batch).max(),4)


if __name__=='__main__':unittest.main()
