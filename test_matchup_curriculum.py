import collections
import random
import unittest
from matchup_curriculum import MatchupCurriculum, ordered_matchups

NAMES=tuple('team'+str(i) for i in range(1,6))

def report(rates=None,phase='development',purpose='development'):
    rates={} if rates is None else rates
    return dict(phase=phase,purpose=purpose,complete=True,cells=[
        dict(learner_team=a,opponent_team=b,battles=10,win_rate=rates.get((a,b),.8))
        for a,b in ordered_matchups(NAMES)])

class CurriculumTests(unittest.TestCase):
    def test_all25_ordered_pairs_include_mirrors_and_reverse_directions(self):
        pairs=ordered_matchups(NAMES)
        self.assertEqual(len(pairs),25)
        self.assertEqual(sum(a==b for a,b in pairs),5)
        self.assertIn(('team1','team2'),pairs);self.assertIn(('team2','team1'),pairs)

    def test_normal_batch_has_half_balanced_coverage_and_all_positive_bounded_weights(self):
        curriculum=MatchupCurriculum(NAMES)
        rows=curriculum.schedule(1000,report({('team1','team2'):0.,('team5','team5'):1.}),rng=random.Random(42))
        counts=collections.Counter(rows)
        self.assertEqual(len(rows),1000)
        self.assertEqual(curriculum.last_summary['uniform_battles'],500)
        self.assertTrue(all(counts[pair]>=20 for pair in curriculum.pairs))
        weights=curriculum.weights(report({('team1','team2'):0.,('team5','team5'):1.}))
        self.assertGreater(min(weights.values()),0)
        self.assertLessEqual(max(weights.values())/min(weights.values()),4.)
        self.assertGreater(weights[('team1','team2')],weights[('team5','team5')])
        self.assertFalse(curriculum.last_summary['replay_mixing'])
        levels=curriculum.weights(report({('team1','team1'):.18,('team2','team2'):.58,('team3','team3'):.85}))
        self.assertGreater(levels[('team1','team1')],levels[('team2','team2')])
        self.assertGreater(levels[('team2','team2')],levels[('team3','team3')])

    def test_partial_batches_cover_every_pair_before_repeating_uniform_deck(self):
        curriculum=MatchupCurriculum(NAMES);rng=random.Random(1)
        rows=[]
        for _ in range(5):rows+=curriculum.schedule(5,rng=rng)
        self.assertEqual(set(rows),set(curriculum.pairs))
        self.assertEqual(len(rows),25)

    def test_round_of25_prioritizes_full_coverage_and_reproducible_schedule(self):
        first=MatchupCurriculum(NAMES);second=MatchupCurriculum(NAMES)
        a=first.schedule(25,report(),rng=random.Random(7));b=second.schedule(25,report(),rng=random.Random(7))
        self.assertEqual(a,b);self.assertEqual(set(a),set(first.pairs))
        self.assertEqual(first.last_summary['deficit_sampled_battles'],0)

    def test_confirmation_outcomes_are_never_curriculum_feedback(self):
        for values in (report(phase='confirmation_1'),report(purpose='confirmation')):
            with self.assertRaisesRegex(ValueError,'Confirmation'):
                MatchupCurriculum(NAMES).schedule(100,values)

    def test_missing_duplicate_incomplete_and_invalid_cell_reports_fail(self):
        variants=[]
        missing=report();missing['cells'].pop();variants.append(missing)
        duplicate=report();duplicate['cells'][-1]=duplicate['cells'][0];variants.append(duplicate)
        incomplete=report();incomplete['complete']=False;variants.append(incomplete)
        invalid=report();invalid['cells'][0]['win_rate']=float('nan');variants.append(invalid)
        for values in variants:
            with self.assertRaises(ValueError):MatchupCurriculum(NAMES).schedule(100,values)

    def test_invalid_names_counts_and_bounds_fail(self):
        for names in ([],['a','a'],['']):
            with self.assertRaises(ValueError):MatchupCurriculum(names)
        for kwargs in (dict(target=0),dict(uniform_fraction=0),dict(minimum_weight=0),
                       dict(maximum_weight_ratio=.5),dict(target=float('nan'))):
            with self.assertRaises(ValueError):MatchupCurriculum(NAMES,**kwargs)
        for n in (0,-1,True,1.5):
            with self.assertRaises(ValueError):MatchupCurriculum(NAMES).schedule(n)

if __name__=='__main__':unittest.main()
