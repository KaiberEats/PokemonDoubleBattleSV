import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from selection_analysis import (COMPONENTS, DEFAULT_COEFFICIENTS, analyze_selection_logs,
                                coefficient_review, main, read_selection_logs)


def row(index, *, score=.01, won=True, own=("a", "b", "c", "d", "e", "f"),
        opponent=("x", "y"), centered=None):
    return dict(kind="selection_summary", battle="battle-"+str(index),
                terminal=1. if won else -1., bonus=score,
                own_species=list(own), opponent_species=list(opponent),
                selected_species=list(own[:4]), lead_species=list(own[:2]),
                centered=dict(zip(COMPONENTS, (score, 0., score, 0.))) if centered is None else centered)


class SelectionAnalysisTests(unittest.TestCase):
    def write(self, directory, name, rows):
        path=Path(directory)/name
        path.write_text("".join(json.dumps(value)+"\n" for value in rows), encoding="utf8")
        return path

    def test_matchup_conditioned_bins_and_distinct_role_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.write(directory, "run.selection.jsonl", [
                row(0, score=-.01, won=False), row(1, score=.01, won=True),
                row(2, score=.02, won=False), row(3, score=.01, won=True, opponent=("z", "w"))])
            result=analyze_selection_logs([path], bins=2, min_group=1)
        self.assertEqual(result["overall"]["games"], 4)
        self.assertEqual(len(result["matchups"]), 2)
        matchup=next(value for value in result["matchups"] if value["opponent_species"]==["x", "y"])
        self.assertEqual(matchup["games"], 3)
        self.assertEqual(sum(value["games"] for value in matchup["score_bins"]), 3)
        self.assertEqual({value["species"] for value in matchup["role_outcomes"]["lead"]}, {"a", "b"})
        self.assertEqual({value["species"] for value in matchup["role_outcomes"]["bench"]}, {"c", "d"})
        self.assertEqual(result["high_centered_score_losses"][0]["battle"], "battle-2")
        self.assertNotIn("coefficient_review", result)

    def test_source_and_matchup_means_do_not_create_spurious_score_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            # Between teams: the stronger group has both a higher score and
            # more wins. Within either group no alternative score was tried.
            records=[row(i, score=.04, won=i<90) for i in range(100)]
            records += [row(100+i, score=-.04, won=i<10, opponent=("u", "v")) for i in range(100)]
            path=self.write(directory, "run.selection.jsonl", records)
            result=analyze_selection_logs([path], min_group=20, suggest_coefficients=True)
        for value in result["component_associations"].values():
            self.assertIsNone(value["within_matchup_correlation"])
            self.assertFalse(value["sufficient_for_review"])
        self.assertEqual(result["coefficient_review"]["review_candidate"], DEFAULT_COEFFICIENTS)

    def test_two_sources_are_audited_separately_even_for_identical_matchups(self):
        with tempfile.TemporaryDirectory() as directory:
            a=self.write(directory, "old.selection.jsonl", [row(0, score=-.01, won=False)])
            b=self.write(directory, "new.selection.jsonl", [row(0, score=.01, won=True)])
            result=analyze_selection_logs([a,b], min_group=1)
        self.assertEqual(len(result["matchups"]), 2)
        self.assertTrue(all(not value["informative_score_variation"] for value in result["matchups"]))

    def test_invalid_truncated_ties_and_duplicate_delivery_are_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            tie=row(2); tie["terminal"]=0
            invalid=row(3); invalid["bonus"]="nan"
            mismatch=row(4);mismatch["outcome"]="loss"
            benchwrong=row(5);benchwrong["bench_species"]=["f"]
            path=self.write(directory, "run.selection.jsonl", [row(1), row(1),tie,invalid,mismatch,benchwrong])
            with path.open("a",encoding="utf8") as stream:stream.write('{"truncated":')
            rows, counts=read_selection_logs([path])
        self.assertEqual(len(rows), 1)
        self.assertEqual(counts["duplicates_excluded"], 1)
        self.assertEqual(counts["ties_excluded"], 1)
        self.assertEqual(counts["invalid_lines"], 4)

    def test_suggestions_are_bounded_budgeted_and_never_applied(self):
        associations={name: dict(within_matchup_correlation=-.5 if name=="synergy" else .5,
                                sufficient_for_review=True) for name in COMPONENTS}
        result=coefficient_review(associations)
        for name,value in result["review_candidate"].items():
            self.assertGreaterEqual(value, .9*DEFAULT_COEFFICIENTS[name]-1e-12)
            self.assertLessEqual(value, 1.1*DEFAULT_COEFFICIENTS[name]+1e-12)
        self.assertLessEqual(sum(result["review_candidate"].values()), .05+1e-12)
        self.assertFalse(result["out_of_sample_validated"])
        self.assertFalse(result["apply_automatically"])

    def test_varying_within_matchup_scores_produce_review_not_reward_edits(self):
        from selection_reward import SELECTION_REWARD_CONFIG
        original=dict(SELECTION_REWARD_CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            path=self.write(directory, "run.selection.jsonl", [row(i, score=.01 if i%2 else -.01,
                            won=bool(i%2)) for i in range(120)])
            result=analyze_selection_logs([path], suggest_coefficients=True)
        self.assertGreater(result["component_associations"]["lead"]["within_matchup_correlation"], .9)
        self.assertEqual(SELECTION_REWARD_CONFIG, original)
        self.assertFalse(result["coefficient_review"]["apply_automatically"])

    def test_cli_saves_reviewable_json_and_handles_empty_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path=self.write(directory, "empty.selection.jsonl", [])
            output=Path(directory)/"report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                result=main([str(path),"--output",str(output)])
            self.assertEqual(json.loads(output.read_text(encoding="utf8"))["schema"], "selection_score_audit_v1")
            self.assertEqual(result["overall"]["games"],0)
            self.assertEqual(result["matchups"],[])

    def test_review_uses_logged_actual_override_and_does_not_choose_between_configs(self):
        custom=dict(attack_coverage=.01,defense_response=.01,lead=.025,synergy=.005)
        records=[row(i) for i in range(4)]
        for value in records:value['reward_coefficients']=custom
        with tempfile.TemporaryDirectory() as directory:
            path=self.write(directory,'custom.selection.jsonl',records)
            result=analyze_selection_logs([path],suggest_coefficients=True)
            self.assertEqual(result['coefficient_review']['current'],custom)
            self.assertEqual(result['coefficient_review']['basis'],'actual logged coefficients')
            records[0]['reward_coefficients']=DEFAULT_COEFFICIENTS
            path=self.write(directory,'custom.selection.jsonl',records)
            mixed=analyze_selection_logs([path],suggest_coefficients=True)
        self.assertIsNone(mixed['coefficient_review']['review_candidate'])
        self.assertEqual(len(mixed['coefficient_review']['current_configurations']),2)

    def test_invalid_audit_options_and_coefficients_fail(self):
        for kwargs in (dict(bins=0),dict(bins=21),dict(min_group=0),dict(top_losses=-1)):
            with self.assertRaises(ValueError): analyze_selection_logs([],**kwargs)
        with self.assertRaises(ValueError): coefficient_review({},dict(lead=.05))
        with self.assertRaises(ValueError): coefficient_review({},dict.fromkeys(COMPONENTS,.1))


if __name__ == "__main__":
    unittest.main()
