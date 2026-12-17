"""Reward reserve, conservative failures, and actual PPO recipient regressions."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reward_audit import analyze_records, main
from turn_reward_events import TurnRewardLedger
from test_turn_reward_events import NoEffects, feed, finish_turn
from test_turn_reward import make_player, battle, record, fake_choose
from players import PPODoublesPlayer


INITIAL = ("|switch|p1a: Own|Iron Hands, L50|100/100\n"
           "|switch|p1b: Ally|Pikachu, L50|100/100\n"
           "|switch|p2a: Foe|Gholdengo, L50|100/100\n"
           "|switch|p2b: Other|Landorus, L50|100/100\n|turn|1")
IMMUNE = "|move|p1a: Own|Drain Punch|p2a: Foe\n|-immune|p2a: Foe"


def ledger(reserve=.05):
    result = TurnRewardLedger("p1", NoEffects(), failure_reserve=reserve)
    feed(result, INITIAL)
    return result


class FailureReserveTests(unittest.TestCase):
    def test_reserve_validation_and_default_shared_budget(self):
        for value in (-.001, .501, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TurnRewardLedger('p1', NoEffects(), failure_reserve=value)
        old = ledger(0)
        old._add('loss', -1)
        row = finish_turn(old)
        self.assertEqual(row['negative_budget_policy'], 'shared_legacy')
        self.assertAlmostEqual(row['reward'], -.2)
        self.assertAlmostEqual(old.negative_spent, .2)

    def test_normal_damage_cannot_consume_failure_reserve_and_budgets_do_not_refill(self):
        book = ledger()
        rows = []
        for turn in range(1, 4):
            book._add('damage_own', -.4)
            rows.append(finish_turn(book, turn + 1))
        self.assertAlmostEqual(book.normal_negative_spent, .45)
        self.assertAlmostEqual(book.failure_negative_spent, 0)
        for turn in range(4, 12):
            book._add('damage_own', -.2)
            book._add('unrelated_positive', .02)
            feed(book, IMMUNE)
            rows.append(finish_turn(book, turn + 1))
        failed = rows[3:]
        self.assertTrue(all(abs(row['paid_parts'].get('damage_own', 0)) < 1e-9 for row in failed))
        self.assertTrue(all(abs(row['failure_audit'][0]['paid'] + .01) < 1e-9 for row in failed[:5]))
        self.assertTrue(all(abs(row['failure_audit'][0]['paid']) < 1e-9 for row in failed[5:]))
        self.assertTrue(all(row['failure_audit'][0]['repeated'] for row in failed[1:]))
        self.assertAlmostEqual(book.normal_negative_spent, .45)
        self.assertAlmostEqual(book.failure_negative_spent, .05)
        self.assertAlmostEqual(book.negative_spent, .5)
        self.assertAlmostEqual(failed[-1]['failure_audit'][0]['skipped_cap'], .01)
        self.assertEqual(failed[-1]['failure_audit'][0]['cap_reason'], 'failure_budget')
        self.assertTrue(all(abs(row['reward']) <= .2 + 1e-12 for row in rows))
        self.assertTrue(all(right['negative_spent'] >= left['negative_spent'] for left, right in zip(rows, rows[1:])))

    def test_exhausted_failure_bucket_does_not_disable_other_negative_feedback(self):
        book = ledger()
        for turn in range(1, 7):
            feed(book, IMMUNE)
            finish_turn(book, turn + 1)
        book._add('damage_own', -.1)
        row = finish_turn(book, 8)
        self.assertAlmostEqual(row['paid_parts']['damage_own'], -.1)
        self.assertAlmostEqual(book.failure_negative_spent, .05)
        self.assertAlmostEqual(book.normal_negative_spent, .1)
        self.assertAlmostEqual(book.negative_spent, .15)

    def test_gross_bucket_allocation_matches_paid_events_under_turn_clip(self):
        book = ledger()
        book._add('damage_own', -.4)
        book._add('positive', .03)
        feed(book, IMMUNE + '\n|move|p1b: Ally|Shadow Ball|p2b: Other\n|-immune|p2b: Other')
        row = finish_turn(book)
        self.assertAlmostEqual(row['reward'], -.2)
        self.assertAlmostEqual(sum(row['paid_parts'].values()), row['reward'])
        self.assertAlmostEqual(sum(event['paid'] for event in row['failure_audit']), row['paid_parts']['avoidable_failure'])
        self.assertAlmostEqual(book.normal_negative_spent + book.failure_negative_spent, book.negative_spent)
        self.assertEqual(row['failure_audit'][0]['cap_reason'], 'turn_limit')

    def test_first_hidden_ability_is_not_penalized_but_revealed_source_is(self):
        book = ledger()
        book.register_decision(1, 17)
        feed(book, '|-ability|p2a: Foe|Levitate\n|move|p1a: Own|Earth Power|p2a: Foe\n'
                   '|-immune|p2a: Foe|[from] ability: Levitate')
        first = finish_turn(book)
        self.assertEqual(first['failure_audit'][0]['classification'], 'first_hidden_ability')
        self.assertEqual(first['failure_audit'][0]['paid'], 0)
        book.register_decision(2, 28)
        book.register_decision(2, 99, 'forced')
        feed(book, '|move|p1a: Own|Earth Power|p2a: Foe\n|-immune|p2a: Foe|[from] ability: Levitate')
        second = finish_turn(book, 3)
        self.assertEqual(second['decision']['action_id'], 28)
        self.assertEqual(second['failure_audit'][0]['classification'], 'known_ability_immunity')
        self.assertAlmostEqual(second['failure_audit'][0]['paid'], -.01)

    def test_unexplained_failures_and_random_or_changed_targets_are_not_avoidable(self):
        book = ledger()
        feed(book, '|move|p1a: Own|Sucker Punch|p2a: Foe\n|-fail|p1a: Own\n'
                   '|move|p1b: Ally|Thunder|p2b: Other\n|-miss|p1b: Ally|p2b: Other\n'
                   '|cant|p1b: Ally|flinch\n'
                   '|move|p2a: Foe|Shadow Ball|p1a: Own\n|-crit|p1a: Own\n|-damage|p1a: Own|70/100')
        row = finish_turn(book)
        kinds = {event['classification'] for event in row['failure_audit']}
        self.assertTrue({'unresolved_condition_failure', 'random_miss', 'random_inability', 'random_critical'} <= kinds)
        self.assertTrue(all(event['paid'] == 0 for event in row['failure_audit']))
        self.assertAlmostEqual(row['paid_parts']['damage_own'], -.006)
        feed(book, '|switch|p2a: New|Gengar, L50|100/100\n'
                   '|move|p1a: Own|Drain Punch|p2a: New\n|-immune|p2a: New')
        row = finish_turn(book, 3)
        self.assertEqual(row['failure_audit'][0]['classification'], 'target_replaced_or_redirected')
        self.assertEqual(row['failure_audit'][0]['paid'], 0)

    def test_known_fake_out_condition_but_probabilistic_protect_is_not_punished(self):
        book = ledger()
        finish_turn(book)
        feed(book, '|move|p1a: Own|Fake Out|p2a: Foe\n|-fail|p1a: Own\n'
                   '|move|p1b: Ally|Protect|p1b: Ally\n|-fail|p1b: Ally')
        row = finish_turn(book, 3)
        events = row['failure_audit']
        self.assertEqual(events[0]['classification'], 'known_condition_failure')
        self.assertAlmostEqual(events[0]['paid'], -.01)
        self.assertEqual(events[1]['classification'], 'random_protect_failure')
        self.assertEqual(events[1]['paid'], 0)

    def test_protection_policy_is_legacy_only_and_failure_messages_are_deduplicated(self):
        for reserve, paid in ((0, -.003), (.05, 0)):
            with self.subTest(reserve=reserve):
                book = ledger(reserve)
                feed(book, '|move|p1a: Own|Drain Punch|p2a: Foe\n'
                           '|-activate|p2a: Foe|move: Protect\n|-activate|p2a: Foe|move: Protect\n|-fail|p2a: Foe')
                row = finish_turn(book)
                self.assertAlmostEqual(row['raw_parts'].get('protect_blocked', 0), paid)
                self.assertEqual(sum(event['classification'] == 'opponent_protection' for event in row['failure_audit']), 1)
                self.assertAlmostEqual(sum(event['paid'] for event in row['failure_audit']), paid)

    def test_public_type_change_does_not_reuse_species_immunity(self):
        book = ledger()
        feed(book, '|-start|p2a: Foe|typechange|Water\n' + IMMUNE)
        row = finish_turn(book)
        self.assertEqual(row['failure_audit'][0]['classification'], 'unexplained_immunity')
        self.assertEqual(row['failure_audit'][0]['paid'], 0)

    def test_new_mid_turn_type_immunity_is_not_retroactively_known(self):
        book = ledger()
        feed(book, '|-start|p2a: Foe|typechange|Normal')
        book.register_decision(1, 15)
        feed(book, '|-start|p2a: Foe|typechange|Ghost\n' + IMMUNE)
        row = finish_turn(book)
        self.assertEqual(row['failure_audit'][0]['classification'], 'unexplained_immunity')
        self.assertEqual(row['failure_audit'][0]['paid'], 0)

    def test_tailwind_already_active_at_selection_is_a_known_condition(self):
        book = TurnRewardLedger('p1', failure_reserve=.05)
        feed(book, INITIAL + '\n|-sidestart|p1: Own Player|move: Tailwind')
        book.register_decision(1, 5)
        feed(book, '|move|p1b: Ally|Tailwind|p1b: Ally\n|-fail|p1b: Ally')
        row = finish_turn(book)
        event = row['failure_audit'][0]
        self.assertEqual(event['classification'], 'known_condition_failure')
        self.assertAlmostEqual(event['paid'], -.01)

    def test_legacy_unqualified_fail_remains_but_reserved_policy_is_conservative(self):
        for reserve, expected in ((0, -.01), (.05, 0)):
            with self.subTest(reserve=reserve):
                book = ledger(reserve)
                feed(book, '|move|p1a: Own|Sucker Punch|p2a: Foe\n|-fail|p1a: Own')
                row = finish_turn(book)
                self.assertAlmostEqual(row['raw_parts'].get('avoidable_failure', 0), expected)


class QualityOutcomeAuditTests(unittest.TestCase):
    def event_record(self):
        from quality_reward import QualityRewardLedger
        from turn_reward import TurnRewardPlayer, _BattleRewards
        from ppo import RolloutBuffer
        book=QualityRewardLedger('p1', NoEffects(), failure_reserve=.05)
        feed(book, INITIAL)
        book.register_decision(1, 9)
        feed(book, '|move|p1a: Own|Recover|p1a: Own\n|-fail|p1a: Own|heal')
        row=finish_turn(book)
        row['battle']='quality-outcome'
        buf=RolloutBuffer();buf.add([0],9,0,0,False,0,[True])
        state=_BattleRewards(book,targets={1:(buf,0)},pending={1:row})
        TurnRewardPlayer._apply_ready(state)
        return row

    def test_only_explicit_new_policy_outcome_cost_is_accepted(self):
        row=self.event_record()
        self.assertEqual(analyze_records([row])['issues'], [])
        for key in ('quality_policy','outcome_waste','known_avoidable_at_selection','actual_outcome','actual_hp_at_execution'):
            copy=json.loads(json.dumps(row));copy['failure_audit'][0].pop(key)
            self.assertTrue(analyze_records([copy])['issues'], key)
        copy=json.loads(json.dumps(row))
        copy['failure_audit'][0]['classification']='random_miss'
        self.assertTrue(analyze_records([copy])['issues'])

    def test_cli_reads_quality_outcome_with_linked_actual_rollout(self):
        row=self.event_record()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'quality.jsonl'
            path.write_text(json.dumps(row)+'\n',encoding='utf-8')
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                main([str(path)])
            result=json.loads(stream.getvalue())
            self.assertEqual(result['issues'],[])
            self.assertAlmostEqual(result['applied_penalty'],-.003)


class RecipientAuditTests(unittest.TestCase):
    def test_failure_penalty_and_log_point_to_normal_transition_not_replacement(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(PPODoublesPlayer, '_choose_move', fake_choose):
            player, state = make_player(directory), battle()
            player.failure_reserve = .05
            record(player, state, INITIAL)
            player._choose_move(state)
            state.force_switch = [True, False]
            player._choose_move(state)
            record(player, state, IMMUNE + '\n|turn|2')
            self.assertAlmostEqual(player.buffer.rewards[0], -.01)
            state.turn, state.force_switch = 2, [False, False]
            player._choose_move(state)
            self.assertEqual(player.buffer.rewards[1], 0)
            state.finished, state.lost = True, True
            player.finalize_battle(state)
            rows = [json.loads(line) for line in player.reward_log_path.read_text(encoding='utf-8').splitlines()]
            first = next(row for row in rows if row.get('turn') == 1)
            event = first['failure_audit'][0]
            self.assertTrue(event['applied'])
            self.assertEqual(event['recipient'], dict(turn=1, action_id=0, buffer_index=0, decision_type='normal'))
            self.assertEqual(event['reward_before'], 0)
            self.assertAlmostEqual(event['reward_after'], -.01)
            report = analyze_records(rows, details=True)
            self.assertEqual(report['issue_count'], 0)
            self.assertAlmostEqual(report['applied_penalty'], -.01)
            self.assertAlmostEqual(rows[-1]['failure_audit_summary']['applied_penalty'], -.01)
            with contextlib.redirect_stdout(io.StringIO()):
                cli_report = main([str(player.reward_log_path), '--details'])
            self.assertEqual(cli_report, report)

    def test_audit_flags_wrong_action_unapplied_and_miss_penalties(self):
        book = ledger()
        book.register_decision(1, 7)
        feed(book, IMMUNE)
        row = finish_turn(book)
        row['battle'] = 'test'
        report = analyze_records([row])
        self.assertEqual(report['issues'][0]['issue'], 'paid_but_not_applied_to_rollout')
        event = row['failure_audit'][0]
        event.update(applied=True, recipient=dict(turn=1, action_id=99, decision_type='normal'))
        report = analyze_records([row])
        self.assertEqual(report['issues'][0]['issue'], 'wrong_action_recipient')
        event['classification'] = 'random_miss'
        event['avoidable'] = False
        report = analyze_records([row])
        self.assertEqual(report['issues'][0]['issue'], 'reserved_policy_penalized_unconfirmed_failure')

    def test_old_logs_are_explicitly_missing_audit_data(self):
        report = analyze_records([dict(battle='old', turn=1, reward=-.01)])
        self.assertEqual(report['audited_turns'], 0)
        self.assertEqual(report['missing_audit_turns'], 1)
        self.assertNotIn('event_details', report)

    def test_budget_state_report_measures_repeat_events_after_exhaustion(self):
        book = ledger()
        rows = []
        for turn in range(1, 4):
            book._add('damage_own', -.4)
            rows.append(finish_turn(book, turn + 1))
        for turn in range(4, 11):
            feed(book, IMMUNE)
            rows.append(finish_turn(book, turn + 1))
        report = analyze_records(rows)
        state = report['budget_states']['negative_budget_exhausted']
        self.assertEqual(state['own_moves'], 2)
        self.assertEqual(state['avoidable_events'], 2)
        self.assertEqual(state['repeated_avoidable_events'], 2)
        self.assertEqual(state['repeats_per_100_moves'], 100)


if __name__ == '__main__':
    unittest.main()
