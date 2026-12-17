"""Opt-in latest policy outcome costs; original reward trainers are unchanged.

Actual full-HP recovery failures are small outcome-waste costs, not assertions
that a full-HP recovery choice was avoidable when the action was selected.
"""
from selection_reward import SelectionRewardPlayer
from turn_reward_events import TurnRewardLedger, _key, _side, _marker

QUALITY_REWARD_POLICY = 'latest90_quality_v1'
OUTCOME_WASTE_CLASS = 'executed_full_hp_heal_failure'
ALLY_ACTION_COST = -.012
_HEAL_MOVES = {'recover','roost','slackoff','softboiled','milkdrink','synthesis',
               'moonlight','morningsun','shoreup','healorder','healpulse',
               'floralhealing','pollenpuff'}


class QualityRewardLedger(TurnRewardLedger):
    """Add bounded costs using observed execution, never hidden choices.

    The first observed useful, single, small nonlethal friendly trigger per
    recipient may retain its legacy exemption. Repeated, large, multihit, or
    lethal hits pay both legacy friendly damage cost and an action cost.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._quality_trigger_used = set()

    def _failure(self, msg):
        move = self._move
        if (move is not None and _side(move.actor) == self.role and len(msg) > 3
                and msg[1] == '-fail' and move.move in _HEAL_MOVES
                and msg[3] in {'heal', '[heal]'} and not _marker(msg, '[from]')):
            target = _key(msg[2])
            health = self._health.get(target)
            if target in {move.actor, move.target} and health is not None and health.hp >= 1. - 1e-9:
                self._audit_event(move, OUTCOME_WASTE_CLASS, target,
                    'executed recovery explicitly failed at observed full HP',
                    avoidable=False, legacy_candidate=False)
                for row in move.audit:
                    if row['classification'] == OUTCOME_WASTE_CLASS and row['target'] == target:
                        row.update(quality_policy=QUALITY_REWARD_POLICY, outcome_waste=True,
                            known_avoidable_at_selection=False,
                            actual_hp_at_execution=health.hp, actual_outcome='heal_failed_full_hp')
                return
        return super()._failure(msg)

    def _finish_move(self):
        move = self._move
        own_move = move is not None and _side(move.actor) == self.role
        outcome = []
        if own_move:
            harmful = False
            for target, hits in move.ally_hits.items():
                health = self._health.get(target)
                alive = health is not None and health.hp > 0
                total = sum(hit.amount for hit in hits)
                exempt = (target not in self._quality_trigger_used and len(hits) == 1
                          and total <= .10 and alive and hits[0].positive_boost)
                if exempt:
                    self._quality_trigger_used.add(target)
                else:
                    for hit in hits:
                        hit.positive_boost = False
                    harmful = harmful or total > 0
            if harmful and (move.target in move.ally_hits or not move.enemy_success):
                self._add('nonbeneficial_ally_action', ALLY_ACTION_COST)
            outcome = [row for row in move.audit if row['classification'] == OUTCOME_WASTE_CLASS]
        super()._finish_move()
        for row in outcome:
            # Same reserved failure bucket, turn clip and overall negative cap.
            cost = -.003 * min(3, row['occurrence'])
            row.update(raw=cost, component='avoidable_failure',
                       skip_reason='posthoc_outcome_waste_not_known_selection_failure')
            self._add('avoidable_failure', cost)


class LatestRewardPlayer(SelectionRewardPlayer):
    """Selection-reward player with explicitly opt-in quality outcome costs."""
    def _new_reward_ledger(self, role):
        return QualityRewardLedger(role, failure_reserve=getattr(self, 'failure_reserve', 0.))
