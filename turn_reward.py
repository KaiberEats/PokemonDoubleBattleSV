"""Add bounded end-of-turn feedback while preserving terminal rewards."""
import json
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

from players import PPODoublesPlayer
from own_set_metadata import own_set_metadata
from turn_reward_events import TurnRewardLedger


@dataclass
class _BattleRewards:
    ledger: TurnRewardLedger
    last_decision: tuple | None = None
    targets: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    turns: list = field(default_factory=list)
    own_configured: bool = False


class TurnRewardPlayer(PPODoublesPlayer):
    """Assign each completed turn to its normal joint action, once.

    poke-env can request forced replacements before a turn has ended. The base
    player already appends the previous action then, so end-of-turn feedback
    must update that saved transition instead of rewarding the replacement.
    No reward is paid to the separate one-step team-selection episode.
    """

    def __init__(self, *args, reward_log_path, failure_reserve=0.0, **kwargs):
        self.reward_log_path = Path(reward_log_path)
        # Validate even when no battle is ever created. This remains opt-in so
        # existing reward trainers preserve their original shared budget.
        from turn_reward_events import REWARD_CONFIG
        import math
        self.failure_reserve = float(failure_reserve)
        if not math.isfinite(self.failure_reserve) or not 0 <= self.failure_reserve <= REWARD_CONFIG["negative_battle_budget"]:
            raise ValueError("failure_reserve must be finite and within the negative battle budget")
        self._turn_rewards = {}
        self._reward_protocol = {}
        self._turn_reward_lock = RLock()
        super().__init__(*args, **kwargs)

    def _new_reward_ledger(self, role):
        return TurnRewardLedger(role, failure_reserve=getattr(self, "failure_reserve", 0.0))

    def _state(self, battle=None, *, tag=None, messages=()):
        tag = tag or battle.battle_tag
        state = self._turn_rewards.get(tag)
        if state is not None:
            return state
        role = getattr(battle, 'player_role', None) if battle is not None else None
        if role not in ('p1', 'p2'):
            for msg in messages:
                if (len(msg) > 3 and msg[1] == 'player'
                        and msg[3] == self.username):
                    role = msg[2]
                    break
        if role not in ('p1', 'p2'):
            return None
        state = _BattleRewards(self._new_reward_ledger(role))
        self._turn_rewards[tag] = state
        backlog = self._reward_protocol.pop(tag, [])
        if backlog:
            state.ledger.record(backlog)
            self._collect(state)
        return state

    @staticmethod
    def _collect(state, *, final=False):
        for row in state.ledger.flush(final=final):
            row = dict(row)
            row['applied'] = False
            state.turns.append(row)
            state.pending[row['turn']] = row
        TurnRewardPlayer._apply_ready(state)

    @staticmethod
    def _apply_ready(state):
        for turn in list(state.pending):
            target = state.targets.pop(turn, None)
            if target is None:
                continue
            buf, index = target
            row = state.pending.pop(turn)
            before = float(buf.rewards[index])
            action_id = int(buf.actions[index])
            decision = row.get('decision')
            if decision and decision['action_id'] != action_id:
                raise RuntimeError("Turn reward recipient does not match its selected normal action")
            recipient = dict(turn=turn, action_id=action_id, buffer_index=index,
                             decision_type='normal')
            buf.rewards[index] += row['reward']
            row['applied'] = True
            row['recipient'] = recipient
            row['reward_before'] = before
            row['reward_after'] = float(buf.rewards[index])
            for audit in row.get('failure_audit', []):
                audit.update(applied=True, recipient=dict(recipient), reward_before=before,
                             reward_after=row['reward_after'], turn_reward_delta=row['reward'])

    @staticmethod
    def _register(state, decision, buf, index):
        if decision is not None and decision[1] == 'normal':
            state.targets[decision[0]] = (buf, index)
        TurnRewardPlayer._apply_ready(state)

    async def _handle_battle_message(self, split_messages):
        if not self.training:
            return await super()._handle_battle_message(split_messages)
        tag = split_messages[0][0].lstrip('>')
        messages = split_messages[1:]
        # Keep the original order even when player-role metadata arrives late.
        with self._turn_reward_lock:
            state = self._turn_rewards.get(tag)
            battle = self.battles.get(tag)
            if state is None and not (battle is not None and battle.finished):
                self._reward_protocol.setdefault(tag, []).extend(messages)
                state = self._state(battle, tag=tag, messages=messages)
            elif state is not None:
                state.ledger.record(messages)
                self._collect(state)
        try:
            return await super()._handle_battle_message(split_messages)
        finally:
            with self._turn_reward_lock:
                battle = self.battles.get(tag)
                state = self._turn_rewards.get(tag)
                if battle is not None and state is not None:
                    self._collect(state, final=battle.finished)

    def _choose_move(self, battle):
        if not self.training:
            return super()._choose_move(battle)
        with self._turn_reward_lock:
            return self._choose_with_rewards(battle)

    def _choose_with_rewards(self, battle):
        state = self._state(battle)
        self._configure_own(state, battle)
        previous = state.last_decision
        had_pending = battle.battle_tag in self._last_obs
        index = len(self.buffer)
        buf = self.buffer
        order = super()._choose_move(battle)
        if self.training and had_pending and len(buf) > index:
            self._register(state, previous, buf, index)
        request = (getattr(battle, 'last_request', None)
                   or getattr(battle, '_last_request', None) or {})
        forced = any(request.get('forceSwitch', [])) or any(
            getattr(battle, 'force_switch', None) or [])
        decision_type = 'forced' if forced else 'normal'
        action_id = self._last_action.get(battle.battle_tag)
        state.last_decision = (int(battle.turn), decision_type)
        if action_id is not None:
            state.ledger.register_decision(int(battle.turn), action_id, decision_type)
        if not forced:
            # A server retry can replace an earlier normal choice this turn.
            # Wait until this latest choice has its own rollout transition.
            state.targets.pop(int(battle.turn), None)
        return order

    def _configure_own(self, state, battle):
        if not state.own_configured and getattr(battle, 'team', None):
            state.ledger.effects.configure_own_team(battle.team, own_set_metadata(self))
            state.own_configured = True

    def teampreview(self, battle):
        if self.training:
            with self._turn_reward_lock:
                self._configure_own(self._state(battle), battle)
        return super().teampreview(battle)

    def transition_reward(self, battle):
        # Completed-turn rewards are patched into their actual action above.
        return 0.0

    def finalize_battle(self, battle):
        with self._turn_reward_lock:
            return self._finalize_with_rewards(battle)

    def _finalize_with_rewards(self, battle):
        tag = battle.battle_tag
        state = self._turn_rewards.get(tag)
        pending = tag in self._last_obs or tag in self._selection_decisions
        if state is None or not pending:
            if battle.finished:
                self._turn_rewards.pop(tag, None)
                self._reward_protocol.pop(tag, None)
            return super().finalize_battle(battle)
        self._collect(state, final=True)
        had_action = tag in self._last_obs
        buf, index = self.buffer, len(self.buffer)
        super().finalize_battle(battle)
        if self.training and had_action:
            self._register(state, state.last_decision, buf, index)
        self._apply_ready(state)
        terminal = 1.0 if battle.won else -1.0 if battle.lost else 0.0
        rows = [dict(battle=tag, **row) for row in state.turns]
        rows.append(dict(battle=tag, kind='battle_summary', terminal=terminal,
                         auxiliary=sum(row['reward'] for row in state.turns
                                       if row['applied']),
                         unapplied_turns=[row['turn'] for row in state.turns
                                          if not row['applied']],
                         positive_spent=state.ledger.positive_spent,
                         negative_spent=state.ledger.negative_spent,
                         normal_negative_spent=state.ledger.normal_negative_spent,
                         failure_negative_spent=state.ledger.failure_negative_spent,
                         failure_reserve=state.ledger.failure_reserve,
                         failure_audit_summary=_failure_summary(state.turns)))
        self.reward_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.reward_log_path.open('a', encoding='utf-8') as stream:
            stream.write(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                 for row in rows))
        self._turn_rewards.pop(tag, None)
        self._reward_protocol.pop(tag, None)


def _failure_summary(turns):
    """Additive battle-local audit totals, separate paid and applied money."""
    events = [event for turn in turns for event in turn.get('failure_audit', [])]
    return dict(events=len(events), avoidable=sum(bool(row['avoidable']) for row in events),
        repeated_avoidable=sum(bool(row['avoidable'] and row['repeated']) for row in events),
        raw_penalty=sum(row['raw'] for row in events),
        ledger_paid_penalty=sum(row['paid'] for row in events),
        applied_penalty=sum(row['paid'] for row in events if row['applied']),
        skipped_cap=sum(row['skipped_cap'] for row in events),
        unapplied_events=sum(not row['applied'] for row in events),
        normal_budget_exhausted_turns=sum(bool(row.get('normal_negative_budget_exhausted')) for row in turns),
        failure_budget_exhausted_turns=sum(bool(row.get('failure_negative_budget_exhausted')) for row in turns))
