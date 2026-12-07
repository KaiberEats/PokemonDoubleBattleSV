from poke_env import Player
import random
from poke_env.player.battle_order import BattleOrder, DoubleBattleOrder
from training_errors import TrainingDiagnosticsMixin


def _enum_name(value):
    return str(getattr(value, "name", getattr(value, "value", value))).upper()


def _safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _target_for_showdown_position(battle, target_position):
    if target_position == 1:
        return _active_at(getattr(battle, "opponent_active_pokemon", []), 0)
    if target_position == 2:
        return _active_at(getattr(battle, "opponent_active_pokemon", []), 1)
    if target_position == -1:
        return _active_at(getattr(battle, "active_pokemon", []), 0)
    if target_position == -2:
        return _active_at(getattr(battle, "active_pokemon", []), 1)
    return None


def _active_at(active, index):
    try:
        if index < len(active):
            return active[index]
    except Exception:
        pass
    return None


def _estimated_max_hp(pokemon, known=False):
    """Use visible HP stats, otherwise species/level with 31 IV, 0 EV.

    Opponent max_hp=100 in poke-env is a percentage scale, not actual HP.
    Never read the other player's private team or assume its EVs/nature.
    """
    if known and _safe_float(getattr(pokemon,"max_hp",0),0) > 0:
        return float(pokemon.max_hp)
    stats = getattr(pokemon, "stats", {}) or {}
    if _safe_float(stats.get("hp"), 0) > 0:
        return float(stats["hp"])
    base = (getattr(pokemon, "base_stats", {}) or {}).get("hp")
    level = max(1, _safe_float(getattr(pokemon, "level", 50), 50))
    if base is not None:
        if str(getattr(pokemon, "species", "")) == "shedinja":
            return 1.0
        return int((2 * float(base) + 31) * level / 100) + level + 10
    return max(1, _safe_float(getattr(pokemon, "max_hp", 200), 200))


def _estimated_hp(pokemon, known=False):
    return _estimated_max_hp(pokemon, known) * max(0, min(1, _safe_float(getattr(pokemon, "current_hp_fraction", 1), 1)))


# The observation and opponent share one HP damage/speed rules implementation.
from battle_predictions import predict_damage, situational_base_power


def estimate_damage_score(battle, attacker, move, target_position):
    """Expected remaining-HP fraction, using the shared public damage engine."""
    if not _safe_damage_target(move, target_position):
        return 0.0
    target = _target_for_showdown_position(battle, target_position)
    targets = [target] if target is not None else list(getattr(battle, "opponent_active_pokemon", []) or [])
    targets = [m for m in targets if m is not None and not getattr(m, "fainted", False)]
    if not targets:
        return 0.0
    return sum(predict_damage(battle, attacker, target, move,
                             attacker_side="own", defender_side="opponent").hp
               / max(1, _estimated_hp(target)) for target in targets)


def _safe_damage_target(move, target):
    # Ally-targeted support (e.g. Helping Hand) does not cause friendly fire.
    # It must remain selectable even when it will fail, so its PP can run out.
    if _enum_name(getattr(move, "category", "")) == "STATUS":
        return True
    # Negative positions explicitly select our side. Earthquake/Surf etc. also
    # hit allies even though their target position is zero.
    move_target = _enum_name(getattr(move, "deduced_target", ""))
    if target < 0 or move_target in {"ALL_ADJACENT", "ALL", "ADJACENT_ALLY", "ADJACENT_ALLY_OR_SELF"}:
        return False
    return move_target != "SELF" or _enum_name(getattr(move, "category", "")) == "STATUS"


def _best_switch_order(switches):
    if not switches:
        return None
    best_switch = max(
        switches,
        key=lambda pokemon: _safe_float(getattr(pokemon, "current_hp_fraction", 1.0), 1.0),
    )
    return BattleOrder(best_switch)


class MaxDamageDoublesPlayer(TrainingDiagnosticsMixin, Player):
    def _action_request_ready(self, battle):
        request = getattr(battle, "last_request", None) or getattr(battle, "_last_request", {}) or {}
        # Replacement choices do not need a damage target (both opposing
        # slots can be empty while the players simultaneously replace KOs).
        if request.get("teamPreview") or any(request.get("forceSwitch", [])):
            return True
        if "active" not in request:
            return True
        # The initial private request can arrive before public switch/turn
        # events. Never interpret this incomplete view as zero damage.
        previous_turn = getattr(self, "_action_request_turns_sent", {}).get(battle.battle_tag, 0)
        return (getattr(battle, "turn", 0) > previous_turn
                and any(mon is not None and not getattr(mon, "fainted", False)
                        for mon in (getattr(battle, "opponent_active_pokemon", []) or [])))

    @staticmethod
    def choose_random_doubles_move(battle):
        """Fallback must obey the same no-friendly-fire rule as the scorer."""
        choices = [[], []]
        forced = any(battle.force_switch)
        for slot in range(2):
            active = _active_at(battle.active_pokemon, slot)
            if forced:
                if battle.force_switch[slot]:
                    choices[slot] = [BattleOrder(mon) for mon in battle.available_switches[slot]]
                continue
            if active is None:
                continue
            for move in battle.available_moves[slot]:
                try:
                    targets = battle.get_possible_showdown_targets(move, active)
                except Exception:
                    continue
                choices[slot].extend(BattleOrder(move, move_target=target)
                                     for target in targets if _safe_damage_target(move, target))
            choices[slot].extend(BattleOrder(mon) for mon in battle.available_switches[slot])
        for slot, available in enumerate(choices):
            if (not forced and _active_at(battle.active_pokemon, slot) is not None
                    and not available):
                raise ValueError("No action available without friendly fire")
        orders = []
        for left in choices[0] or [None]:
            for right in choices[1] or [None]:
                if (left is not None and right is not None
                        and left.order in battle.available_switches[0]
                        and right.order in battle.available_switches[1]
                        and left.order == right.order):
                    continue
                orders.append(DoubleBattleOrder(left, right))
        if not orders:
            raise ValueError("No joint action available without friendly fire")
        return random.choice(orders)

    def _choose_move(self, battle):
        order = self._choose_scored_move(battle)
        if order is not None:
            return order
        # Run fallback once. Its own failure must propagate rather than retrying
        # the identical failing operation through the scorer's exception path.
        return self.choose_random_doubles_move(battle)

    def _choose_scored_move(self, battle):
        try:
            if getattr(battle, "teampreview", False):
                return self.random_teampreview(battle)

            if any(getattr(battle, "force_switch", [False, False])):
                first_order = None
                second_order = None
                if battle.force_switch[0]:
                    first_order = _best_switch_order(battle.available_switches[0])
                if battle.force_switch[1]:
                    second_switches = [
                        pokemon
                        for pokemon in battle.available_switches[1]
                        if first_order is None or pokemon != first_order.order
                    ]
                    second_order = _best_switch_order(second_switches)
                return DoubleBattleOrder(first_order, second_order)

            orders = []
            for slot in range(2):
                orders.append(self._best_slot_order(battle, slot))

            for slot, active in enumerate(getattr(battle, "active_pokemon", []) or []):
                if active is not None and not getattr(active, "fainted", False) and orders[slot] is None:
                    return None

            if (
                orders[0] is not None
                and orders[1] is not None
                and orders[0].order in battle.available_switches[0]
                and orders[1].order in battle.available_switches[1]
                and orders[0].order == orders[1].order
            ):
                return None

            if orders[0] is None and orders[1] is None:
                return None
            return DoubleBattleOrder(orders[0], orders[1])
        except Exception as exc:
            self.record_training_error(battle, "max_damage_fallback", exc)
            return None

    def _best_slot_order(self, battle, slot):
        active = _active_at(getattr(battle, "active_pokemon", []), slot)
        if active is None:
            return None

        best_order = None
        best_score = float("-inf")
        moves = battle.available_moves[slot] if slot < len(battle.available_moves) else []

        for move in moves:
            try:
                targets = battle.get_possible_showdown_targets(move, active)
            except Exception as exc:
                self.record_training_error(battle, "move_target_exception", exc,
                                           related_moves=[getattr(move, "id", "unknown")])
                targets = []
            for target in targets:
                if not _safe_damage_target(move, target):
                    continue
                try:
                    score = estimate_damage_score(battle, active, move, target)
                except Exception as exc:
                    self.record_training_error(battle, "move_score_exception", exc,
                                               related_moves=[getattr(move, "id", "unknown")])
                    raise
                if score > best_score:
                    best_score = score
                    best_order = BattleOrder(move, move_target=target)

        if best_order is not None and best_score > 0:
            return best_order
        switches = battle.available_switches[slot] if slot < len(battle.available_switches) else []
        # Preserve a legal zero-damage move when switching is impossible.
        return _best_switch_order(switches) or best_order
