"""MaxDamage opponent that stays in unless the server requires replacement."""

from max_damage_player import MaxDamageDoublesPlayer


class _StayInBattle:
    """Read-only view; keep the original battle and damage calculation intact."""

    def __init__(self, battle):
        self._battle = battle
        forced = getattr(battle, "force_switch", [False, False])
        self.available_switches = [
            list(switches) if forced[slot] else []
            for slot, switches in enumerate(battle.available_switches)
        ]
        # U-turn, Volt Switch and Parting Shot also cause voluntary switching.
        self.available_moves = [
            [move for move in moves if not getattr(move, "self_switch", False)]
            for moves in battle.available_moves
        ]

    def __getattr__(self, name):
        return getattr(self._battle, name)


class MaxDamageNoChangeDoublesPlayer(MaxDamageDoublesPlayer):
    """Use the same scores, preview and KO replacements, without optional switches.

    A server-required replacement (including one forced by the opponent) must
    still be answered. If only self-switching moves remain legal, fail explicitly
    rather than silently switching or submitting an illegal pass/Struggle.
    """

    def _best_slot_order(self, battle, slot):
        return super()._best_slot_order(_StayInBattle(battle), slot)

    @staticmethod
    def choose_random_doubles_move(battle):
        view = _StayInBattle(battle)
        if not any(view.force_switch):
            for slot, active in enumerate(view.active_pokemon):
                if (active is not None and not getattr(active, "fainted", False)
                        and not view.available_moves[slot]):
                    raise ValueError(
                        f"No legal non-switching move in active slot {slot}; "
                        "self-switching moves are disabled for maxdamage_nochange"
                    )
        return MaxDamageDoublesPlayer.choose_random_doubles_move(view)

    async def _handle_battle_request(self, battle, from_teampreview_request=False,
                                     maybe_default_order=False):
        request = (getattr(battle, "last_request", None)
                   or getattr(battle, "_last_request", {}) or {})
        if not maybe_default_order or request.get("wait") or request.get("teamPreview"):
            return await super()._handle_battle_request(
                battle, from_teampreview_request=from_teampreview_request,
                maybe_default_order=maybe_default_order,
            )
        # poke-env can retry via `/choose default`, which bypasses this policy
        # and may select a pivot move. Retry through our filtered policy instead.
        self._trying_again.set()
        order = self.choose_move(battle)
        await self.ps_client.send_message(order.message, battle.battle_tag)
