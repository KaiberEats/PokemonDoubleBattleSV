"""Validate that forecast candidate IDs mean exactly the orders being sent."""
from action_mapper import decode_action
from action_tactics import describe_slot_actions


def audit_action_order(battle, action_id, order):
    if getattr(battle, "teampreview", False):
        return ()
    descriptors = describe_slot_actions(battle)
    actual = (getattr(order, "first_order", None), getattr(order, "second_order", None))
    summary = []
    for slot, slot_id in enumerate(decode_action(action_id)):
        expected = descriptors[slot][slot_id]
        sent = actual[slot]
        kind = expected["kind"]
        if kind == "pass":
            if sent is not None:
                raise ValueError(f"Action alignment: slot {slot} expected pass")
        elif kind == "move":
            if (sent is None or getattr(getattr(sent, "order", None), "id", None) != expected["move_id"]
                    or getattr(sent, "move_target", None) != expected["target"]):
                raise ValueError(f"Action alignment: slot {slot} forecast move/target differs from sent order")
        elif kind == "switch":
            index = expected["switch_index"]
            switches = battle.available_switches[slot]
            if sent is None or not 0 <= index < len(switches) or sent.order is not switches[index]:
                raise ValueError(f"Action alignment: slot {slot} forecast switch differs from sent order")
        else:
            raise ValueError(f"Action alignment: slot {slot} unavailable candidate was selected")
        summary.append(dict(expected))
    return tuple(summary)
