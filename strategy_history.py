"""Recent public sequence and delayed, observed auxiliary prediction targets."""
import numpy as np
from rich_observation import sketch

HISTORY_STEPS = 32
HISTORY_WIDTH = 32
HISTORY_SEQUENCE_DIM = HISTORY_STEPS * HISTORY_WIDTH
AUXILIARY_NAMES = ("enemy_ko", "enemy_immunity", "own_moves_first")
AUXILIARY_DIM = len(AUXILIARY_NAMES)
_EVENTS = ("move", "switch", "drag", "faint", "-immune", "-fail", "-miss",
           "cant", "-ability", "-activate", "-enditem", "-fieldstart",
           "-fieldend", "-sidestart", "-sideend", "-boost", "-unboost", "-damage")

def recent_history_features(battle, flow=None):
    """Left-aligned chronological events from completed earlier turns only.

    Keeping the raw window in every rollout makes GRU training use precisely
    the sequence seen during sampling, with no hidden state shared by battles.
    """
    out = np.zeros((HISTORY_STEPS, HISTORY_WIDTH), dtype=np.float32)
    role = getattr(battle, "player_role", None)
    turn = int(getattr(battle, "turn", 0) or 0)
    if flow is None or role not in ("p1", "p2") or getattr(flow, "turn", 0) > turn:
        return out.ravel()
    other = "p2" if role == "p1" else "p1"
    picked = []
    for event_turn, msg in reversed(getattr(flow, "events", ())):
        if event_turn >= turn or len(msg) < 2 or msg[1] not in _EVENTS:
            continue
        picked.append((event_turn, msg))
        if len(picked) == HISTORY_STEPS:
            break
    for i, (event_turn, msg) in enumerate(reversed(picked)):
        out[i, 0] = 1.
        out[i, 1] = 1. / (1. + max(0, turn - event_turn))
        tokens = [str(part).replace(role + ":", "own:")
                  .replace(other + ":", "foe:")
                  .replace(role + "a:", "own_a:").replace(role + "b:", "own_b:")
                  .replace(other + "a:", "foe_a:").replace(other + "b:", "foe_b:")
                  for part in msg[1:]]
        out[i, 2:] = np.tanh(sketch([str(j) + ":" + token for j, token in enumerate(tokens)], HISTORY_WIDTH - 2))
    return out.ravel()

def observed_outcomes(flow, turn, role, *, final=False):
    """Targets describe realized executed actions, never forecasting labels.

    Missing/cancelled orders and incomplete turns are masked. Action ordering
    describes public execution order including priority; it is not a claim
    about an opponent's exact hidden Speed stat.
    """
    values = np.zeros(AUXILIARY_DIM, dtype=np.float32)
    mask = np.zeros(AUXILIARY_DIM, dtype=np.float32)
    if flow is None or role not in ("p1", "p2") or turn is None:
        return values, mask
    rows = [msg for event_turn, msg in getattr(flow, "events", ()) if event_turn == turn]
    complete = final or getattr(flow, "turn", 0) > turn or any(
        len(m) > 1 and m[1] in ("upkeep", "win", "tie") for m in rows)
    if not complete:
        return values, mask
    other = "p2" if role == "p1" else "p1"
    moves, actor, own_executed = [], None, False
    pending_faints = {}
    for msg in rows:
        if len(msg) < 2:
            continue
        event = msg[1]
        if event == "move" and len(msg) > 3:
            actor = msg[2][:2]
            pending_faints.clear()
            if actor in (role, other):
                moves.append(actor)
            own_executed |= actor == role
        elif event == "-immune" and len(msg) > 2 and actor == role and msg[2].startswith(other):
            sources = [str(part)[len("[from]"):].strip() for part in msg[3:]
                       if str(part).startswith("[from]")]
            if not sources or all(source.lower().startswith("ability:") for source in sources):
                values[1] = 1.
        elif event == "-damage" and len(msg) > 3:
            direct = not any(str(p).startswith("[from]") for p in msg[4:])
            token = str(msg[3]).split(" ", 1)[0].split("/", 1)[0].removesuffix("%")
            try:
                zero_hp = float(token) == 0.
            except ValueError:
                zero_hp = False
            if direct and zero_hp and actor in (role, other):
                pending_faints[msg[2]] = actor
            else:
                pending_faints.pop(msg[2], None)
        elif event == "-heal" and len(msg) > 2:
            pending_faints.pop(msg[2], None)
        elif event == "faint" and len(msg) > 2:
            if pending_faints.pop(msg[2], None) == role and msg[2].startswith(other):
                values[0] = 1.
        elif event in ("switch", "drag", "replace", "swap", "upkeep", "turn", "cant", "-weather", "-fieldend", "-sideend"):
            actor = None
            pending_faints.clear()
    if own_executed:
        mask[:2] = 1.
    if role in moves and other in moves:
        values[2] = float(moves.index(role) < moves.index(other))
        mask[2] = 1.
    return values, mask
