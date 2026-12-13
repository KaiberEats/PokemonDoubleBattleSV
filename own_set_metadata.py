"""Read only the calling player's chosen, constant team metadata.

No battle opponent, global team files, or other Player is inspected. Dynamic
teambuilders intentionally return no metadata because their next yielded team
need not match the team in the current battle. Call again after update_team().
"""
from poke_env.data import to_id_str
from poke_env.stats import STATS_TO_IDX
from poke_env.teambuilder import ConstantTeambuilder, TeambuilderPokemon


_STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def own_set_metadata(player_or_teambuilder) -> dict:
    """Return own species -> explicit nature, six IVs and EVs, preserving zeros.

    An actual ConstantTeambuilder can be passed directly. Otherwise only the
    supplied object's _team attribute is consulted, and only an actual constant
    builder there is accepted. Checking the concrete type avoids Mock(spec=...)
    pretending to be a teambuilder via its synthetic __class__ attribute.
    """
    candidate = player_or_teambuilder
    if not issubclass(type(candidate), ConstantTeambuilder):
        candidate = getattr(player_or_teambuilder, "_team", None)
    if not issubclass(type(candidate), ConstantTeambuilder):
        return {}
    members = candidate.team
    if not isinstance(members, (list, tuple)):
        return {}
    result = {}
    for member in members:
        if not issubclass(type(member), TeambuilderPokemon):
            continue
        # Unnicknamed Showdown exports store the species in nickname.
        species = member.species or member.nickname
        if not isinstance(species, str) or not species.strip():
            continue
        nature = member.nature if isinstance(member.nature, str) and member.nature.strip() else "Serious"
        ivs = member.ivs
        if not isinstance(ivs, (list, tuple)) or len(ivs) < 6:
            continue
        explicit_ivs = {}
        for stat in _STATS:
            value = ivs[STATS_TO_IDX[stat]]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 31:
                break
            explicit_ivs[stat] = value
        if len(explicit_ivs) != 6:
            continue
        evs = member.evs
        if not isinstance(evs, (list, tuple)) or len(evs) < 6:
            continue
        explicit_evs = {}
        for stat in _STATS:
            value = evs[STATS_TO_IDX[stat]]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 252:
                break
            explicit_evs[stat] = value
        if len(explicit_evs) != 6 or sum(explicit_evs.values()) > 510:
            continue
        result[to_id_str(species)] = {"nature": nature.strip(), "ivs": explicit_ivs,
                                      "evs": explicit_evs}
    return result
