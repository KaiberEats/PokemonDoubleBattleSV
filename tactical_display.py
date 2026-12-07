"""Japanese, human-readable views of the exact tactical observation sources."""

def _damage(values):
    return "[" + " / ".join(f"{float(value):.1f}" for value in values) + "]"


def format_tactical(report, *, detailed=False, translate=str):
    """Format the shared report; never inspect an opponent's private team."""
    own, opponent = report.get('own', []), report.get('opponent', [])
    lines = ['\n===== ダメージ・行動順の予測 =====',
             'HPダメージの順: 攻撃0/防御0、攻撃0/防御252、攻撃252/防御0、攻撃252/防御252 EV。',
             '命中率込みの期待値。自分の既知の個体値・性格を使用し、未公開の値はIV31・性格補正なしを仮定します。',
             '控えは現在の場で行動・被弾すると仮定。交代時に起きる全イベントを再現するものではありません。']
    for side, mons in (('自分', own), ('相手', opponent)):
        lines.append('\n' + side + 'の素早さ（無振り / 252 EV）')
        for mon in mons:
            if not mon.get('present'):
                continue
            place = '場' if mon.get('active') else '控え／選出候補'
            status = '・ひんし' if mon.get('fainted') else ''
            values = ' / '.join(f'{float(value):.0f}' for value in mon.get('speed', []))
            uncertain = ' ※一部未確定' if not all(mon.get('speed_supported', [False])) else ''
            lines.append(f"  {translate(mon['species'])}（{place}{status}）: {values}{uncertain}")
    active = [(side, mon) for side, mons in (('自分', own), ('相手', opponent))
              for mon in mons if mon.get('present') and mon.get('active') and not mon.get('fainted')]
    for index, profile in enumerate(('無振り', '252 EV')):
        ordered = sorted(active, key=lambda pair: pair[1].get('speed_rank_active', [99, 99])[index])
        order = ' → '.join(side + ':' + translate(mon['species']) for side, mon in ordered)
        if order:
            lines.append(f'同じ優先度での予測順（{profile}）: ' + order)
    lines.append('同速は順不同。技の優先度、先制技の無効化、相手の未公開の選択で実際の順序は変わります。')
    lines.append('\n自分の使用可能な技 → 相手の場・控え候補へのダメージ')
    for slot, moves in enumerate(report.get('outgoing', [])):
        for move in moves:
            if not move.get('present'):
                continue
            lines.append(f"  場{slot + 1} {translate(move['move_id'])}（優先度{move.get('priority', 0):+}）")
            if not move.get('damaging'):
                lines.append('    変化技: 直接ダメージ0（技自体が無効という意味ではありません）')
                continue
            for target in move.get('targets', []):
                if not target.get('species'):
                    continue
                mark = ' ※推定条件あり' if not all(target.get('supported', [False])) else ''
                lines.append(f"    {translate(target['species'])}: {_damage(target['damage_hp'])}{mark}")
            spread = move.get('spread_damage', {})
            if move.get('spread') and spread:
                lines.append('    範囲技: 相手合計 ' + _damage(spread.get('enemy_hp', []))
                             + ' − 味方被害 ' + _damage(spread.get('ally_hp', []))
                             + ' = 差引 ' + _damage(spread.get('net_hp', [])))
    lines.append('\n相手の上位10採用技 → 自分の場・控えへの被ダメージ')
    if detailed:
        for index, moves in enumerate(report.get('incoming', [])):
            species = opponent[index].get('species', '') if index < len(opponent) else ''
            if not species:
                continue
            lines.append('  相手 ' + translate(species))
            for move in moves:
                if not move.get('present'):
                    continue
                lines.append(f"    {translate(move['move_id'])}: 採用率{move.get('usage_percent', 0):.3f}% / 優先度{move.get('priority', 0):+}")
                for target in move.get('targets', []):
                    if not target.get('species'):
                        continue
                    mark = ' ※推定条件あり' if not all(target.get('supported', [False])) else ''
                    lines.append(f"      {translate(target['species'])}: {_damage(target['damage_hp'])}{mark}")
    else:
        for index, mon in enumerate(own):
            if not mon.get('present'):
                continue
            risks = []
            for enemy_index, moves in enumerate(report.get('incoming', [])):
                enemy = opponent[enemy_index].get('species', '') if enemy_index < len(opponent) else ''
                for move in moves:
                    targets = move.get('targets', [])
                    if move.get('present') and move.get('damaging') and index < len(targets):
                        target = targets[index]
                        values = target.get('damage_hp', [])
                        if values:
                            risks.append((max(values), enemy, move, target))
            lines.append('  ' + translate(mon['species']) + ('（場）' if mon.get('active') else '（控え／候補）'))
            for _, enemy, move, target in sorted(risks, key=lambda row: row[0], reverse=True)[:3]:
                lines.append(f"    {translate(enemy)}の{translate(move['move_id'])}（採用率{move.get('usage_percent', 0):.3f}%）: {_damage(target['damage_hp'])}")
        lines.append('全ポケモン・全10技の被ダメージは、選択時に d を入力すると表示できます。')
    lines.append('採用率は技を持つ割合であり、そのターンに技を選ぶ確率ではありません。')
    return '\n'.join(lines)
