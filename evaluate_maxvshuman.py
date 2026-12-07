"""Human vs MaxDamage, with Japanese views of the PPO observation sources."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from poke_env.data import GenData, to_id_str
from action_mapper import (legal_action_mask, decode_action, _decode_slot_action,
                           action_to_order, team_preview_order_from_action, _teampreview_orders)
from config import LOCAL_SERVER, EVAL_FORMAT, PPOConfig, new_error_log_path
from max_damage_player import MaxDamageDoublesPlayer
from players import PPODoublesPlayer
from train import training_account, run_training_battle, stop_players
from train_team import load_teams
from training_errors import TrainingErrorRecorder
from tactical_observation import describe_tactical
from tactical_display import format_tactical
from own_set_metadata import own_set_metadata

# The fixed five teams and public field vocabulary. Unknown IDs remain visible.
JA = {}
for group in [
    'Flutter Mane=ハバタクカミ;Iron Hands=テツノカイナ;Amoonguss=モロバレル;Arcanine=ウインディ;Landorus-Therian=ランドロス（霊獣）;Chien-Pao=パオジアン;Pelipper=ペリッパー;Urshifu-Rapid-Strike=ウーラオス（れんげき）;Archaludon=ブリジュラス;Rillaboom=ゴリランダー;Kingambit=ドドゲザン;Maushold=イッカネズミ;Torkoal=コータス;Lilligant-Hisui=ドレディア（ヒスイ）;Walking Wake=ウネルミナモ;Indeedee-F=イエッサン♀;Armarouge=グレンアルマ;Salamence=ボーマンダ;Tornadus=トルネロス;Chi-Yu=イーユイ;Gholdengo=サーフゴー;Incineroar=ガオガエン;Gastrodon=トリトドン;Baxcalibur=セグレイブ;Porygon2=ポリゴン２;Ursaluna=ガチグマ;Hariyama=ハリテヤマ;Primarina=アシレーヌ;Bronzong=ドータクン;Tsareena=アマージョ',
    'Moonblast=ムーンフォース;Shadow Ball=シャドーボール;Protect=まもる;Icy Wind=こごえるかぜ;Fake Out=ねこだまし;Drain Punch=ドレインパンチ;Wild Charge=ワイルドボルト;Volt Switch=ボルトチェンジ;Spore=キノコのほうし;Rage Powder=いかりのこな;Pollen Puff=かふんだんご;Flare Blitz=フレアドライブ;Snarl=バークアウト;Will-O-Wisp=おにび;Stomping Tantrum=じだんだ;Rock Slide=いわなだれ;U-turn=とんぼがえり;Tera Blast=テラバースト;Ice Spinner=アイススピナー;Sucker Punch=ふいうち;Sacred Sword=せいなるつるぎ;Weather Ball=ウェザーボール;Hurricane=ぼうふう;Tailwind=おいかぜ;Surging Strikes=すいりゅうれんだ;Close Combat=インファイト;Aqua Jet=アクアジェット;Electro Shot=エレクトロビーム;Draco Meteor=りゅうせいぐん;Flash Cannon=ラスターカノン;Body Press=ボディプレス;Grassy Glide=グラススライダー;Wood Hammer=ウッドハンマー;Kowtow Cleave=ドゲザン;Iron Head=アイアンヘッド;Follow Me=このゆびとまれ;Super Fang=いかりのまえば;Helping Hand=てだすけ;Eruption=ふんか;Heat Wave=ねっぷう;Earth Power=だいちのちから;Solar Blade=ソーラーブレード;After You=おさきにどうぞ;Sleep Powder=ねむりごな;Hydro Steam=ハイドロスチーム;Flamethrower=かえんほうしゃ;Psychic=サイコキネシス;Trick Room=トリックルーム;Expanding Force=ワイドフォース;Armor Cannon=アーマーキャノン;Air Slash=エアスラッシュ;Bleakwind Storm=こがらしあらし;Taunt=ちょうはつ;Dark Pulse=あくのはどう;Overheat=オーバーヒート;Make It Rain=ゴールドラッシュ;Nasty Plot=わるだくみ;Knock Off=はたきおとす;Parting Shot=すてゼリフ;Ice Beam=れいとうビーム;Recover=じこさいせい;Icicle Spear=つららばり;Glaive Rush=きょけんとつげき;Ice Shard=こおりのつぶて;Thunderbolt=１０まんボルト;Facade=からげんき;Headlong Rush=ぶちかまし;Ice Punch=れいとうパンチ;Heavy Slam=ヘビーボンバー;Hyper Voice=ハイパーボイス;Energy Ball=エナジーボール;Gyro Ball=ジャイロボール;Power Whip=パワーウィップ;Triple Axel=トリプルアクセル;Struggle=わるあがき',
    'Booster Energy=ブーストエナジー;Assault Vest=とつげきチョッキ;Sitrus Berry=オボンのみ;Safety Goggles=ぼうじんゴーグル;Choice Scarf=こだわりスカーフ;Focus Sash=きあいのタスキ;Mystic Water=しんぴのしずく;Miracle Seed=きせきのタネ;Black Glasses=くろいメガネ;Charcoal=もくたん;Life Orb=いのちのたま;Psychic Seed=サイコシード;Twisted Spoon=まがったスプーン;Covert Cloak=おんみつマント;Loaded Dice=いかさまダイス;Eviolite=しんかのきせき;Flame Orb=かえんだま;Throat Spray=のどスプレー;Mental Herb=メンタルハーブ',
    'Protosynthesis=こだいかっせい;Quark Drive=クォークチャージ;Regenerator=さいせいりょく;Intimidate=いかく;Sword of Ruin=わざわいのつるぎ;Drizzle=あめふらし;Unseen Fist=ふかしのこぶし;Stamina=じきゅうりょく;Grassy Surge=グラスメイカー;Defiant=まけんき;Friend Guard=フレンドガード;Drought=ひでり;Chlorophyll=ようりょくそ;Psychic Surge=サイコメイカー;Flash Fire=もらいび;Prankster=いたずらごころ;Beads of Ruin=わざわいのたま;Good as Gold=おうごんのからだ;Storm Drain=よびみず;Thermal Exchange=ねつこうかん;Download=ダウンロード;Guts=こんじょう;Thick Fat=あついしぼう;Liquid Voice=うるおいボイス;Levitate=ふゆう;Queenly Majesty=じょおうのいげん',
    'Dazzling Gleam=マジカルシャイン;Thunder Wave=でんじは;Mystical Fire=マジカルフレイム;Low Kick=けたぐり;Thunder Punch=かみなりパンチ;Swords Dance=つるぎのまい;Sludge Bomb=ヘドロばくだん;Clear Smog=クリアスモッグ;Giga Drain=ギガドレイン;Foul Play=イカサマ;Toxic=どくどく;Synthesis=こうごうせい;Extreme Speed=しんそく;Morning Sun=あさのひざし;Earthquake=じしん;Crunch=かみくだく;Brick Break=かわらわり;Icicle Crash=つららおとし;Throat Chop=じごくづき;Psychic Fangs=サイコファング;Wide Guard=ワイドガード;Hydro Pump=ハイドロポンプ;Surf=なみのり;Detect=みきり;Coaching=コーチング;Poison Jab=どくづき;Dragon Pulse=りゅうのはどう;Aura Sphere=はどうだん;Iron Defense=てっぺき;High Horsepower=１０まんばりき;Drum Beating=ドラムアタック;Feint=フェイント;Population Bomb=ネズミざん;Encore=アンコール;Beat Up=ふくろだたき;Tidy Up=おかたづけ;Solar Beam=ソーラービーム;Leaf Blade=リーフブレード;Axe Kick=かかとおとし;Heal Pulse=いやしのはどう;Imprison=ふういん;Alluring Voice=みわくのボイス;Stored Power=アシストパワー;Endure=こらえる;Dual Wingbeat=ダブルウイング;Dragon Dance=りゅうのまい;Dragon Claw=ドラゴンクロー;Outrage=げきりん;Scary Face=こわいかお;Snowscape=ゆきげしき;Trick=トリック;Power Gem=パワージェム;Focus Blast=きあいだま;Darkest Lariat=ＤＤラリアット;Yawn=あくび;Muddy Water=だくりゅう;Scale Shot=スケイルショット;Tri Attack=トライアタック;Eerie Impulse=かいでんぱ;Substitute=みがわり;Bullet Punch=バレットパンチ;Calm Mind=めいそう;Water Pledge=みずのちかい;Draining Kiss=ドレインキッス;Safeguard=しんぴのまもり;Hypnosis=さいみんじゅつ;Night Shade=ナイトヘッド;High Jump Kick=とびひざげり;Trop Kick=トロピカルキック;Play Rough=じゃれつく',
    'Normal=ノーマル;Fire=ほのお;Water=みず;Electric=でんき;Grass=くさ;Ice=こおり;Fighting=かくとう;Poison=どく;Ground=じめん;Flying=ひこう;Psychic=エスパー;Bug=むし;Rock=いわ;Ghost=ゴースト;Dragon=ドラゴン;Dark=あく;Steel=はがね;Fairy=フェアリー;Physical=物理;Special=特殊;Status=変化;brn=やけど;par=まひ;slp=ねむり;psn=どく;tox=もうどく;frz=こおり;fnt=ひんし',
    'RainDance=雨;SunnyDay=晴れ;Sandstorm=砂嵐;Snow=雪;Hail=あられ;Reflect=リフレクター;Light Screen=ひかりのかべ;Aurora Veil=オーロラベール;Electric Terrain=エレキフィールド;Grassy Terrain=グラスフィールド;Misty Terrain=ミストフィールド;Psychic Terrain=サイコフィールド;Stealth Rock=ステルスロック;Spikes=まきびし;Toxic Spikes=どくびし;Sticky Web=ねばねばネット;atk=攻撃;def=防御;spa=特攻;spd=特防;spe=素早さ;accuracy=命中;evasion=回避',
]:
    for pair in group.split(';'):
        key, value = pair.split('=', 1)
        JA[to_id_str(key)] = value
# Psychic is both a type and a move. Display move names separately.
JA['psychic'] = 'サイコキネシス（タイプ名ではエスパー）'


def jp(value):
    if value is None or value == '':
        return '不明／なし'
    text = str(getattr(value, 'name', value))
    return JA.get(to_id_str(text.removeprefix('move: ')), text)


def ask_number(prompt, count):
    while True:
        text = input(prompt).strip()
        if text.lower() == 'q':
            raise EOFError('ユーザーが対戦を終了しました')
        if text.isdigit() and 1 <= int(text) <= count:
            return int(text) - 1
        print(f'1～{count}の番号を入力してください（終了はq）。')


def translated_data(value):
    labels = {'chance':'???','boosts':'????','status':'????','volatileStatus':'????','self':'??','atk':'??','def':'??','spa':'??','spd':'??','spe':'???','accuracy':'??','evasion':'??','flinch':'???'}
    if isinstance(value,dict):
        return {labels.get(k,k):translated_data(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [translated_data(v) for v in value]
    if isinstance(value,str):
        return labels.get(value,jp(value))
    return value


def move_info(move):
    data = GenData.from_gen(9).moves.get(move.id, {})
    accuracy = data.get('accuracy', True)
    accuracy = '必中' if accuracy is True else str(accuracy)
    parts = [jp(move.id), ('????' if data.get('type') == 'Psychic' else jp(data.get('type'))), jp(data.get('category')),
             f"威力{data.get('basePower', 0)}", f'命中{accuracy}',
             f"PP {getattr(move, 'current_pp', '?')}/{getattr(move, 'max_pp', '?')}",
             f"優先度{data.get('priority', 0)}"]
    labels = {'secondary':'追加効果','secondaries':'追加効果','boosts':'能力変化',
              'self':'自分への効果','status':'状態異常','volatileStatus':'一時状態',
              'heal':'回復','drain':'吸収','recoil':'反動','selfSwitch':'使用後交代',
              'forceSwitch':'相手を交代','weather':'天候','terrain':'フィールド',
              'sideCondition':'サイド効果','pseudoWeather':'場の効果', 'multihit':'連続攻撃'}
    for key, label in labels.items():
        if data.get(key):
            parts.append(label + '=' + json.dumps(translated_data(data[key]), ensure_ascii=False))
    rules = {'fakeout':'出場直後のみ成功', 'firstimpression':'出場直後のみ成功',
             'suckerpunch':'相手が攻撃技を選び、まだ行動していない場合に成功',
             'protect':'連続使用で成功率低下', 'electroshot':'通常は溜め、雨では即攻撃',
             'weatherball':'天候でタイプ・威力が変化', 'eruption':'自分の残りHPで威力変化',
             'expandingforce':'サイコフィールド等の条件で威力・範囲が変化'}
    if move.id in rules:
        parts.append(rules[move.id])
    if any('Callback' in key or key.startswith('on') for key in data):
        parts.append('条件依存処理あり（完全な成功判定・ダメージ予測ではありません）')
    return ' / '.join(parts)


def mon_info(mon, own):
    status = jp(getattr(mon, 'status', None)) if mon.status else '正常'
    boosts = ', '.join(f'{jp(k)}{v:+}' for k, v in mon.boosts.items() if v) or 'なし'
    types = '/'.join('????' if getattr(t,'name','')=='PSYCHIC' else jp(t) for t in (mon.type_1, mon.type_2) if t is not None)
    text = f'{jp(mon.species)} [{types}] HP {mon.current_hp_fraction:.0%} 状態:{status} ランク:{boosts}'
    if mon.fainted:
        text += '【ひんし】'
    if own:
        text += f' 持ち物:{jp(mon.item)} 特性:{jp(mon.ability)}'
    return text


def event_jp(msg, role):
    def actor(s):
        if ':' not in s:
            return jp(s)
        side, name = s.split(':', 1)
        return ('自分' if side[:2] == role else '相手') + side[2:] + ':' + jp(name.strip())
    ev = msg[1]
    args = list(msg[2:])
    if ev == 'move' and len(args) >= 3:
        return f'{actor(args[0])} → {actor(args[2])}: {jp(args[1])}' + ('（範囲・条件等: ' + ' '.join(args[3:]) + '）' if len(args)>3 else '')
    labels = {'switch':'交代・登場','drag':'強制交代','faint':'ひんし','-damage':'HP減少',
              '-heal':'HP回復','-immune':'無効','-fail':'失敗','-miss':'命中失敗','cant':'行動不可',
              '-boost':'能力上昇','-unboost':'能力低下','-weather':'天候','-fieldstart':'場の効果開始',
              '-fieldend':'場の効果終了','-sidestart':'サイド効果開始','-sideend':'サイド効果終了',
              '-ability':'特性発動','-status':'状態異常','-curestatus':'状態回復','-activate':'効果発動',
              '-start':'状態開始','-end':'状態終了','-item':'持ち物','-enditem':'持ち物消費',
              'turn':'ターン','win':'勝者','tie':'引き分け','-crit':'急所','-supereffective':'効果抜群',
              '-resisted':'効果いまひとつ','-singleturn':'そのターンの効果'}
    return labels.get(ev, ev) + ': ' + ' / '.join(actor(s) if ':' in s and s[:2] in ('p1','p2') else jp(s) for s in args)


class HumanPlayer(PPODoublesPlayer):
    def __init__(self, *args, output_dir, **kwargs):
        super().__init__(*args, ppo_agent=None, training=False, block_fake_out=False, **kwargs)
        self.output_dir = Path(output_dir)
        self.seen_events = {}
        self.decision_count = Counter()
        self.quit_requested = False

    async def prompt(self, function, battle):
        try:
            return await asyncio.to_thread(function,battle)
        except EOFError:
            self.quit_requested = True
            self.training_error.set()
            return None

    async def _handle_battle_request(self, battle, from_teampreview_request=False, maybe_default_order=False):
        request = getattr(battle, 'last_request', None) or getattr(battle, '_last_request', {}) or {}
        if battle.finished or request.get('wait'):
            return
        if battle.battle_tag in getattr(self, '_parsing_battle_messages', ()) and not maybe_default_order:
            return
        if from_teampreview_request and not request.get('teamPreview'):
            return
        if request.get('teamPreview'):
            if not hasattr(self, '_preview_orders_sent'):
                self._preview_orders_sent = set()
            key = (battle.battle_tag, request.get('rqid'))
            if key in self._preview_orders_sent:
                return
            message = await self.prompt(self.teampreview, battle)
            if message is None:
                return
            self._preview_orders_sent.add(key)
        elif 'active' in request or any(request.get('forceSwitch', [])):
            self._sync_active_request(battle)
            order = await self.prompt(self.choose_move, battle)
            if order is None:
                return
            message = order.message
        else:
            return
        await self.ps_client.send_message(message, battle.battle_tag)

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0].lstrip('>')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Public events only; do not copy opponent-private requests.
        with (self.output_dir / f'{tag}.txt').open('a', encoding='utf-8') as f:
            for msg in split_messages[1:]:
                if len(msg)>1 and msg[1] != 'request':
                    f.write('|'.join(msg)+'\n')
        result = await super()._handle_battle_message(split_messages)
        battle = self.battles.get(tag)
        if battle is not None and battle.finished:
            print('\n対戦終了：' + ('勝利' if battle.won else '敗北' if battle.lost else '引き分け'), flush=True)
            self.seen_events.pop(tag, None)
            getattr(self, '_tactical_reports', {}).pop(tag, None)
        return result

    def show_observation(self, battle):
        tag = battle.battle_tag
        flow = self._battle_flows.get(tag)
        self.decision_count[tag] += 1
        vec = self._observation(battle)
        np.save(self.output_dir / f'{tag}_obs_{self.decision_count[tag]:04}.npy', vec)
        report = describe_tactical(battle, own_sets=own_set_metadata(self))
        if not hasattr(self, '_tactical_reports'):
            self._tactical_reports = {}
        self._tactical_reports[tag] = report
        prediction_path = self.output_dir / f'{tag}_obs_{self.decision_count[tag]:04}.predictions.json'
        prediction_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                              default=lambda value: value.tolist()), encoding='utf-8')
        print(f'\n===== 第{battle.turn}ターン：観測情報 =====', flush=True)
        print('エージェントと同じ観測元・観測ベクトルを使用。相手の未公開の技・持ち物・特性は表示しません。')
        print('履歴・技データはモデルではハッシュ圧縮されます。以下は圧縮元の読みやすい表示です。')
        print('天候:', ', '.join(jp(k) for k in battle.weather) or 'なし')
        print('フィールド:', ', '.join(jp(k) for k in battle.fields) or 'なし')
        if flow:
            for (side, name), (start, low, high, layers) in flow.timers.items():
                elapsed = max(0, battle.turn-max(1, start))
                left, right = max(0,low-elapsed), max(0,high-elapsed)
                owner = '共通' if side=='global' else '自分' if side==battle.player_role else '相手'
                duration = f'残り{left}～{right}ターン（推定）' if low != high else f'残り{left}ターン'
                if low == high == 0:
                    duration = f'{layers}層・終了まで継続'
                print(f'  {owner}: {jp(name)} {duration}')
        for own, team in ((True,battle.team),(False,battle.opponent_team)):
            print('\n自分のチーム' if own else '\n相手の公開チーム情報')
            active = battle.active_pokemon if own else battle.opponent_active_pokemon
            for i, mon in enumerate(team.values(),1):
                position = next((f'【場の{n+1}】' for n,m in enumerate(active) if m is mon), '【控え／選出未確定】')
                print(f'{i}. {position} {mon_info(mon, own)}')
                if own:
                    for move in mon.moves.values():
                        print('   '+move_info(move))
                    print('   種族値:', translated_data(dict(mon.base_stats)))
                else:
                    print('   公開済み技:', ', '.join(jp(k) for k in mon.moves) or 'なし')
        if flow:
            print('\n前回の入力以降の対戦の流れ（全履歴は入力h）')
            for turn, msg in flow.events[self.seen_events.get(tag,0):]:
                if len(msg)>1 and msg[1] not in ('','t:','init','title','player','teamsize','gen','tier','rule','j','l','gametype'):
                    print(f'  T{turn} '+event_jp(msg,battle.player_role))
            self.seen_events[tag] = len(flow.events)
        print(format_tactical(report, translate=jp), flush=True)

    def read(self, prompt, battle):
        while True:
            text = input(prompt).strip()
            if text.lower() == 'q':
                raise EOFError('ユーザーが対戦を終了しました')
            if text.lower() == 'd':
                report = getattr(self, '_tactical_reports', {}).get(battle.battle_tag)
                if report is None:
                    report = describe_tactical(battle, own_sets=own_set_metadata(self))
                print(format_tactical(report, detailed=True, translate=jp), flush=True)
                continue
            if text.lower() == 'h':
                flow = self._battle_flows.get(battle.battle_tag)
                for turn, msg in flow.events if flow else []:
                    print(f'T{turn} '+event_jp(msg,battle.player_role))
                continue
            return text

    def teampreview(self, battle):
        self.show_observation(battle)
        size = min(4,len(battle.team))
        while True:
            text = self.read(f'選出{size}体を順番に入力（最初の2体が先発。例: 1 3 5 6、全履歴h、終了q）: ',battle)
            try:
                order = tuple(int(v) for v in text.replace(',',' ').split())
                if len(order)==size and len(set(order))==size and all(1<=v<=len(battle.team) for v in order):
                    index = _teampreview_orders(battle).index(order)
                    return team_preview_order_from_action(battle,index)
            except ValueError:
                pass
            print('重複しない有効な番号を指定してください。')

    def option_text(self,battle,slot,action):
        kind,index,target = _decode_slot_action(action)
        if kind=='pass':
            return '待機（この枠の行動は不要）'
        if kind=='switch':
            return '交代 → '+jp(battle.available_switches[slot][index].species)
        move = battle.available_moves[slot][index]
        if target == 0:
            dest = '自動／自分／範囲（技による）'
        else:
            mons = battle.opponent_active_pokemon if target>0 else battle.active_pokemon
            mon = mons[abs(target)-1]
            dest = ('相手' if target>0 else '自分')+str(abs(target))+':'+(jp(mon.species) if mon else '不在')
        return move_info(move)+' → '+dest

    def _choose_move(self,battle):
        self.show_observation(battle)
        mask = legal_action_mask(battle)
        candidates = list(np.flatnonzero(mask))
        if not candidates:
            raise ValueError('合法手がありません。ログを確認してください。')
        for slot in range(2):
            choices = sorted({decode_action(int(a))[slot] for a in candidates})
            print(f'\n自分の場の{slot+1}：選択肢')
            for i, action in enumerate(choices,1):
                print(f'{i}. '+self.option_text(battle,slot,action))
            while True:
                text = self.read('番号（全履歴h、終了q）: ',battle)
                if text.isdigit() and 1<=int(text)<=len(choices):
                    picked = choices[int(text)-1]
                    candidates = [a for a in candidates if decode_action(int(a))[slot]==picked]
                    break
                print('表示された番号を入力してください。')
        return action_to_order(self,battle,int(candidates[0]),action_mask=mask)


async def main(args):
    teams = load_teams()
    own = args.team or ask_number('自分のチーム番号（1～5）: ',5)+1
    other = args.opponent_team or ask_number('MaxDamageのチーム番号（1～5）: ',5)+1
    cfg = PPOConfig(error_log_path=new_error_log_path().replace('training_errors_','human_errors_'),
                    battle_timeout_seconds=args.timeout)
    output = Path(cfg.error_log_path).with_suffix('')
    output.mkdir(parents=True,exist_ok=True)
    recorder = TrainingErrorRecorder(cfg.error_log_path)
    common = dict(battle_format=EVAL_FORMAT,server_configuration=LOCAL_SERVER,max_concurrent_battles=1,error_recorder=recorder)
    human = HumanPlayer(output_dir=output,team=teams[f'team{own}'],account_configuration=training_account('human'),**common)
    opponent = None
    try:
        opponent = MaxDamageDoublesPlayer(team=teams[f'team{other}'],account_configuration=training_account('maxhuman'),**common)
        print(f'人間team{own} vs MaxDamage team{other} / 保存先: {output}')
        for _ in range(args.battles):
            try:
                await run_training_battle(human,opponent,cfg,battle_format=EVAL_FORMAT)
            except RuntimeError:
                if human.quit_requested:
                    print('?????????????????????????????')
                    return
                raise
        results = dict(human_team=own,opponent_team=other,battles=human.n_finished_battles,
                       wins=human.n_won_battles,losses=human.n_lost_battles)
        (output/'human_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        print('結果:', results)
    finally:
        await stop_players(*([human,opponent] if opponent else [human]))


if __name__ == '__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='人間がteam1～5でMaxDamageと対戦します。Showdownを先に起動してください。')
    parser.add_argument('--team',type=int,choices=range(1,6))
    parser.add_argument('--opponent-team',type=int,choices=range(1,6))
    parser.add_argument('--battles',type=int,default=1)
    parser.add_argument('--timeout',type=float,default=7200,help='1試合の制限秒数（入力待ちを含む）')
    args = parser.parse_args()
    if args.battles<1 or args.timeout<=0:
        parser.error('battlesとtimeoutは正の値を指定してください')
    try:
        asyncio.run(main(args))
    except (EOFError,KeyboardInterrupt):
        print('\n対戦を終了しました。')
