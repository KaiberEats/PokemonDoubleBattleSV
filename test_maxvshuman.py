import asyncio
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch
import numpy as np

from evaluate_maxvshuman import HumanPlayer, jp, move_info
from test_request_slots import RequestSlotTests


class HumanTests(unittest.TestCase):
    def test_translation(self):
        self.assertEqual(jp('stormdrain'), 'よびみず')
        self.assertEqual(jp('Flutter Mane'), 'ハバタクカミ')
        self.assertEqual(jp('unknown-id'), 'unknown-id')

    def test_preview_order_and_validation(self):
        p = object.__new__(HumanPlayer)
        p.show_observation = Mock()
        p.read = Mock(side_effect=['1 1 2 3', '1 2 3', '6 2 3 1'])
        b = NS(team={str(i):None for i in range(6)})
        with redirect_stdout(io.StringIO()):
            self.assertEqual(p.teampreview(b), '/team 6231')
        self.assertEqual(p.read.call_count, 3)

    def test_legal_slot_selection_on_real_battle(self):
        b = RequestSlotTests().make_battle('p1')
        HumanPlayer._sync_active_request(b)
        p = object.__new__(HumanPlayer)
        p.show_observation = Mock()
        p.read = Mock(side_effect=['invalid','1','1'])
        with redirect_stdout(io.StringIO()):
            order = p._choose_move(b)
        self.assertNotIn('pass',order.message)
        self.assertIn('protect',order.message)

    def test_observation_vector_saved_and_opponent_set_hidden(self):
        b = RequestSlotTests().make_battle('p1')
        HumanPlayer._sync_active_request(b)
        p = object.__new__(HumanPlayer)
        p._battle_flows = {}
        p.seen_events = {}
        from collections import Counter
        p.decision_count = Counter()
        vector = np.arange(12,dtype=np.float32)
        p._observation = Mock(return_value=vector)
        with TemporaryDirectory() as directory:
            p.output_dir = Path(directory)
            with redirect_stdout(io.StringIO()):
                p.show_observation(b)
            np.testing.assert_array_equal(np.load(next(p.output_dir.glob('*.npy'))),vector)
        p._observation.assert_called_once_with(b)


    def test_display_predictions_match_actual_ppo_vector_with_own_set_metadata(self):
        import json
        from collections import Counter
        from config import TACTICAL_OFFSET
        from tactical_observation import encode_tactical, TACTICAL_DIM
        from poke_env.teambuilder import ConstantTeambuilder
        battle = RequestSlotTests().make_battle('p1')
        HumanPlayer._sync_active_request(battle)
        player = object.__new__(HumanPlayer)
        player._team = ConstantTeambuilder('Pikachu\nTimid Nature\nIVs: 0 Spe\n- Protect\n\nEevee\nJolly Nature\n- Protect')
        player._battle_flows = {}
        player._move_histories = {}
        player._switch_histories = {}
        player.seen_events = {}
        player.decision_count = Counter()
        with TemporaryDirectory() as directory:
            player.output_dir = Path(directory)
            with redirect_stdout(io.StringIO()):
                player.show_observation(battle)
            vector = np.load(next(player.output_dir.glob('*.npy')))
            records = json.loads(next(player.output_dir.glob('*.predictions.json')).read_text(encoding='utf-8'))
        records['speed_order'] = np.array(records['speed_order'], dtype=np.float32)
        np.testing.assert_array_equal(vector[TACTICAL_OFFSET:TACTICAL_OFFSET + TACTICAL_DIM], encode_tactical(records))
        pikachu = next(mon for mon in records['own'] if mon['species'] == 'pikachu')
        self.assertTrue(pikachu['nature_iv_known'])


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_wait_and_worker_thread(self):
        p = object.__new__(HumanPlayer)
        p._sync_active_request = Mock()
        p.ps_client = NS(send_message=AsyncMock())
        b = NS(finished=False,battle_tag='test',_last_request={'wait':True})
        await p._handle_battle_request(b)
        p.ps_client.send_message.assert_not_awaited()
        thread = threading.get_ident()
        def choose(battle):
            self.assertNotEqual(thread,threading.get_ident())
            return NS(message='/choose move protect, move protect')
        p.choose_move = choose
        b._last_request = {'active':[{},{}],'rqid':4}
        await p._handle_battle_request(b)
        p.ps_client.send_message.assert_awaited_once_with('/choose move protect, move protect','test')

    async def test_preview_is_sent_once(self):
        p = object.__new__(HumanPlayer)
        p.ps_client = NS(send_message=AsyncMock())
        p.teampreview = Mock(return_value='/team 1234')
        b = NS(finished=False,battle_tag='test',_last_request={'teamPreview':True,'rqid':2})
        await p._handle_battle_request(b,from_teampreview_request=True)
        await p._handle_battle_request(b,from_teampreview_request=True)
        p.teampreview.assert_called_once()
        p.ps_client.send_message.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
