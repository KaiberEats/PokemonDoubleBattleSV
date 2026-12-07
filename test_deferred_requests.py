import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import unittest
from test_preview_protocol import PreviewProtocolTests, PreviewPlayer
from max_damage_player import MaxDamageDoublesPlayer


class ReadyPlayer(PreviewPlayer):
    _action_request_ready = MaxDamageDoublesPlayer._action_request_ready


class DeferredTests(unittest.IsolatedAsyncioTestCase):
    def setup_player(self):
        original = PreviewProtocolTests().make_player()
        p = ReadyPlayer()
        p.battles, p.ps_client, p.logger = original.battles, original.ps_client, original.logger
        b = p.battles['battle-test-1']
        b.turn = 0
        b.opponent_active_pokemon = [None,None]
        def parse(msg):
            if msg[1]=='turn': b.turn=int(msg[2])
            if msg[1]=='switch': b.opponent_active_pokemon[0]=NS(fainted=False)
        b.parse_message=parse
        return p,b

    async def send(self,p,*events):
        await p._handle_battle_message([[">battle-test-1"],*events])

    async def test_request_before_switch_and_turn_waits_then_sends_once(self):
        p,b=self.setup_player()
        req=['','request',json.dumps({'active':[{},{}],'rqid':4})]
        await self.send(p,req)
        p.ps_client.send_message.assert_not_awaited()
        self.assertNotIn('battle-test-1',p._action_requests_sent)
        await self.send(p,['','switch','p2a: Eevee','Eevee','100/100'])
        p.ps_client.send_message.assert_not_awaited()
        await self.send(p,['','turn','1'])
        p.ps_client.send_message.assert_awaited_once()
        await self.send(p,req,['','turn','1'])
        self.assertEqual(p.ps_client.send_message.await_count,1)
        self.assertFalse(p._deferred_action_requests)

    async def test_public_events_before_request_and_same_batch(self):
        for together in (False,True):
            p,b=self.setup_player()
            events=[['','switch','p2a: Eevee','Eevee','100/100'],['','turn','1']]
            req=['','request',json.dumps({'active':[{},{}],'rqid':4})]
            if together: await self.send(p,req,*events)
            else:
                await self.send(p,*events)
                p.ps_client.send_message.assert_not_awaited()
                await self.send(p,req)
            p.ps_client.send_message.assert_awaited_once()

    async def test_next_request_waits_for_new_public_turn(self):
        p,b=self.setup_player()
        await self.send(p,['','switch','p2a: Eevee','Eevee','100/100'],['','turn','1'],
                        ['','request',json.dumps({'active':[{},{}],'rqid':4})])
        await self.send(p,['','request',json.dumps({'active':[{},{}],'rqid':5})])
        self.assertEqual(p.ps_client.send_message.await_count,1)
        await self.send(p,['','turn','2'])
        self.assertEqual(p.ps_client.send_message.await_count,2)
        self.assertFalse(p._deferred_action_requests)

    async def test_forced_switch_does_not_wait_for_opponent(self):
        p,b=self.setup_player()
        await self.send(p,['','request',json.dumps({'forceSwitch':[True,False],'rqid':5})])
        p.ps_client.send_message.assert_awaited_once()

    async def test_wait_replaces_deferred_request(self):
        p,b=self.setup_player()
        await self.send(p,['','request',json.dumps({'active':[{},{}],'rqid':4})])
        await self.send(p,['','request',json.dumps({'wait':True,'rqid':5})])
        await self.send(p,['','switch','p2a: Eevee','Eevee','100/100'],['','turn','1'])
        p.ps_client.send_message.assert_not_awaited()
        self.assertFalse(p._deferred_action_requests)


if __name__=='__main__': unittest.main()
