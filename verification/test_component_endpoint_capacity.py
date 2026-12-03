"""The Host model gateway holds a connection for every generation its sessions admit at once."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from urllib.request import Request, urlopen

from rsicomposer.api import AccountedModelBackend, GenerationResponse, ModelRef
from rsicomposer.runtime.models.component_endpoint import ComponentModelServer
from rsicomposer.runtime.models.model_session import HostModelSession

MODEL = ModelRef('engine', 'weights', 'r1')
WIDTH = 48  # Above the gateway's base connection limit of 32.


class Together:
    """Answers only once WIDTH generations are in flight together."""
    def __init__(self):
        self.barrier = Barrier(WIDTH, timeout=20)

    def generate(self, request):
        self.barrier.wait()
        return GenerationResponse('ok', request.model, simulated=True)


class GatewayCapacityTest(unittest.TestCase):
    def test_a_session_can_use_all_of_its_concurrency_through_the_gateway(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        account = AccountedModelBackend(Together(), None, root / 'account', max_calls=WIDTH, max_input_tokens=None,
                                        allowed_models=(MODEL,), max_concurrent=WIDTH)
        server = ComponentModelServer()
        self.addCleanup(server.close)
        attribution = {'component': 'lab:math', 'decision_id': None, 'call_id': 'call'}
        credential = server.issue('lab:math', HostModelSession({MODEL.backend_id: account}, (MODEL,)),
                                  attribution_provider=lambda: dict(attribution))
        body = json.dumps({'model': MODEL.model_id, 'messages': [{'role': 'user', 'content': 'hi'}]}).encode()

        def ask(_):
            request = Request(credential.base_url + '/chat/completions', body, {
                'Authorization': 'Bearer ' + credential.environment()['OPENAI_API_KEY'],
                'Content-Type': 'application/json'})
            with urlopen(request, timeout=30) as response:
                return json.loads(response.read())['choices'][0]['message']['content']

        with ThreadPoolExecutor(WIDTH) as pool:
            self.assertEqual(list(pool.map(ask, range(WIDTH))), ['ok'] * WIDTH)


if __name__ == '__main__':
    unittest.main()
