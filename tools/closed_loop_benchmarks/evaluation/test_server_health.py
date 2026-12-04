"""CPU-only regression: health cannot queue behind a long model call."""
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, build_opener, ProxyHandler
from evaluation.server import make_server


class HealthTest(unittest.TestCase):
    def test_health_during_serialized_inference(self):
        class SlowPolicy:
            checkpoint = 'test-checkpoint'
            model_contract = {'strict_load': True}
            active = 0
            peak = 0
            calls = 0
            entered = threading.Event()
            release = threading.Event()

            def predict(self, request):
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.entered.set()
                if not self.release.wait(5):
                    raise RuntimeError('Test release timeout')
                self.calls += 1
                self.active -= 1
                return {'ok': True}

        policy = SlowPolicy()
        server = make_server(policy, '127.0.0.1', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = 'http://127.0.0.1:'+str(server.server_port)
        def call():
            with build_opener(ProxyHandler({})).open(Request(url+'/predict', data=b'{}'), timeout=6) as r:
                return json.load(r)
        try:
            with ThreadPoolExecutor(2) as pool:
                first = pool.submit(call)
                self.assertTrue(policy.entered.wait(2))
                second = pool.submit(call)
                try:
                    with build_opener(ProxyHandler({})).open(url+'/health', timeout=1) as r:
                        self.assertEqual(json.load(r)['checkpoint'], policy.checkpoint)
                    self.assertFalse(first.done())
                finally:
                    policy.release.set()
                self.assertTrue(first.result()['ok'])
                self.assertTrue(second.result()['ok'])
            self.assertEqual(policy.calls, 2)
            self.assertEqual(policy.peak, 1)
        finally:
            policy.release.set()
            server.shutdown()
            server.server_close()
            thread.join(2)

if __name__ == '__main__':
    unittest.main()
