"""The parent can observe an atomic terminal publication concurrent with guard exit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsicomposer.runtime.execution import nested
from rsicomposer.runtime.storage.files import atomic_write, json_bytes


class NestedSupervisorPublicationTests(unittest.TestCase):
    def test_poll_and_cancel_read_result_published_during_identity_lookup(self):
        for method in ('poll', 'terminate'):
            with self.subTest(method=method), TemporaryDirectory() as temp:
                handle = nested._LocalAttachment({'directory': temp, 'pid': 141, 'identity': 'old-process'})

                def just_exited(pid):
                    atomic_write(Path(temp) / 'result.json', json_bytes({'returncode': 0, 'timed_out': False}))
                    return None

                with patch.object(nested, 'process_identity', side_effect=just_exited):
                    self.assertEqual(getattr(handle, method)(), 0 if method == 'poll' else None)

    def test_absent_pid_alone_does_not_prove_cleanup(self):
        with TemporaryDirectory() as temp, patch.object(nested, 'process_identity', return_value=None):
            handle = nested._LocalAttachment({'directory': temp, 'pid': 141, 'identity': 'old-process'})
            with self.assertRaisesRegex(RuntimeError, 'effects remain uncertain'):
                handle.poll()


if __name__ == '__main__':
    unittest.main()
