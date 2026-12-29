"""CPU-only launcher tests with a simulated scheduler and no CUDA imports."""
import contextlib
import fcntl
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

spec = importlib.util.spec_from_file_location('k23_launcher', Path(__file__).resolve().parents[1]/'run.py')
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class Clock:
    elapsed = 0

    def sleep(self, seconds):
        self.elapsed += seconds

    def monotonic(self):
        return self.elapsed


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        src = Path(self.temp.name)
        self.root = src/'out'
        self.root.mkdir()
        self.lock = os.open(self.root, os.O_RDONLY|os.O_DIRECTORY)
        self.addCleanup(os.close, self.lock)
        fcntl.flock(self.lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('data_v2.py', 'val_v2.py', 'f23_20261226/results/F3/config.json'):
            (src/name).parent.mkdir(parents=True, exist_ok=True)
            (src/name).touch()
        self.args = run.parse(['run', '--out', str(self.root), '--src', str(src), '--gpus', '0','1'])
        self.clock = Clock()
        self.cards = ['GPU-'+str(uuid.uuid4()) for _ in range(2)]
        for uid in self.cards:
            self.addCleanup(Path('/tmp/parse22-I1-'+uid+'.lock').unlink, missing_ok=True)
        self.busy_until = [0, 0]
        self.free = ['24000', '24000']
        self.starts = []
        self.fail = set()
        self.duration = {'K2': 30, 'K3': 5}
        self.queries = 0

    def query(self, fields):
        self.queries += 1
        if fields == 'compute-apps=gpu_uuid':
            return [[u] for u, t in zip(self.cards, self.busy_until) if self.clock.elapsed < t]
        self.assertEqual(fields, 'gpu=index,uuid,memory.total,memory.free,utilization.gpu')
        return [[str(i), uid, '24000', self.free[i], '0'] for i, uid in enumerate(self.cards)]

    def spawn(self, cmd, **kw):
        arm = cmd[cmd.index('--arm')+1]
        uid = kw['env']['CUDA_VISIBLE_DEVICES']
        folder = Path(cmd[cmd.index('--out')+1])
        self.assertEqual(folder, self.root/arm)
        self.assertIn('k23.worker', cmd)
        self.assertTrue(kw['start_new_session'])
        self.assertEqual(kw['pass_fds'][0], self.lock)
        self.assertEqual(len(kw['pass_fds']), 2 if uid else 1)
        self.assertEqual(Path(kw['stdout'].name), self.root/(arm+'.log'))
        folder.mkdir(exist_ok=True)
        self.starts.append((arm, uid, self.clock.elapsed))
        run.save(folder/'config.json', dict(arm=arm, demo=not uid, gpu_uuid=uid, signature='sig'))
        end = self.clock.elapsed + self.duration[arm]
        failed = arm in self.fail
        clock = self.clock

        class Process:
            pid = 700 if arm == 'K2' else 701

            def poll(self):
                if clock.elapsed < end:
                    return None
                if failed:
                    return 1
                (folder/'report').mkdir(exist_ok=True)
                (folder/'report'/'REPORT.md').touch()
                run.save(folder/'complete.json', dict(signature='sig'))
                return 0

        return Process()

    def dispatch(self):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(run, 'time', self.clock), \
             patch.object(run, 'query', self.query), patch.object(run.subprocess, 'Popen', self.spawn), \
             patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0,1'):
            run.supervise(self.args, self.lock)

    def test_simultaneous_and_skip_complete(self):
        self.dispatch()
        self.assertEqual(self.starts, [('K2', self.cards[0], 0), ('K3', self.cards[1], 0)])
        self.queries = 0
        self.dispatch()
        self.assertEqual(len(self.starts), 2)
        self.assertEqual(self.queries, 0)

    def test_serial_on_only_idle_card(self):
        self.args.wait_minutes = 0
        self.busy_until[0] = 300
        self.dispatch()
        self.assertEqual([s[:2] for s in self.starts], [('K2', self.cards[1]), ('K3', self.cards[1])])
        self.assertGreaterEqual(self.starts[1][2], self.duration['K2'])

    def test_newly_freed_card_during_first_run(self):
        self.busy_until[0] = 10
        self.dispatch()
        self.assertEqual(self.starts, [('K2', self.cards[1], 0), ('K3', self.cards[0], 15)])

    def test_locked_and_low_memory_timeout(self):
        self.args.wait_minutes = 1
        self.free[0] = '12000'
        with open('/tmp/parse22-I1-'+self.cards[1]+'.lock', 'w') as other:
            fcntl.flock(other, fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(SystemExit):
                self.dispatch()
        self.assertEqual(self.starts, [])
        self.assertEqual(self.clock.elapsed, 60)
        self.assertEqual(run.load(self.root/'tasks.json')['K2']['state'], 'timeout')

    def test_failure_does_not_kill_peer_and_resume_pins(self):
        self.fail.add('K2')
        with self.assertRaises(SystemExit):
            self.dispatch()
        self.assertEqual(run.load(self.root/'tasks.json')['K3']['state'], 'complete')
        self.fail.clear()
        self.starts.clear()
        self.args.gpus = ['1', '0']
        self.busy_until[0] = self.clock.elapsed + 10
        self.dispatch()
        self.assertEqual(self.starts, [('K2', self.cards[0], 45)])

    def test_interrupt_only_own_worker(self):
        self.busy_until[0] = 300
        with patch.object(self.clock, 'sleep', side_effect=KeyboardInterrupt), \
             patch.object(run.os, 'killpg') as stop, self.assertRaises(KeyboardInterrupt):
            self.dispatch()
        stop.assert_called_once_with(700, run.signal.SIGTERM)
        self.assertEqual(run.load(self.root/'tasks.json')['K2']['state'], 'interrupted')

    def test_cpu_smoke(self):
        self.args = run.parse(['smoke', '--out', str(self.root)])
        self.dispatch()
        self.assertEqual(self.queries, 0)
        self.assertEqual(self.starts, [('K2', '', 0), ('K3', '', 30)])

    def test_paths_only_given_to_k2(self):
        self.args.v_cache = self.args.raw = self.args.images = self.root
        for option in ('--v-cache', '--raw', '--images'):
            self.assertIn(option, run.command(self.args, 'K2'))
            self.assertNotIn(option, run.command(self.args, 'K3'))

    def test_visible_and_distinct(self):
        with patch.object(run, 'query', self.query), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'):
            with self.assertRaises(ValueError):
                run.resolve(['1'])
            with self.assertRaises(ValueError):
                run.resolve(['0', self.cards[0]])


if __name__ == '__main__':
    unittest.main()
