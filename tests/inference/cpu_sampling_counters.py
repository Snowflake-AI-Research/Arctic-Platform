"""Standalone CPU contract; import stubs require an isolated interpreter."""
import asyncio
import importlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for name in ('vllm', 'vllm.config', 'vllm.v1', 'vllm.v1.metrics',
             'vllm.v1.metrics.loggers', 'vllm.v1.metrics.stats',
             'vllm.v1.engine', 'vllm.v1.engine.exceptions', 'ray'):
    sys.modules[name] = types.ModuleType(name)
sys.modules['vllm.config'].VllmConfig = object
sys.modules['vllm.v1.engine.exceptions'].EngineDeadError = type('EngineDeadError', (Exception,), {})
sys.modules['vllm.v1.metrics.loggers'].StatLoggerBase = object
for name in ('SchedulerStats', 'IterationStats', 'MultiModalCacheStats'):
    setattr(sys.modules['vllm.v1.metrics.stats'], name, object)
package = types.ModuleType('arctic_platform.inference.server')
package.__path__ = [str(ROOT / 'arctic_platform/inference/server')]
sys.modules[package.__name__] = package
metrics = importlib.import_module(package.__name__ + '.metrics')
worker = importlib.import_module(package.__name__ + '.worker')
scheduler = importlib.import_module(package.__name__ + '.scheduler')
NS = types.SimpleNamespace


class SamplingCounterContract(unittest.TestCase):
    def test_iteration_totals_survive_thinning_eviction_and_repeated_drains(self):
        collector = metrics.WorkerMetricsCollector(max_snapshots=1, min_interval_s=1)
        metrics._COLLECTORS[0] = collector
        actor = worker.InferenceWorker.__new__(worker.InferenceWorker)

        async def drain():
            return actor.drain_metrics()

        handle = NS(drain_metrics=NS(remote=drain), set_replica_id=NS(remote=lambda _: None))
        sched = scheduler.Scheduler([handle], capacity=1024)
        stats = NS(kv_cache_usage=.5, num_running_reqs=1, num_waiting_reqs=0,
                   num_preempted_reqs=1,
                   spec_decoding_stats=NS(num_drafts=2, num_draft_tokens=6, num_accepted_tokens=3))
        iteration = NS(num_generation_tokens=4,
                       prompt_token_stats=NS(computed=0))
        with patch.object(metrics.time, 'time', side_effect=[100., 100.1, 102., 102.1]):
            for _ in range(3):
                collector.push_snapshot(stats, iteration)
            collector.push_snapshot(NS(kv_cache_usage=.5, num_running_reqs=1, num_waiting_reqs=0,
                                       num_preempted_reqs=1, spec_decoding_stats=None), None)
        collector.push_snapshot(None, iteration)
        with patch.dict(sys.modules, psutil=None):
            payload = asyncio.run(sched.drain_metrics())
        replica = payload['replicas'][0]
        self.assertEqual(replica['host_memory'], {})
        self.assertEqual(len(replica['snapshots']), 1)
        totals = replica['engine_totals']
        self.assertEqual({k: v for k, v in totals.items() if k != 'started_at'},
                         dict(num_preempted_reqs=4, num_drafts=6,
                              num_draft_tokens=18, num_accepted_tokens=9))
        again = asyncio.run(sched.drain_metrics())['replicas'][0]
        self.assertEqual(again['snapshots'], [])
        self.assertEqual(again['engine_totals'], totals)
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_drain_reports_the_worker_process_tree_rss_and_node_available_memory(self):
        metrics._COLLECTORS[0] = metrics.WorkerMetricsCollector()
        actor = worker.InferenceWorker.__new__(worker.InferenceWorker)

        async def drain():
            return actor.drain_metrics()

        sched = scheduler.Scheduler([NS(drain_metrics=NS(remote=drain), set_replica_id=NS(remote=lambda _: None))],
                                    capacity=1)
        # A child holding 64 MiB of written pages stands in for the engine core process.
        child = subprocess.Popen([sys.executable, '-c', 'import sys; b = b"x" * (64 << 20); print(flush=True); '
                                  'sys.stdin.read()'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            child.stdout.readline()
            payload = asyncio.run(sched.drain_metrics())
            own = psutil.Process().memory_info().rss
        finally:
            child.stdin.close()
            child.wait()
        memory = json.loads(json.dumps(payload))['replicas'][0]['host_memory']
        self.assertGreater(memory['process_tree_rss_bytes'], own + (64 << 20))
        self.assertLess(0, memory['node_available_bytes'])
        self.assertLess(memory['node_available_bytes'], psutil.virtual_memory().total)

    def test_container_memory_is_read_from_cgroup_v2_else_v1_and_an_unlimited_limit_is_left_out(self):
        limit = psutil.virtual_memory().total
        both = dict(container_memory_limit_bytes=limit, container_memory_usage_bytes=4096)
        usage_only = dict(container_memory_usage_bytes=4096)
        v1 = 'memory/memory.limit_in_bytes', 'memory/memory.usage_in_bytes'
        layouts = {
            'v2': ({'memory.max': f'{limit}\n', 'memory.current': '4096\n'}, both),
            'v2 max': ({'memory.max': 'max\n', 'memory.current': '4096\n'}, usage_only),
            'v1': ({v1[0]: f'{limit}\n', v1[1]: '4096\n'}, both),
            'v1 unlimited': ({v1[0]: '9223372036854771712\n', v1[1]: '4096\n'}, usage_only),
            'neither': ({}, {}),
        }
        for name, (files, expected) in layouts.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as root:
                for rel, text in files.items():
                    Path(root, rel).parent.mkdir(exist_ok=True)
                    Path(root, rel).write_text(text)
                with patch.object(worker, '_CGROUP_ROOT', root):
                    memory = worker._host_memory()
                self.assertEqual({k: v for k, v in memory.items() if k.startswith('container_')}, expected)
                self.assertEqual(set(memory) - set(expected), {'process_tree_rss_bytes', 'node_available_bytes'})

    def test_request_metrics_are_serialized_only_when_vllm_supplies_them(self):
        detail = dict(num_draft_tokens=6, num_accepted_draft_tokens=3,
                      per_step_accepted=[1, 2], per_step_drafted=[3, 3])
        choice = NS(text='x', token_ids=[42], finish_reason='stop', logprobs=None,
                    spec_decode_metrics=NS(to_dict=lambda: detail))
        output = NS(outputs=[choice], prompt_token_ids=[41], num_cached_tokens=0,
                    prompt_logprobs=None)
        result = worker._result_from_output(output, return_sampled_logprobs_only=True)
        self.assertEqual(json.loads(json.dumps(result))['spec_decode_metrics'], detail)
        choice.spec_decode_metrics = None
        result = worker._result_from_output(output, return_sampled_logprobs_only=True)
        self.assertNotIn('spec_decode_metrics', result)

    def test_a_non_finite_sampled_logprob_is_logged_once_per_request(self):
        token_ids = [7, 8, 9, 10, 11]
        values = [-.5, float('nan'), -.25, float('nan'), float('-inf')]
        choice = NS(text='x', token_ids=token_ids, finish_reason='stop', spec_decode_metrics=None,
                    logprobs=[{t: NS(logprob=v, rank=1)} for t, v in zip(token_ids, values)])
        output = NS(outputs=[choice], prompt_token_ids=[41], num_cached_tokens=0, prompt_logprobs=None)
        for sampled_only in (True, False):
            with self.subTest(sampled_only=sampled_only):
                with self.assertLogs('arctic_platform.inference.server', 'WARNING') as logs:
                    result = worker._result_from_output(output, return_sampled_logprobs_only=sampled_only,
                                                        request_id='req-1')
                self.assertEqual(logs.output, [
                    'WARNING:arctic_platform.inference.server:Non-finite sampled logprob in request req-1 '
                    'at position 1 (token 8); 3 of 5 positions non-finite'])
                self.assertEqual(len(result['logprobs']), 5)
        choice.logprobs = [{t: NS(logprob=-.5, rank=1)} for t in token_ids]
        with self.assertNoLogs('arctic_platform.inference.server', 'WARNING'):
            worker._result_from_output(output, return_sampled_logprobs_only=True, request_id='req-2')

    def test_phase_timestamps_reach_results_and_non_streaming_records(self):
        choice = NS(text='x', token_ids=[42], finish_reason='stop', logprobs=None,
                    spec_decode_metrics=None)
        stats = NS(queued_ts=10., scheduled_ts=10.25, first_token_ts=11.5, last_token_ts=12.)
        output = NS(outputs=[choice], prompt_token_ids=[41], num_cached_tokens=0,
                    prompt_logprobs=None, metrics=stats)

        async def generate(prompt, sampling_params):
            return worker._result_from_output(output, return_sampled_logprobs_only=True)

        def remote(*args):
            return NS(as_future=lambda: asyncio.ensure_future(generate(*args)))

        handle = NS(generate=NS(remote=remote), set_replica_id=NS(remote=lambda _: None))
        sched = scheduler.Scheduler([handle], capacity=1024)

        async def run():
            for output.metrics in (stats, None):
                result = json.loads(json.dumps(await sched.submit([41], {})))
                expected = dict(queued_ts=999_990., scheduled_ts=999_990.25, first_token_ts=999_991.5,
                                last_token_ts=999_992.) if output.metrics else {}
                self.assertEqual({k: v for k, v in result.items() if k.endswith('_ts')}, expected)
            return sched._request_records.drain()

        # Only the worker's clock is faked, so it disagrees with the scheduler's as on two hosts.
        with patch.object(worker, 'time', NS(time=lambda: 1_000_000., monotonic=lambda: 20.)):
            stamped, unstamped = asyncio.run(run())
        self.assertAlmostEqual(stamped.completion_time - stamped.first_delta_time, .5, places=5)
        self.assertLess(abs(stamped.first_delta_time - stamped.arrival_time), 60)
        self.assertIsNone(unstamped.first_delta_time)

    def test_each_result_names_the_replica_that_served_it(self):
        def handle(idx):
            async def generate(prompt, sampling_params):
                choice = NS(text=f'w{idx}', token_ids=[42], finish_reason='stop', logprobs=None,
                            spec_decode_metrics=None)
                output = NS(outputs=[choice], prompt_token_ids=prompt, num_cached_tokens=0, prompt_logprobs=None)
                return worker._result_from_output(output, return_sampled_logprobs_only=True)

            def remote(*args):
                return NS(as_future=lambda: asyncio.ensure_future(generate(*args)))

            return NS(generate=NS(remote=remote), set_replica_id=NS(remote=lambda _: None))

        sched = scheduler.Scheduler([handle(0), handle(1)], capacity=1024)
        sched._keys.update(a=0, b=1)

        async def run():
            return await asyncio.gather(*(sched.submit([41], {}, routing_key=key) for key in 'abab'))

        results = json.loads(json.dumps(asyncio.run(run())))
        self.assertEqual([(r['text'], r['replica_id']) for r in results], [('w0', 0), ('w1', 1)] * 2)


if __name__ == '__main__':
    unittest.main()
