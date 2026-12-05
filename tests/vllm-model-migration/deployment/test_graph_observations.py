"""图证据与普通评分或服务定界结论分别验收。"""
from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[3] / 'skills/vllm-model-migration/scripts'
sys.path.insert(0, str(SCRIPTS))


def complete_trace(scope, identifier):
    rank = {'rank': 0, 'mode': scope['requested_mode'], 'replays': [{'graph_id': 'graph-0'}]}
    return {**scope, 'response_id': identifier, 'status': 'completed', 'tp_size': 1,
            'forwards': [{'ranks': [rank]}]}


class GraphObservations(unittest.TestCase):
    def test_each_http_attempt_is_distinct(self):
        from coordination.runtime.graph_trace import summarize
        ledger = [{'route': '/tokenize'}, {'route': '/v1/chat/completions', 'response_id': 'chat-1'},
                  {'route': '/v1/chat/completions', 'response_id': 'chat-2'}, {'route': '/v1/completions'}]
        result = summarize(ledger, lambda identifier: {'status': 'verified' if identifier == 'chat-1' else 'fallback'})
        self.assertEqual([a['status'] for a in result['requests']], ['not_applicable','verified','fallback','missing'])
        self.assertEqual(result['counts'], {'verified': 1, 'partial': 0, 'fallback': 1, 'missing': 1})

    def test_incomplete_rank_or_runtime_fallback(self):
        from coordination.runtime.graph_trace import classify
        ranks = [{'rank': 0, 'mode': 'FULL', 'replays': [{'graph_id': 'a'}]},
                 {'rank': 1, 'mode': 'FULL', 'replays': [{'graph_id': 'b'}]}]
        trace = {'requested_mode': 'FULL', 'tp_size': 2, 'status': 'completed',
                 'forwards': [{'forward_id':'f', 'ranks':ranks}]}
        self.assertEqual(classify(trace, True), 'verified')
        ranks[1]['replays'].append({'graph_id': 'extra'})
        self.assertEqual(classify(trace, True), 'partial')
        ranks.pop()
        self.assertEqual(classify(trace, True), 'partial')
        for mode in ('NONE', 'PIECEWISE', 'FULL_DECODE_ONLY', 'FULL_AND_PIECEWISE'):
            ranks[0]['mode'] = mode
            self.assertEqual(classify(trace, False), 'fallback', mode)

    def test_archived_proof_damage_is_local_to_one_sample(self):
        import json
        from tempfile import TemporaryDirectory
        from coordination.runtime import sources
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent-plus') / 'scripts'))
        from precision.runtime.evalscope.graph import history
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            scope = {'deployment': {'path': '/work/deploy.json', 'sha256': 'd'*64}, 'requested_mode': 'FULL'}
            rows = []
            for sample in (1, 0):
                identifier = 'chat-' + str(sample)
                path = root / (identifier + '.json')
                path.write_text(json.dumps(complete_trace(scope, identifier)))
                rows.append({'sample_id': sample, 'status': 'verified', 'response_id': identifier,
                             'scored_response': True, 'trace': sources.ref(path)})
            report = root / 'graph-evidence.json'
            report.write_text(json.dumps({'requests': rows, 'scope': scope}))
            task = {'sample_ids': [0, 1], 'graph_scope': scope, 'graph_report': sources.ref(report)}
            self.assertEqual(history(task)['graph_execution']['unverified_samples'], [])
            for row in rows:
                del row['scored_response']
            report.write_text(json.dumps({'requests': rows, 'scope': scope}))
            task['graph_report'] = sources.ref(report)
            predicted = [{'id': i, 'model_output': {'id': 'chat-' + str(i)}} for i in (0, 1)]
            self.assertEqual(history(task, predicted)['graph_execution']['unverified_samples'], [])
            path.write_text('{}')
            result = history(task, predicted)['graph_execution']
            self.assertEqual(result['unverified_samples'], [0])
            self.assertEqual(result['counts']['verified'], 1)
            self.assertEqual(result['requests'][1]['status'], 'missing')

    def test_repeated_prompt_and_retry_match_response_identity(self):
        import json
        from tempfile import TemporaryDirectory
        from coordination.runtime import sources
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent-plus') / 'scripts'))
        from precision.runtime.evalscope.graph import attempts
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            capture = root / 'http-capture'
            capture.mkdir()
            rows = []
            for index, (sample, identifier) in enumerate(((1, 'retry-1'), (0, 'done-0'), (1, 'done-1'))):
                files = {}
                for name, data in [('request.bin', {'prompt': 'same'}), ('response.bin', {'id': identifier})]:
                    path = capture / str(index) / name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(json.dumps(data))
                    files[str(path.relative_to(capture))] = sources.ref(path)['sha256']
                rows.append({'sample_id': sample, 'route': '/v1/completions', 'status': 200, 'files': files})
            (capture / 'index.json').write_text(json.dumps({'requests': rows}))
            predictions = [{'id': i, 'model_output': {'id': f'done-{i}'}} for i in (0, 1)]
            task = {'output_root': str(root), 'subset': 'main', 'sample_ids': [0, 1]}
            result = list(attempts(task, predictions))
            self.assertEqual([(r['sample_id'], r['response_id']) for r in result],
                             [(1, 'retry-1'), (0, 'done-0'), (1, 'done-1')])
            self.assertEqual([r.get('scored_response') for r in result], [False, True, True])
            (capture / '0' / 'response.bin').write_text('{}')
            self.assertIn('identity_error', list(attempts(task, predictions))[0])

    def test_verified_retry_does_not_certify_the_scored_response(self):
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent-plus') / 'scripts'))
        from precision.runtime.evalscope.graph import sample_coverage
        rows = [{'sample_id': 0, 'status': 'verified', 'scored_response': False},
                {'sample_id': 0, 'status': 'fallback', 'scored_response': True}]
        self.assertEqual(sample_coverage({'sample_ids': [0]}, rows)['unverified_samples'], [0])

    def test_invalid_response_id_is_local_to_its_request(self):
        from coordination.runtime.graph_trace import summarize
        ledger = [{'route': '/v1/completions', 'response_id': key} for key in ({'id': 1}, 'ordinary')]
        result = summarize(ledger, lambda key: {'status': 'verified'})
        self.assertEqual([r['status'] for r in result['requests']], ['missing', 'verified'])

    def test_duplicate_service_id_verifies_neither_attempt(self):
        from coordination.runtime.graph_trace import summarize
        duplicate = {'route': '/v1/completions', 'response_id': 'reused'}
        result = summarize([duplicate, duplicate], lambda _: self.fail('重复身份不得用于归因'))
        self.assertEqual(result['counts']['missing'], 2)

    def test_joint_quality_preserves_subset_when_local_sample_numbers_repeat(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from coordination.runtime import sources
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent-plus') / 'scripts'))
        from precision.quality import graph
        with TemporaryDirectory() as folder:
            attempt = Path(folder).resolve()
            root = attempt / 'scope'
            capture = root / 'http-capture'
            capture.mkdir(parents=True)
            scope = {'requested_mode': 'FULL', 'deployment': {'path': '/work/source', 'sha256': '0'*64}}
            tasks = [{'benchmark': 'exam', 'model_abbr': 'demo', 'sample_ids': [0], 'subset': s,
                      'graph_scope': scope} for s in ('math', 'physics')]
            requests = []
            for i, subset in enumerate(('physics', 'math', None)):
                key = f'response-{i}'
                if subset:
                    p = root/'evalscope/predictions/demo'/('exam_' + subset + '.jsonl')
                    p.parent.mkdir(exist_ok=True, parents=True)
                    original = {'id': key, 'choices': [{'stop_reason': 'stop', 'message': {'content': '42'}}]}
                    p.write_text(json.dumps({'model': 'demo', 'index': 0, 'model_output': original}))
                files = {}
                for filename, value in [('request.bin', {'prompt': 'same'}), ('response.bin', {'id': key})]:
                    p = capture / str(i) / filename
                    p.parent.mkdir(exist_ok=True)
                    p.write_text(json.dumps(value))
                    files[str(p.relative_to(capture))] = sources.ref(p)['sha256']
                requests.append({'route': '/v1/completions', 'files': files})
            (capture / 'index.json').write_text(json.dumps({'requests': requests}))
            details = {'tasks': tasks}
            with patch.object(graph.graph_trace, 'read', return_value={'status': 'missing', 'reason': 'offline'}):
                result = graph.archive(attempt, tasks, details)['graph_execution']
            self.assertEqual(result['subsets']['math']['requests'][0]['response_id'], 'response-1')
            self.assertEqual(result['subsets']['physics']['requests'][0]['response_id'], 'response-0')
            self.assertEqual(result['unattributed_requests'][0]['response_id'], 'response-2')
            self.assertEqual(graph.historical(details)['graph_execution'], result)

    def test_functional_cases_bind_verified_http_bytes_and_one_stream_id(self):
        import json
        from tempfile import TemporaryDirectory
        from coordination.runtime import sources
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('verify-agent') / 'scripts'))
        from verification.runtime.capture.aclgraph.functional import case_ledger
        cases = [{'id': k, 'required': True, 'route': '/v1/chat/completions'} for k in ('chat', 'stream')]
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            results = []
            for kind in ('chat', 'stream'):
                p = root / (kind + '.json')
                raw = root / (kind + '.bin')
                body = {'id': 'one'} if kind == 'chat' else {'events': [{'id': 'two'}, {'id': 'two'}]}
                p.write_text(json.dumps(body))
                raw.write_bytes(b'original payload')
                results.append({'kind': kind, 'response': {**sources.ref(p), 'raw_path': str(raw),
                                                           'raw_sha256': sources.ref(raw)['sha256']}})
            self.assertEqual([r['response_id'] for r in case_ledger(cases, results)], ['one', 'two'])
            p.write_text(json.dumps({'events': [{'id': 'two'}, {'id': 'another'}]}))
            results[1]['response'].update(sources.ref(p))
            self.assertIsNone(list(case_ledger(cases, results))[1]['response_id'])
            (root / 'chat.bin').write_bytes(b'changed')
            self.assertIn('identity_error', list(case_ledger(cases, results))[0])

    def test_large_trace_can_be_rechecked_without_loading_it_as_a_manifest(self):
        import json
        from tempfile import TemporaryDirectory
        from coordination.runtime import graph_trace, sources
        from task_assets import sha256
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            scope = {'deployment': {'path': '/work/source', 'sha256': 'a'*64}, 'requested_mode': 'PIECEWISE'}
            path = root / 'trace.json'
            # A large graph response exceeds the control-plane JSON limit.
            with path.open('wb') as stream:
                stream.write(b'{' + b'"padding":"')
                block = b'x' * (1024 * 1024)
                for _ in range(65):
                    stream.write(block)
                stream.write(b'"}')
            trace = {'path': str(path), 'sha256': sha256(path)}
            proof_path = root / 'coverage.json'
            proof_path.write_text(json.dumps({**scope, 'status': 'verified', 'response_id': 'same', 'trace': trace}))
            proof = sources.ref(proof_path)
            self.assertEqual(graph_trace.check_observation(proof, trace, scope, 'same'), 'verified')
            with self.assertRaises(ValueError):
                graph_trace.check_observation(proof, trace, scope, 'another')
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                graph_trace.check_observation(proof, trace, scope, 'same')

    def test_demarcation_history_loses_only_the_damaged_graph_proof(self):
        import json
        from tempfile import TemporaryDirectory
        from coordination.runtime import sources
        from skill_paths import skill_root
        sys.path.insert(0, str(skill_root('three-step-demarcation') / 'scripts'))
        from demarcation import graph
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            scope = {'deployment': {'path': '/work/source', 'sha256': 'a'*64}, 'requested_mode': 'FULL'}
            path = root / 'trace.json'
            trace = complete_trace(scope, 'real')
            path.write_text(json.dumps(trace))
            row = {'response_id': 'real', 'status': 'verified', 'trace': sources.ref(path)}
            report = {'graph_execution': {'scope': scope, 'requests': [row, {'status':'not_applicable'}]}}
            self.assertEqual(graph.historical(report)['graph_execution']['counts']['verified'], 1)
            trace['forwards'][0]['ranks'][0]['mode'] = 'NONE'
            path.write_text(json.dumps(trace))
            row['trace'] = sources.ref(path)
            self.assertEqual(graph.historical(report)['graph_execution']['counts']['fallback'], 1)
            path.write_text('{}')
            result = graph.historical(report)['graph_execution']
            self.assertEqual([r['status'] for r in result['requests']], ['missing', 'not_applicable'])
