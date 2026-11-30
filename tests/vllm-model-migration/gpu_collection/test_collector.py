"""CPU 回放同一份调度、两个 worker、分块 prefill 和独立的引擎接受事件。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
import sys

VERIFY = next((Path(__file__).resolve().parents[3]/'skills').rglob('verify-agent/scripts/verify.py')).parent
sys.path.insert(0, str(VERIFY))


class WorkerReplay(unittest.TestCase):
    def replay(self, folder, *, corrupt=False):
        import torch
        from verification.gpu_capture.offline.worker import Recording
        from verification.gpu_capture.offline.package import seal_token
        from verification.gpu_capture.record import write_json
        opts = {'case':{'subset':'default','sample_id':0}, 'prompt_token_ids':[1, 0, 1],
                'trace_id':'trace', 'devices':['4','7'], 'folder':str(folder)}
        runners = []
        for rank in range(2):
            req = NS(prompt_token_ids=opts['prompt_token_ids'], output_token_ids=[], mm_features=[])
            runner = NS(device=torch.device('cpu'),requests={'internal':req},input_batch=NS(req_ids=['internal'],
                        sampling_metadata=NS(all_greedy=True),vocab_size=3),sampler=NS(greedy_sample=lambda x:x.argmax(-1)))
            runner._prepare_inputs = lambda count: (torch.tensor([count-1]),None)
            runner._model_forward = lambda **kw: torch.tensor([[0.,1.,2.]])
            runner.execute_model = lambda schedule,r=runner:self.execute(r,schedule)
            runner.sample_tokens = lambda r=runner:self.sample(r)
            rec = Recording(runner,opts,rank)
            rec.install()
            runners.append((runner,rec))
        for i,(start,ids,accepted) in enumerate(((0,[1,0],[]),(2,[1],[2]),(3,[2],[2]))):
            fid='forward'+str(i)
            packet={'forward_id':fid,'internal_id':'internal','trace_id':'trace','output_index':len(runners[0][0].requests['internal'].output_token_ids)}
            schedule=NS(num_scheduled_tokens={'internal':len(ids)},gpu_collection=packet)
            for runner,_ in runners:
                runner.start,runner.ids,runner.accepted=start,ids,accepted
                runner.execute_model(schedule)
                runner.sample_tokens()
            if accepted:
                write_json(folder/('accepted-'+str(i-1)+'.json'), {**packet,'token_id':1 if corrupt else 2})
        for _,rec in runners:
            rec.close()
        reply=NS(prompt_token_ids=[1,0,1],finished=True,outputs=[NS(token_ids=[2,2],finish_reason='length',stop_reason=None)])
        return seal_token(folder,opts,reply)

    def execute(self,runner,schedule):
        import torch
        runner._prepare_inputs(len(runner.ids))
        logits=runner._model_forward(input_ids=torch.tensor(runner.ids),positions=torch.arange(runner.start,runner.start+len(runner.ids)))
        runner.execute_model_state=NS(logits=logits)

    def sample(self,runner):
        runner.sampler.greedy_sample(runner.execute_model_state.logits)
        runner.requests['internal'].output_token_ids.extend(runner.accepted)
        return NS(sampled_token_ids=[runner.accepted],req_id_to_index={'internal':0})

    def test_all_rank_forwards_and_real_output_only(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            record=self.replay(root)
            self.assertEqual(record['output_token_ids'],[2,2])
            self.assertEqual(record['topology'],{'tp_size':2,'devices':['4','7']})
            self.assertEqual([r['size'] for r in record['raw_logits']],[3,3])
            self.assertEqual(len(list(root.rglob('*.bin'))),4)
            for ref in record['processed_probs']:
                self.assertTrue((root/ref['path']).is_file())

    def test_worker_candidate_is_not_an_accept_event(self):
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError,'接受'):
            self.replay(Path(tmp).resolve(),corrupt=True)

    def test_only_gathered_unpadded_vocab_is_a_prediction(self):
        import torch
        from verification.gpu_capture.offline.worker import Recording
        from verification.runtime.capture.adapters.worker import vector_snapshot

        with TemporaryDirectory() as tmp:
            runner = NS(input_batch=NS(vocab_size=3))
            recorder = Recording(runner, {'folder':tmp}, 0)
            padded = torch.tensor([[1., 2., 3., 99.]])
            valid = padded[:, :3]
            self.assertEqual(recorder.full_row(valid).tolist(), [[1., 2., 3.]])
            self.assertEqual(vector_snapshot(valid, 3)[1]['size'], 3)
            for invalid in (padded, padded[:, :2], valid.argmax(dim=-1)):
                with self.subTest(shape=invalid.shape):
                    with self.assertRaisesRegex(ValueError, '词表'):
                        recorder.full_row(invalid)
                    with self.assertRaisesRegex(ValueError, '词表'):
                        vector_snapshot(invalid, 3)


class EmbeddedTextForward(unittest.TestCase):
    def capture(self, folder, *, mismatched_axis=False, prompt_embeds=None, media=None, foreign_embeds=False):
        import torch
        from verification.gpu_capture.offline.worker import Recording
        ids = torch.tensor([5, 6, 91], dtype=torch.int32)
        embeddings = torch.ones(3, 4)
        # The padding position differs across axes. Only the first two scheduled rows are valid.
        positions = torch.tensor([[0, 1, 2], [0, 1, 8], [0, int(not mismatched_axis), 9]])
        request = NS(prompt_token_ids=[5, 6], output_token_ids=[], mm_features=media, prompt_embeds=prompt_embeds)
        runner = NS(input_batch=NS(req_ids=['q']), requests={'q':request}, input_ids=NS(gpu=ids),
                    supports_mm_inputs=True, inputs_embeds=NS(gpu=embeddings))
        rec = Recording(runner, {'folder':str(folder), 'prompt_token_ids':[5, 6]}, 0)
        rec.packet = {'internal_id':'q', 'output_index':0}
        rec.count, rec.rows = 2, torch.tensor([1])
        rec.forward(lambda **kwargs: None)(input_ids=None, positions=positions,
                                           inputs_embeds=embeddings.clone() if foreign_embeds else embeddings[:])
        return rec.frame

    def test_model_embedded_text_and_repeated_mrope_axes(self):
        with TemporaryDirectory() as tmp:
            frame = self.capture(Path(tmp))
            self.assertEqual((frame['positions'], frame['input_ids']), ([0, 1], [5, 6]))

    def test_reject_unproved_text_and_axes(self):
        for variant in (dict(mismatched_axis=True), dict(media=['image']), dict(prompt_embeds=object()),
                        dict(foreign_embeds=True)):
            with self.subTest(variant=variant), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                self.capture(Path(tmp), **variant)


if __name__=='__main__':
    unittest.main()
