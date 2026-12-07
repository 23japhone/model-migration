"""重捕图的命令、实际镜像、模型、环境与图后端源码都必须一致。"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4] / 'skills/vllm-model-migration'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'skills/vllm-precision-align/skills/verify-agent-plus/scripts')]
from precision.diagnostic_capture import graph


class DeploymentTests(unittest.TestCase):
    def test_approved_review_and_its_original_share_only_the_same_raw_verify_identity(self):
        from migration_contracts.graph_equivalence import same_deployment
        raw={'task_id':'verify-agent','operation':'verify','status':'completed','evidence':{'handoff':'h'}}
        review={**raw,'operation':'review','success':True,'inputs':{'source':'v1'}}
        values={'v1':raw,'v2':{**raw,'evidence':{'handoff':'another'}},'review':review}
        self.assertTrue(same_deployment('v1','review',values.__getitem__))
        self.assertTrue(same_deployment('review','v1',values.__getitem__))
        self.assertFalse(same_deployment('review','v2',values.__getitem__))
        review['evidence']={'handoff':'wrong'}
        with self.assertRaises(ValueError):
            same_deployment('v1','review',values.__getitem__)

    def test_equal_command_cannot_hide_different_model_runtime_image_or_hook(self):
        model={'files':{'w':'a'*64,'config':'b'*64},'weight_files':['w']}
        runtime={'kind':'docker','versions':{'vllm':'v'},'files':{'/runtime':'a'*64},
                 'python':'/python','env':{'VLLM_USE_V2_MODEL_RUNNER':'0'}}
        image='sha256:'+'a'*64
        probe={'msprobe_version':'v','graph_versions':{'torch':'t','torch-npu':'n','vllm':'v','vllm-ascend':'a'},
               'graph':{'vllm_ascend.compilation.acl_graph':'a'*64},'executable_realpath':'/python'}
        raw={'inputs':{'service':{'docker':{'image_id':image},'command':['--compilation-config','{"cudagraph_mode":"FULL"}']}}}
        handoff={'model':model,'runtime':runtime,'effective_runtime':'effective',
                 'resource':{'kind':'docker','identity':{'image_id':image}},'worker_capture':{'receipt':'prep'}}
        paths={'effective':{'runtime':runtime},'prep':{'probe':probe}}
        changes=[('model.files.w','c'*64),('model.weight_files',['config']),('runtime.files./runtime','c'*64),
                 ('runtime.env.VLLM_USE_V2_MODEL_RUNNER','1'),('resource.identity.image_id','sha256:'+'c'*64),
                 ('probe.graph_versions.torch','other'),('probe.graph.vllm_ascend.compilation.acl_graph','c'*64),
                 ('effective.env.VLLM_USE_V2_MODEL_RUNNER','1')]
        for field,value in [(None,None),*changes]:
            right=deepcopy(handoff)
            right.update(effective_runtime='effective2',worker_capture={'receipt':'prep2'})
            paths.update(effective2=deepcopy(paths['effective']),prep2=deepcopy(paths['prep']))
            target=right
            if field:
                parts=field.split('.',2)
                if parts[0]=='probe':
                    target=paths['prep2']['probe']
                    parts=parts[1:]
                elif parts[0]=='effective':
                    target=paths['effective2']['runtime']
                    parts=parts[1:]
                for key in parts[:-1]:target=target[key]
                target[parts[-1]]=value
            native={'measurement':{'deployment':'source'}}
            with self.subTest(field=field),patch.object(graph,'handoff',side_effect=[(None,raw,handoff),(None,raw,right)]),patch.object(graph,'bound',side_effect=paths.__getitem__):
                if field:
                    with self.assertRaises(ValueError):graph.deployment(native,'other')
                else:
                    self.assertEqual(graph.deployment(native,'other')['measurement']['deployment'],'other')
