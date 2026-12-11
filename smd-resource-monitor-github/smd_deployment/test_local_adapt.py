import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from .local_adapt import adapt, file_sha
from .test_deployment import sample

class LocalAdaptTests(unittest.TestCase):
    def test_real_checkpoint_contract_and_temporal_split(self):
        source=Path('artifacts/multi_machine_v1/fold_05/model.pt')
        if not source.exists():self.skipTest('原检查点不可用')
        before=file_sha(source)
        with TemporaryDirectory() as d:
            root=Path(d);old=root/'old.jsonl';new=root/'new.jsonl';out=root/'output'
            def write(path,start,count):
                with path.open('w',encoding='utf-8') as f:
                    for i in range(count):
                        r=sample(start+i*10);r.update(system={'machine_id_sha256':'test-host','cpu_logical':4},mode='observation')
                        f.write(json.dumps(r)+'\n')
            write(old,1_700_000_000,1100);write(new,1_700_020_000,550)
            report=adapt(old,new,source,out,epochs=1)
            self.assertGreater(report['partitions']['old_train']['windows'],0)
            self.assertGreater(report['partitions']['new_train']['windows'],0)
            self.assertGreater(report['partitions']['validation']['windows'],0)
            self.assertGreater(report['partitions']['test']['windows'],0)
            original=torch.load(source,map_location='cpu',weights_only=False)
            candidate=torch.load(out/'candidate_checkpoint.pt',map_location='cpu',weights_only=False)
            for key in ('metric_count','window','horizons'):
                self.assertEqual(original[key],candidate[key])
            self.assertEqual([float(x['threshold']) for x in original['thresholds']],
                             [float(x['threshold']) for x in candidate['thresholds']])
            self.assertIn('deployment-target',candidate['normalizers'])
            self.assertTrue(candidate['local_adaptation']['no_anomaly_labels'])
            self.assertTrue(any(not torch.equal(original['model_state_dict'][k],candidate['model_state_dict'][k])
                                for k in original['model_state_dict'] if original['model_state_dict'][k].dtype.is_floating_point))
        self.assertEqual(before,file_sha(source))

if __name__=='__main__':unittest.main()
