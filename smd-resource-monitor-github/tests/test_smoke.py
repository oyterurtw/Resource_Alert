import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]


class CliSmokeTests(unittest.TestCase):
    def run_cli(self,*args):
        env=os.environ.copy()
        env['PYTHONUTF8']='1'
        env['PYTHONIOENCODING']='utf-8'
        return subprocess.run(
            [sys.executable,*args],cwd=ROOT,capture_output=True,text=True,
            encoding='utf-8',env=env)

    def test_all_help_entries(self):
        for script in ('train.py','evaluate.py','predict.py'):
            with self.subTest(script=script):
                result=self.run_cli(script,'--help')
                self.assertEqual(result.returncode,0,result.stderr)

    def test_cv_dry_run(self):
        result=self.run_cli(
            'train.py','--config','configs/default.json',
            '--dry-run')
        self.assertEqual(result.returncode,0,result.stderr)
        payload=json.loads(result.stdout)
        self.assertEqual(payload['cv_folds'],7)
        self.assertEqual(payload['fold_count'],7)
        self.assertEqual(payload['folds'][0]['train_count'],20)
        self.assertEqual(payload['folds'][0]['val_count'],4)
        self.assertEqual(payload['folds'][0]['test_count'],4)

if __name__=='__main__':
    unittest.main()
