"""CPU numerical regression checks; does not load a model or start evaluation."""
import os
import unittest
from unittest.mock import patch
import importlib.util
from pathlib import Path
import torch
from evaluation.inactive_noise_bridge import configure, install

from kairos.pipelines.diffsynth._impl.schedulers import flow_match as mod

class Pipe:
    def __init__(self, fail=False, same_shape_co=False):
        self.scheduler_action=mod.FlowMatchScheduler()
        self.scheduler_action.set_timesteps(5)
        self.fail=fail; self.seen=[];self.co_seen=[]
        self.co=torch.ones((1,36,256) if same_shape_co else (1,4,32))
    def _solver_step(self,base,solver,pred,idx,sample):
        return base.step(pred,base.timesteps[idx],sample)
    def infer_action(self, inputs, **kw):
        x=inputs['noise_action']; co=self.co.clone()
        for i,t in enumerate(self.scheduler_action.timesteps):
            self.seen.append(x.clone())
            co=self._solver_step(self.scheduler_action,None,torch.ones_like(co),i,co)
            self.co_seen.append(co.clone())
            if self.fail:raise RuntimeError('injected failure')
            x=self._solver_step(self.scheduler_action,None,torch.full_like(x,13),i,x)
        return {'action':x, 'co_latent':co}

class Checks(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'KAIROS_INACTIVE_SLOT_MODE':'fixed_noise_v1'})
        self.env.start();self.addCleanup(self.env.stop)
        self.noise=torch.randn(1,36,256,generator=torch.Generator().manual_seed(7))
        self.mask=torch.zeros_like(self.noise,dtype=torch.bool);self.mask[...,14:23]=True
    def run_pipe(self,pipe,mask=None):
        configure(pipe,self.mask if mask is None else mask)
        return pipe.infer_action({'noise_action':self.noise.clone()})
    def test_each_step_uses_actual_training_scheduler_bridge(self):
        p=Pipe(); result=self.run_pipe(p)
        for i,x in enumerate(p.seen):
            expected=p.scheduler_action.add_noise(torch.zeros_like(self.noise),self.noise,p.scheduler_action.timesteps[i])
            torch.testing.assert_close(x[~self.mask],expected[~self.mask],rtol=0,atol=0)
        self.assertTrue(torch.equal(result['action'][~self.mask],torch.zeros_like(result['action'][~self.mask])))
    def test_active_updates_and_latent_branch_unchanged(self):
        baseline=Pipe();expected=baseline.infer_action({'noise_action':self.noise.clone()})
        p=Pipe();result=self.run_pipe(p)
        torch.testing.assert_close(result['action'][self.mask],expected['action'][self.mask],rtol=0,atol=0)
        torch.testing.assert_close(result['co_latent'],expected['co_latent'],rtol=0,atol=0)
    def test_same_shape_latent_stream_not_projected(self):
        p=Pipe(same_shape_co=True); b=Pipe(same_shape_co=True)
        expected=b.infer_action({'noise_action':self.noise.clone()})
        result=self.run_pipe(p)
        torch.testing.assert_close(result['co_latent'],expected['co_latent'],rtol=0,atol=0)
    def test_all_active_is_identity(self):
        p=Pipe();b=Pipe();expected=b.infer_action({'noise_action':self.noise.clone()})
        result=self.run_pipe(p,torch.ones_like(self.mask))
        torch.testing.assert_close(result['action'],expected['action'],rtol=0,atol=0)
    def test_all_inactive_finishes_zero(self):
        result=self.run_pipe(Pipe(),torch.zeros_like(self.mask))
        self.assertEqual(result['action'].count_nonzero().item(),0)
    def test_cleanup_after_failure(self):
        p=Pipe(fail=True)
        with self.assertRaisesRegex(RuntimeError,'injected'):self.run_pipe(p)
        self.assertNotIn('_solver_step',p.__dict__)
        self.assertIsNone(p._inactive_bridge_mask)
        p.fail=False;self.run_pipe(p)
    def test_bad_mask_fails_closed(self):
        with self.assertRaises(ValueError):self.run_pipe(Pipe(),self.mask[...,:32])
        with self.assertRaises(ValueError):self.run_pipe(Pipe(),self.mask.float()+0.1)
    def test_legacy_mode_does_not_install(self):
        with patch.dict(os.environ,{'KAIROS_INACTIVE_SLOT_MODE':'legacy'}):
            p=Pipe();configure(p,self.mask)
            self.assertNotIn('infer_action',p.__dict__)
    def test_repeat_requests_use_new_noise_and_mask(self):
        p=Pipe();self.run_pipe(p)
        self.noise=-self.noise;self.mask=~self.mask;p.seen=[]
        self.run_pipe(p)
        expected=p.scheduler_action.add_noise(torch.zeros_like(self.noise),self.noise,p.scheduler_action.timesteps[0])
        torch.testing.assert_close(p.seen[0][~self.mask],expected[~self.mask],rtol=0,atol=0)

if __name__=='__main__':unittest.main(verbosity=2)
