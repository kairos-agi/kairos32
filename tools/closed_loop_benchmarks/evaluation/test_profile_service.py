"""Verify actual model-call arguments and profile separation without GPU allocation."""
import base64,io,os,types,unittest,threading
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from evaluation.server_profile import Policy
from evaluation.server import EVALUATION_PROTOCOL
from evaluation.semantics import HEAD_ROUTES
from evaluation.server import CONTRACTS

class ProfileTest(unittest.TestCase):
 def test_all_embodiments_use_five_steps_and_correct_masks(self):
  raw=io.BytesIO();Image.new('RGB',(32,32)).save(raw,format='PNG')
  original=torch.as_tensor
  for profile in ['all_data']:
   with patch.dict(os.environ,{'KAIROS_EVAL_PROFILE':profile,'KAIROS_INACTIVE_SLOT_MODE':'uas_input_mask_v1'}):
    for name,contract in CONTRACTS.items():
     horizon=64 if name=='robotwin' else 36
     policy=Policy.__new__(Policy);policy.checkpoint='test';policy._head_lock=threading.RLock();calls=[]
     def state(x):return x,np.broadcast_to(contract.mask('state'),x.shape).copy()
     def action(x):return np.where(contract.mask('action'),x,0),contract.mask('action')
     policy.normalizers={name:types.SimpleNamespace(state=state,action=action)}
     policy.conditioning=types.SimpleNamespace(image=lambda b,x:x,prompt=lambda b,x:x,rope=lambda b:dict(action_fps=50 if b=='robotwin' else 20,fps=6.25))
     def pipe(**kw):calls.append(kw);return {'action':torch.zeros((1,horizon,256))}
     bank=types.SimpleNamespace(active=None)
     head=types.SimpleNamespace(active=None)
     def select(route):head.active=route;bank.active=route
     head.select=select
     pipe.dit=types.SimpleNamespace(action_dit=types.SimpleNamespace(head_real=head,action_encoder_real=bank,proprio_encoder=bank))
     policy.model=types.SimpleNamespace(pipe=pipe,evaluation_training_config={})
     with patch('evaluation.server.inference_kwargs',return_value=dict(action_fps=20,fps=6.25,num_frames=13,co_latent_horizon=6,co_latent_fps=5)), patch('torch.as_tensor',side_effect=lambda x,**kw:original(x,**{k:v for k,v in kw.items() if k!='device'})):
      result=policy.predict(dict(benchmark=name,state_uas=[0]*256,horizon=horizon,denoising_steps=5,image_png=base64.b64encode(raw.getvalue()).decode(),prompt='test'))
     self.assertEqual(calls[0]['num_inference_steps'],5)
     self.assertEqual(result['denoising_steps'],5)
     self.assertEqual(result['evaluation_protocol'],EVALUATION_PROTOCOL)
     self.assertTrue(np.array_equal(calls[0]['robot_action_mask'].numpy(),np.broadcast_to(contract.mask('action'),(1,horizon,256))))
     self.assertTrue(np.array_equal(calls[0]['robot_state_mask'].numpy(),np.broadcast_to(contract.mask('state'),(1,256))))
if __name__=='__main__':unittest.main()
