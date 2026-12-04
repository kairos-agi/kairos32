"""Dedicated profile entry; shared HTTP and inference implementation."""
import os
from evaluation import server
from evaluation.load_model_profile import load_model
from evaluation.server import Policy, make_server

def main():
    if os.environ.get('KAIROS_EVAL_PROFILE') not in ('all_data','no_selfcollected'):
        raise ValueError('Explicit experiment profile required')
    server.load_model=load_model
    server.main()

if __name__=='__main__':main()
