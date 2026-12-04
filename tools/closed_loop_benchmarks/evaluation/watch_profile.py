"""Explicit experiment profiles over the shared scheduler."""
import os
from evaluation.watch_suite import main

if __name__=='__main__':
    if os.environ.get('KAIROS_EVAL_PROFILE') not in ('all_data','no_selfcollected'):
        raise ValueError('Explicit experiment profile required')
    main()
