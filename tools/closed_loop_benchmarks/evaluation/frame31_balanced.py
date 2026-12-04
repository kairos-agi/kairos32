"""Opt-in deterministic, measured-cost scheduling; official jobs remain intact."""
import json
import statistics
from pathlib import Path

COST_PATH = Path(__file__).with_name('frame31_costs.json')

def cost(job, costs):
    key = job['benchmark'] + '/' + job['key']
    if key in costs:
        return float(costs[key])
    # Unmeasured clean/random counterparts share task geometry and budgets.
    task = job['key'].split('-', 1)[-1]
    peers = [v for k, v in costs.items()
             if k.startswith(job['benchmark'] + '/') and k.split('/', 1)[1].split('-', 1)[-1] == task]
    if not peers:
        peers = [v / (100 if k.startswith('robotwin/') else 1)
                 for k, v in costs.items() if k.startswith(job['benchmark'] + '/')]
        return statistics.median(peers) * job['episodes'] if peers else 60.0 * job['episodes']
    return statistics.median(peers)

def partition(queue, count, costs):
    if count < 1:
        raise ValueError('Invalid shard count')
    bins = [[] for _ in range(count)]
    loads = [0.0] * count
    # Longest-processing-time first: long RoboTwin tasks start immediately,
    # with short episode jobs filling remaining local executor slots.
    for index, job in sorted(enumerate(queue), key=lambda pair: (-cost(pair[1], costs), pair[0])):
        node = min(range(count), key=lambda i: (loads[i], i))
        bins[node].append(job)
        loads[node] += cost(job, costs)
    return bins

def shard_jobs(queue, shard_count, shard_index):
    if not 0 <= shard_index < shard_count:
        raise ValueError('Invalid shard index')
    return partition(queue, shard_count, json.loads(COST_PATH.read_text()))[shard_index]

def main():
    from evaluation import watch_suite
    watch_suite.shard_jobs = shard_jobs
    watch_suite.main()

if __name__ == '__main__':
    main()
