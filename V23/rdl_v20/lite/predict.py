"""Inference-only port of V18's two relation GNN, greedy PPO actor and value function."""
import numpy as np
from scipy.special import expit, log_softmax

from .graph import arrays, graph, observation


class Policy:
    def __init__(self, path, version, votes):
        with np.load(path, allow_pickle=False) as archive:
            self.w = dict(archive)
        if any(w.dtype != np.float32 or not np.isfinite(w).all() for w in self.w.values()):
            raise ValueError('Invalid exported layer')
        self.version = version
        self.votes = votes

    def linear(self, name, x):
        return x @ self.w[name + '.weight'].T + self.w[name + '.bias']

    def rank(self, plan):
        key, m, s, t = arrays(plan)
        g = graph(m, s, t)
        x, crowd, conflict = g

        def layer(name, h):
            features = np.concatenate((h, crowd @ h, conflict @ h), axis=1)
            return np.tanh(self.linear(name, features))

        h1 = layer('gnn.layer1', x)
        h2 = layer('gnn.layer2', h1)
        logits = self.linear('gnn.head', np.concatenate((h1, h2), axis=1))
        risk = expit(logits.ravel())
        if not np.isfinite(risk).all():
            raise FloatingPointError('Nonfinite wire risks')
        return key, g, risk

    def global_choice(self):
        # Empirical 0/1-loss minimizer among constant actions, ties go to the first.
        return self.votes.index(max(self.votes))

    def dense(self, name, x):
        for i in (0, 2):
            x = np.tanh(self.linear(f'{name}.{i}', x))
        return self.linear(f'{name}.4', x)

    def act(self, key, graph_data, risk, failed, global_action, step):
        x = observation(graph_data, risk, failed, global_action, step)
        logs = log_softmax(self.dense('actor', x))
        probs = np.exp(logs).astype('f8')
        probs /= probs.sum()
        value = float(self.dense('critic', x)[0])
        if not (np.isfinite(probs).all() and np.isfinite(value)):
            raise FloatingPointError('Nonfinite PPO output')
        action = int(np.argmax(probs))
        return dict(action=action, logp=float(logs[action]), value=value, sample=False,
                    uniform=None, probabilities=probs.tolist(), step=int(step),
                    qwen=global_action, state=x.tolist(), plan_hash=key, version=self.version,
                    previous_failed=[int(i) for i in failed])
