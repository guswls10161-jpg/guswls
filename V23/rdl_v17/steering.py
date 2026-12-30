"""V17 전역 하한 증명의 C4 점유량 분기 순서 결정.

HiGHS가 푼 LP에서 C4 한 곳 또는 3×3 밀도 창의 점유량이 소수이면 분기할 수 있다.
proof15.solve_tree가 정한 분기 점수 s의 상위 10개를 가져와 s(1+εp)로 재정렬한다.
기본 최댓값보다 s(1+ε)가 작으면 순서가 역전될 수 없으므로 비교에서 제외한다.
ε는 Qwen 전략 0~3에 따라 2%, 6%, 4.5%, 4.5%다.

각 후보 행에서 현재 LP 배정량 x의 소수부 가중치 w=max(0,min(x,1-x))를 쓴다.
g는 GNN 위험도 가중평균, a는 축 정렬 배정 비중, l은 거리 90백분위수로
정규화한 경로 직선거리의 가중평균이다. 혼잡 점수 c=1-exp(-2·Σw·g)와
대안 다양성 d=1-exp(-0.25·유효 소수 열 수)를 구한다. 모두 [0,1] 범위다.
p=0.45g+0.30Q+0.25P이며 Qwen의 Q는 [0.7g+0.3a,g,c,l]에서 고른다.
PPO의 P는 [a,d,l,c]에서 고른다. 모델의 배선 판단을 분기 우선도에 옮기는
명시적 규칙이며 분기 시점마다 모델을 다시 호출하지 않는다.

양쪽 정수 분기와 정수 검산은 그대로 수행한다. 결정마다 원래 행, 선택된 행,
후보 수와 원래 점수 비율을 증명 파일 trace.steering에 저장한다. changed_branches는
각 시점의 동일한 LP 상태에서 기본 선택과 달랐던 횟수다. 다른 실행의 트리와
일대일 비교한 값이 아니다. 안내를 사용한 탐색에서 하한이 부족하면 certify.attempt가
분기 전 상태부터 기존 방식으로 한 차례 더 풀고 두 시도의 작업을 모두 집계한다.
"""
import hashlib
import json

import numpy as np


class BranchGuide:
    def __init__(self, z, A, payload):
        obj = json.loads(payload)
        risk = np.asarray(obj["risk"], dtype=float)
        if risk.shape != (z.d.n,) or not np.isfinite(risk).all() or risk.min() < 0 or risk.max() > 1:
            raise ValueError("Expected one finite GNN score in [0,1] per active net")
        q, p = obj["qwen"], obj["ppo"]
        if any(type(t) is not int or t not in range(4) for t in (q, p)):
            raise ValueError("Invalid route strategy for proof steering")
        self.n = z.d.n
        self.rows = A
        self.q, self.p = q, p
        self.cap = (.02, .06, .045, .045)[q]
        self.log = dict(guide_sha256=hashlib.sha256(payload).hexdigest(), qwen=q, ppo=p,
                        cap=self.cap, decisions=[])

        # Column k represents an assignment of net z.i[k] to site z.j[k].
        # The same assignment can have both direct and detour columns.
        self.risk = risk[z.i]
        lengths = np.abs(z.d.net[z.i] - z.d.site[z.j])
        span = np.linalg.norm(lengths, axis=1)
        self.long = np.minimum(1., span/max(1., float(np.percentile(span, 90))))
        self.thin = (lengths.min(axis=1) == 0).astype(float)

    def choose(self, ids, quality, x):
        """Return index into the math top-ten list and the on-path audit record."""
        cap = self.cap
        eligible = int(np.count_nonzero(quality * (1 + cap) >= quality[0]))
        if eligible < 2:
            return 0, (int(ids[0] + self.n), 1, 0, 1.0)
        rows = self.rows[ids[:eligible]+self.n]
        x = np.asarray(x, dtype=float)
        # Weight only fractional live arc mass. Integer columns can't explain
        # the nonintegral occupancy that led to this branch.
        weight = np.clip(np.minimum(x, 1-x), 0., .5)
        mass = np.maximum(rows @ weight, 1e-12)
        def mean(feature):
            return (rows @ (weight * feature)) / mass
        g = mean(self.risk)
        span = mean(self.long)
        narrow = mean(self.thin)
        # Risk-weighted local traffic and count of alternative live arcs,
        # both bounded in [0,1] regardless of window size or LP degeneracy.
        pressure = 1 - np.exp(-2*mass*g)
        diversity = 1 - np.exp(-.25*(rows @ (weight > 1e-7).astype(float)))
        q_signal = (.7*g + .3*narrow, g, pressure, span)[self.q]
        p_signal = (narrow, diversity, span, pressure)[self.p]
        policy = np.clip(.45*g + .30*q_signal + .25*p_signal, 0., 1.)
        pick = int(np.argmax(quality[:eligible] * (1 + cap*policy)))
        return pick, (int(ids[0] + self.n), eligible, pick, float(quality[pick]/quality[0]))

    def record(self, chosen, decision, counts):
        """Count executed splits only. Queued but unexplored nodes do not count."""
        original, eligible, rank, ratio = decision
        counts["guided_branches"] += 1
        counts["guided_contests"] += int(eligible > 1)
        counts["changed_branches"] += int(chosen != original)
        self.log["decisions"].append(dict(math_row=original, actual_row=chosen,
            eligible=eligible, original_rank=1+rank, relative_math_score=ratio))
