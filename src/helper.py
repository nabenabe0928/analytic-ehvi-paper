from __future__ import annotations

import itertools
import math
import torch
import gpytorch
import numpy as np
from scipy.stats import multivariate_normal


def mvn_cdf(mu: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """N(0, cov) の CDF Φ(mu; cov) = P(Z <= mu)"""
    dim = mu.shape[0]
    if dim == 0:
        return torch.tensor(1.0, dtype=mu.dtype)
    if dim == 1:
        std = torch.sqrt(cov[0, 0].clamp_min(1e-12))
        return torch.special.ndtr(mu[0] / std)

    mu_np = mu.detach().cpu().numpy()
    cov_np = cov.detach().cpu().numpy()
    cov_np = 0.5 * (cov_np + cov_np.T) + np.eye(dim) * 1e-10
    val = multivariate_normal.cdf(mu_np, mean=np.zeros(dim), cov=cov_np)
    return torch.tensor(val, dtype=mu.dtype)


# ==========================================
# 2. 直交モーメント Ψ_M(μ; Σ) の計算 (Algorithm 1)
# ==========================================
def orthant_moment(mu: torch.Tensor, cov: torch.Tensor, active_indices=None) -> torch.Tensor:
    """
    Algorithm 1: メモ化再帰による直交モーメント Ψ_M(μ; Σ) の計算
    E[ I[z >= 0] * prod_{m in M} z_m ],  z ~ N(mu, cov)
    """
    K = mu.shape[0]
    if active_indices is None:
        active_indices = frozenset(range(K))
    else:
        active_indices = frozenset(active_indices)

    memo = {}
    params_cache = {frozenset(): (mu, cov)}

    def get_conditioned_params(C: frozenset, k: int):
        """条件付き分布 (μ_{-k|k}, Σ_{-k|k}) を計算してキャッシュ (Eq. 4)"""
        next_C = C | {k}
        if next_C in params_cache:
            return params_cache[next_C]

        cur_mu, cur_cov = params_cache[C]
        rem = sorted(set(range(K)) - C)
        idx_k = rem.index(k)

        var_k = cur_cov[idx_k, idx_k].clamp_min(1e-12)
        mu_k = cur_mu[idx_k]

        # k 以外のインデックスを抽出
        mask = [i for i in range(len(rem)) if i != idx_k]
        if not mask:
            params_cache[next_C] = (
                torch.empty(0, dtype=mu.dtype),
                torch.empty((0, 0), dtype=cov.dtype),
            )
            return params_cache[next_C]

        cov_other_k = cur_cov[mask, idx_k]
        new_mu = cur_mu[mask] - (cov_other_k / var_k) * mu_k
        new_cov = cur_cov[mask][:, mask] - torch.outer(cov_other_k, cov_other_k) / var_k
        new_cov = 0.5 * (new_cov + new_cov.T)

        params_cache[next_C] = (new_mu, new_cov)
        return new_mu, new_cov

    def recurse(M_set: frozenset, C_set: frozenset) -> torch.Tensor:
        key = (M_set, C_set)
        if key in memo:
            return memo[key]

        cur_mu, cur_cov = params_cache[C_set]
        if len(M_set) == 0:
            val = mvn_cdf(cur_mu, cur_cov)
            memo[key] = val
            return val

        def _normal_pdf(x: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
            return torch.exp(-0.5 * (x ** 2) / var) / torch.sqrt(2.0 * math.pi * var)

        rem = sorted(set(range(K)) - C_set)
        # 任意の要素 m in M_set を選択
        m = next(iter(M_set))
        M_prime = M_set - {m}
        idx_m = rem.index(m)

        # 第1項: μ_m * Ψ_{M'}(μ; Σ)
        v = cur_mu[idx_m] * recurse(M_prime, C_set)

        # 第2項: Σ_{m, m'} * Ψ_{M' \ {m'}}(μ; Σ)
        for m_prime in M_prime:
            idx_mp = rem.index(m_prime)
            v = v + cur_cov[idx_m, idx_mp] * recurse(M_prime - {m_prime}, C_set)

        # 第3項: Σ_{m, k} * φ(μ_k; Σ_kk) * Ψ_{M'}(μ_{-k|k}; Σ_{-k|k})
        for k in set(rem) - M_prime:
            idx_k = rem.index(k)
            get_conditioned_params(C_set, k)
            phi_k = _normal_pdf(cur_mu[idx_k], cur_cov[idx_k, idx_k].clamp_min(1e-12))
            v = v + cur_cov[idx_m, idx_k] * phi_k * recurse(M_prime, C_set | {k})

        memo[key] = v
        return v

    return recurse(active_indices, frozenset())


# ==========================================
# 3. 閉形式 Correlated EHVI (Theorem 1)
# ==========================================
def box_decomposition_2d(pareto_Y: torch.Tensor, ref_point: torch.Tensor):
    """
    2目的最小化問題における非劣領域の簡易ボックス分割
    pareto_Y: (P, 2) 参照点より優位なパレート最適解
    """
    # 第1目的で昇順ソート
    idx = torch.argsort(pareto_Y[:, 0])
    Y = pareto_Y[idx]
    P = Y.shape[0]

    boxes = []
    # 領域を x1 軸に沿ってスライスし、(b_low, b_up) のペアを作成
    for i in range(P + 1):
        low_0 = -float("inf") if i == 0 else Y[i - 1, 0].item()
        up_0 = ref_point[0].item() if i == P else Y[i, 0].item()
        low_1 = -float("inf")
        up_1 = ref_point[1].item() if i == 0 else Y[i - 1, 1].item()
        if up_0 > low_0 and up_1 > low_1:
            boxes.append(([low_0, low_1], [up_0, up_1]))
    return boxes


def correlated_ehvi(mu: torch.Tensor, cov: torch.Tensor, boxes: list) -> torch.Tensor:
    """
    Theorem 1 (Eq. 5): 相関ありガウス事後分布に対する閉形式 EHVI
    """
    M = mu.shape[0]
    total_ehvi = torch.tensor(0.0, dtype=mu.dtype)

    for b_low, b_up in boxes:
        # 有限頂点集合 B_h の生成
        dim_choices = []
        for m in range(M):
            choices = [(b_up[m], 0)]  # (値, lowを選んだかフラグ)
            if not math.isinf(b_low[m]):
                choices.append((b_low[m], 1))
            dim_choices.append(choices)

        for vertex_info in itertools.product(*dim_choices):
            b = torch.tensor([v[0] for v in vertex_info], dtype=mu.dtype)
            num_low = sum(v[1] for v in vertex_info)
            sign = -1.0 if (num_low % 2 == 1) else 1.0
            total_ehvi = total_ehvi + sign * orthant_moment(b - mu, cov)

    return total_ehvi


# ==========================================
# 4. GPyTorch による Multi-task GP モデル
# ==========================================
class MultitaskGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, num_tasks=2):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_tasks
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.RBFKernel(), num_tasks=num_tasks, rank=num_tasks
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


# ==========================================
# 5. 動作確認 & MC-EHVI との比較
# ==========================================
if __name__ == "__main__":
    torch.manual_seed(42)

    # 相関のある2目的合成データ (最小化問題)
    train_x = torch.linspace(0, 1, 15).unsqueeze(-1)
    y1 = torch.sin(train_x * 2 * math.pi).squeeze(-1) + 0.05 * torch.randn(15)
    y2 = -0.8 * y1 + 0.3 * torch.cos(train_x * 2 * math.pi).squeeze(-1) + 0.05 * torch.randn(15)
    train_y = torch.stack([y1, y2], dim=-1)

    # Multi-task GP の学習
    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)
    model = MultitaskGPModel(train_x, train_y, likelihood, num_tasks=2)

    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for _ in range(100):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y)
        loss.backward()
        optimizer.step()

    # パレートフロントとボックス分割の準備
    ref_point = torch.tensor([1.5, 1.5])
    # 簡易的な非劣解抽出
    is_pareto = torch.ones(train_y.shape[0], dtype=torch.bool)
    for i in range(train_y.shape[0]):
        if torch.any(torch.all(train_y <= train_y[i], dim=1) & torch.any(train_y < train_y[i], dim=1)):
            is_pareto[i] = False
    pareto_Y = train_y[is_pareto]
    boxes = box_decomposition_2d(pareto_Y, ref_point)

    # テスト点での予測と EHVI 計算
    model.eval()
    likelihood.eval()
    test_x = torch.tensor([[0.35]])
    with torch.no_grad():
        posterior = model(test_x)
        mu = posterior.mean.squeeze(0)             # shape: (2,)
        cov = posterior.covariance_matrix          # shape: (2, 2)

    # 閉形式 EHVI の計算
    ehvi_exact = correlated_ehvi(mu, cov, boxes)

    # 検証用: モンテカルロ法 (100,000 サンプル) による EHVI 推定
    samples = posterior.rsample(torch.Size([100000])).squeeze(1)  # (S, 2)
    mc_hvi = torch.zeros(samples.shape[0])
    for b_low, b_up in boxes:
        vol = torch.ones(samples.shape[0])
        for m in range(2):
            low_val = torch.tensor(b_low[m])
            up_val = torch.tensor(b_up[m])
            vol *= torch.relu(up_val - torch.maximum(low_val, samples[:, m]))
        mc_hvi += vol
    ehvi_mc = mc_hvi.mean()

    print(f"Posterior Mean: {mu.tolist()}")
    print(f"Posterior Cov:\n{cov}")
    print(f"Closed-form Correlated EHVI: {ehvi_exact.item():.6f}")
    print(f"Monte Carlo EHVI (100k):     {ehvi_mc.item():.6f}")
