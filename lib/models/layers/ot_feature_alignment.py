import torch
import torch.nn.functional as F


def sinkhorn_algorithm(cost_matrix, eps=0.1, max_iter=100, device='cpu', tol=1e-6):
    """
    使用Sinkhorn算法计算熵正则化的最优传输计划

    参数:
    cost_matrix: 代价矩阵，形状为 [batch_size, n, m]
    eps: 熵正则化参数，增大此值可提高数值稳定性
    max_iter: 最大迭代次数
    device: 计算设备
    tol: 收敛容差

    返回:
    P: 最优传输计划，形状为 [batch_size, n, m]
    """
    batch_size, n, m = cost_matrix.shape

    # 初始化分布
    a = torch.ones((batch_size, n), device=device) / n
    b = torch.ones((batch_size, m), device=device) / m

    # 数值稳定性处理：减去每行的最大值
    cost_matrix = cost_matrix - cost_matrix.max(dim=2, keepdim=True)[0]

    # 计算Gibbs核，添加一个小的偏移量避免数值下溢
    K = torch.exp(-cost_matrix / eps) + 1e-10

    # Sinkhorn迭代
    u = torch.ones_like(a, device=device)
    for i in range(max_iter):
        # 计算v，并添加小常数避免除以0
        v = b / ((K.transpose(1, 2) @ u.unsqueeze(2)).squeeze(2) + 1e-10)
        u_new = a / ((K @ v.unsqueeze(2)).squeeze(2) + 1e-10)

        # 检查收敛性
        if i % 10 == 0:
            err = (u_new - u).abs().mean()
            if err < tol:
                break

        u = u_new
    # print('=============={}============='.format(i))
    # 计算最优传输计划
    P = u.unsqueeze(2) * K * v.unsqueeze(1)

    return P


def feature_alignment(source_features, target_features, eps=0.1, max_iter=100, device='cpu'):
    """
    使用最优传输理论实现特征对齐，使用余弦距离计算代价矩阵

    参数:
    source_features: 源域特征，形状为 [batch_size, num_source_samples, feature_dim]
    target_features: 目标域特征，形状为 [batch_size, num_target_samples, feature_dim]
    eps: Sinkhorn算法的熵正则化参数
    max_iter: Sinkhorn算法的最大迭代次数
    device: 计算设备

    返回:
    aligned_features: 对齐后的特征，形状为 [batch_size, num_source_samples, feature_dim]
    transport_plan: 最优传输计划，形状为 [batch_size, num_source_samples, num_target_samples]
    """
    # 确保特征在相同设备上
    source_features = source_features.to(device)
    target_features = target_features.to(device)

    # 计算余弦相似度矩阵
    # 首先将特征归一化到单位长度
    source_norm = F.normalize(source_features, p=2, dim=2)
    target_norm = F.normalize(target_features, p=2, dim=2)

    # 计算余弦相似度: [batch_size, num_source, num_target]
    cos_sim = torch.bmm(source_norm, target_norm.transpose(1, 2))

    # 将相似度转换为距离 (余弦距离 = 1 - 余弦相似度)
    cost_matrix = 1.0 - cos_sim

    # 计算最优传输计划
    transport_plan = sinkhorn_algorithm(cost_matrix, eps=eps, max_iter=max_iter, device=device)

    # 应用传输计划进行特征对齐
    aligned_features = transport_plan @ target_features

    return aligned_features, transport_plan


class OTFeatureAlignment(torch.nn.Module):
    """
    基于最优传输的特征对齐模块，使用余弦距离
    """

    def __init__(self, eps=0.1, max_iter=100, device='cpu'):
        super(OTFeatureAlignment, self).__init__()
        self.eps = eps
        self.max_iter = max_iter
        self.device = device

    def forward(self, source, target):
        """
        前向传播方法

        参数:
        source: 源域特征
        target: 目标域特征

        返回:
        aligned_source: 对齐后的源域特征
        """
        aligned_source, _ = feature_alignment(
            source, target,
            eps=self.eps,
            max_iter=self.max_iter,
            device=self.device
        )
        return aligned_source
