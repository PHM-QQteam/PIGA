import math
import torch
import torch.nn as nn
import numpy as np
import random
from sklearn.decomposition import PCA
from scipy.special import erfinv
from scipy.sparse.csgraph import dijkstra
import pandas as pd
import os


def set_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_De(H, W):
    # 横截面积
    A = H*W
    # 湿周
    Pr = 2*(H+W)
    De = (4 * A) / Pr
    return De, A, Pr

def calculate_We(rho_g, v_g, D_h, rho_l, sigma):

    term1 = (rho_g * v_g**2 * D_h) / sigma
    term2 = ((rho_l - rho_g) / rho_g) ** (1/3)
    We = term1 * term2
    return We

def calculate_Rel(rho_l, v_l, D_h, mu_l):

    Re_l = (rho_l * v_l * D_h) / mu_l
    return Re_l

def phi_z(z_1, We, Re_l, D_h):
    #φ∞
    phi_00 = np.tanh(7.25e-7 * (We ** 1.25) * (Re_l ** 0.25))

    zeta_f1 = z_1 * np.sqrt(Re_l) / (D_h * (We ** 0.25))

    phi_z_val1 = phi_00 * (1 - np.exp(-1.87e-5 * (zeta_f1 ** 2)))

    return phi_z_val1, phi_00


def calculate_dphi_dz(z, D_h, We, Re_l):

    _, phi_oo = phi_z(z, We, Re_l, D_h)
    term1 = 3.74e-5 * phi_oo
    term2 = (Re_l * z) / ((D_h ** 2) * (We ** 0.5))
    exponent_part = ((z * (Re_l ** 0.5)) / (D_h * (We ** 0.25))) ** 2
    term3 = math.exp(-1.87e-5 * exponent_part)
    dphi_dz = term1 * term2 * term3
    return dphi_dz


def calculate_Wf_cha(z_list, j_l=0.5, j_g=12, rho_l=1000, mu_l=0.001, rho_g=1.2, sigma=0.0728, H=0.003, W=0.04):
    z = np.array(z_list)

    D_h, A, Pr = calculate_De(H, W)
    We = calculate_We(rho_g, j_g, D_h, rho_l, sigma)
    Re_l = calculate_Rel(rho_l, j_l, D_h, mu_l)
    phi_vals, _ = phi_z(z, We, Re_l, D_h)

    phi_i = phi_vals[:, None]
    phi_j = phi_vals[None, :]

    z_i = z[:, None]
    z_j = z[None, :]

    numerator = -(rho_l * j_l * A) * (phi_j - phi_i)
    denominator = (z_i - z_j)

    Wf_matrix = np.divide(numerator, denominator,
                          out=np.zeros_like(numerator),
                          where=denominator != 0)

    return Wf_matrix


def calculate_Z_oo( j_l=0.5, j_g=12, rho_l=1000, mu_l=0.001, rho_g=1.2, sigma=0.0728, H=0.003, W=0.04):
     D_h, A, Pr = calculate_De(H, W)
     We = calculate_We(rho_g, j_g, D_h, rho_l, sigma)
     Re_l = calculate_Rel(rho_l, j_l, D_h, mu_l)
     Z = (440 * D_h * (We**0.25))/(Re_l**0.5)

     return print(Z)


def calculate_physical_flow_diffs(
        j_l, j_g,
        z_start=0.01, delta_z=0.015, num_nodes=8,
        rho_l=1000, mu_l=0.001, rho_g=1.2, sigma=0.0728,
        H=0.003, W_channel=0.04
):

    z_nodes = z_start + np.arange(num_nodes) * delta_z
    z_nodes = np.array(z_nodes)

    D_h, A, Pr = calculate_De(H, W_channel)
    We = calculate_We(rho_g, j_g, D_h, rho_l, sigma)
    Re_l = calculate_Rel(rho_l, j_l, D_h, mu_l)

    phi_vals, _ = phi_z(z_nodes, We, Re_l, D_h)

    phi_i = phi_vals[:, None]
    phi_j = phi_vals[None, :]

    z_i = z_nodes[:, None]
    z_j = z_nodes[None, :]

    numerator = -(rho_l * j_l * A) * (phi_j - phi_i)
    denominator = (z_i - z_j)

    Wf_matrix = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0
    )

    return Wf_matrix.astype(np.float32)



class PhysicalGraphGenerator(nn.Module):
    def __init__(self, num_nodes=8):
        super(PhysicalGraphGenerator, self).__init__()
        self.num_nodes = num_nodes

    def calculate_ranking_loss(self, adj, Wf_matrix):
        import torch
        import torch.nn.functional as F

        if adj.dim() == 3:
            W = adj.mean(dim=0)
        else:
            W = adj

        if not isinstance(Wf_matrix, torch.Tensor):
            Wf_matrix = torch.tensor(Wf_matrix, dtype=torch.float32, device=W.device)
        else:
            Wf_matrix = Wf_matrix.to(W.device)

        mask = torch.triu(torch.ones_like(Wf_matrix), diagonal=1).bool()

        Wf_vec = Wf_matrix[mask]
        W_vec = W[mask]

        sort_indices = torch.argsort(Wf_vec)

        W_sorted = W_vec[sort_indices]

        diffs = W_sorted[1:] - W_sorted[:-1]

        loss = 0.1 * torch.sum(F.softplus(-diffs))

        return loss



class MMDloss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMDloss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)

        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples) if n_samples > 1 else torch.tensor(
                1.0).to(source.device)

        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target, weight_s=None, weight_t=None):

        if source.size(0) == 0 or target.size(0) == 0:
            return torch.tensor(0.0, device=source.device)

        batch_size_src = source.size(0)
        batch_size_tgt = target.size(0)
        kernels = self.gaussian_kernel(source, target)

        if weight_s is None or weight_t is None:

            XX = kernels[:batch_size_src, :batch_size_src]
            YY = kernels[batch_size_src:, batch_size_src:]
            XY = kernels[:batch_size_src, batch_size_src:]
            return torch.mean(XX) + torch.mean(YY) - 2 * torch.mean(XY)
        else:
            weight_s = weight_s.view(-1, 1)
            weight_t = weight_t.view(-1, 1)

            ws_sum = torch.sum(weight_s)
            wt_sum = torch.sum(weight_t)

            w_s = weight_s / ws_sum
            w_t = weight_t / wt_sum
            W = torch.cat([w_s, -w_t], dim=0)  # (n_s + n_t, 1)

            matrix_W = torch.mm(W, W.transpose(0, 1))
            loss = torch.sum(kernels * matrix_W)
            return loss


class LMMSDLoss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        super(LMMSDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma

    def gaussian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)

        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target, weight_s=None, weight_t=None):
        n_s = source.size(0)
        n_t = target.size(0)

        if n_s == 0 or n_t == 0:
            return torch.tensor(0.0, device=source.device)

        kernels = self.gaussian_kernel(source, target, kernel_mul=self.kernel_mul,
                                       kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
        kernels_sq = torch.pow(kernels, 2)

        if weight_s is None or weight_t is None:
            w_s = torch.ones(n_s, 1).to(source.device) / n_s
            w_t = torch.ones(n_t, 1).to(target.device) / n_t
        else:
            w_s = weight_s.view(-1, 1) / (torch.sum(weight_s) + 1e-6)
            w_t = weight_t.view(-1, 1) / (torch.sum(weight_t) + 1e-6)

        W_vec = torch.cat([w_s, -w_t], dim=0)
        matrix_W = torch.mm(W_vec, W_vec.transpose(0, 1))

        loss = torch.sum(kernels_sq * matrix_W)
        return loss


class SDA_AlignmentLoss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5, num_classes=4):
        super(SDA_AlignmentLoss, self).__init__()
        self.mmsd_core = LMMSDLoss(kernel_mul=kernel_mul, kernel_num=kernel_num)
        self.num_classes = num_classes

    def forward(self, source_feats, target_feats, source_labels, target_probs, t, T):

        loss_global = self.mmsd_core(source_feats, target_feats)

        loss_subdomain = 0.0
        active_classes = 0

        for c in range(self.num_classes):

            s_mask = (source_labels == c)
            s_c = source_feats[s_mask]


            t_pred_labels = target_probs.argmax(dim=1)
            t_mask = (t_pred_labels == c)
            t_c_candidate = target_feats[t_mask]
            t_probs_c = target_probs[t_mask][:, c]  # 获取该类的预测概率作为软权重

            if s_c.size(0) > 1 and t_c_candidate.size(0) > 1:

                high_conf_idx = get_high_confidence_samples(t_c_candidate, t, T)

                if len(high_conf_idx) > 1:

                    t_c = t_c_candidate[high_conf_idx]
                    w_t_c = t_probs_c[high_conf_idx]

                    w_s_c = torch.ones(s_c.size(0), 1).to(source_feats.device)

                    loss_subdomain += self.mmsd_core(s_c, t_c, weight_s=w_s_c, weight_t=w_t_c)
                    active_classes += 1

        if active_classes > 0:
            loss_subdomain = loss_subdomain / active_classes


        total_loss = 0.01 * loss_subdomain

        return total_loss


def get_dann_schedule(t, T):

    p = float(t) / float(T)
    sched = 2. / (1. + np.exp(-5 * p)) - 1
    return sched


def get_high_confidence_samples(features, t, T, alpha_0=0.2):

    pca = PCA(n_components=1)
    y = pca.fit_transform(features.detach().cpu().numpy()).flatten()

    mu_y = np.mean(y)
    sigma_y = np.std(y)

    sched = get_dann_schedule(t, T)
    alpha_t = alpha_0 + (1 - alpha_0) * sched

    sigma_limit = sigma_y * np.sqrt(2) * erfinv(alpha_t)

    mask = (y >= mu_y - sigma_limit) & (y <= mu_y + sigma_limit)
    return torch.where(torch.from_numpy(mask))[0]


def get_and_print_high_conf(features, logits, t, T, alpha_0=0.2, target_class=1):

    geo_indices = get_high_confidence_samples(features, t, T, alpha_0)

    if len(geo_indices) == 0:
        return None, None, None

    device = logits.device

    probs_all = torch.nn.functional.softmax(logits, dim=1)
    confidences_all, predictions_all = torch.max(probs_all, dim=1)

    geo_indices = geo_indices.to(device)

    selected_labels_temp = predictions_all[geo_indices]

    class_mask = (selected_labels_temp == target_class)

    final_indices = geo_indices[class_mask]

    if len(final_indices) == 0:
        return None, None, None

    selected_probs = confidences_all[final_indices].detach()
    selected_labels = predictions_all[final_indices].detach()

    return final_indices.detach(), selected_labels, selected_probs


def save_to_csv_for_origin(indices, labels, probs, file_id, save_dir=r'C:\Users\Admin\Desktop\111'):

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    idx_np = indices.cpu().numpy()
    lbl_np = labels.cpu().numpy()
    prb_np = probs.cpu().numpy()

    df = pd.DataFrame({
        'Index': idx_np,
        'Class': lbl_np,
        'Confidence': prb_np
    })

    file_path = os.path.join(save_dir, f'Data_{file_id}.csv')
    df.to_csv(file_path, index=False)


def get_geodesic_edge_set(predecessors, n_samples):

    edges = set()
    for i in range(n_samples):
        for j in range(n_samples):
            if i == j: continue
            curr = j
            while curr != -1 and curr != i:
                prev = predecessors[i, curr]
                if prev == -1: break
                edge = tuple(sorted((int(prev), int(curr))))
                edges.add(edge)
                curr = prev
    return edges


def optimized_geodesic_energy(z_k, tau=1.0, p_norm=2):
    N = z_k.size(0)
    if N < 2: return torch.tensor(0.0).to(z_k.device)

    dist_matrix = torch.cdist(z_k, z_k, p=2)
    k = max(5, int(np.log(N)))
    topk_values, topk_indices = torch.topk(dist_matrix, k=min(k + 1, N), largest=False)

    row_indices = torch.arange(N).view(-1, 1).repeat(1, topk_indices.shape[1]).to(z_k.device)

    weighted_edges = topk_values ** p_norm

    adj_np = np.full((N, N), np.inf)
    adj_np[row_indices.cpu(), topk_indices.cpu()] = weighted_edges.detach().cpu().numpy()

    d_F_np = dijkstra(adj_np, directed=False, unweighted=False)
    d_F = torch.from_numpy(d_F_np).to(z_k.device)
    d_F = torch.where(torch.isinf(d_F), torch.zeros_like(d_F), d_F)

    mean_d_F = d_F.mean()
    w_matrix = torch.exp(-(d_F / (mean_d_F)) ** 2 / tau)

    knn_mask = torch.zeros_like(dist_matrix, dtype=torch.bool)
    knn_mask.scatter_(1, topk_indices, True)

    z_diff_sq = dist_matrix ** 2
    E_c = (w_matrix[knn_mask] * z_diff_sq[knn_mask]).mean()

    return E_c


def dense_constraint_loss(features, labels, t, T, K_classes):

    energies = []

    sched = get_dann_schedule(t, T)

    if sched < 0.01:
        return torch.tensor(0.0).to(features.device)

    for c in range(K_classes):
        class_mask = (labels == c)
        if class_mask.sum() < 2: continue

        z_c = features[class_mask]

        high_conf_idx = get_high_confidence_samples(z_c, t, T)

        if len(high_conf_idx) < 2: continue

        z_k = z_c[high_conf_idx]

        E_c = optimized_geodesic_energy(z_k)
        energies.append(E_c)

    if not energies:
        return torch.tensor(0.0).to(features.device)

    energies = torch.stack(energies)
    E_bar = torch.mean(energies)


    L_dense = 0.1 * sched * torch.sum(torch.abs(energies - E_bar))

    return L_dense


