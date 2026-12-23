from utils.util_1 import set_seed
set_seed(44)
import matplotlib
matplotlib.use('TkAgg')
from datasets.dataset import train_loader
import utils.util_1 as func
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from model.model2 import *
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import os


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count != 0 else 0.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class_names = ['1.2mm ell', '1.2mm occ', '1.8mm ell', '1.8mm occ']

def train_step():
    model = DeepPhysicsGCN().to(device)
    source_graph_gen = func.PhysicalGraphGenerator(num_nodes=8).to(device)
    target_graph_gen = func.PhysicalGraphGenerator(num_nodes=8).to(device)
    optimizer = optim.Adam(list(model.parameters()), lr=0.0012)
    scheduler = StepLR(optimizer, step_size=100, gamma=0)
    num_epochs = 100
    rank_weight, cls_weight, jda_weight, dense_weight = 0.2, 3, 1.5, 1
    loss_cls = nn.CrossEntropyLoss()
    loss_jda = func.SDA_AlignmentLoss()
    loss_dense = func.dense_constraint_loss

    save_dir = "./checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    clc_loss_ = []
    jda_loss_ = []
    rank_loss_ = []
    dense_loss_ = []
    train_acc = []
    test_acc = []

    for epoch in range(num_epochs):
        model.train()

        all_source_preds = []
        all_source_labels = []
        all_target_preds = []
        all_target_labels = []
        source_features_all = []
        target_features_all = []

        # 初始化本 epoch 的平均器
        loss_r_meter = AverageMeter()
        loss_d_meter = AverageMeter()
        loss_k_meter = AverageMeter()
        loss_c_meter = AverageMeter()

        for source_data, target_data, source_label, target_label in train_loader:
            source_data = source_data.float().to(device)
            source_label = source_label.to(device).long()
            target_data = target_data.float().to(device)
            target_label = target_label.to(device).long()

            model.zero_grad()

            S_feat, S_logits, S_adj = model(source_data, adj_weighted=None)
            T_feat, T_logits, T_adj = model(target_data, adj_weighted=None)
            T_labels = torch.argmax(T_logits, dim=1)

            Wf_source = func.calculate_physical_flow_diffs(j_l=0.2, j_g=12)
            Wf_target = func.calculate_physical_flow_diffs(j_l=0.4, j_g=12)

            loss_r = rank_weight * (
                    source_graph_gen.calculate_ranking_loss(S_adj, Wf_source) +
                    target_graph_gen.calculate_ranking_loss(T_adj, Wf_target)
            )

            loss_k = jda_weight * loss_jda(S_feat, T_feat, source_label, T_logits, t=epoch,
            T=num_epochs)
            loss_c = cls_weight * loss_cls(S_logits, source_label)
            loss_d = dense_weight * loss_dense(T_feat, T_labels, t=epoch,
            T=num_epochs, K_classes=4)

            total_loss = loss_r + loss_k + loss_c + loss_d


            total_loss.backward()
            optimizer.step()


            loss_r_meter.update(loss_r.item())
            loss_k_meter.update(loss_k.item())
            loss_c_meter.update(loss_c.item())
            loss_d_meter.update(loss_d.item())

            source_features_all.append(S_feat.detach().cpu().numpy())
            target_features_all.append(T_feat.detach().cpu().numpy())

            all_source_preds.extend(torch.argmax(S_logits, dim=1).cpu().numpy())
            all_source_labels.extend(source_label.cpu().numpy())
            all_target_preds.extend(torch.argmax(T_logits, dim=1).cpu().numpy())
            all_target_labels.extend(target_label.cpu().numpy())

        rank_loss_.append(loss_r_meter.avg)
        jda_loss_.append(loss_k_meter.avg)
        clc_loss_.append(loss_c_meter.avg)
        dense_loss_.append(loss_d_meter.avg)

        source_features_all = np.concatenate(source_features_all, axis=0)
        target_features_all = np.concatenate(target_features_all, axis=0)

        source_acc = accuracy_score(all_source_labels, all_source_preds)
        target_acc = accuracy_score(all_target_labels, all_target_preds)

        train_acc.append(source_acc)
        test_acc.append(target_acc)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
                f"Source Acc: {source_acc:.4f} | "
                f"Target Acc: {target_acc:.4f} | "
                f"Cls Loss: {loss_c_meter.avg:.4f} | "
                f"Rank Loss: {loss_r_meter.avg:.4f} | "
                f"MMD Loss: {loss_k_meter.avg:.4f} |"
                f"dense Loss: {loss_d_meter.avg:.4f}"
              )


        scheduler.step()

        save_path = os.path.join(save_dir, f"model_epoch_{epoch + 1}.pth")
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_acc': source_acc,
            'test_acc': target_acc,
            'clc_loss': loss_c_meter.avg,
            'rank_loss': loss_r_meter.avg,
            'mmd_loss': loss_k_meter.avg,
            'dense_loss': loss_d_meter.avg
            }, save_path)



train_step()




