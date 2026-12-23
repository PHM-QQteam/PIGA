import torch
import torch.nn as nn
import torch.nn.functional as F



class DeepPhysicsGCN(nn.Module):
    def __init__(self, num_nodes=8, num_classes=4, hidden_dim=128):
        super(DeepPhysicsGCN, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim


        self.cnn_layers = nn.Sequential(
            nn.Conv1d(8, 16, 16, 4, 8),  # Input: (Batch, 8, 1024)
            nn.ReLU(), nn.BatchNorm1d(16), nn.MaxPool1d(2),
            nn.Conv1d(16, 64, 3, 2, 2),
            nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, 2, 2),
            nn.ReLU(), nn.BatchNorm1d(128), nn.MaxPool1d(2),

        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(8)
        self.cnn_flatten_dim = 128 * 8



        self.node_encoder = nn.Sequential(
            nn.Linear(self.cnn_flatten_dim, num_nodes * hidden_dim),
            nn.ReLU(inplace=True))

        self.adj_generator = nn.Linear(self.cnn_flatten_dim, num_nodes * num_nodes)


        self.gcn1_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        self.gcn1_bias = nn.Parameter(torch.FloatTensor(hidden_dim))
        self.gcn2_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        self.gcn2_bias = nn.Parameter(torch.FloatTensor(hidden_dim))
        self.gcn3_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        self.gcn3_bias = nn.Parameter(torch.FloatTensor(hidden_dim))

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)


        self.shared_encoder_fc1 = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.0),
        )
        self.shared_encoder_fc2 = nn.Sequential(
            nn.Linear(64, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for w in [self.gcn1_weight, self.gcn2_weight, self.gcn3_weight]:
            nn.init.xavier_uniform_(w)
        for b in [self.gcn1_bias, self.gcn2_bias, self.gcn3_bias]:
            nn.init.zeros_(b)

    def forward(self, x, adj_weighted):

        x = x.permute(0, 2, 1)
        batch_size = x.size(0)


        feat = self.cnn_layers(x)
        feat = self.adaptive_pool(feat)
        feat = feat.view(batch_size, -1)


        adj_raw = self.adj_generator(feat)  # (B, N*N)
        adj_cnn = adj_raw.view(batch_size, self.num_nodes, self.num_nodes)

        adj_cnn = torch.sigmoid(adj_cnn)


        adj_cnn = (adj_cnn + adj_cnn.transpose(1, 2)) / 2


        I = torch.eye(self.num_nodes, device=adj_cnn.device)
        adj_cnn = adj_cnn * (1 - I) + I


        if adj_weighted is not None:
            if adj_weighted.dim() == 2:
                adj_phy = adj_weighted.unsqueeze(0).expand(batch_size, -1, -1)
            else:
                adj_phy = adj_weighted

            adj = adj_cnn * adj_phy
        else:
            adj = adj_cnn


        h0 = self.node_encoder(feat)
        h0 = h0.view(batch_size, self.num_nodes, self.hidden_dim)


        support1 = torch.bmm(adj, h0)
        h1 = torch.matmul(support1, self.gcn1_weight) + self.gcn1_bias
        h1 = self.ln1(h1)
        h1 = F.relu(h1)
        h1 = F.dropout(h1, 0.0, training=self.training)

        support2 = torch.bmm(adj, h1)
        h2 = torch.matmul(support2, self.gcn2_weight) + self.gcn2_bias
        h2 = self.ln2(h2)
        h2 = F.relu(h2)
        h2 = F.dropout(h2, 0.0, training=self.training)

        support3 = torch.bmm(adj, h2)
        h3 = torch.matmul(support3, self.gcn3_weight) + self.gcn3_bias
        h3 = self.ln3(h3)

        final_features = h3

        graph_embedding = torch.mean(final_features, dim=1)

        out = self.shared_encoder_fc1(graph_embedding)
        logits = self.shared_encoder_fc2(out)

        return feat, logits, adj