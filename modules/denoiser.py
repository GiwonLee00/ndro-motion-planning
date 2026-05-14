import torch
import torch.nn as nn

from .layers import PositionalEncoding, ConcatSquashLinear

class TransformerConcatLinear(nn.Module):

    def __init__(self, point_dim, context_dim, tf_layer, residual):
        super().__init__()
        self.residual = residual
        self.pos_emb = PositionalEncoding(d_model=2*context_dim, dropout=0.1, max_len=24)
        self.concat1 = ConcatSquashLinear(2,2*context_dim,context_dim+3)   # 2, 512, 259
        self.layer = nn.TransformerEncoderLayer(d_model=2*context_dim, nhead=4, dim_feedforward=4*context_dim)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=tf_layer)
        self.concat3 = ConcatSquashLinear(2*context_dim,context_dim,context_dim+3)
        self.concat4 = ConcatSquashLinear(context_dim,context_dim//2,context_dim+3)
        self.linear = ConcatSquashLinear(context_dim//2, 2, context_dim+3)
        #self.linear = nn.Linear(128,2)


    def forward(self, x, beta, context):
        batch_size = x.size(0)
        beta = beta.view(batch_size, 1, 1)          # (B, 1, 1)
        context = context.view(batch_size, 1, -1)   # (B, 1, F)

        time_emb = torch.cat([beta, torch.sin(beta), torch.cos(beta)], dim=-1)  # (B, 1, 3)
        ctx_emb = torch.cat([time_emb, context], dim=-1)    # (B, 1, F+3)    # 2,1,259
        # breakpoint()

        # breakpoint()
        x = self.concat1(ctx_emb,x)           # x -> 2,8,2


        # print("x.mean: ", x.mean())
        # print("ctx_emb.mean: ", ctx_emb.mean())
        # if torch.isnan(x.mean()):
        #     print('concat1 print isnan')

        final_emb = x.permute(1,0,2)
        final_emb = self.pos_emb(final_emb)

        # print("x.mean: ", x.mean())
        trans = self.transformer_encoder(final_emb).permute(1,0,2)
        # print("trans1: ", trans.mean())
        trans = self.concat3(ctx_emb, trans)
        # print("trans2: ", trans.mean())
        trans = self.concat4(ctx_emb, trans)
        # print("trans3: ", trans.mean())   # 여기는 잘 전달 돼.
        # print("trans4: ", self.linear(ctx_emb, trans).mean())
        return self.linear(ctx_emb, trans)